from __future__ import annotations

from collections.abc import AsyncGenerator

from app.config import settings
from app.harness.context_pruner import MultimodalContextPruner
from app.harness.llm import BaseLLMProvider
from app.harness.tools import ToolRegistry
from app.harness.types import AgentMessage, ContextPruningMetrics, HarnessEvent


class AgentLoopRunner:
    """
    从零自研的事件驱动 Agent 核心执行循环（ReAct / Multimodal Tool-Calling Loop）：
    核心职责：
      1. 每轮调用大模型前自动运行 `MultimodalContextPruner` 剥离过期渲染图，实时量化并广播节省的 Vision Token；
      2. 解析大模型返回的 `tool_calls`，调用 `ToolRegistry` 执行并将产出的文本 + 新图像拼回上下文；
      3. 全程通过异步生成器 `yield HarnessEvent`，上层 FastAPI 直接桥接为 SSE 流推送到 iOS 客户端；
      4. 严格执行 `max_steps` 安全护栏，杜绝死循环。
    """

    def __init__(
        self,
        llm: BaseLLMProvider,
        tools: ToolRegistry,
        pruner: MultimodalContextPruner | None = None,
        max_steps: int | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.pruner = pruner or MultimodalContextPruner(
            keep_latest_renders=settings.context_keep_latest_render_images
        )
        self.max_steps = max_steps or settings.agent_max_tool_steps
        self.latest_pruning_metrics: ContextPruningMetrics = ContextPruningMetrics()
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    async def run_stream(
        self,
        messages: list[AgentMessage],
    ) -> AsyncGenerator[HarnessEvent, None]:
        tool_schemas = self.tools.openai_schemas()

        for step in range(1, self.max_steps + 1):
            # 1. 多模态滑动窗口上下文裁剪
            pruned_messages, prune_metrics = self.pruner.prune(messages)
            self.latest_pruning_metrics = prune_metrics

            yield HarnessEvent(
                event="context_pruned",
                step=step,
                data=prune_metrics.model_dump(),
            )

            # 2. 调用多模态大模型推理
            try:
                llm_resp = await self.llm.chat(pruned_messages, tools=tool_schemas)
            except Exception as exc:  # noqa: BLE001
                yield HarnessEvent(
                    event="error",
                    step=step,
                    data={"message": str(exc)},
                )
                return
            self.total_prompt_tokens += llm_resp.prompt_tokens
            self.total_completion_tokens += llm_resp.completion_tokens

            if llm_resp.content:
                yield HarnessEvent(
                    event="agent_thinking",
                    step=step,
                    data={"thought": llm_resp.content},
                )

            messages.append(
                AgentMessage(
                    role="assistant",
                    content=llm_resp.content,
                    tool_calls=llm_resp.tool_calls,
                )
            )

            # 3. 若无工具调用，说明 Agent 已收敛得出最终回复
            if not llm_resp.tool_calls:
                yield HarnessEvent(
                    event="agent_completed",
                    step=step,
                    data={
                        "final_reply": llm_resp.content,
                        "total_prompt_tokens": self.total_prompt_tokens,
                        "total_completion_tokens": self.total_completion_tokens,
                        "pruning_metrics": self.latest_pruning_metrics.model_dump(),
                    },
                )
                return

            # 4. 依次执行本轮所有 Tool Calls 并将观察结果（含新渲染图像引用）写回消息历史
            for tc in llm_resp.tool_calls:
                yield HarnessEvent(
                    event="tool_called",
                    step=step,
                    data={
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "arguments": tc.arguments,
                    },
                )

                tool_out = await self.tools.execute(tc.name, tc.arguments)

                messages.append(
                    AgentMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        content=tool_out.content,
                        images=tool_out.images,
                    )
                )

                yield HarnessEvent(
                    event="tool_result",
                    step=step,
                    data={
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "metadata": tool_out.metadata,
                        "attached_images": [img.label or img.image_role for img in tool_out.images],
                    },
                )

        # 达到最大步数安全护栏，正常收尾
        yield HarnessEvent(
            event="agent_completed",
            step=self.max_steps,
            data={
                "final_reply": "已达到最大迭代步数上限，返回当前最新调色成品图。",
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "pruning_metrics": self.latest_pruning_metrics.model_dump(),
            },
        )
