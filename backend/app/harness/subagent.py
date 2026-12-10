from __future__ import annotations

from typing import TYPE_CHECKING

from app.harness.types import AgentMessage, ImageAttachment, LLMResponse

if TYPE_CHECKING:
    from app.harness.llm import BaseLLMProvider


class SubAgentRunner:
    """
    自研 Harness 子 Agent 隔离委派器：
    核心设计目的：
      1. 消除确认偏见（Confirmation Bias）：主调色 Agent 自己生成的参数如果自己看图打分，容易自我合理化；
         启动全新空白上下文的 Critic Sub-Agent 仅凭 [原图, 目标样片, 当前渲染图] 独立评审，客观严格。
      2. 隔离上下文污染：样片入库反推与审美质检的中间推理 Token 不会堆积回主循环历史。
    """

    def __init__(self, name: str, system_prompt: str, llm: BaseLLMProvider) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm

    async def run_isolated(
        self,
        task_prompt: str,
        images: list[ImageAttachment] | None = None,
    ) -> LLMResponse:
        fresh_messages = [
            AgentMessage(role="system", content=self.system_prompt),
            AgentMessage(role="user", content=task_prompt, images=images or []),
        ]
        return await self.llm.chat(fresh_messages, tools=None, subagent_name=self.name)
