from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.critic_subagent import run_aesthetic_critic_subagent
from app.config import settings
from app.engine.schema import ColorGradingParams, diff_grading_params, merge_grading_params
from app.engine.worker_pool import render_pool
from app.harness.checkpoint import CheckpointManager
from app.harness.llm import BaseLLMProvider, get_llm_provider
from app.harness.loop import AgentLoopRunner
from app.harness.memory import AestheticMemoryManager
from app.harness.tools import ToolOutput, ToolRegistry
from app.harness.types import AgentMessage, HarnessEvent, ImageAttachment
from app.infra.models import GradingSessionModel, StyleCardModel
from app.infra.storage import storage
from app.infra.style_rag import StyleMatchResult, search_style_cards


def _apply_additive_delta(current: ColorGradingParams, delta_patch: dict[str, Any]) -> ColorGradingParams:
    """将增量模式补丁（如曝光 +0.2、色温 +12）安全叠加到当前参数上并自动钳位到合法阈值范围。"""
    cur_dict = current.model_dump()

    def _add_walk(target: dict[str, Any], delta: dict[str, Any], bounds: dict[str, tuple[float, float]]) -> None:
        for k, v in delta.items():
            if k.startswith("_"):
                continue
            if isinstance(v, dict) and isinstance(target.get(k), dict):
                _add_walk(target[k], v, bounds)
            elif isinstance(v, (int, float)) and isinstance(target.get(k), (int, float)):
                lo, hi = bounds.get(k, (-100.0, 100.0))
                target[k] = round(max(lo, min(hi, float(target[k]) + float(v))), 3)

    field_bounds = {
        "exposure": (-3.0, 3.0),
        "r": (-1.0, 1.0),
        "g": (-1.0, 1.0),
        "b": (-1.0, 1.0),
    }
    _add_walk(cur_dict, delta_patch, field_bounds)
    return ColorGradingParams.model_validate(cur_dict)


# ---- Tool Argument Schemas ----
class EmptyArgs(BaseModel):
    pass


class SearchStyleArgs(BaseModel):
    scene_query: str = Field(description="原图画面内容、光影氛围与期望色调的自然语言检索描述")
    detected_tags: list[str] = Field(default_factory=list, description="识别出的场景与光线关键词标签列表")


class RenderParamsArgs(BaseModel):
    style_id: str | None = Field(default=None, description="选用的目标风格卡 ID（首轮必传）")
    use_style_preset_as_base: bool = Field(
        default=True,
        description="True=以所选风格卡基准参数为底叠加 param_patch；False=在当前上一版参数基础上微调",
    )
    param_patch: dict[str, Any] = Field(
        default_factory=dict,
        description="针对原图适配或微调的局部调色参数 JSON（仅传需要修改的字段即可）",
    )
    rationale: str = Field(default="", description="本次调参的简明理由")


class CriticReviewArgs(BaseModel):
    round_num: int = Field(default=1, description="当前调色迭代轮次编号 (1 或 2)")


def _build_grading_system_prompt(user_memory_text: str) -> str:
    return f"""你是专业影像 AI 调色师（AI Color Grading Agent）。
你严禁直接篡改画面像素内容，只通过输出结构化的 5 类参数化调色指令烘焙 3D LUT 来完成高品质摄影调色。

<user_aesthetic_memory>
{user_memory_text}
</user_aesthetic_memory>

`render_with_params` 工具中 `param_patch` 支持的合法 JSON 字段与取值范围（只需传需要调整的局部字段）：
{{
  "white_balance": {{"temperature": -100~100 (负冷蓝/正暖黄), "tint": -100~100 (负偏绿/正洋红)}},
  "tone": {{
    "exposure": -3.0~3.0 (EV曝光档位),
    "contrast": -100~100,
    "highlights": -100~100,
    "shadows": -100~100,
    "whites": -100~100,
    "blacks": -100~100,
    "saturation": -100~100,
    "vibrance": -100~100 (自然饱和度，保护肤色)
  }},
  "curves": {{
    "master": [[0.0, 0.0], [0.25, 0.23], [0.75, 0.78], [1.0, 0.98]],
    "red": [[0.0, 0.0], [1.0, 1.0]],
    "green": [[0.0, 0.0], [1.0, 1.0]],
    "blue": [[0.0, 0.0], [1.0, 1.0]]
  }},
  "hsl": {{
    "red|orange|yellow|green|aqua|blue|purple|magenta": {{
      "hue": -100~100, "saturation": -100~100, "luminance": -100~100
    }}  // 注意：orange 通道是人像肤色核心控制区
  }},
  "color_wheels": {{
    "shadows": {{"r": -1.0~1.0, "g": -1.0~1.0, "b": -1.0~1.0}},
    "midtones": {{"r": -1.0~1.0, "g": -1.0~1.0, "b": -1.0~1.0}},
    "highlights": {{"r": -1.0~1.0, "g": -1.0~1.0, "b": -1.0~1.0}}
  }}
}}

标准自动出片工作流（严控在 {settings.agent_max_grading_rounds} 轮渲染以内快速出片）：
1. 调用 `analyze_uploaded_photo` 获取原图客观明度、动态范围、冷暖偏差与肤色占比；
2. 结合画面视觉内容与用户审美偏好，调用 `search_matching_styles` 从样片风格知识库检索 Top 风格卡；
3. 选定最搭的风格卡（传入 `style_id` 且 `use_style_preset_as_base=true`），在其基准参数模板上针对原图自身曝光/色偏做适配，调用 `render_with_params` 烘焙 3D LUT 渲染预览图；
4. 调用 `review_with_critic_subagent` 委派独立审美质检 Sub-Agent 复核：若返回 PASS 则直接总结交付；若返回 REFINE，设置 `use_style_preset_as_base=false` 再调用 1 次 `render_with_params` 微调后立即交付。

若处于 `[MODE:USER_CHAT_REFINE]` 用户自然语言微调模式：
- 请设置 `use_style_preset_as_base=false`（除非用户要求切换新风格），直接在当前参数基础上传入目标调整后的 `param_patch` 调用 1 次 `render_with_params`，完成后用简明中文回复用户调整了哪些色彩细节。
"""


class GradingAgentService:
    """串联自研 Agent Harness、多模态 Style RAG、多进程 3D LUT 渲染池与 Checkpoint/Memory 持久化的核心编排服务。"""

    def __init__(self, db: AsyncSession, llm: BaseLLMProvider | None = None) -> None:
        self.db = db
        self.llm = llm or get_llm_provider()
        self.checkpoints = CheckpointManager(db)
        self.memories = AestheticMemoryManager(db)

    def _build_runtime_tools(self, session: GradingSessionModel, state: dict[str, Any]) -> ToolRegistry:
        registry = ToolRegistry()
        orig_local_path = str(storage.resolve_path(session.original_image_key))
        orig_att = ImageAttachment(
            image_role="original",
            local_path=orig_local_path,
            public_url=storage.public_url(session.original_image_key),
            label="待修原图",
        )

        async def _handle_analyze(_: EmptyArgs) -> dict[str, Any]:
            full_stats = await render_pool.analyze_image_full(orig_local_path)
            session.original_stats = full_stats
            await self.db.commit()
            state["original_stats"] = full_stats
            return {k: v for k, v in full_stats.items() if k != "oklab_fingerprint"}

        async def _handle_search_styles(args: SearchStyleArgs) -> ToolOutput:
            matches: list[StyleMatchResult] = await search_style_cards(
                self.db,
                query_text=args.scene_query,
                query_tags=args.detected_tags,
                source_stats=state.get("original_stats"),
                user_id=session.user_id,
                top_k=3,
                embed_fn=self.llm.embed,
            )
            state["candidate_styles"] = [m.model_dump() for m in matches]
            imgs: list[ImageAttachment] = []
            if matches:
                top = matches[0]
                state["active_style"] = top
                style_path = str(storage.resolve_path(top.sample_image_key))
                style_att = ImageAttachment(
                    image_role="style_reference",
                    local_path=style_path,
                    public_url=top.sample_image_url,
                    label=f"目标样片:{top.name}",
                )
                state["style_attachment"] = style_att
                imgs.append(style_att)

            payload = {"matches": [m.model_dump() for m in matches]}
            return ToolOutput(content=json.dumps(payload, ensure_ascii=False), images=imgs, metadata=payload)

        async def _handle_render(args: RenderParamsArgs) -> ToolOutput:
            prev_params: ColorGradingParams = state["current_params"]
            style_obj: StyleCardModel | None = None

            if args.style_id:
                style_obj = await self.db.get(StyleCardModel, args.style_id)
                if style_obj:
                    state["selected_style_id"] = style_obj.id
                    state["selected_style_name"] = style_obj.name
                    session.matched_style_id = style_obj.id
                    session.matched_style_name = style_obj.name

            if args.use_style_preset_as_base and style_obj is not None:
                base = ColorGradingParams.model_validate(style_obj.base_params)
            elif args.use_style_preset_as_base and state.get("active_style") is not None:
                top_match: StyleMatchResult = state["active_style"]
                base = ColorGradingParams.model_validate(top_match.base_params)
                state["selected_style_id"] = top_match.id
                state["selected_style_name"] = top_match.name
                session.matched_style_id = top_match.id
                session.matched_style_name = top_match.name
            else:
                base = prev_params

            if args.param_patch.get("_mode") == "additive_delta":
                next_params = _apply_additive_delta(base, args.param_patch)
            else:
                clean_patch = {k: v for k, v in args.param_patch.items() if not k.startswith("_")}
                next_params = merge_grading_params(base, clean_patch)

            state["render_round"] = int(state.get("render_round", 0)) + 1
            r_num = state["render_round"]

            proxy_key, proxy_path = storage.allocate_path("renders", ".jpg")
            lut_key, lut_path = storage.allocate_path("luts", ".cube")
            lut_title = state.get("selected_style_name") or "ColorAgent_Look"

            render_info = await render_pool.render_image(
                input_path=orig_local_path,
                output_path=str(proxy_path),
                params=next_params,
                max_edge=settings.proxy_max_edge,
                cube_output_path=str(lut_path),
                lut_title=lut_title,
            )

            p_diff = diff_grading_params(prev_params, next_params)
            state["prev_params"] = prev_params
            state["current_params"] = next_params
            state["latest_proxy_key"] = proxy_key
            state["latest_lut_key"] = lut_key
            state["latest_render_stats"] = render_info["stats"]
            state["latest_rationale"] = args.rationale

            render_att = ImageAttachment(
                image_role="render_attempt",
                local_path=str(proxy_path),
                public_url=storage.public_url(proxy_key),
                label=f"第{r_num}轮渲染预览",
                version_num=r_num,
            )
            state["latest_render_attachment"] = render_att

            meta = {
                "render_round": r_num,
                "style_name": state.get("selected_style_name"),
                "preview_image_url": storage.public_url(proxy_key),
                "lut_cube_url": storage.public_url(lut_key),
                "param_diff": p_diff,
                "stats": render_info["stats"],
                "rationale": args.rationale,
            }
            return ToolOutput(content=json.dumps(meta, ensure_ascii=False), images=[render_att], metadata=meta)

        async def _handle_critic(args: CriticReviewArgs) -> dict[str, Any]:
            render_att: ImageAttachment | None = state.get("latest_render_attachment")
            if render_att is None:
                return {"verdict": "PASS", "comment": "尚未生成渲染图，跳过复核"}

            verdict_data = await run_aesthetic_critic_subagent(
                llm=self.llm,
                original_image=orig_att,
                style_image=state.get("style_attachment"),
                rendered_image=render_att,
                render_stats=state.get("latest_render_stats") or {},
                style_name=state.get("selected_style_name") or "自动匹配风格",
                round_num=args.round_num,
            )
            state["latest_critic_feedback"] = json.dumps(verdict_data, ensure_ascii=False)
            return verdict_data

        registry.register(
            name="analyze_uploaded_photo",
            description="提取待修原图的客观曝光、动态范围、冷暖平衡与人像肤色区域占比指标",
            args_schema=EmptyArgs,
            handler=_handle_analyze,
        )
        registry.register(
            name="search_matching_styles",
            description="根据原图内容与光线描述，从多模态样片风格知识库（Style RAG）检索最匹配的 Top-3 风格样片卡及基准参数",
            args_schema=SearchStyleArgs,
            handler=_handle_search_styles,
        )
        registry.register(
            name="render_with_params",
            description="输入调色参数补丁，在多进程池烘焙 33^3 3D LUT 并渲染最新预览图与 .cube 文件",
            args_schema=RenderParamsArgs,
            handler=_handle_render,
        )
        registry.register(
            name="review_with_critic_subagent",
            description="委派独立上下文的审美质检 Sub-Agent 客观审查当前渲染图是否存在过曝、死黑或肤色偏色",
            args_schema=CriticReviewArgs,
            handler=_handle_critic,
        )
        return registry

    async def _finalize_full_res_and_checkpoint(
        self,
        *,
        session: GradingSessionModel,
        state: dict[str, Any],
        trigger_type: str,
        user_instruction: str | None,
        final_summary: str,
        messages: list[AgentMessage],
        runner: AgentLoopRunner,
    ):
        """定稿收尾：异步在多进程池渲染原尺寸高分辨率成品大图，并将参数、产物与上下文快照落库为新 Checkpoint。"""
        orig_local_path = str(storage.resolve_path(session.original_image_key))
        final_params: ColorGradingParams = state["current_params"]

        full_key, full_path = storage.allocate_path("renders", ".jpg")
        lut_key = state.get("latest_lut_key")
        if not lut_key:
            lut_key, lut_path_obj = storage.allocate_path("luts", ".cube")
            cube_out = str(lut_path_obj)
        else:
            cube_out = None

        await render_pool.render_image(
            input_path=orig_local_path,
            output_path=str(full_path),
            params=final_params,
            max_edge=None,  # None = 保持用户上传的原始全尺寸高分辨率输出成品图！
            cube_output_path=cube_out,
            lut_title=state.get("selected_style_name") or "ColorAgent_Look",
        )

        proxy_key = state.get("latest_proxy_key") or full_key
        cp = await self.checkpoints.save_checkpoint(
            session_id=session.id,
            trigger_type=trigger_type,
            params=final_params,
            prev_params=state.get("prev_params"),
            proxy_image_key=proxy_key,
            full_image_key=full_key,
            lut_cube_key=lut_key,
            render_stats=state.get("latest_render_stats"),
            style_id=state.get("selected_style_id"),
            user_instruction=user_instruction,
            critic_feedback=state.get("latest_critic_feedback"),
            agent_summary=final_summary,
            messages=messages,
            token_metrics={
                "prompt_tokens": runner.total_prompt_tokens,
                "completion_tokens": runner.total_completion_tokens,
                **runner.latest_pruning_metrics.model_dump(),
            },
        )
        return cp

    async def auto_grade_stream(self, session_id: str) -> AsyncGenerator[HarnessEvent, None]:
        """主流程：上传原图 -> 全自动选风格 -> 上限 2 轮闭环调色 -> 输出高分成品图与 .cube LUT（全程 SSE 流式推送）。"""
        session = await self.db.get(GradingSessionModel, session_id)
        if session is None:
            yield HarnessEvent(event="error", data={"message": f"Session {session_id} not found"})
            return

        session.status = "running"
        await self.db.commit()

        yield HarnessEvent(
            event="session_started",
            step=0,
            data={
                "session_id": session.id,
                "original_image_url": storage.public_url(session.original_image_key),
            },
        )

        mem_prompt = await self.memories.format_memory_prompt(session.user_id)
        orig_path = str(storage.resolve_path(session.original_image_key))
        orig_att = ImageAttachment(
            image_role="original",
            local_path=orig_path,
            public_url=storage.public_url(session.original_image_key),
            label="待修原图",
        )

        state: dict[str, Any] = {
            "current_params": ColorGradingParams(),
            "prev_params": ColorGradingParams(),
            "render_round": 0,
        }
        tools = self._build_runtime_tools(session, state)
        runner = AgentLoopRunner(llm=self.llm, tools=tools)

        messages = [
            AgentMessage(role="system", content=_build_grading_system_prompt(mem_prompt)),
            AgentMessage(
                role="user",
                content="请根据这张照片的画面内容与光影特点，从风格知识库挑选最适合的风格并完成调色出片。",
                images=[orig_att],
            ),
        ]

        final_reply = ""
        async for ev in runner.run_stream(messages):
            if ev.event == "tool_called" and ev.data.get("tool_name") == "review_with_critic_subagent":
                yield HarnessEvent(
                    event="subagent_started",
                    step=ev.step,
                    data={"subagent": "aesthetic_critic", "purpose": "独立空白上下文审美复核"},
                )
            if ev.event == "tool_result" and ev.data.get("tool_name") == "review_with_critic_subagent":
                yield HarnessEvent(
                    event="subagent_finished",
                    step=ev.step,
                    data={"subagent": "aesthetic_critic", "verdict": ev.data.get("metadata")},
                )
            if ev.event == "agent_completed":
                final_reply = str(ev.data.get("final_reply") or "")
                # 在发出最终完成事件前，先把原尺寸成品大图与 Checkpoint 落盘，一并返回成品图 URL！
                cp = await self._finalize_full_res_and_checkpoint(
                    session=session,
                    state=state,
                    trigger_type="auto_grade",
                    user_instruction=None,
                    final_summary=final_reply,
                    messages=messages,
                    runner=runner,
                )
                yield HarnessEvent(
                    event="checkpoint_saved",
                    step=ev.step,
                    data={
                        "checkpoint_id": cp.id,
                        "version_num": cp.version_num,
                        "matched_style_name": session.matched_style_name,
                        "candidate_styles": state.get("candidate_styles", []),
                        "finished_image_url": storage.public_url(cp.full_image_key),
                        "preview_image_url": storage.public_url(cp.proxy_image_key),
                        "lut_cube_url": storage.public_url(cp.lut_cube_key),
                        "params": cp.params,
                        "param_diff": cp.param_diff,
                        "token_metrics": cp.token_metrics,
                    },
                )
            yield ev

    async def chat_refine_stream(
        self,
        session_id: str,
        instruction: str,
        switch_style_id: str | None = None,
    ) -> AsyncGenerator[HarnessEvent, None]:
        """事后自然语言对话微调 / 切换备选风格：从最新 Checkpoint 无缝恢复上下文并自动沉淀用户审美偏好记忆。"""
        session = await self.db.get(GradingSessionModel, session_id)
        if session is None:
            yield HarnessEvent(event="error", data={"message": f"Session {session_id} not found"})
            return

        latest_cp = await self.checkpoints.get_latest_checkpoint(session_id)
        if latest_cp is None:
            yield HarnessEvent(event="error", data={"message": "该会话尚无基础调色版本，请先执行自动调色"})
            return

        # 1. 异步提炼并记录用户的个人长期审美偏好
        updated_mems = await self.memories.extract_and_store_from_instruction(
            instruction=instruction,
            user_id=session.user_id,
        )
        if updated_mems:
            yield HarnessEvent(
                event="memory_updated",
                step=0,
                data={
                    "learned_rules": [m.rule_summary for m in updated_mems],
                },
            )

        # 2. 从 Checkpoint 恢复历史参数与多模态消息树
        restored_params = ColorGradingParams.model_validate(latest_cp.params)
        messages = [AgentMessage.model_validate(m) for m in (latest_cp.messages_snapshot or [])]
        if not messages:
            mem_prompt = await self.memories.format_memory_prompt(session.user_id)
            messages = [AgentMessage(role="system", content=_build_grading_system_prompt(mem_prompt))]

        state: dict[str, Any] = {
            "current_params": restored_params,
            "prev_params": restored_params,
            "selected_style_id": switch_style_id or latest_cp.style_id,
            "selected_style_name": session.matched_style_name,
            "render_round": latest_cp.version_num,
        }
        tools = self._build_runtime_tools(session, state)
        runner = AgentLoopRunner(llm=self.llm, tools=tools, max_steps=4)

        style_hint = f"（同时切换基底风格 ID={switch_style_id}）" if switch_style_id else ""
        messages.append(
            AgentMessage(
                role="user",
                content=(
                    f"[MODE:USER_CHAT_REFINE] 用户对当前第 v{latest_cp.version_num} 版成片提出自然语言微调要求{style_hint}："
                    f"「{instruction}」。请在当前参数基础上调用 `render_with_params` 进行精确调整。"
                ),
            )
        )

        async for ev in runner.run_stream(messages):
            if ev.event == "agent_completed":
                final_reply = str(ev.data.get("final_reply") or "")
                cp = await self._finalize_full_res_and_checkpoint(
                    session=session,
                    state=state,
                    trigger_type="user_chat",
                    user_instruction=instruction,
                    final_summary=final_reply,
                    messages=messages,
                    runner=runner,
                )
                yield HarnessEvent(
                    event="checkpoint_saved",
                    step=ev.step,
                    data={
                        "checkpoint_id": cp.id,
                        "version_num": cp.version_num,
                        "matched_style_name": session.matched_style_name,
                        "finished_image_url": storage.public_url(cp.full_image_key),
                        "preview_image_url": storage.public_url(cp.proxy_image_key),
                        "lut_cube_url": storage.public_url(cp.lut_cube_key),
                        "params": cp.params,
                        "param_diff": cp.param_diff,
                        "token_metrics": cp.token_metrics,
                    },
                )
            yield ev
