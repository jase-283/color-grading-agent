from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.engine.schema import ColorGradingParams, diff_grading_params
from app.harness.types import AgentMessage
from app.infra.models import CheckpointModel, GradingSessionModel


class CheckpointManager:
    """
    Agent Harness 状态持久化与 Time-travel 版本回滚管理器：
    每次产生新的调色渲染版本即刻落库，支持：
      1. 断线或跨请求无缝恢复上下文进行自然语言多轮微调；
      2. Time-travel 一键回退到任意历史版本（创建新的 rollback 分支快照，不破坏历史审计链）。
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def next_version_num(self, session_id: str) -> int:
        stmt = select(func.max(CheckpointModel.version_num)).where(CheckpointModel.session_id == session_id)
        max_ver = (await self.db.execute(stmt)).scalar_one_or_none()
        return int(max_ver or 0) + 1

    async def get_checkpoint(self, checkpoint_id: str) -> CheckpointModel | None:
        return await self.db.get(CheckpointModel, checkpoint_id)

    async def get_latest_checkpoint(self, session_id: str) -> CheckpointModel | None:
        sess = await self.db.get(GradingSessionModel, session_id)
        if sess and sess.latest_checkpoint_id:
            cp = await self.db.get(CheckpointModel, sess.latest_checkpoint_id)
            if cp:
                return cp
        stmt = (
            select(CheckpointModel)
            .where(CheckpointModel.session_id == session_id)
            .order_by(CheckpointModel.version_num.desc())
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_checkpoints(self, session_id: str) -> list[CheckpointModel]:
        stmt = (
            select(CheckpointModel)
            .where(CheckpointModel.session_id == session_id)
            .order_by(CheckpointModel.version_num.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def save_checkpoint(
        self,
        *,
        session_id: str,
        trigger_type: str,
        params: ColorGradingParams,
        prev_params: ColorGradingParams | None,
        proxy_image_key: str,
        full_image_key: str | None = None,
        lut_cube_key: str | None = None,
        render_stats: dict[str, Any] | None = None,
        style_id: str | None = None,
        user_instruction: str | None = None,
        critic_feedback: str | None = None,
        agent_summary: str = "",
        messages: list[AgentMessage] | None = None,
        token_metrics: dict[str, Any] | None = None,
    ) -> CheckpointModel:
        prev_cp = await self.get_latest_checkpoint(session_id)
        ver = await self.next_version_num(session_id)

        baseline = prev_params or (
            ColorGradingParams.model_validate(prev_cp.params) if prev_cp else ColorGradingParams()
        )
        p_diff = diff_grading_params(baseline, params)

        cp = CheckpointModel(
            session_id=session_id,
            version_num=ver,
            parent_checkpoint_id=prev_cp.id if prev_cp else None,
            trigger_type=trigger_type,
            user_instruction=user_instruction,
            style_id=style_id or (prev_cp.style_id if prev_cp else None),
            params=params.model_dump(),
            param_diff=p_diff,
            proxy_image_key=proxy_image_key,
            full_image_key=full_image_key,
            lut_cube_key=lut_cube_key,
            render_stats=render_stats or {},
            critic_feedback=critic_feedback,
            agent_summary=agent_summary,
            messages_snapshot=[m.model_dump() for m in (messages or [])],
            token_metrics=token_metrics or {},
        )
        self.db.add(cp)
        await self.db.flush()

        sess = await self.db.get(GradingSessionModel, session_id)
        if sess:
            sess.latest_checkpoint_id = cp.id
            sess.status = "completed"
            if style_id:
                sess.matched_style_id = style_id

        await self.db.commit()
        await self.db.refresh(cp)
        return cp

    async def rollback_to(self, session_id: str, target_checkpoint_id: str) -> CheckpointModel:
        """Time-travel 回滚：复用目标历史版本的参数与渲染产物创建新的头节点，保留完整演进树。"""
        target = await self.get_checkpoint(target_checkpoint_id)
        if target is None or target.session_id != session_id:
            raise ValueError(f"Target checkpoint '{target_checkpoint_id}' not found in session '{session_id}'")

        curr = await self.get_latest_checkpoint(session_id)
        prev_params = ColorGradingParams.model_validate(curr.params) if curr else None
        restored_params = ColorGradingParams.model_validate(target.params)
        restored_msgs = [AgentMessage.model_validate(m) for m in (target.messages_snapshot or [])]

        return await self.save_checkpoint(
            session_id=session_id,
            trigger_type="rollback",
            params=restored_params,
            prev_params=prev_params,
            proxy_image_key=target.proxy_image_key,
            full_image_key=target.full_image_key,
            lut_cube_key=target.lut_cube_key,
            render_stats=target.render_stats,
            style_id=target.style_id,
            user_instruction=f"回滚至历史版本 v{target.version_num}",
            agent_summary=f"已通过 Time-travel 回退至版本 v{target.version_num}",
            messages=restored_msgs,
            token_metrics=target.token_metrics,
        )
