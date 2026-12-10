from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.grading_agent import GradingAgentService
from app.harness.checkpoint import CheckpointManager
from app.infra.database import AsyncSessionLocal, get_db_session
from app.infra.models import CheckpointModel, GradingSessionModel
from app.infra.storage import storage

router = APIRouter(prefix="/api/v1/sessions", tags=["Grading Sessions"])

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class RefineRequest(BaseModel):
    instruction: str = Field(..., min_length=1, description="自然语言微调要求，例如：肤色再暖一点，暗部提亮")
    switch_style_id: str | None = Field(default=None, description="可选：切换备选风格卡 ID")


class RollbackRequest(BaseModel):
    target_checkpoint_id: str = Field(..., description="要回退到的历史 Checkpoint ID")


def _serialize_checkpoint(cp: CheckpointModel) -> dict[str, Any]:
    return {
        "id": cp.id,
        "session_id": cp.session_id,
        "version_num": cp.version_num,
        "parent_checkpoint_id": cp.parent_checkpoint_id,
        "trigger_type": cp.trigger_type,
        "user_instruction": cp.user_instruction,
        "style_id": cp.style_id,
        "finished_image_url": storage.public_url(cp.full_image_key or cp.proxy_image_key),
        "preview_image_url": storage.public_url(cp.proxy_image_key),
        "lut_cube_url": storage.public_url(cp.lut_cube_key),
        "params": cp.params,
        "param_diff": cp.param_diff,
        "render_stats": cp.render_stats,
        "critic_feedback": cp.critic_feedback,
        "agent_summary": cp.agent_summary,
        "token_metrics": cp.token_metrics,
        "created_at": cp.created_at.isoformat() if cp.created_at else None,
    }


@router.post("", summary="1. 上传待修原图创建调色会话")
async def create_grading_session(
    file: UploadFile = File(...),
    user_id: str = Form(default="default_user"),
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    ext = Path(file.filename or "photo.jpg").suffix.lower() or ".jpg"
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"仅支持静态图片格式: {sorted(ALLOWED_IMAGE_EXTS)}")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上传的图片内容为空")

    orig_key = storage.save_bytes("uploads", raw_bytes, ext=ext)
    sess = GradingSessionModel(
        user_id=user_id,
        original_image_key=orig_key,
        status="created",
    )
    db.add(sess)
    await db.commit()
    await db.refresh(sess)

    return {
        "session_id": sess.id,
        "user_id": sess.user_id,
        "original_image_url": storage.public_url(sess.original_image_key),
        "status": sess.status,
    }


@router.get("/{session_id}/auto-grade/stream", summary="2a. 启动全自动选风与闭环调色（SSE 实时事件流）")
async def stream_auto_grade(session_id: str) -> StreamingResponse:
    async def _event_gen():
        async with AsyncSessionLocal() as db:
            service = GradingAgentService(db)
            async for ev in service.auto_grade_stream(session_id):
                yield ev.to_sse()

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{session_id}/auto-grade", summary="2b. 启动全自动选风与闭环调色（同步返回完整轨迹与成品图 JSON）")
async def run_auto_grade_json(
    session_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    service = GradingAgentService(db)
    trace_events: list[dict[str, Any]] = []
    checkpoint_data: dict[str, Any] = {}

    async for ev in service.auto_grade_stream(session_id):
        if ev.event == "error":
            raise HTTPException(status_code=404, detail=ev.data.get("message", "Auto grade error"))
        trace_events.append(ev.model_dump())
        if ev.event == "checkpoint_saved":
            checkpoint_data = ev.data

    return {
        "session_id": session_id,
        "result": checkpoint_data,
        "trace": trace_events,
    }


@router.post("/{session_id}/refine/stream", summary="3a. 事后自然语言对话微调（SSE 实时事件流）")
async def stream_chat_refine(session_id: str, req: RefineRequest) -> StreamingResponse:
    async def _event_gen():
        async with AsyncSessionLocal() as db:
            service = GradingAgentService(db)
            async for ev in service.chat_refine_stream(
                session_id=session_id,
                instruction=req.instruction,
                switch_style_id=req.switch_style_id,
            ):
                yield ev.to_sse()

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/{session_id}/refine", summary="3b. 事后自然语言对话微调（直接返回 JSON）")
async def run_chat_refine_json(
    session_id: str,
    req: RefineRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    service = GradingAgentService(db)
    trace_events: list[dict[str, Any]] = []
    checkpoint_data: dict[str, Any] = {}
    learned_memories: list[str] = []

    async for ev in service.chat_refine_stream(
        session_id=session_id,
        instruction=req.instruction,
        switch_style_id=req.switch_style_id,
    ):
        if ev.event == "error":
            raise HTTPException(status_code=400, detail=ev.data.get("message", "Refine error"))
        trace_events.append(ev.model_dump())
        if ev.event == "memory_updated":
            learned_memories.extend(ev.data.get("learned_rules") or [])
        if ev.event == "checkpoint_saved":
            checkpoint_data = ev.data

    return {
        "session_id": session_id,
        "learned_memories": learned_memories,
        "result": checkpoint_data,
        "trace": trace_events,
    }


@router.get("/{session_id}", summary="4. 查询会话详情与历史 Checkpoint 版本链")
async def get_session_detail(
    session_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    sess = await db.get(GradingSessionModel, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found")

    cp_mgr = CheckpointManager(db)
    cps = await cp_mgr.list_checkpoints(session_id)
    latest = cps[-1] if cps else None

    return {
        "session_id": sess.id,
        "user_id": sess.user_id,
        "status": sess.status,
        "original_image_url": storage.public_url(sess.original_image_key),
        "original_stats": sess.original_stats,
        "matched_style_id": sess.matched_style_id,
        "matched_style_name": sess.matched_style_name,
        "latest_checkpoint": _serialize_checkpoint(latest) if latest else None,
        "checkpoints": [_serialize_checkpoint(c) for c in cps],
    }


@router.post("/{session_id}/rollback", summary="5. Time-travel 一键回退到任意历史版本")
async def rollback_session_version(
    session_id: str,
    req: RollbackRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    cp_mgr = CheckpointManager(db)
    try:
        new_head = await cp_mgr.rollback_to(session_id, req.target_checkpoint_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "session_id": session_id,
        "rolled_back_checkpoint": _serialize_checkpoint(new_head),
    }
