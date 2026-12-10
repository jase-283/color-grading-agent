from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.ingest_subagent import ingest_custom_style_card
from app.harness.llm import LLMNotConfiguredError, get_llm_provider
from app.infra.database import get_db_session
from app.infra.models import StyleCardModel
from app.infra.storage import storage
from app.infra.style_rag import search_style_cards

router = APIRouter(prefix="/api/v1/styles", tags=["Style RAG Knowledge Base"])


def _serialize_style(card: StyleCardModel) -> dict[str, Any]:
    return {
        "id": card.id,
        "slug": card.slug,
        "name": card.name,
        "category": card.category,
        "description": card.description,
        "scene_tags": card.scene_tags,
        "lighting_tags": card.lighting_tags,
        "sample_image_url": storage.public_url(card.sample_image_key),
        "base_params": card.base_params,
        "color_stats": card.color_stats,
        "is_builtin": card.is_builtin,
        "created_at": card.created_at.isoformat() if card.created_at else None,
    }


@router.get("", summary="浏览样片风格知识库所有风格卡（内置 + 用户收藏）")
async def list_styles(db: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    stmt = select(StyleCardModel).order_by(StyleCardModel.is_builtin.desc(), StyleCardModel.created_at.desc())
    cards = (await db.execute(stmt)).scalars().all()
    return {"total": len(cards), "styles": [_serialize_style(c) for c in cards]}


@router.get("/search", summary="调试多模态 Style RAG 检索与偏好重排得分")
async def test_search_styles(
    q: str,
    user_id: str = "default_user",
    top_k: int = 3,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    llm = get_llm_provider()
    matches = await search_style_cards(db, query_text=q, user_id=user_id, top_k=top_k, embed_fn=llm.embed)
    return {"query": q, "matches": [m.model_dump() for m in matches]}


@router.post("/ingest", summary="上传喜欢的参考图“一键入库”（自动提取标签、反推基准调色参数与向量）")
async def ingest_style(
    name: str = Form(..., description="自定义风格名称，如：胶片海边清冷蓝"),
    notes: str = Form(default="", description="可选备注"),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    ext = Path(file.filename or "sample.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="仅支持 JPG/PNG/WebP 格式参考图")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上传参考图为空")

    llm = get_llm_provider()
    try:
        card = await ingest_custom_style_card(
            db=db,
            llm=llm,
            name=name,
            image_bytes=raw_bytes,
            ext=ext,
            user_notes=notes,
        )
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"style": _serialize_style(card)}
