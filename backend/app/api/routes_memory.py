from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.harness.memory import AestheticMemoryManager
from app.infra.database import get_db_session
from app.infra.models import AestheticMemoryModel

router = APIRouter(prefix="/api/v1/memories", tags=["User Aesthetic Memory"])


@router.get("", summary="查看已沉淀的用户个人长期审美偏好画像")
async def list_user_memories(
    user_id: str = "default_user",
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    mgr = AestheticMemoryManager(db)
    items = await mgr.list_memories(user_id)
    return {
        "user_id": user_id,
        "memories": [
            {
                "id": m.id,
                "rule_summary": m.rule_summary,
                "preferred_tags": m.preferred_tags,
                "param_tendencies": m.param_tendencies,
                "source_instruction": m.source_instruction,
                "confidence": m.confidence,
                "updated_at": m.updated_at.isoformat() if m.updated_at else None,
            }
            for m in items
        ],
    }


@router.delete("/{memory_id}", summary="删除单条审美偏好记忆")
async def delete_user_memory(
    memory_id: str,
    db: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    mem = await db.get(AestheticMemoryModel, memory_id)
    if mem is None:
        raise HTTPException(status_code=404, detail="Memory item not found")
    await db.delete(mem)
    await db.commit()
    return {"deleted": memory_id}
