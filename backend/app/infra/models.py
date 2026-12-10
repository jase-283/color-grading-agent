from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return uuid.uuid4().hex


class StyleCardModel(Base):
    """样片风格知识库（Style RAG）条目：包含多模态标签、基准调色参数模板 Preset JSON 与向量。"""

    __tablename__ = "style_cards"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(40), index=True)
    description: Mapped[str] = mapped_column(Text)
    scene_tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    lighting_tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    sample_image_key: Mapped[str] = mapped_column(String(255))
    base_params: Mapped[dict[str, Any]] = mapped_column(JSON)
    color_stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    embedding: Mapped[list[float]] = mapped_column(JSON, default=list)
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class GradingSessionModel(Base):
    """一次修图会话（从上传原图自动出片，到后续多轮自然语言微调与版本回退）。"""

    __tablename__ = "grading_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default="default_user")
    original_image_key: Mapped[str] = mapped_column(String(255))
    original_stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    matched_style_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    matched_style_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    latest_checkpoint_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class CheckpointModel(Base):
    """
    Agent Harness 状态持久化快照（Checkpoint）：
    记录每次参数变更后的完整调色参数、Diff、渲染成品图、.cube LUT、上下文消息快照与裁剪 Token 统计。
    支持多轮对话无缝续接及 Time-travel 任意历史版本一键回退。
    """

    __tablename__ = "grading_checkpoints"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String(64), ForeignKey("grading_sessions.id"), index=True)
    version_num: Mapped[int] = mapped_column(Integer)
    parent_checkpoint_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trigger_type: Mapped[str] = mapped_column(String(32))  # auto_grade | critic_refine | user_chat | rollback
    user_instruction: Mapped[str | None] = mapped_column(Text, nullable=True)
    style_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    param_diff: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    proxy_image_key: Mapped[str] = mapped_column(String(255))
    full_image_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    lut_cube_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    render_stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    critic_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    agent_summary: Mapped[str] = mapped_column(Text, default="")
    messages_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    token_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AestheticMemoryModel(Base):
    """用户长期审美偏好记忆条目（从自然语言微调指令中自动提炼沉淀）。"""

    __tablename__ = "aesthetic_memories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default="default_user")
    rule_summary: Mapped[str] = mapped_column(Text)
    preferred_tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    param_tendencies: Mapped[dict[str, Any]] = mapped_column(
        "param_tendencies", JSON, default=dict
    )  # e.g. {"skin_warmth": "+warm", "shadows": "+lifted"}
    source_instruction: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
