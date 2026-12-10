from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class ImageAttachment(BaseModel):
    """多模态消息挂载的图像引用（由 ContextPruner 根据 image_role 决定保留或裁剪）。"""

    image_role: Literal["original", "style_reference", "render_attempt"]
    local_path: str
    public_url: str | None = None
    label: str = ""
    version_num: int = 0
    estimated_vision_tokens: int = 850


class ToolCallSpec(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    """自研 Harness 标准多模态消息结构（可序列化存入 Checkpoint）。"""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    images: list[ImageAttachment] = Field(default_factory=list)
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class ContextPruningMetrics(BaseModel):
    """多模态上下文裁剪量化指标（供面试展示与客户端 Trace 面板实时透视）。"""

    raw_estimated_tokens: int = 0
    pruned_estimated_tokens: int = 0
    saved_tokens: int = 0
    saved_ratio: float = 0.0
    active_images_count: int = 0
    pruned_images_count: int = 0


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class HarnessEvent(BaseModel):
    """驱动 SSE 实时流式推送的统一事件协议。"""

    event: Literal[
        "session_started",
        "context_pruned",
        "agent_thinking",
        "tool_called",
        "tool_result",
        "subagent_started",
        "subagent_finished",
        "checkpoint_saved",
        "memory_updated",
        "agent_completed",
        "error",
    ]
    step: int = 0
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_sse(self) -> str:
        payload = self.model_dump_json()
        return f"event: {self.event}\ndata: {payload}\n\n"
