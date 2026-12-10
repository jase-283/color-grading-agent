from __future__ import annotations

import base64
import io
import json
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from app.config import settings
from app.harness.types import AgentMessage, ImageAttachment, LLMResponse, ToolCallSpec
from app.infra.style_rag import deterministic_semantic_embedding


class LLMNotConfiguredError(RuntimeError):
    """当 backend/.env 中的 LLM_API_KEY 尚未填写时抛出明确提示。"""


def _encode_image_to_data_url(img_att: ImageAttachment, max_edge: int = 1024) -> str | None:
    path = Path(img_att.local_path)
    if not path.exists():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class BaseLLMProvider(ABC):
    @abstractmethod
    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        subagent_name: str | None = None,
    ) -> LLMResponse:
        """多模态对话与 Tool Calling 统一接口。"""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """文本/风格特征向量化接口。"""


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """
    真实云端多模态大模型驱动器（兼容 OpenAI Chat Completions & Embeddings 协议）：
    支持通义千问 VL (qwen-vl-max)、Gemini、火山方舟豆包视觉模型、GPT-4o 等。
    """

    @staticmethod
    def _load_live_settings():
        from app.config import Settings

        return Settings()

    def _ensure_configured(self):
        cfg = self._load_live_settings()
        if not cfg.is_llm_configured:
            raise LLMNotConfiguredError(
                "尚未配置真实大模型 API Key：请打开 backend/.env 将 LLM_API_KEY 替换为你的真实密钥（保存即刻生效）。"
            )
        return cfg

    def _convert_messages(self, messages: list[AgentMessage]) -> list[dict[str, Any]]:
        api_msgs: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                api_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or "call_unknown",
                        "content": m.content,
                    }
                )
                if m.images:
                    parts: list[dict[str, Any]] = [{"type": "text", "text": "上述工具产出的最新视觉图像如下，请仔细观察："}]
                    for img in m.images:
                        data_url = _encode_image_to_data_url(img)
                        if data_url:
                            parts.append({"type": "text", "text": f"[{img.label or img.image_role}]"})
                            parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    api_msgs.append({"role": "user", "content": parts})
                continue

            if m.role == "assistant" and m.tool_calls:
                api_msgs.append(
                    {
                        "role": "assistant",
                        "content": m.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in m.tool_calls
                        ],
                    }
                )
                continue

            if m.images:
                content_parts: list[dict[str, Any]] = []
                if m.content:
                    content_parts.append({"type": "text", "text": m.content})
                for img in m.images:
                    data_url = _encode_image_to_data_url(img)
                    if data_url:
                        content_parts.append({"type": "text", "text": f"[{img.label or img.image_role}]"})
                        content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                api_msgs.append({"role": m.role, "content": content_parts})
            else:
                api_msgs.append({"role": m.role, "content": m.content})
        return api_msgs

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: list[dict[str, Any]] | None = None,
        subagent_name: str | None = None,
    ) -> LLMResponse:
        cfg = self._ensure_configured()

        base_url = cfg.llm_base_url.rstrip("/")
        api_key = cfg.llm_api_key.strip()

        payload: dict[str, Any] = {
            "model": cfg.vlm_model,
            "messages": self._convert_messages(messages),
            "temperature": 0.2,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"大模型 API 调用失败 ({resp.status_code}): {resp.text[:400]}")
            data = resp.json()

        choice = data["choices"][0]["message"]
        content = choice.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))

        parsed_calls: list[ToolCallSpec] = []
        for raw_tc in choice.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args_dict = {}
            parsed_calls.append(
                ToolCallSpec(
                    id=raw_tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                    name=fn.get("name") or "",
                    arguments=args_dict,
                )
            )

        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )

    async def embed(self, text: str) -> list[float]:
        cfg = self._ensure_configured()

        base_url = cfg.llm_base_url.rstrip("/")
        api_key = cfg.llm_api_key.strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": cfg.embedding_model,
            "input": text,
        }
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(f"{base_url}/embeddings", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return [float(x) for x in data["data"][0]["embedding"]]
        except Exception:  # noqa: BLE001
            # 当部分纯视觉模型供应商未提供同端点 /embeddings 时，使用确定性语义特征投影保证 Style RAG 检索不断链
            return deterministic_semantic_embedding(text)


def get_llm_provider() -> BaseLLMProvider:
    return OpenAICompatibleLLMProvider()
