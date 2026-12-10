from __future__ import annotations

import io
import json

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.harness.llm import BaseLLMProvider
from app.harness.types import AgentMessage, LLMResponse, ToolCallSpec
from app.infra.database import AsyncSessionLocal, init_db
from app.infra.style_rag import deterministic_semantic_embedding, seed_builtin_styles
from app.main import app


def _make_test_jpeg(width: int = 480, height: int = 360) -> bytes:
    canvas = np.full((height, width, 3), 0.25, dtype=np.float32)
    canvas[100:260, 140:340] = np.array([0.45, 0.32, 0.24], dtype=np.float32)
    uint8_img = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(uint8_img, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _TestOnlyStubLLM(BaseLLMProvider):
    """仅存在于 tests/ 中的单测桩（生产代码 app/ 中已 100% 移除所有 Mock）。"""

    async def embed(self, text: str) -> list[float]:
        return deterministic_semantic_embedding(text)

    async def chat(self, messages: list[AgentMessage], tools=None, subagent_name=None) -> LLMResponse:
        if subagent_name == "aesthetic_critic":
            return LLMResponse(content=json.dumps({"verdict": "PASS", "score": 93, "issues": [], "comment": "OK"}))
        if subagent_name == "style_ingestor":
            return LLMResponse(
                content=json.dumps(
                    {
                        "category": "landscape",
                        "description": "海边胶片测试样片",
                        "scene_tags": ["海边", "胶片"],
                        "lighting_tags": ["晴天"],
                        "base_params": {"white_balance": {"temperature": -10.0, "tint": 2.0}},
                    },
                    ensure_ascii=False,
                )
            )

        last_user_idx = max(i for i, m in enumerate(messages) if m.role == "user")
        user_msg = messages[last_user_idx].content
        tool_msgs = [m for m in messages[last_user_idx + 1 :] if m.role == "tool"]
        called = [m.tool_name for m in tool_msgs]

        if "[MODE:USER_CHAT_REFINE]" in user_msg:
            if not tool_msgs:
                return LLMResponse(
                    content="微调参数中",
                    tool_calls=[
                        ToolCallSpec(
                            id="c_ref",
                            name="render_with_params",
                            arguments={
                                "use_style_preset_as_base": False,
                                "param_patch": {"tone": {"shadows": 25.0}},
                                "rationale": "提亮暗部",
                            },
                        )
                    ],
                )
            return LLMResponse(content="微调完成")

        if "analyze_uploaded_photo" not in called:
            return LLMResponse(tool_calls=[ToolCallSpec(id="c1", name="analyze_uploaded_photo", arguments={})])
        if "search_matching_styles" not in called:
            return LLMResponse(
                tool_calls=[
                    ToolCallSpec(
                        id="c2",
                        name="search_matching_styles",
                        arguments={"scene_query": "日系清透人像", "detected_tags": ["人像"]},
                    )
                ]
            )
        if "render_with_params" not in called:
            return LLMResponse(
                tool_calls=[
                    ToolCallSpec(
                        id="c3",
                        name="render_with_params",
                        arguments={
                            "use_style_preset_as_base": True,
                            "param_patch": {"tone": {"exposure": 0.3}},
                            "rationale": "提亮曝光",
                        },
                    )
                ]
            )
        if "review_with_critic_subagent" not in called:
            return LLMResponse(
                tool_calls=[ToolCallSpec(id="c4", name="review_with_critic_subagent", arguments={"round_num": 1})]
            )
        return LLMResponse(content="自动选风与闭环调色已完成")


@pytest.mark.asyncio
async def test_unconfigured_key_rejects_without_mock():
    """验证移除 Mock 后：未填写 LLM_API_KEY 时严禁走任何假数据，必须明确报错提示填写 backend/.env。"""
    await init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        create_resp = await client.post(
            "/api/v1/sessions",
            files={"file": ("raw.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        sid = create_resp.json()["session_id"]
        grade_resp = await client.post(f"/api/v1/sessions/{sid}/auto-grade")
        assert grade_resp.status_code == 404 or grade_resp.status_code == 400
        assert "LLM_API_KEY" in grade_resp.text


@pytest.mark.asyncio
async def test_full_e2e_pipeline_with_injected_provider(monkeypatch):
    await init_db()
    stub = _TestOnlyStubLLM()
    monkeypatch.setattr("app.agents.grading_agent.get_llm_provider", lambda: stub)
    monkeypatch.setattr("app.api.routes_styles.get_llm_provider", lambda: stub)

    async with AsyncSessionLocal() as db:
        await seed_builtin_styles(db)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        photo_bytes = _make_test_jpeg()
        create_resp = await client.post(
            "/api/v1/sessions",
            data={"user_id": "e2e_tester"},
            files={"file": ("portrait.jpg", photo_bytes, "image/jpeg")},
        )
        session_id = create_resp.json()["session_id"]

        grade_resp = await client.post(f"/api/v1/sessions/{session_id}/auto-grade")
        assert grade_resp.status_code == 200
        res_v1 = grade_resp.json()["result"]
        assert res_v1["version_num"] == 1
        assert res_v1["lut_cube_url"].startswith("/files/luts/")

        refine_resp = await client.post(
            f"/api/v1/sessions/{session_id}/refine",
            json={"instruction": "我喜欢冷白皮，暗部再提亮不要死黑"},
        )
        assert refine_resp.status_code == 200
        assert refine_resp.json()["result"]["version_num"] == 2

        rb_resp = await client.post(
            f"/api/v1/sessions/{session_id}/rollback",
            json={"target_checkpoint_id": res_v1["checkpoint_id"]},
        )
        assert rb_resp.status_code == 200
        assert rb_resp.json()["rolled_back_checkpoint"]["version_num"] == 3
