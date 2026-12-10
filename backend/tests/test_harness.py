from __future__ import annotations

from app.harness.context_pruner import MultimodalContextPruner
from app.harness.types import AgentMessage, ImageAttachment


def test_multimodal_context_pruner_strips_old_renders_and_saves_tokens():
    """验证多模态上下文滑动窗口裁剪器：永久保留原图与最新样片，仅保留最新 1 张渲染图，剥离历史渲染图。"""
    messages = [
        AgentMessage(role="system", content="System instructions"),
        AgentMessage(
            role="user",
            content="请帮我修这张图",
            images=[ImageAttachment(image_role="original", local_path="/tmp/orig.jpg", label="原图")],
        ),
        AgentMessage(
            role="tool",
            tool_call_id="c1",
            tool_name="search_matching_styles",
            content='{"matches": []}',
            images=[ImageAttachment(image_role="style_reference", local_path="/tmp/style1.jpg", label="样片1")],
        ),
        AgentMessage(
            role="tool",
            tool_call_id="c2",
            tool_name="render_with_params",
            content='{"render_round": 1}',
            images=[
                ImageAttachment(
                    image_role="render_attempt", local_path="/tmp/r1.jpg", label="第1轮渲染", version_num=1
                )
            ],
        ),
        AgentMessage(
            role="tool",
            tool_call_id="c3",
            tool_name="render_with_params",
            content='{"render_round": 2}',
            images=[
                ImageAttachment(
                    image_role="render_attempt", local_path="/tmp/r2.jpg", label="第2轮渲染", version_num=2
                )
            ],
        ),
        AgentMessage(
            role="tool",
            tool_call_id="c4",
            tool_name="render_with_params",
            content='{"render_round": 3}',
            images=[
                ImageAttachment(
                    image_role="render_attempt", local_path="/tmp/r3.jpg", label="第3轮渲染", version_num=3
                )
            ],
        ),
    ]

    pruner = MultimodalContextPruner(keep_latest_renders=1)
    pruned, metrics = pruner.prune(messages)

    assert metrics.pruned_images_count == 2
    assert metrics.active_images_count == 3  # 原图 + 样片1 + 第3轮渲染
    assert metrics.saved_tokens >= 1600
    assert metrics.saved_ratio > 0.30

    # 第 1 轮与第 2 轮渲染图已被剥离并替换为文本占位说明，第 3 轮渲染图仍保留
    assert len(pruned[3].images) == 0
    assert "Harness ContextPruner" in pruned[3].content
    assert len(pruned[4].images) == 0
    assert len(pruned[5].images) == 1
    assert pruned[5].images[0].version_num == 3
