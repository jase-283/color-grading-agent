from __future__ import annotations

from app.harness.types import AgentMessage, ContextPruningMetrics, ImageAttachment


def _estimate_text_tokens(text: str) -> int:
    # 中英文混合经验估算：约每 2.5 个字符折算 1 Token
    return max(1, len(text) // 3 + 8)


def _estimate_message_tokens(messages: list[AgentMessage]) -> int:
    total = 0
    for m in messages:
        total += _estimate_text_tokens(m.content)
        for tc in m.tool_calls:
            total += _estimate_text_tokens(tc.name + str(tc.arguments))
        for img in m.images:
            total += img.estimated_vision_tokens
    return total


class MultimodalContextPruner:
    """
    多模态视觉滑动窗口上下文裁剪器：
    解决视觉闭环 Agent 多轮渲染及多轮对话微调时的两大痛点：
      1. 视觉 Token 爆炸：每张高分预览图消耗 ~850 Vision Tokens，多轮累积会导致延迟与成本飙升；
      2. 视觉注意力混淆：上下文中同时存在第 1 版、第 2 版、第 3 版渲染图时，VLM 极易看错版本。

    裁剪策略：
      - 永久保留 `image_role == "original"`（待修原图，作为色彩与内容基准）；
      - 仅保留最新激活的一张 `image_role == "style_reference"`（当前目标风格样片）；
      - 对于 `image_role == "render_attempt"`，仅保留最近 `keep_latest_renders` 张（默认 1 张最新渲染图）；
      - 被剥离图像的消息自动追加结构化占位说明，完整保留该轮的参数 Diff 与客观统计文本轨迹。
    """

    def __init__(self, keep_latest_renders: int = 1) -> None:
        self.keep_latest_renders = max(1, keep_latest_renders)

    def prune(self, messages: list[AgentMessage]) -> tuple[list[AgentMessage], ContextPruningMetrics]:
        raw_tokens = _estimate_message_tokens(messages)

        # 扫描定位需要保留的最新 style_reference 和最近 N 张 render_attempt 的全局位置 (msg_idx, img_idx)
        style_positions: list[tuple[int, int]] = []
        render_positions: list[tuple[int, int]] = []

        for m_idx, msg in enumerate(messages):
            for i_idx, img in enumerate(msg.images):
                if img.image_role == "style_reference":
                    style_positions.append((m_idx, i_idx))
                elif img.image_role == "render_attempt":
                    render_positions.append((m_idx, i_idx))

        keep_styles = set(style_positions[-1:])
        keep_renders = set(render_positions[-self.keep_latest_renders :])

        pruned_messages: list[AgentMessage] = []
        active_imgs = 0
        pruned_imgs = 0

        for m_idx, msg in enumerate(messages):
            if not msg.images:
                pruned_messages.append(msg.model_copy(deep=True))
                continue

            retained: list[ImageAttachment] = []
            stripped_notes: list[str] = []

            for i_idx, img in enumerate(msg.images):
                pos = (m_idx, i_idx)
                should_keep = (
                    img.image_role == "original"
                    or (img.image_role == "style_reference" and pos in keep_styles)
                    or (img.image_role == "render_attempt" and pos in keep_renders)
                )
                if should_keep:
                    retained.append(img)
                    active_imgs += 1
                else:
                    pruned_imgs += 1
                    stripped_notes.append(
                        f"[Harness ContextPruner: 已剥离历史图像 ({img.label or img.image_role} v{img.version_num})，"
                        "仅保留下方结构化参数 Diff 与统计摘要]"
                    )

            new_content = msg.content
            if stripped_notes:
                note_block = "\n".join(stripped_notes)
                new_content = f"{note_block}\n{new_content}".strip()

            copied = msg.model_copy(deep=True)
            copied.images = retained
            copied.content = new_content
            pruned_messages.append(copied)

        pruned_tokens = _estimate_message_tokens(pruned_messages)
        saved = max(0, raw_tokens - pruned_tokens)
        ratio = round(saved / raw_tokens, 4) if raw_tokens > 0 else 0.0

        metrics = ContextPruningMetrics(
            raw_estimated_tokens=raw_tokens,
            pruned_estimated_tokens=pruned_tokens,
            saved_tokens=saved,
            saved_ratio=ratio,
            active_images_count=active_imgs,
            pruned_images_count=pruned_imgs,
        )
        return pruned_messages, metrics
