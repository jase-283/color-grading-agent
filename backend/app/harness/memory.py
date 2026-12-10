from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.models import AestheticMemoryModel

# 审美口语指令 -> 长期偏好特征映射规则（同时支持 LLM 提炼结果合并）
PREFERENCE_PATTERNS: list[tuple[list[str], str, list[str], dict[str, str]]] = [
    (
        ["肤色暖", "再暖一点", "偏暖", "温暖", "阳光感", "暖黄"],
        "偏好温暖柔和的色温与红润暖肤色",
        ["暖阳", "日落", "warm"],
        {"temperature": "+warm", "skin_hue": "warm"},
    ),
    (
        ["冷白皮", "冷一点", "清冷", "去黄", "太黄", "偏冷", "通透"],
        "讨厌画面发黄，偏好清透偏冷白平衡与冷白明亮肤色",
        ["清透", "日系", "cool"],
        {"temperature": "-cool", "orange_luminance": "+bright", "yellow_saturation": "-desaturate"},
    ),
    (
        ["暗部提亮", "不要死黑", "太暗", "亮一点", "通透一点", "阴影提亮"],
        "讨厌暗部死黑压抑，偏好提亮阴影保留暗部细节与高调通透感",
        ["清透", "柔和自然光"],
        {"shadows": "+lifted", "exposure": "+bright"},
    ),
    (
        ["对比度低", "柔和", "淡雅", "胶片灰", "不要太艳", "低饱和"],
        "偏好低反差、低饱和度的克制耐看胶片灰调",
        ["极简", "胶片", "高级灰"],
        {"contrast": "-soft", "saturation": "-muted"},
    ),
    (
        ["反差大", "浓郁", "电影感", "复古", "港风", "更有质感"],
        "偏好高反差电影质感与浓郁色彩分离",
        ["电影感", "复古", "街拍"],
        {"contrast": "+punchy", "vibrance": "+rich"},
    ),
]


class AestheticMemoryManager:
    """
    用户长期审美偏好记忆模块：
    从用户的事后自然语言微调指令（如“太黄了，我喜欢冷白皮”、“暗部不要这么死黑”）中，
    自动提炼并更新用户的个人审美画像，在下次上传新照片时：
      1. 参与 Style RAG 风格检索的个性化重排（Rerank）；
      2. 注入主调色 Agent 的 System Prompt，提前规避用户讨厌的色偏。
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def list_memories(self, user_id: str = "default_user") -> list[AestheticMemoryModel]:
        stmt = (
            select(AestheticMemoryModel)
            .where(AestheticMemoryModel.user_id == user_id)
            .order_by(AestheticMemoryModel.confidence.desc(), AestheticMemoryModel.updated_at.desc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def format_memory_prompt(self, user_id: str = "default_user") -> str:
        memories = await self.list_memories(user_id)
        if not memories:
            return "暂无已记录的历史个人审美偏好（按画面内容客观匹配最佳风格）。"
        lines = [f"- {m.rule_summary} (权重={m.confidence}, 倾向={m.param_tendencies})" for m in memories[:6]]
        return "\n".join(lines)

    async def extract_and_store_from_instruction(
        self,
        instruction: str,
        user_id: str = "default_user",
        extra_tendencies: dict[str, Any] | None = None,
    ) -> list[AestheticMemoryModel]:
        text = instruction.strip().lower()
        if not text:
            return []

        existing = await self.list_memories(user_id)
        by_summary = {m.rule_summary: m for m in existing}
        touched: list[AestheticMemoryModel] = []

        for keywords, summary, tags, tendencies in PREFERENCE_PATTERNS:
            if any(kw in text for kw in keywords):
                if summary in by_summary:
                    mem = by_summary[summary]
                    mem.confidence += 1
                    mem.source_instruction = instruction
                else:
                    merged_tend = dict(tendencies)
                    if extra_tendencies:
                        merged_tend.update(extra_tendencies)
                    mem = AestheticMemoryModel(
                        user_id=user_id,
                        rule_summary=summary,
                        preferred_tags=tags,
                        param_tendencies=merged_tend,
                        source_instruction=instruction,
                        confidence=1,
                    )
                    self.db.add(mem)
                    by_summary[summary] = mem
                touched.append(mem)

        # 若未命中预设高频词但指令明确表达了个人喜好（如“我喜欢…”、“以后都…”），直接沉淀原句摘要
        if not touched and any(trigger in text for trigger in ("我喜欢", "我偏爱", "不要太", "讨厌", "平时喜欢")):
            summary = f"用户自定义审美偏好：{instruction.strip()[:60]}"
            if summary not in by_summary:
                mem = AestheticMemoryModel(
                    user_id=user_id,
                    rule_summary=summary,
                    preferred_tags=[],
                    param_tendencies=extra_tendencies or {},
                    source_instruction=instruction,
                    confidence=1,
                )
                self.db.add(mem)
                touched.append(mem)

        if touched:
            await self.db.commit()
            for m in touched:
                await self.db.refresh(m)
        return touched
