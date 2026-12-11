from __future__ import annotations

import json
import re
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.engine.schema import ColorGradingParams
from app.engine.worker_pool import render_pool
from app.harness.llm import BaseLLMProvider
from app.harness.subagent import SubAgentRunner
from app.harness.types import ImageAttachment
from app.infra.models import StyleCardModel
from app.infra.storage import storage
from app.infra.style_rag import build_style_embedding_text

INGEST_SYSTEM_PROMPT = """你是一位精通达芬奇与 Lightroom 的色彩科学拆解专家（Style Ingest Sub-Agent）。
用户上传了一张他非常喜欢的参考样片，希望将其提取为“风格样片卡”存入多模态风格知识库。
请结合样片画面与客观色彩统计指标，输出严格合法的 JSON（不要输出多余解释）：
{
  "category": "portrait | street | landscape | cinema | still_life 之一",
  "description": "50字以内的影调、冷暖、反差与适用场景凝练描述",
  "scene_tags": ["场景标签1", "场景标签2", "场景标签3"],
  "lighting_tags": ["光线标签1", "光线标签2"],
  "base_params": {
    "white_balance": {"temperature": -100~100, "tint": -100~100},
    "tone": {"exposure": -1.0~1.0, "contrast": -50~50, "highlights": -60~60, "shadows": -60~60, "saturation": -40~40, "vibrance": -40~40},
    "color_wheels": {
      "shadows": {"r": -0.3~0.3, "g": -0.3~0.3, "b": -0.3~0.3},
      "highlights": {"r": -0.3~0.3, "g": -0.3~0.3, "b": -0.3~0.3}
    }
  }
}
"""


def _slugify(name: str) -> str:
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "_", name.lower()).strip("_")
    suffix = uuid.uuid4().hex[:6]
    return f"{ascii_part}_{suffix}" if ascii_part else f"custom_style_{suffix}"


async def ingest_custom_style_card(
    *,
    db: AsyncSession,
    llm: BaseLLMProvider,
    name: str,
    image_bytes: bytes,
    ext: str = ".jpg",
    user_notes: str = "",
) -> StyleCardModel:
    """
    样片“一键入库”完整异步流水线：
    保存样片 -> 多进程池提取客观色彩指纹 -> 独立 Sub-Agent 拆解语义标签与反推基准调色参数 -> 云端向量化 -> 存入风格向量库。
    """
    sample_key = storage.save_bytes("styles", image_bytes, ext=ext)
    sample_path = str(storage.resolve_path(sample_key))
    full_stats = await render_pool.analyze_image_full(sample_path)

    runner = SubAgentRunner(
        name="style_ingestor",
        system_prompt=INGEST_SYSTEM_PROMPT,
        llm=llm,
    )
    img_att = ImageAttachment(
        image_role="style_reference",
        local_path=sample_path,
        public_url=storage.public_url(sample_key),
        label=name,
    )
    prompt = (
        f"STYLE_NAME: {name}\n"
        f"USER_NOTES: {user_notes}\n"
        f"STATS_JSON: {json.dumps({k: v for k, v in full_stats.items() if k != 'oklab_fingerprint'}, ensure_ascii=False)}\n"
        "请拆解该参考样片的场景光线标签并逆向反推基准调色参数 JSON。"
    )
    resp = await runner.run_isolated(task_prompt=prompt, images=[img_att])

    parsed = {}
    raw = resp.content.strip()
    s_idx, e_idx = raw.find("{"), raw.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        try:
            parsed = json.loads(raw[s_idx : e_idx + 1])
        except json.JSONDecodeError:
            parsed = {}

    category = str(parsed.get("category") or "street")
    description = str(parsed.get("description") or user_notes or f"用户收藏自定义样片「{name}」")
    scene_tags = list(parsed.get("scene_tags") or ["自定义", category])
    lighting_tags = list(parsed.get("lighting_tags") or ["自然光"])

    try:
        validated_params = ColorGradingParams.model_validate(parsed.get("base_params") or {})
    except Exception:  # noqa: BLE001
        validated_params = ColorGradingParams()

    emb_text = build_style_embedding_text(name, category, description, scene_tags, lighting_tags)
    embedding = await llm.embed(emb_text)

    card = StyleCardModel(
        slug=_slugify(name),
        name=name,
        category=category,
        description=description,
        scene_tags=scene_tags,
        lighting_tags=lighting_tags,
        sample_image_key=sample_key,
        base_params=validated_params.model_dump(),
        color_stats=full_stats,
        embedding=embedding,
        is_builtin=False,
    )
    db.add(card)
    await db.commit()
    await db.refresh(card)
    return card
