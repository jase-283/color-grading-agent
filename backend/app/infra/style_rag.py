from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.engine.lut import apply_3d_lut_trilinear, bake_3d_lut, compute_stats_from_array, save_rgb_image
from app.engine.schema import ColorGradingParams
from app.evals.metrics import extract_oklab_color_fingerprint
from app.infra.models import AestheticMemoryModel, StyleCardModel
from app.infra.storage import storage


class StyleMatchResult(BaseModel):
    id: str
    slug: str
    name: str
    category: str
    description: str
    scene_tags: list[str]
    lighting_tags: list[str]
    sample_image_url: str | None
    sample_image_key: str
    base_params: dict[str, Any]
    vector_score: float
    tag_score: float
    color_compat_score: float
    memory_boost: float
    final_score: float


# 语义特征词袋（用于在离线/无云端 Embedding Key 时也能生成具备强语义区分度的确定性多模态特征向量）
SEMANTIC_ANCHORS: list[tuple[int, list[str]]] = [
    (0, ["portrait", "人像", "肤色", "skin", "girl", "face", "写真", "冷白皮"]),
    (1, ["japanese", "日系", "清新", "airy", "清透", "校园", "逆光", "backlight", "夏"]),
    (2, ["fuji", "富士", "classic_neg", "街拍", "street", "人文", "胶片", "film", "日常"]),
    (3, ["vintage", "复古", "王家卫", "港风", "暖绿", "neon", "室内", "情绪", "cinema", "电影感"]),
    (4, ["kodak", "柯达", "portra", "暖阳", "日落", "sunset", "golden", "温暖", "旅行", "晴天"]),
    (5, ["cyber", "赛博", "夜景", "night", "都市", "雨夜", "蓝紫", "city", "霓虹"]),
    (6, ["nordic", "北欧", "极简", "静物", "阴天", "overcast", "建筑", "咖啡", "高级灰", "minimal"]),
    (7, ["warm", "暖", "暖调", "金黄", "夕阳"]),
    (8, ["cool", "冷", "清冷", "蓝调", "通透"]),
    (9, ["low_contrast", "低对比", "柔和", "淡雅", "胶片灰"]),
    (10, ["high_contrast", "高反差", "浓郁", "强烈", "立体"]),
    (11, ["landscape", "风光", "自然", "海边", "天空", "森林"]),
]


def deterministic_semantic_embedding(text: str, dim: int | None = None) -> list[float]:
    """
    轻量语义锚点 + 字符 N-gram 哈希投影向量生成器：
    当用户配置了真实云端 Embedding API 时由 LLMProvider 覆盖；未配置时作为零依赖确定性语义向量兜底，
    确保同义场景（如“逆光清透人像”与“日系校园写真”）依然具备高余弦相似度。
    """
    d = dim or settings.embedding_dim
    vec = np.zeros(d, dtype=np.float32)
    lower = text.lower()

    for idx, keywords in SEMANTIC_ANCHORS:
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > 0:
            vec[idx % d] += 2.5 * hits

    # 2-gram & 3-gram 局部特征哈希投影
    clean = "".join(ch for ch in lower if not ch.isspace())
    for n in (2, 3):
        for i in range(max(0, len(clean) - n + 1)):
            gram = clean[i : i + n].encode("utf-8")
            digest = hashlib.md5(gram).digest()
            bucket = int.from_bytes(digest[:2], "little") % d
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[bucket] += 0.25 * sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    else:
        vec[0] = 1.0
    return [round(float(x), 6) for x in vec]


def _generate_synthetic_base_scene(height: int = 320, width: int = 480) -> np.ndarray:
    """生成一张包含天空渐变、暖肤色色块、绿植与暗部街景阴影的标准测试底图，用于渲染内置样片预览卡。"""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # 天空到地面的自然渐变基底
    r = 0.25 + 0.55 * y + 0.12 * x
    g = 0.42 + 0.35 * y + 0.05 * (1.0 - x)
    b = 0.72 - 0.38 * y + 0.08 * (1.0 - x)
    canvas = np.stack([r, g, b], axis=-1)

    # 中央模拟人像暖肤色圆形区
    cy, cx = 0.52, 0.48
    dist2 = ((y - cy) / 0.24) ** 2 + ((x - cx) / 0.18) ** 2
    skin_mask = (dist2 <= 1.0)[..., None]
    skin_color = np.array([0.82, 0.63, 0.52], dtype=np.float32) * (1.0 - 0.22 * dist2[..., None])
    canvas = np.where(skin_mask, skin_color, canvas)

    # 左下模拟绿植色块，右下模拟城市阴影与暖灯高光
    foliage_mask = ((y > 0.62) & (x < 0.35))[..., None]
    canvas = np.where(foliage_mask, np.array([0.22, 0.46, 0.24], dtype=np.float32), canvas)

    shadow_mask = ((y > 0.68) & (x > 0.68))[..., None]
    canvas = np.where(shadow_mask, np.array([0.12, 0.13, 0.16], dtype=np.float32), canvas)
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


BUILTIN_STYLE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "slug": "japanese_airy_portrait",
        "name": "日系清透空气感人像",
        "category": "portrait",
        "description": "通透明亮的高调影调，柔和低反差，高光带淡淡青蓝呼吸感，同时保持冷白清透肤色，适合逆光人像、校园与日常写真。",
        "scene_tags": ["人像", "写真", "校园", "日常", "清透", "portrait"],
        "lighting_tags": ["逆光", "晴天", "柔和自然光", "daylight", "backlight"],
        "base_params": {
            "white_balance": {"temperature": -8.0, "tint": 4.0},
            "tone": {
                "exposure": 0.35,
                "contrast": -18.0,
                "highlights": -28.0,
                "shadows": 36.0,
                "whites": 12.0,
                "blacks": 18.0,
                "saturation": -8.0,
                "vibrance": 16.0,
            },
            "curves": {
                "master": [[0.0, 0.05], [0.25, 0.29], [0.75, 0.80], [1.0, 0.98]],
                "blue": [[0.0, 0.03], [0.5, 0.52], [1.0, 1.0]],
            },
            "hsl": {
                "orange": {"hue": -4.0, "saturation": -12.0, "luminance": 18.0},
                "yellow": {"hue": -12.0, "saturation": -18.0, "luminance": 10.0},
                "green": {"hue": 14.0, "saturation": -22.0, "luminance": 12.0},
                "aqua": {"hue": 6.0, "saturation": 18.0, "luminance": 8.0},
                "blue": {"hue": -8.0, "saturation": 12.0, "luminance": 10.0},
            },
            "color_wheels": {
                "shadows": {"r": -0.04, "g": 0.02, "b": 0.06},
                "midtones": {"r": 0.02, "g": 0.0, "b": 0.02},
                "highlights": {"r": -0.04, "g": 0.03, "b": 0.07},
            },
        },
    },
    {
        "slug": "fuji_classic_neg",
        "name": "富士经典负片 Classic Neg",
        "category": "street",
        "description": "硬朗立体的街头胶片反差，暗部沉稳偏冷青绿，高光与红橙色温暖浓郁，极具人文扫街与生活纪实故事感。",
        "scene_tags": ["街拍", "人文", "日常", "旅行", "胶片", "street"],
        "lighting_tags": ["晴天", "多云", "街头光影", "daylight"],
        "base_params": {
            "white_balance": {"temperature": 6.0, "tint": -6.0},
            "tone": {
                "exposure": 0.05,
                "contrast": 22.0,
                "highlights": -22.0,
                "shadows": -10.0,
                "whites": 8.0,
                "blacks": 10.0,
                "saturation": -6.0,
                "vibrance": 18.0,
            },
            "curves": {
                "master": [[0.0, 0.04], [0.22, 0.18], [0.78, 0.83], [1.0, 0.97]],
                "red": [[0.0, 0.0], [0.3, 0.27], [0.75, 0.79], [1.0, 1.0]],
                "green": [[0.0, 0.03], [0.5, 0.50], [1.0, 0.98]],
            },
            "hsl": {
                "red": {"hue": 8.0, "saturation": 16.0, "luminance": -6.0},
                "orange": {"hue": -5.0, "saturation": 10.0, "luminance": 6.0},
                "green": {"hue": 18.0, "saturation": -28.0, "luminance": -14.0},
                "blue": {"hue": -14.0, "saturation": -16.0, "luminance": -10.0},
            },
            "color_wheels": {
                "shadows": {"r": -0.08, "g": 0.04, "b": 0.06},
                "midtones": {"r": 0.03, "g": 0.0, "b": -0.03},
                "highlights": {"r": 0.07, "g": 0.03, "b": -0.06},
            },
        },
    },
    {
        "slug": "kodak_portra_400",
        "name": "柯达 Portra 400 暖阳胶片",
        "category": "portrait",
        "description": "金黄温润的阳光感与极佳的红润健康肤色还原，动态范围宽广，适合日落黄昏、户外人像与温暖旅行记录。",
        "scene_tags": ["人像", "日落", "旅行", "暖阳", "户外", "portrait", "landscape"],
        "lighting_tags": ["日落", "黄金时刻", "暖光", "晴天", "sunset", "golden_hour"],
        "base_params": {
            "white_balance": {"temperature": 16.0, "tint": 5.0},
            "tone": {
                "exposure": 0.15,
                "contrast": 8.0,
                "highlights": -24.0,
                "shadows": 20.0,
                "whites": 6.0,
                "blacks": 12.0,
                "saturation": 4.0,
                "vibrance": 15.0,
            },
            "curves": {
                "master": [[0.0, 0.03], [0.25, 0.24], [0.76, 0.81], [1.0, 0.98]],
            },
            "hsl": {
                "orange": {"hue": -3.0, "saturation": 8.0, "luminance": 10.0},
                "yellow": {"hue": -14.0, "saturation": 12.0, "luminance": 6.0},
                "green": {"hue": -10.0, "saturation": -18.0, "luminance": -4.0},
                "blue": {"hue": -10.0, "saturation": -8.0, "luminance": -4.0},
            },
            "color_wheels": {
                "shadows": {"r": 0.03, "g": -0.01, "b": -0.03},
                "midtones": {"r": 0.05, "g": 0.02, "b": -0.04},
                "highlights": {"r": 0.09, "g": 0.05, "b": -0.08},
            },
        },
    },
    {
        "slug": "wong_kar_wai_vintage",
        "name": "王家卫复古港风暖绿",
        "category": "cinema",
        "description": "浓郁电影感色调：暗部深邃墨绿、高光迷离琥珀暖黄，褪色胶片灰黑位，适合室内氛围、夜晚街景与情绪写真。",
        "scene_tags": ["电影感", "复古", "港风", "室内", "情绪", "夜景", "cinema"],
        "lighting_tags": ["室内灯光", "夜晚", "霓虹", "暗调", "indoor", "night"],
        "base_params": {
            "white_balance": {"temperature": 20.0, "tint": -16.0},
            "tone": {
                "exposure": -0.1,
                "contrast": 24.0,
                "highlights": -18.0,
                "shadows": -12.0,
                "whites": -6.0,
                "blacks": 16.0,
                "saturation": 8.0,
                "vibrance": 12.0,
            },
            "curves": {
                "master": [[0.0, 0.06], [0.24, 0.19], [0.76, 0.82], [1.0, 0.94]],
                "green": [[0.0, 0.05], [0.5, 0.53], [1.0, 0.96]],
                "blue": [[0.0, 0.02], [0.5, 0.45], [1.0, 0.88]],
            },
            "hsl": {
                "red": {"hue": 10.0, "saturation": 20.0, "luminance": -4.0},
                "orange": {"hue": -4.0, "saturation": 14.0, "luminance": 6.0},
                "yellow": {"hue": -16.0, "saturation": 22.0, "luminance": 4.0},
                "green": {"hue": 20.0, "saturation": 10.0, "luminance": -16.0},
            },
            "color_wheels": {
                "shadows": {"r": -0.07, "g": 0.09, "b": -0.02},
                "midtones": {"r": 0.05, "g": 0.03, "b": -0.06},
                "highlights": {"r": 0.12, "g": 0.06, "b": -0.12},
            },
        },
    },
    {
        "slug": "cyber_neon_night",
        "name": "都市冷调霓虹夜景",
        "category": "street",
        "description": "通透干净的冷蓝暗部搭配高分离度青品霓虹高光，有效压制夜景路灯杂乱黄污感，适合城市夜景、建筑与雨夜扫街。",
        "scene_tags": ["夜景", "城市", "赛博", "建筑", "雨夜", "街拍", "night"],
        "lighting_tags": ["夜景", "霓虹灯", "暗光", "城市灯光", "night", "neon"],
        "base_params": {
            "white_balance": {"temperature": -24.0, "tint": 14.0},
            "tone": {
                "exposure": 0.1,
                "contrast": 20.0,
                "highlights": -32.0,
                "shadows": 18.0,
                "whites": 14.0,
                "blacks": -8.0,
                "saturation": 6.0,
                "vibrance": 26.0,
            },
            "curves": {
                "master": [[0.0, 0.01], [0.25, 0.21], [0.78, 0.84], [1.0, 0.99]],
            },
            "hsl": {
                "yellow": {"hue": -22.0, "saturation": -25.0, "luminance": 0.0},
                "aqua": {"hue": 8.0, "saturation": 32.0, "luminance": 10.0},
                "blue": {"hue": 6.0, "saturation": 24.0, "luminance": -6.0},
                "purple": {"hue": 10.0, "saturation": 28.0, "luminance": 8.0},
                "magenta": {"hue": -6.0, "saturation": 26.0, "luminance": 8.0},
            },
            "color_wheels": {
                "shadows": {"r": -0.08, "g": -0.02, "b": 0.14},
                "midtones": {"r": -0.03, "g": 0.01, "b": 0.06},
                "highlights": {"r": 0.04, "g": 0.04, "b": 0.08},
            },
        },
    },
    {
        "slug": "nordic_clean_minimal",
        "name": "北欧极简低饱和高级灰",
        "category": "still_life",
        "description": "克制干净的低饱和中性灰调，细腻保留阴影层次与纯正白场，适合咖啡探店、室内家居静物、阴天建筑与极简风光。",
        "scene_tags": ["静物", "咖啡", "建筑", "探店", "极简", "风光", "阴天", "still_life"],
        "lighting_tags": ["阴天", "窗边散射光", "室内自然光", "overcast", "soft_light"],
        "base_params": {
            "white_balance": {"temperature": -6.0, "tint": 0.0},
            "tone": {
                "exposure": 0.2,
                "contrast": 10.0,
                "highlights": -26.0,
                "shadows": 28.0,
                "whites": 10.0,
                "blacks": 8.0,
                "saturation": -24.0,
                "vibrance": 8.0,
            },
            "curves": {
                "master": [[0.0, 0.03], [0.28, 0.27], [0.75, 0.79], [1.0, 0.97]],
            },
            "hsl": {
                "yellow": {"hue": -8.0, "saturation": -30.0, "luminance": 8.0},
                "green": {"hue": 12.0, "saturation": -38.0, "luminance": -6.0},
                "blue": {"hue": -8.0, "saturation": -22.0, "luminance": -4.0},
            },
            "color_wheels": {
                "shadows": {"r": -0.02, "g": 0.0, "b": 0.03},
                "midtones": {"r": 0.0, "g": 0.0, "b": 0.0},
                "highlights": {"r": 0.02, "g": 0.01, "b": -0.01},
            },
        },
    },
]


def build_style_embedding_text(
    name: str,
    category: str,
    description: str,
    scene_tags: list[str],
    lighting_tags: list[str],
) -> str:
    return f"{name} | {category} | {' '.join(scene_tags)} | {' '.join(lighting_tags)} | {description}"


async def seed_builtin_styles(db: AsyncSession, embed_fn=None) -> int:
    """首次启动时自动播种 6 套内置精选风格样片卡（含真实烘焙渲染的样片预览图）。"""
    existing = (await db.execute(select(StyleCardModel.slug))).scalars().all()
    existing_slugs = set(existing)

    base_canvas = _generate_synthetic_base_scene()
    inserted = 0

    for item in BUILTIN_STYLE_DEFINITIONS:
        if item["slug"] in existing_slugs:
            continue

        params = ColorGradingParams.model_validate(item["base_params"])
        lut = bake_3d_lut(params, size=settings.lut_size)
        preview_arr = apply_3d_lut_trilinear(base_canvas, lut)

        sample_key = f"styles/{item['slug']}.jpg"
        sample_path = storage.resolve_path(sample_key)
        save_rgb_image(preview_arr, sample_path)
        stats = compute_stats_from_array(preview_arr, preview_arr.shape[1], preview_arr.shape[0])
        stats_dict = stats.model_dump()
        stats_dict["oklab_fingerprint"] = extract_oklab_color_fingerprint(preview_arr)

        emb_text = build_style_embedding_text(
            item["name"],
            item["category"],
            item["description"],
            item["scene_tags"],
            item["lighting_tags"],
        )
        if embed_fn is not None:
            embedding = await embed_fn(emb_text)
        else:
            embedding = deterministic_semantic_embedding(emb_text)

        card = StyleCardModel(
            slug=item["slug"],
            name=item["name"],
            category=item["category"],
            description=item["description"],
            scene_tags=item["scene_tags"],
            lighting_tags=item["lighting_tags"],
            sample_image_key=sample_key,
            base_params=params.model_dump(),
            color_stats=stats_dict,
            embedding=embedding,
            is_builtin=True,
        )
        db.add(card)
        inserted += 1

    if inserted > 0:
        await db.commit()
    return inserted


def _compute_lighting_compatibility(
    source_stats: dict[str, Any] | None,
    card_stats: dict[str, Any] | None,
) -> float:
    """
    物理光影与 OKLab 色彩结构兼容度评分（0~1）：
    防止把高调晴天风格强行匹配给极暗夜景原图（避免强拉暗部导致噪点与色块崩坏），
    同时综合 27 维 OKLab 三段色彩指纹向量的余弦亲和度。
    """
    if not source_stats or not card_stats:
        return 0.75

    src_l = float(source_stats.get("mean_luminance", 0.5))
    card_l = float(card_stats.get("mean_luminance", 0.5))
    # 明度跨度过大时施加温和物理衰减
    luma_compat = max(0.0, 1.0 - abs(src_l - card_l) * 1.15)

    src_fp = source_stats.get("oklab_fingerprint")
    card_fp = card_stats.get("oklab_fingerprint")
    if src_fp and card_fp and len(src_fp) == len(card_fp):
        v1 = np.asarray(src_fp, dtype=np.float32)
        v2 = np.asarray(card_fp, dtype=np.float32)
        denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
        fp_cos = max(0.0, min(1.0, float(np.dot(v1, v2) / denom)))
        return round(0.55 * luma_compat + 0.45 * fp_cos, 4)

    return round(luma_compat, 4)


async def search_style_cards(
    db: AsyncSession,
    query_text: str,
    query_tags: list[str] | None = None,
    source_stats: dict[str, Any] | None = None,
    user_id: str = "default_user",
    top_k: int = 3,
    embed_fn=None,
) -> list[StyleMatchResult]:
    """
    四路多模态混合检索与个性化重排（4-Way Hybrid Style RAG & Personalized Rerank）：
      FinalScore = 0.40 * SemanticVectorCosine
                 + 0.25 * SceneLightingTagOverlap
                 + 0.20 * PhysicalColorFingerprintCompatibility
                 + 0.15 * UserAestheticMemoryBoost
    """
    cards = (await db.execute(select(StyleCardModel))).scalars().all()
    if not cards:
        return []

    memories = (
        await db.execute(select(AestheticMemoryModel).where(AestheticMemoryModel.user_id == user_id))
    ).scalars().all()
    preferred_tags_set = {t.lower() for m in memories for t in (m.preferred_tags or [])}

    q_vec_list = await embed_fn(query_text) if embed_fn is not None else deterministic_semantic_embedding(query_text)
    q_vec = np.asarray(q_vec_list, dtype=np.float32)
    q_norm = max(float(np.linalg.norm(q_vec)), 1e-6)

    q_tags = {t.strip().lower() for t in (query_tags or []) if t.strip()}
    q_lower = query_text.lower()

    results: list[StyleMatchResult] = []
    for card in cards:
        c_vec = np.asarray(card.embedding or deterministic_semantic_embedding(card.description), dtype=np.float32)
        if c_vec.shape != q_vec.shape:
            c_vec = np.asarray(deterministic_semantic_embedding(card.description, len(q_vec)), dtype=np.float32)
        c_norm = max(float(np.linalg.norm(c_vec)), 1e-6)
        vec_score = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
        vec_score = max(0.0, min(1.0, (vec_score + 1.0) / 2.0 if vec_score < 0 else vec_score))

        card_tags = {t.lower() for t in (card.scene_tags or []) + (card.lighting_tags or [])}
        tag_hits = len(q_tags & card_tags) + sum(1 for t in card_tags if t in q_lower)
        tag_score = min(1.0, tag_hits / 3.0)

        color_compat = _compute_lighting_compatibility(source_stats, card.color_stats)

        mem_hits = len(preferred_tags_set & card_tags)
        mem_boost = min(1.0, mem_hits / 2.0) if preferred_tags_set else 0.0

        final_score = 0.40 * vec_score + 0.25 * tag_score + 0.20 * color_compat + 0.15 * mem_boost
        results.append(
            StyleMatchResult(
                id=card.id,
                slug=card.slug,
                name=card.name,
                category=card.category,
                description=card.description,
                scene_tags=card.scene_tags or [],
                lighting_tags=card.lighting_tags or [],
                sample_image_url=storage.public_url(card.sample_image_key),
                sample_image_key=card.sample_image_key,
                base_params=card.base_params,
                vector_score=round(vec_score, 4),
                tag_score=round(tag_score, 4),
                color_compat_score=round(color_compat, 4),
                memory_boost=round(mem_boost, 4),
                final_score=round(final_score, 4),
            )
        )

    results.sort(key=lambda r: r.final_score, reverse=True)
    return results[:top_k]
