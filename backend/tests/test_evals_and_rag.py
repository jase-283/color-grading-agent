from __future__ import annotations

import numpy as np
import pytest

from app.engine.lut import apply_3d_lut_trilinear, bake_3d_lut
from app.engine.schema import ColorGradingParams, merge_grading_params
from app.evals.metrics import (
    compute_ciede2000,
    compute_style_alignment_emd,
    evaluate_technical_health,
    extract_oklab_color_fingerprint,
)
from app.infra.database import AsyncSessionLocal, init_db
from app.infra.style_rag import BUILTIN_STYLE_DEFINITIONS, search_style_cards, seed_builtin_styles


def test_ciede2000_and_style_alignment_emd():
    """验证工业标准 CIEDE2000 (ΔE00) 与 OKLab 风格推土机距离的数学单调性。"""
    rng = np.random.default_rng(123)
    base_img = rng.uniform(0.15, 0.85, size=(64, 64, 3)).astype(np.float32)

    # 1. 相同图像 ΔE00 必须严格为 0
    assert compute_ciede2000(base_img, base_img) == 0.0

    # 2. 套用柯达暖阳风格 LUT 后，成片与该风格目标图的 OKLab 推土机距离应显著小于未调色冷调废片
    kodak_params = ColorGradingParams.model_validate(BUILTIN_STYLE_DEFINITIONS[2]["base_params"])
    kodak_lut = bake_3d_lut(kodak_params, size=17)
    target_style_img = apply_3d_lut_trilinear(base_img, kodak_lut)

    # 制造一张偏冷欠曝的待修废片
    degraded_params = merge_grading_params(
        ColorGradingParams(),
        {"white_balance": {"temperature": -45.0}, "tone": {"exposure": -0.8}},
    )
    bad_raw = apply_3d_lut_trilinear(base_img, bake_3d_lut(degraded_params, size=17))

    de_before = compute_ciede2000(bad_raw, target_style_img)
    emd_before = compute_style_alignment_emd(bad_raw, target_style_img)

    # 模拟 Agent 恢复曝光并套用暖阳风格
    recovered_params = merge_grading_params(
        kodak_params,
        {"white_balance": {"temperature": 45.0}, "tone": {"exposure": 0.85}},
    )
    recovered_img = apply_3d_lut_trilinear(bad_raw, bake_3d_lut(recovered_params, size=17))

    de_after = compute_ciede2000(recovered_img, target_style_img)
    emd_after = compute_style_alignment_emd(recovered_img, target_style_img)

    assert de_after < de_before * 0.55
    assert emd_after < emd_before * 0.55


def test_technical_health_failure_attribution():
    """验证无参考技术健康度评测器能够准确识别过曝、人脸发绿偏色与健康成片。"""
    # 构造一张带自然人像暖肤色区域的正常图像
    healthy_img = np.full((64, 64, 3), [0.76, 0.57, 0.47], dtype=np.float32)
    lut_ok = bake_3d_lut(ColorGradingParams(), size=17)
    rep_ok = evaluate_technical_health(healthy_img, lut=lut_ok, orig_img=healthy_img)
    assert rep_ok.passed is True
    assert rep_ok.health_score == 100.0

    # 1. 制造严重高光过曝翻车图
    overexposed = np.clip(healthy_img + 0.45, 0.0, 1.0)
    rep_over = evaluate_technical_health(overexposed, lut=lut_ok, orig_img=healthy_img)
    assert rep_over.passed is False
    assert "highlight_overexposed" in rep_over.failure_reasons

    # 2. 制造人脸发绿病态偏色翻车图
    green_skin = np.full((64, 64, 3), [0.42, 0.62, 0.45], dtype=np.float32)
    rep_skin = evaluate_technical_health(green_skin, lut=lut_ok, orig_img=healthy_img)
    assert rep_skin.passed is False
    assert "skin_color_cast" in rep_skin.failure_reasons


@pytest.mark.asyncio
async def test_four_way_hybrid_style_rag_fingerprint_compatibility():
    """验证四路混合 Style RAG：27 维 OKLab 色彩指纹与光影兼容度正常参与混合打分。"""
    await init_db()
    async with AsyncSessionLocal() as db:
        await seed_builtin_styles(db)

        dark_night_img = np.full((32, 32, 3), [0.10, 0.12, 0.22], dtype=np.float32)
        fp = extract_oklab_color_fingerprint(dark_night_img)
        assert len(fp) == 27

        matches = await search_style_cards(
            db,
            query_text="城市暗光霓虹夜晚街拍",
            query_tags=["夜景", "霓虹"],
            source_stats={"mean_luminance": 0.14, "oklab_fingerprint": fp},
            top_k=3,
        )
        assert len(matches) == 3
        assert matches[0].slug == "cyber_neon_night"
        assert matches[0].color_compat_score > 0.0
