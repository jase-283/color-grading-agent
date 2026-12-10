from __future__ import annotations

import numpy as np

from app.engine.lut import apply_3d_lut_trilinear, bake_3d_lut, export_cube_lut_string
from app.engine.schema import ColorGradingParams, diff_grading_params, merge_grading_params


def test_identity_lut_preserves_colors():
    """默认全零参数烘焙出的 33^3 3D LUT 应当是严格恒等映射（零色偏）。"""
    params = ColorGradingParams()
    lut = bake_3d_lut(params, size=33)
    assert lut.shape == (33, 33, 33, 3)

    rng = np.random.default_rng(42)
    sample_img = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    out = apply_3d_lut_trilinear(sample_img, lut)
    assert np.max(np.abs(out - sample_img)) < 2e-3


def test_all_five_operator_categories_and_cube_export():
    """验证 5 类算子组合烘焙及达芬奇标准 .cube 文件格式规范。"""
    base = ColorGradingParams()
    patched = merge_grading_params(
        base,
        {
            "white_balance": {"temperature": 18.0, "tint": -5.0},
            "tone": {"exposure": 0.4, "contrast": 15.0, "highlights": -25.0, "shadows": 22.0, "vibrance": 18.0},
            "curves": {"master": [[0.0, 0.04], [0.25, 0.22], [0.75, 0.80], [1.0, 0.98]]},
            "hsl": {"orange": {"hue": -3.0, "saturation": 8.0, "luminance": 12.0}},
            "color_wheels": {
                "shadows": {"r": -0.05, "g": 0.02, "b": 0.06},
                "highlights": {"r": 0.06, "g": 0.03, "b": -0.05},
            },
        },
    )

    diff = diff_grading_params(base, patched)
    assert "white_balance" in diff
    assert "tone" in diff
    assert "hsl" in diff

    lut = bake_3d_lut(patched, size=17)
    assert np.all((lut >= 0.0) & (lut <= 1.0))

    cube_str = export_cube_lut_string(lut, title="Fuji Test Look")
    lines = [ln.strip() for ln in cube_str.splitlines() if ln.strip() and not ln.startswith("#")]
    assert lines[0] == 'TITLE "Fuji Test Look"'
    assert "LUT_3D_SIZE 17" in lines
    # 17^3 = 4913 行 RGB 浮点数据 + 4 行头部元数据
    assert len(lines) == 4 + 17**3
