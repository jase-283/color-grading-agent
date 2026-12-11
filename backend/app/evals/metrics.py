from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel

from app.engine.operators import srgb_to_linear


# =====================================================================
# 色彩空间基础转换：sRGB -> Linear -> CIEXYZ (D65) -> CIELAB / OKLab
# =====================================================================
def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Björn Ottosson 标准 sRGB [0,1] -> OKLab (L in [0,1], a, b in [-0.4, 0.4])。"""
    lin = srgb_to_linear(np.asarray(rgb, dtype=np.float32))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l_lms = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_lms = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_lms = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l_lms, 0.0))
    m_ = np.cbrt(np.maximum(m_lms, 0.0))
    s_ = np.cbrt(np.maximum(s_lms, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ch = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def srgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """IEC sRGB [0,1] -> D65 CIEXYZ -> CIELAB (L* in [0,100], a*, b* in [-128,127])。"""
    lin = srgb_to_linear(np.asarray(rgb, dtype=np.float32))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    # sRGB D65 XYZ 矩阵
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(np.maximum(x, 0.0)), _f(np.maximum(y, 0.0)), _f(np.maximum(z, 0.0))
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


# =====================================================================
# 1. 有参考专家真值指标：CIEDE2000 (ΔE00) 与 PSNR（用于 FiveK / 合成还原基准）
# =====================================================================
def compute_ciede2000(img_pred: np.ndarray, img_target: np.ndarray) -> float:
    """
    Sharma et al. (2005) 完整工业标准 CIEDE2000 (ΔE00) 人眼感知色差计算。
    用于对标 MIT-Adobe FiveK (Expert C) 人类修图师真值或合成逆向还原 Ground Truth：
      - ΔE00 < 1.0 : 人眼不可分辨差异
      - ΔE00 < 3.0 : 专业级高度还原
      - ΔE00 > 10.0: 存在显著色调/曝光偏离
    """
    if img_pred.shape != img_target.shape:
        raise ValueError(f"Shape mismatch: {img_pred.shape} vs {img_target.shape}")

    lab1 = srgb_to_cielab(img_pred).reshape(-1, 3).astype(np.float64)
    lab2 = srgb_to_cielab(img_target).reshape(-1, 3).astype(np.float64)

    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    C_prod = C1_p * C2_p
    dh_diff = h2_p - h1_p
    dh_p = np.where(
        C_prod == 0.0,
        0.0,
        np.where(np.abs(dh_diff) <= 180.0, dh_diff, np.where(dh_diff > 180.0, dh_diff - 360.0, dh_diff + 360.0)),
    )
    dH_p = 2.0 * np.sqrt(C_prod) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_bar_p = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1_p - h2_p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p**7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))

    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    dE = np.sqrt(
        (dL_p / S_L) ** 2
        + (dC_p / S_C) ** 2
        + (dH_p / S_H) ** 2
        + R_T * (dC_p / S_C) * (dH_p / S_H)
    )
    return round(float(np.mean(dE)), 4)


def compute_psnr(img_pred: np.ndarray, img_target: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(img_pred, dtype=np.float64) - np.asarray(img_target, dtype=np.float64)) ** 2))
    if mse < 1e-12:
        return 99.0
    return round(float(10.0 * np.log10(1.0 / mse)), 3)


# =====================================================================
# 2. 色彩指纹提取 & 目标样片风格对齐距离（OKLab 1D Wasserstein / EMD）
# =====================================================================
def extract_oklab_color_fingerprint(rgb: np.ndarray) -> list[float]:
    """
    提取 27 维物理光影色彩指纹向量（用于 Style RAG 色彩指纹检索 + 风格对齐评估）：
    将像素按明度分为 暗部(L<0.35)、中间调(0.35<=L<0.70)、高光(L>=0.70) 三段：
      - 每段提取 (占比 ratio, L均值, L标准差, a均值, a标准差, b均值, b标准差, 色度C均值, 色度C标准差) = 3 x 9 = 27 维。
    该指纹对画面具体构图物体位置不敏感，专门刻画一张样片的“影调骨架与三段冷暖色彩分离结构”。
    """
    flat_rgb = rgb.reshape(-1, 3)
    if flat_rgb.shape[0] > 40000:
        flat_rgb = flat_rgb[:: flat_rgb.shape[0] // 40000]

    ok = srgb_to_oklab(flat_rgb)
    L, a, b = ok[:, 0], ok[:, 1], ok[:, 2]
    chroma = np.hypot(a, b)

    zones = [
        L < 0.35,
        (L >= 0.35) & (L < 0.70),
        L >= 0.70,
    ]
    feats: list[float] = []
    total = max(len(L), 1)
    for mask in zones:
        ratio = float(np.sum(mask)) / total
        if np.any(mask):
            feats.extend(
                [
                    ratio,
                    float(np.mean(L[mask])),
                    float(np.std(L[mask])),
                    float(np.mean(a[mask])),
                    float(np.std(a[mask])),
                    float(np.mean(b[mask])),
                    float(np.std(b[mask])),
                    float(np.mean(chroma[mask])),
                    float(np.std(chroma[mask])),
                ]
            )
        else:
            feats.extend([0.0] * 9)
    return [round(x, 5) for x in feats]


def _wasserstein_1d_quantiles(u: np.ndarray, v: np.ndarray, n_quantiles: int = 100) -> float:
    """基于经验分位数函数的精确一维 Wasserstein-1 (Earth Mover's Distance) 推土机距离。"""
    qs = np.linspace(0.0, 100.0, n_quantiles)
    qu = np.percentile(u, qs)
    qv = np.percentile(v, qs)
    return float(np.mean(np.abs(qu - qv)))


def compute_style_alignment_emd(img_graded: np.ndarray, img_style_ref: np.ndarray) -> float:
    """
    无真值场景下的风格对齐核心指标：
    计算调色成片与目标风格样片在 OKLab (L, a, b) 空间的一维推土机距离（Wasserstein EMD，数值越小说明影调与色彩分布越贴近样片）。
    色度通道 a/b 赋予更高权重以聚焦色调气质迁移而非强行拉平构图明暗面积。
    """
    g_flat = img_graded.reshape(-1, 3)
    s_flat = img_style_ref.reshape(-1, 3)
    if g_flat.shape[0] > 40000:
        g_flat = g_flat[:: g_flat.shape[0] // 40000]
    if s_flat.shape[0] > 40000:
        s_flat = s_flat[:: s_flat.shape[0] // 40000]

    ok_g = srgb_to_oklab(g_flat)
    ok_s = srgb_to_oklab(s_flat)

    emd_L = _wasserstein_1d_quantiles(ok_g[:, 0], ok_s[:, 0])
    emd_a = _wasserstein_1d_quantiles(ok_g[:, 1], ok_s[:, 1])
    emd_b = _wasserstein_1d_quantiles(ok_g[:, 2], ok_s[:, 2])
    # 归一化加权风格距离（典型值在 0.01 ~ 0.25 之间，越小越好）
    weighted = 0.30 * emd_L + 0.35 * (emd_a * 2.5) + 0.35 * (emd_b * 2.5)
    return round(float(weighted), 5)


# =====================================================================
# 3. 无参考摄影技术健康度与失败自动归因（Technical Health & Failure Attribution）
# =====================================================================
class TechnicalHealthReport(BaseModel):
    passed: bool
    health_score: float  # 0 ~ 100
    highlight_clip_ratio: float
    shadow_clip_ratio: float
    lut_max_gradient_jump: float
    skin_tone_deviation: float
    failure_reasons: list[str]


def evaluate_technical_health(
    img_graded: np.ndarray,
    lut: np.ndarray | None = None,
    orig_img: np.ndarray | None = None,
) -> TechnicalHealthReport:
    """
    无参考底线评测器：检测一张调色成片是否“翻车”，并自动归因到 4 类典型失败模式：
      1. highlight_overexposed : 高光死白过曝溢出 (> 5%)
      2. shadow_crushed        : 暗部死黑断层 (> 12%)
      3. skin_color_cast       : 人像肤色严重偏色（偏绿/死灰/荧光过饱和）
      4. lut_color_banding     : 3D LUT 晶格一阶梯度跳变过大导致渐变断层伪影
    """
    flat = img_graded.reshape(-1, 3)
    if flat.shape[0] > 50000:
        flat = flat[:: flat.shape[0] // 50000]

    luma = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
    hi_clip = float(np.mean(luma > 0.98))
    sh_clip = float(np.mean(luma < 0.02))

    failures: list[str] = []
    penalty = 0.0

    if hi_clip > 0.05:
        failures.append("highlight_overexposed")
        penalty += min(35.0, (hi_clip - 0.05) * 350.0 + 12.0)
    if sh_clip > 0.12:
        failures.append("shadow_crushed")
        penalty += min(30.0, (sh_clip - 0.12) * 220.0 + 10.0)

    # 3D LUT 连续平滑度检测（相邻晶格最大色彩跳跃阈值：理想恒等 LUT 相邻步长为 1/32 ≈ 0.03125）
    lut_jump = 0.03125
    if lut is not None:
        dr = np.max(np.linalg.norm(np.diff(lut, axis=0), axis=-1))
        dg = np.max(np.linalg.norm(np.diff(lut, axis=1), axis=-1))
        db = np.max(np.linalg.norm(np.diff(lut, axis=2), axis=-1))
        lut_jump = float(max(dr, dg, db))
        if lut_jump > 0.22:
            failures.append("lut_color_banding")
            penalty += min(30.0, (lut_jump - 0.22) * 120.0 + 15.0)

    # 人像肤色健康椭圆检测（若原图存在肤色像素，检查成片对应像素在 CIELAB a*b* 平面是否畸变）
    skin_dev = 0.0
    ref_for_skin = orig_img.reshape(-1, 3) if orig_img is not None else flat
    if ref_for_skin.shape[0] != flat.shape[0]:
        ref_for_skin = flat
    lab_ref = srgb_to_cielab(ref_for_skin)
    # 经验自然肤色区：L* in [35, 85], a* in [4, 28], b* in [7, 38]
    skin_mask = (
        (lab_ref[:, 0] >= 35.0)
        & (lab_ref[:, 0] <= 85.0)
        & (lab_ref[:, 1] >= 4.0)
        & (lab_ref[:, 1] <= 28.0)
        & (lab_ref[:, 2] >= 7.0)
        & (lab_ref[:, 2] <= 38.0)
    )
    if float(np.mean(skin_mask)) > 0.08:
        graded_skin_lab = srgb_to_cielab(flat[skin_mask])
        mean_a = float(np.mean(graded_skin_lab[:, 1]))
        mean_b = float(np.mean(graded_skin_lab[:, 2]))
        # 健康东亚/通用人像肤色中心约在 (a*=13, b*=19)
        skin_dev = float(np.hypot(mean_a - 13.0, mean_b - 19.0))
        if skin_dev > 20.0 or mean_a < -1.0:  # mean_a < -1 表示人脸发绿/发青！
            failures.append("skin_color_cast")
            penalty += min(35.0, max(15.0, (skin_dev - 18.0) * 1.5))

    score = round(max(0.0, 100.0 - penalty), 2)
    return TechnicalHealthReport(
        passed=len(failures) == 0,
        health_score=score,
        highlight_clip_ratio=round(hi_clip, 4),
        shadow_clip_ratio=round(sh_clip, 4),
        lut_max_gradient_jump=round(lut_jump, 4),
        skin_tone_deviation=round(skin_dev, 3),
        failure_reasons=failures,
    )
