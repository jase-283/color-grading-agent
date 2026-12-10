from __future__ import annotations

import numpy as np

from app.engine.schema import ColorGradingParams, HSLChannel

# 8 通道 HSL 中心色相角（单位：度，0~360）
HSL_CENTERS_DEG: list[tuple[str, float]] = [
    ("red", 0.0),
    ("orange", 30.0),
    ("yellow", 60.0),
    ("green", 120.0),
    ("aqua", 180.0),
    ("blue", 240.0),
    ("purple", 280.0),
    ("magenta", 320.0),
]


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 标准 sRGB 转线性光空间（曝光与白平衡必须在线性空间运算才符合物理光学）。"""
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """线性光空间转回 sRGB 显示空间。"""
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def evaluate_monotone_cubic_curve(x_eval: np.ndarray, control_points: list[list[float]]) -> np.ndarray:
    """
    Fritsch-Carlson 单调三次埃尔米特样条插值（Monotone Cubic Hermite Spline）。
    相比普通三次样条，单调三次插值绝不会产生曲线过冲震荡（Overshoot / Ringing），与 Lightroom/达芬奇曲线手感一致。
    """
    pts = np.asarray(control_points, dtype=np.float32)
    if pts.shape[0] == 2 and np.allclose(pts, [[0.0, 0.0], [1.0, 1.0]], atol=1e-4):
        return x_eval

    xs = pts[:, 0]
    ys = pts[:, 1]
    n = len(xs)

    if n == 2:
        slope = (ys[1] - ys[0]) / max(float(xs[1] - xs[0]), 1e-6)
        res = ys[0] + slope * (np.clip(x_eval, xs[0], xs[1]) - xs[0])
        res = np.where(x_eval <= xs[0], ys[0], res)
        res = np.where(x_eval >= xs[-1], ys[-1], res)
        return np.clip(res, 0.0, 1.0).astype(np.float32)

    dx = np.diff(xs)
    dy = np.diff(ys)
    secants = dy / np.maximum(dx, 1e-6)

    tangents = np.zeros(n, dtype=np.float32)
    tangents[0] = secants[0]
    tangents[-1] = secants[-1]
    for i in range(1, n - 1):
        if secants[i - 1] * secants[i] <= 0.0:
            tangents[i] = 0.0
        else:
            tangents[i] = 0.5 * (secants[i - 1] + secants[i])

    # Fritsch-Carlson 单调性约束
    for i in range(n - 1):
        if abs(secants[i]) < 1e-6:
            tangents[i] = 0.0
            tangents[i + 1] = 0.0
        else:
            alpha = tangents[i] / secants[i]
            beta = tangents[i + 1] / secants[i]
            hypot = float(np.hypot(alpha, beta))
            if hypot > 3.0:
                tau = 3.0 / hypot
                tangents[i] = tau * alpha * secants[i]
                tangents[i + 1] = tau * beta * secants[i]

    x_clamped = np.clip(x_eval, xs[0], xs[-1])
    idx = np.searchsorted(xs, x_clamped, side="right") - 1
    idx = np.clip(idx, 0, n - 2)

    h = np.maximum(xs[idx + 1] - xs[idx], 1e-6)
    t = (x_clamped - xs[idx]) / h
    t2 = t * t
    t3 = t2 * t

    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    out = h00 * ys[idx] + h10 * h * tangents[idx] + h01 * ys[idx + 1] + h11 * h * tangents[idx + 1]
    out = np.where(x_eval <= xs[0], ys[0], out)
    out = np.where(x_eval >= xs[-1], ys[-1], out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def rgb_to_hsl_vec(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化 RGB [0,1] -> H [0,360), S [0,1], L [0,1]。"""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    lum = 0.5 * (cmax + cmin)
    denom = 1.0 - np.abs(2.0 * lum - 1.0)
    sat = np.where(delta < 1e-6, 0.0, delta / np.maximum(denom, 1e-6))
    sat = np.clip(sat, 0.0, 1.0)

    hue = np.zeros_like(lum)
    mask = delta >= 1e-6
    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g) & (~r_mask)
    b_mask = mask & (~r_mask) & (~g_mask)

    hue[r_mask] = 60.0 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0)
    hue[g_mask] = 60.0 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0)
    hue[b_mask] = 60.0 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0)
    hue = hue % 360.0
    return hue, sat, lum


def hsl_to_rgb_vec(hue: np.ndarray, sat: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """向量化 H [0,360), S [0,1], L [0,1] -> RGB [0,1]。"""
    hue = hue % 360.0
    sat = np.clip(sat, 0.0, 1.0)
    lum = np.clip(lum, 0.0, 1.0)

    c = (1.0 - np.abs(2.0 * lum - 1.0)) * sat
    h_prime = hue / 60.0
    x = c * (1.0 - np.abs((h_prime % 2.0) - 1.0))
    m = lum - 0.5 * c

    r1 = np.zeros_like(lum)
    g1 = np.zeros_like(lum)
    b1 = np.zeros_like(lum)

    s0 = (h_prime >= 0.0) & (h_prime < 1.0)
    s1 = (h_prime >= 1.0) & (h_prime < 2.0)
    s2 = (h_prime >= 2.0) & (h_prime < 3.0)
    s3 = (h_prime >= 3.0) & (h_prime < 4.0)
    s4 = (h_prime >= 4.0) & (h_prime < 5.0)
    s5 = h_prime >= 5.0

    r1[s0], g1[s0], b1[s0] = c[s0], x[s0], 0.0
    r1[s1], g1[s1], b1[s1] = x[s1], c[s1], 0.0
    r1[s2], g1[s2], b1[s2] = 0.0, c[s2], x[s2]
    r1[s3], g1[s3], b1[s3] = 0.0, x[s3], c[s3]
    r1[s4], g1[s4], b1[s4] = x[s4], 0.0, c[s4]
    r1[s5], g1[s5], b1[s5] = c[s5], 0.0, x[s5]

    out = np.stack([r1 + m, g1 + m, b1 + m], axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_operators_to_rgb_points(rgb: np.ndarray, params: ColorGradingParams) -> np.ndarray:
    """
    核心色彩管线：将 5 类调色算子按工业级顺序作用于形状为 (N, 3)、范围 [0, 1] 的 sRGB 点阵上。
    管线顺序：
      sRGB -> Linear 光空间
      -> 1. 白平衡 (WB Temperature & Tint，保持能量归一化)
      -> 2. 物理曝光 (2^EV) 与 Filmic 高光压缩防溢出
      -> Linear -> sRGB 感知空间
      -> 3. 高光/阴影/黑白场分区影调 & S 型对比度
      -> 4. 三路色轮 (Lift / Gamma / Gain 分区染色)
      -> 5. 单调三次 RGB 曲线 (Master + R/G/B)
      -> 6. 8 通道余弦平滑窗口 HSL + 自然饱和度 (Vibrance) / 全局饱和度
    """
    pts = np.asarray(rgb, dtype=np.float32)
    lin = srgb_to_linear(pts)

    # ---- 1. 白平衡（线性空间通道增益 + 亮度能量守恒） ----
    temp = params.white_balance.temperature / 100.0
    tint = params.white_balance.tint / 100.0
    if abs(temp) > 1e-4 or abs(tint) > 1e-4:
        r_gain = float(np.exp(0.32 * temp + 0.14 * tint))
        g_gain = float(np.exp(-0.22 * tint))
        b_gain = float(np.exp(-0.32 * temp + 0.14 * tint))
        # Rec.709 亮度权重归一化，避免调色温时整体忽亮忽暗
        luma_norm = 0.2126 * r_gain + 0.7152 * g_gain + 0.0722 * b_gain
        gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32) / max(luma_norm, 1e-6)
        lin = lin * gains

    # ---- 2. 曝光（真实光学 EV 档位 + 柔和肩部滚降 Shoulder Rolloff） ----
    if abs(params.tone.exposure) > 1e-4:
        ev_mult = float(np.power(2.0, params.tone.exposure))
        lin = lin * ev_mult
    # 仅当正曝光或白平衡增益导致高光超出 1.0 线性上限时，启用柔和肩部滚降防止硬截断死白；零参数恒等变换下保持 100% 精确无损
    if float(np.max(lin)) > 1.0 + 1e-5:
        over = np.maximum(lin - 0.85, 0.0)
        lin = np.where(lin > 0.85, 0.85 + 0.15 * (1.0 - np.exp(-over / 0.15)), lin)
    cur = linear_to_srgb(np.clip(lin, 0.0, 1.0))

    # ---- 3. 分区影调（阴影/高光/黑白场）与对比度 ----
    luma = 0.2126 * cur[:, 0] + 0.7152 * cur[:, 1] + 0.0722 * cur[:, 2]
    shadows = params.tone.shadows / 100.0
    highlights = params.tone.highlights / 100.0
    whites = params.tone.whites / 100.0
    blacks = params.tone.blacks / 100.0

    if any(abs(v) > 1e-4 for v in (shadows, highlights, whites, blacks)):
        shadow_mask = np.power(1.0 - luma, 2.0)
        highlight_mask = np.power(luma, 2.0)
        white_mask = np.power(luma, 4.0)
        black_mask = np.power(1.0 - luma, 4.0)
        delta_l = (
            0.25 * shadows * shadow_mask
            + 0.25 * highlights * highlight_mask
            + 0.18 * whites * white_mask
            + 0.18 * blacks * black_mask
        )
        # 按比例缩放 RGB 以保护原有色相，暗部接近 0 时平滑过渡为加法提亮
        scale = (luma + delta_l) / np.maximum(luma, 0.04)
        cur = np.where(luma[:, None] > 0.04, cur * scale[:, None], cur + delta_l[:, None])
        cur = np.clip(cur, 0.0, 1.0)

    contrast = params.tone.contrast / 100.0
    if abs(contrast) > 1e-4:
        # 以 0.5 中灰为支点的平滑 S 型幂对比度
        gamma_c = float(np.power(2.0, contrast * 0.65))
        cur = np.where(
            cur < 0.5,
            0.5 * np.power(np.maximum(2.0 * cur, 0.0), gamma_c),
            1.0 - 0.5 * np.power(np.maximum(2.0 * (1.0 - cur), 0.0), gamma_c),
        )
        cur = np.clip(cur, 0.0, 1.0)

    # ---- 4. 三路色轮（阴影 / 中间调 / 高光 平滑分区染色） ----
    cw = params.color_wheels
    sh_vec = np.array([cw.shadows.r, cw.shadows.g, cw.shadows.b], dtype=np.float32)
    mid_vec = np.array([cw.midtones.r, cw.midtones.g, cw.midtones.b], dtype=np.float32)
    hi_vec = np.array([cw.highlights.r, cw.highlights.g, cw.highlights.b], dtype=np.float32)
    if np.any(np.abs(sh_vec) > 1e-4) or np.any(np.abs(mid_vec) > 1e-4) or np.any(np.abs(hi_vec) > 1e-4):
        luma = 0.2126 * cur[:, 0] + 0.7152 * cur[:, 1] + 0.0722 * cur[:, 2]
        w_sh = np.power(1.0 - luma, 2.2)[:, None]
        w_hi = np.power(luma, 2.2)[:, None]
        w_mid = (4.0 * luma * (1.0 - luma))[:, None]
        # 去除色轮向量的纯亮度分量，使色轮主要改变色彩倾向而不破坏明暗曝光
        sh_vec = sh_vec - np.mean(sh_vec)
        mid_vec = mid_vec - np.mean(mid_vec)
        hi_vec = hi_vec - np.mean(hi_vec)
        tint_shift = 0.16 * (w_sh * sh_vec + w_mid * mid_vec + w_hi * hi_vec)
        # 保护纯黑点与纯白点不被硬染色溢出
        anchor_guard = (np.sin(np.pi * np.clip(luma, 0.0, 1.0)) ** 0.35)[:, None]
        cur = np.clip(cur + tint_shift * anchor_guard, 0.0, 1.0)

    # ---- 5. RGB 曲线（Master 明度曲线 + R/G/B 分通道曲线） ----
    cur = evaluate_monotone_cubic_curve(cur, params.curves.master)
    cur[:, 0] = evaluate_monotone_cubic_curve(cur[:, 0], params.curves.red)
    cur[:, 1] = evaluate_monotone_cubic_curve(cur[:, 1], params.curves.green)
    cur[:, 2] = evaluate_monotone_cubic_curve(cur[:, 2], params.curves.blue)

    # ---- 6. 8 通道精细 HSL + 自然饱和度 (Vibrance) + 全局饱和度 ----
    hsl_active = any(
        abs(getattr(params.hsl, name).hue) > 1e-4
        or abs(getattr(params.hsl, name).saturation) > 1e-4
        or abs(getattr(params.hsl, name).luminance) > 1e-4
        for name, _ in HSL_CENTERS_DEG
    )
    sat_global = params.tone.saturation / 100.0
    vibrance = params.tone.vibrance / 100.0

    if hsl_active or abs(sat_global) > 1e-4 or abs(vibrance) > 1e-4:
        h, s, lum = rgb_to_hsl_vec(cur)
        dh_total = np.zeros_like(h)
        ds_total = np.zeros_like(s)
        dl_total = np.zeros_like(lum)

        if hsl_active:
            half_width = 42.0  # 相邻色相窗口余弦平滑交叠，杜绝色彩断层
            for ch_name, center_deg in HSL_CENTERS_DEG:
                ch: HSLChannel = getattr(params.hsl, ch_name)
                if abs(ch.hue) < 1e-4 and abs(ch.saturation) < 1e-4 and abs(ch.luminance) < 1e-4:
                    continue
                ang_dist = np.abs(((h - center_deg + 180.0) % 360.0) - 180.0)
                w = np.where(
                    ang_dist < half_width,
                    0.5 * (1.0 + np.cos(np.pi * ang_dist / half_width)),
                    0.0,
                )
                # 低饱和中性灰区域减弱 HSL 扰动，防止灰墙出现杂色噪点
                chroma_gate = np.clip(s / 0.12, 0.0, 1.0)
                eff_w = w * chroma_gate
                dh_total += eff_w * (ch.hue / 100.0) * 28.0
                ds_total += eff_w * (ch.saturation / 100.0) * 0.55
                dl_total += eff_w * (ch.luminance / 100.0) * 0.22

        h = (h + dh_total) % 360.0
        s = np.clip(s * (1.0 + ds_total), 0.0, 1.0)
        lum = np.clip(lum + dl_total * lum * (1.0 - lum) * 2.2, 0.0, 1.0)

        # 自然饱和度（Vibrance）：对低饱和色彩增益大，对已高饱和区域及橙色肤色带温和保护
        if abs(vibrance) > 1e-4:
            skin_dist = np.abs(((h - 28.0 + 180.0) % 360.0) - 180.0)
            skin_protect = np.where(skin_dist < 25.0, 0.55, 1.0)
            vib_boost = vibrance * (1.0 - s) * skin_protect * 0.65
            s = np.clip(s * (1.0 + vib_boost), 0.0, 1.0)

        if abs(sat_global) > 1e-4:
            s = np.clip(s * (1.0 + sat_global * 0.85), 0.0, 1.0)

        cur = hsl_to_rgb_vec(h, s, lum)

    return np.clip(cur, 0.0, 1.0).astype(np.float32)
