from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class WhiteBalanceParams(BaseModel):
    """1. 白平衡参数"""

    temperature: float = Field(0.0, ge=-100.0, le=100.0, description="色温：负值偏冷蓝，正值偏暖黄 (-100~100)")
    tint: float = Field(0.0, ge=-100.0, le=100.0, description="色调：负值偏绿，正值偏洋红 (-100~100)")


class ToneParams(BaseModel):
    """2. 曝光与影调参数"""

    exposure: float = Field(0.0, ge=-3.0, le=3.0, description="曝光补偿 EV 档位 (-3.0~+3.0)")
    contrast: float = Field(0.0, ge=-100.0, le=100.0, description="对比度 (-100~100)")
    highlights: float = Field(0.0, ge=-100.0, le=100.0, description="高光恢复/提亮 (-100~100)")
    shadows: float = Field(0.0, ge=-100.0, le=100.0, description="阴影提亮/压暗 (-100~100)")
    whites: float = Field(0.0, ge=-100.0, le=100.0, description="白色色阶 (-100~100)")
    blacks: float = Field(0.0, ge=-100.0, le=100.0, description="黑色色阶 (-100~100)")
    saturation: float = Field(0.0, ge=-100.0, le=100.0, description="全局饱和度 (-100~100)")
    vibrance: float = Field(0.0, ge=-100.0, le=100.0, description="自然饱和度，智能保护高饱和区与肤色 (-100~100)")


def _default_curve() -> list[list[float]]:
    return [[0.0, 0.0], [1.0, 1.0]]


class CurveParams(BaseModel):
    """3. RGB 曲线控制点（每个通道为 [[x0, y0], [x1, y1], ...]，x 单调递增于 [0, 1]）"""

    master: list[list[float]] = Field(default_factory=_default_curve, description="RGB 主明度曲线控制点")
    red: list[list[float]] = Field(default_factory=_default_curve, description="红通道曲线控制点")
    green: list[list[float]] = Field(default_factory=_default_curve, description="绿通道曲线控制点")
    blue: list[list[float]] = Field(default_factory=_default_curve, description="蓝通道曲线控制点")

    @field_validator("master", "red", "green", "blue")
    @classmethod
    def validate_points(cls, pts: list[list[float]]) -> list[list[float]]:
        if len(pts) < 2:
            return [[0.0, 0.0], [1.0, 1.0]]
        cleaned = [[max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))] for p in pts if len(p) >= 2]
        cleaned.sort(key=lambda p: p[0])
        # 确保首尾覆盖 [0, 1] 或单调不重
        deduped: list[list[float]] = []
        for x, y in cleaned:
            if deduped and abs(x - deduped[-1][0]) < 1e-4:
                deduped[-1][1] = y
            else:
                deduped.append([x, y])
        return deduped if len(deduped) >= 2 else [[0.0, 0.0], [1.0, 1.0]]


class HSLChannel(BaseModel):
    hue: float = Field(0.0, ge=-100.0, le=100.0, description="色相偏移 (-100~100，映射至 ±30°)")
    saturation: float = Field(0.0, ge=-100.0, le=100.0, description="饱和度偏移 (-100~100)")
    luminance: float = Field(0.0, ge=-100.0, le=100.0, description="明度偏移 (-100~100)")


class HSLParams(BaseModel):
    """4. 8 通道精细 HSL（其中 orange 是人像肤色核心通道）"""

    red: HSLChannel = Field(default_factory=HSLChannel)
    orange: HSLChannel = Field(default_factory=HSLChannel)
    yellow: HSLChannel = Field(default_factory=HSLChannel)
    green: HSLChannel = Field(default_factory=HSLChannel)
    aqua: HSLChannel = Field(default_factory=HSLChannel)
    blue: HSLChannel = Field(default_factory=HSLChannel)
    purple: HSLChannel = Field(default_factory=HSLChannel)
    magenta: HSLChannel = Field(default_factory=HSLChannel)


class WheelOffset(BaseModel):
    r: float = Field(0.0, ge=-1.0, le=1.0, description="红通道染色偏移 (-1.0~1.0)")
    g: float = Field(0.0, ge=-1.0, le=1.0, description="绿通道染色偏移 (-1.0~1.0)")
    b: float = Field(0.0, ge=-1.0, le=1.0, description="蓝通道染色偏移 (-1.0~1.0)")


class ColorWheelParams(BaseModel):
    """5. 三路色轮（阴影 Lift / 中间调 Gamma / 高光 Gain 色彩倾向）"""

    shadows: WheelOffset = Field(default_factory=WheelOffset)
    midtones: WheelOffset = Field(default_factory=WheelOffset)
    highlights: WheelOffset = Field(default_factory=WheelOffset)


class ColorGradingParams(BaseModel):
    """完整参数化调色协议：所有参数只定义全局点对点色彩变换，天然 100% 可烘焙为 3D LUT。"""

    white_balance: WhiteBalanceParams = Field(default_factory=WhiteBalanceParams)
    tone: ToneParams = Field(default_factory=ToneParams)
    curves: CurveParams = Field(default_factory=CurveParams)
    hsl: HSLParams = Field(default_factory=HSLParams)
    color_wheels: ColorWheelParams = Field(default_factory=ColorWheelParams)


class ImageColorStats(BaseModel):
    """图像客观色彩统计摘要（辅助 VLM 精确感知曝光缺陷、色偏与肤色占比）"""

    width: int
    height: int
    mean_luminance: float = Field(description="平均明度 (0~1)")
    p5_luminance: float = Field(description="暗部 5% 分位明度 (0~1)")
    p95_luminance: float = Field(description="亮部 95% 分位明度 (0~1)")
    dynamic_range: float = Field(description="动态范围 P95 - P5")
    shadow_clip_ratio: float = Field(description="死黑欠曝像素占比 (L < 0.03)")
    highlight_clip_ratio: float = Field(description="过曝溢出像素占比 (L > 0.97)")
    mean_saturation: float = Field(description="平均饱和度 (0~1)")
    warm_cool_index: float = Field(description="冷暖平衡指数 R-B (-1~+1，正为偏暖，负为偏冷)")
    green_magenta_index: float = Field(description="绿洋红指数 (R+B)/2 - G (-1~+1)")
    skin_pixel_ratio: float = Field(description="疑似人像肤色区域像素占比 (0~1)")


def _deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        elif v is not None:
            merged[k] = v
    return merged


def merge_grading_params(base: ColorGradingParams, patch: dict[str, Any]) -> ColorGradingParams:
    """支持 Agent 传入局部参数补丁（Partial Patch），叠加到基准模板或上一轮参数之上。"""
    merged_raw = _deep_merge_dict(base.model_dump(), patch)
    return ColorGradingParams.model_validate(merged_raw)


def diff_grading_params(prev: ColorGradingParams, curr: ColorGradingParams) -> dict[str, Any]:
    """计算两版调色参数的结构化 Diff，用于多模态上下文裁剪后保留轻量文本轨迹及客户端展示。"""
    d1 = prev.model_dump()
    d2 = curr.model_dump()

    def _diff(a: Any, b: Any) -> Any:
        if isinstance(a, dict) and isinstance(b, dict):
            sub = {}
            for key in b:
                res = _diff(a.get(key), b[key])
                if res is not None:
                    sub[key] = res
            return sub if sub else None
        if isinstance(a, float) and isinstance(b, float):
            if abs(a - b) > 1e-3:
                return {"from": round(a, 3), "to": round(b, 3)}
            return None
        if a != b:
            return {"from": a, "to": b}
        return None

    return _diff(d1, d2) or {}
