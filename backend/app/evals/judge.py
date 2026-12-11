from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel

from app.harness.llm import BaseLLMProvider
from app.harness.subagent import SubAgentRunner
from app.harness.types import ImageAttachment

JUDGE_SYSTEM_PROMPT = """你是一位盲测评审席上的资深影像色彩科学裁判（Blind Pairwise Photography Judge）。
你将看到【原图】以及两张匿名调色方案【方案 Left】与【方案 Right】（可选附带【参考风格样片】）。
请抛开任何先入为主的偏好，从以下 4 个专业维度独立打分（1~10 分）并选出胜者：
1. exposure_clarity : 影调通透度与高光/暗部细节保留（有无过曝死白或死黑压抑）
2. color_harmony    : 整体冷暖平衡与色彩分离协调度（有无脏色偏色）
3. skin_and_detail  : 肤色健康自然度与渐变平滑度（若无人像则看主体色彩还原）
4. style_fit        : 与画面场景情绪（或参考风格样片）的契合度

请严格只输出 JSON 对象：
{
  "left_scores": {"exposure_clarity": 8, "color_harmony": 8, "skin_and_detail": 8, "style_fit": 8},
  "right_scores": {"exposure_clarity": 7, "color_harmony": 7, "skin_and_detail": 7, "style_fit": 7},
  "winner": "LEFT" 或 "RIGHT" 或 "TIE",
  "reason": "一句话说明胜出核心原因"
}
"""


class PairwiseJudgeVerdict(BaseModel):
    winner: Literal["A", "B", "TIE"]
    position_consistent: bool
    a_avg_score: float
    b_avg_score: float
    rationale: str


def _parse_judge_json(raw: str) -> dict[str, Any]:
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(raw[s : e + 1])
        except json.JSONDecodeError:
            pass
    return {"winner": "TIE", "left_scores": {}, "right_scores": {}, "reason": raw[:160]}


def _mean_rubric(scores: dict[str, Any]) -> float:
    vals = [float(v) for v in scores.values() if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 2) if vals else 5.0


async def run_debiased_pairwise_judge(
    *,
    llm: BaseLLMProvider,
    original_path: str,
    candidate_a_path: str,
    candidate_b_path: str,
    style_ref_path: str | None = None,
    bidirectional_swap: bool = True,
) -> PairwiseJudgeVerdict:
    """
    双向位置交换消偏双盲评测（Bidirectional Swap Pairwise Arena）：
    大模型在多图对比时普遍存在位置偏见（Position Bias，例如倾向选第一张或最后一张）。
    本评测器默认执行两次独立空白上下文盲评：
      - Pass 1: Left = A, Right = B
      - Pass 2: Left = B, Right = A
    仅当两次交换位置后均指向同一方案胜出时才判定为 WIN，若两次因位置翻转而自相矛盾则严格判为 TIE！
    """
    judge = SubAgentRunner(name="blind_pairwise_judge", system_prompt=JUDGE_SYSTEM_PROMPT, llm=llm)
    orig_att = ImageAttachment(image_role="original", local_path=original_path, label="原图")
    style_att = (
        ImageAttachment(image_role="style_reference", local_path=style_ref_path, label="参考风格样片")
        if style_ref_path
        else None
    )

    async def _single_pass(left_path: str, right_path: str) -> dict[str, Any]:
        imgs = [orig_att]
        if style_att:
            imgs.append(style_att)
        imgs.append(ImageAttachment(image_role="render_attempt", local_path=left_path, label="方案 Left"))
        imgs.append(ImageAttachment(image_role="render_attempt", local_path=right_path, label="方案 Right"))
        resp = await judge.run_isolated(
            task_prompt="请对【方案 Left】与【方案 Right】进行盲测打分并输出 JSON。",
            images=imgs,
        )
        return _parse_judge_json(resp.content)

    # Pass 1: Left=A, Right=B
    p1 = await _single_pass(candidate_a_path, candidate_b_path)
    w1_raw = str(p1.get("winner", "TIE")).upper()
    w1 = "A" if w1_raw == "LEFT" else ("B" if w1_raw == "RIGHT" else "TIE")
    a_score_1 = _mean_rubric(p1.get("left_scores") or {})
    b_score_1 = _mean_rubric(p1.get("right_scores") or {})

    if not bidirectional_swap:
        return PairwiseJudgeVerdict(
            winner=w1,  # type: ignore[arg-type]
            position_consistent=True,
            a_avg_score=a_score_1,
            b_avg_score=b_score_1,
            rationale=str(p1.get("reason", "")),
        )

    # Pass 2: Left=B, Right=A (交换左右顺序检验一致性)
    p2 = await _single_pass(candidate_b_path, candidate_a_path)
    w2_raw = str(p2.get("winner", "TIE")).upper()
    w2 = "B" if w2_raw == "LEFT" else ("A" if w2_raw == "RIGHT" else "TIE")
    b_score_2 = _mean_rubric(p2.get("left_scores") or {})
    a_score_2 = _mean_rubric(p2.get("right_scores") or {})

    a_final = round(0.5 * (a_score_1 + a_score_2), 2)
    b_final = round(0.5 * (b_score_1 + b_score_2), 2)

    if w1 == w2:
        final_winner = w1
        consistent = True
    elif w1 == "TIE" and w2 in ("A", "B"):
        final_winner = w2
        consistent = True
    elif w2 == "TIE" and w1 in ("A", "B"):
        final_winner = w1
        consistent = True
    else:
        # Pass 1 与 Pass 2 结论完全相反 -> 典型位置偏见，消偏归零为 TIE
        final_winner = "TIE"
        consistent = False

    return PairwiseJudgeVerdict(
        winner=final_winner,  # type: ignore[arg-type]
        position_consistent=consistent,
        a_avg_score=a_final,
        b_avg_score=b_final,
        rationale=f"Pass1({w1}): {p1.get('reason', '')} | Pass2({w2}): {p2.get('reason', '')}",
    )
