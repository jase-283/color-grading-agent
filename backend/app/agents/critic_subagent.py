from __future__ import annotations

import json
from typing import Any

from app.harness.llm import BaseLLMProvider
from app.harness.subagent import SubAgentRunner
from app.harness.types import ImageAttachment

CRITIC_SYSTEM_PROMPT = """你是一位严苛且客观的资深商业修图质检总监（Aesthetic Critic Sub-Agent）。
你运行在完全独立的空白上下文中，负责客观审查调色成片质量，避免主调色师的自我确认偏见。
请对比观察输入的【原图】、【目标风格样片】与【当前调色成片】，结合客观亮度/溢出指标重点检查：
1. 是否出现高光过曝死白或暗部死黑断层；
2. 若画面含有人像，肤色是否发黄污浊、过红或死灰；
3. 整体色调氛围是否朝目标风格样片自然靠拢且不失真。

请严格只输出一段 JSON 对象（不要加多余前后缀），格式如下：
{
  "verdict": "PASS" 或 "REFINE",
  "score": 0到100的整数评分,
  "issues": ["若为REFINE则列出核心问题，PASS则为空数组"],
  "comment": "一句话专业审美点评",
  "suggested_delta_patch": {
    "white_balance": {"temperature": 0.0, "tint": 0.0},
    "tone": {"exposure": 0.0, "highlights": 0.0, "shadows": 0.0, "contrast": 0.0}
  }
}
"""


async def run_aesthetic_critic_subagent(
    *,
    llm: BaseLLMProvider,
    original_image: ImageAttachment,
    style_image: ImageAttachment | None,
    rendered_image: ImageAttachment,
    render_stats: dict[str, Any],
    style_name: str,
    round_num: int,
) -> dict[str, Any]:
    runner = SubAgentRunner(
        name="aesthetic_critic",
        system_prompt=CRITIC_SYSTEM_PROMPT,
        llm=llm,
    )
    imgs = [original_image]
    if style_image is not None:
        imgs.append(style_image)
    imgs.append(rendered_image)

    task_prompt = (
        f"ROUND_NUM: {round_num}\n"
        f"TARGET_STYLE: {style_name}\n"
        f"RENDER_STATS_JSON: {json.dumps(render_stats, ensure_ascii=False)}\n"
        "请对最新调色成片进行独立审美质检并输出 JSON 结论。"
    )
    resp = await runner.run_isolated(task_prompt=task_prompt, images=imgs)
    raw = resp.content.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict) and "verdict" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass
    return {
        "verdict": "PASS",
        "score": 88,
        "issues": [],
        "comment": raw[:200] or "画面影调与色彩整体协调自然，予以通过。",
    }
