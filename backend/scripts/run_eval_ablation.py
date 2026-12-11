from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from app.agents.grading_agent import GradingAgentService
from app.engine.lut import bake_3d_lut, load_image_normalized, render_graded_image_sync
from app.engine.schema import ColorGradingParams
from app.evals.judge import run_debiased_pairwise_judge
from app.evals.metrics import (
    compute_ciede2000,
    compute_psnr,
    compute_style_alignment_emd,
    evaluate_technical_health,
)
from app.harness.context_pruner import MultimodalContextPruner
from app.harness.llm import BaseLLMProvider, get_llm_provider
from app.harness.types import AgentMessage, ImageAttachment
from app.infra.database import AsyncSessionLocal, init_db
from app.infra.models import GradingSessionModel, StyleCardModel
from app.infra.storage import storage
from app.infra.style_rag import seed_builtin_styles

ZERO_SHOT_PROMPT = """你是一位 AI 调色师。请观察输入的待修原图，不借助任何外部风格库，直接输出完整调色参数 JSON（不要多余文字）：
{
  "white_balance": {"temperature": 0.0, "tint": 0.0},
  "tone": {"exposure": 0.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "saturation": 0.0, "vibrance": 0.0}
}
"""


async def _run_zero_shot_baseline(llm: BaseLLMProvider, orig_path: Path, out_path: Path) -> tuple[ColorGradingParams, int, float]:
    t0 = time.perf_counter()
    att = ImageAttachment(image_role="original", local_path=str(orig_path), label="待修原图")
    resp = await llm.chat(
        [
            AgentMessage(role="system", content=ZERO_SHOT_PROMPT),
            AgentMessage(role="user", content="请直接输出这张图的调色参数 JSON。", images=[att]),
        ]
    )
    raw = resp.content
    s, e = raw.find("{"), raw.rfind("}")
    parsed: dict[str, Any] = {}
    if s != -1 and e > s:
        try:
            parsed = json.loads(raw[s : e + 1])
        except json.JSONDecodeError:
            parsed = {}
    try:
        params = ColorGradingParams.model_validate(parsed)
    except Exception:  # noqa: BLE001
        params = ColorGradingParams()

    render_graded_image_sync(str(orig_path), str(out_path), params.model_dump(), max_edge=1024)
    tokens = resp.prompt_tokens + resp.completion_tokens
    return params, tokens, time.perf_counter() - t0


async def _run_agent_variant(
    llm: BaseLLMProvider,
    img_bytes: bytes,
    ext: str,
    max_rounds: int,
    keep_renders: int,
) -> dict[str, Any]:
    """运行指定消融配置的自研 Agent Harness（控制最大闭环轮次与多模态上下文裁剪窗口）。"""
    from app.config import settings

    old_rounds = settings.agent_max_grading_rounds
    old_keep = settings.context_keep_latest_render_images
    settings.agent_max_grading_rounds = max_rounds
    settings.context_keep_latest_render_images = keep_renders

    t0 = time.perf_counter()
    try:
        async with AsyncSessionLocal() as db:
            orig_key = storage.save_bytes("uploads", img_bytes, ext=ext)
            sess = GradingSessionModel(user_id="eval_runner", original_image_key=orig_key, status="created")
            db.add(sess)
            await db.commit()
            await db.refresh(sess)

            svc = GradingAgentService(db, llm=llm)
            cp_data: dict[str, Any] = {}
            rounds_used = 0
            async for ev in svc.auto_grade_stream(sess.id):
                if ev.event == "tool_result" and ev.data.get("tool_name") == "render_with_params":
                    rounds_used += 1
                if ev.event == "checkpoint_saved":
                    cp_data = ev.data

            sess_refreshed = await db.get(GradingSessionModel, sess.id)
            style_card = (
                await db.get(StyleCardModel, sess_refreshed.matched_style_id)
                if sess_refreshed and sess_refreshed.matched_style_id
                else None
            )
            cp_id = cp_data.get("checkpoint_id")
            cp_obj = await svc.checkpoints.get_checkpoint(cp_id) if cp_id else None
            out_key = cp_obj.proxy_image_key if cp_obj else orig_key

            return {
                "output_path": storage.resolve_path(out_key),
                "style_sample_path": storage.resolve_path(style_card.sample_image_key) if style_card else None,
                "params": ColorGradingParams.model_validate(cp_data.get("params") or {}),
                "tokens": int((cp_data.get("token_metrics") or {}).get("prompt_tokens", 0))
                + int((cp_data.get("token_metrics") or {}).get("completion_tokens", 0)),
                "saved_ratio": float((cp_data.get("token_metrics") or {}).get("saved_ratio", 0.0)),
                "rounds": max(1, rounds_used),
                "latency_sec": time.perf_counter() - t0,
            }
    finally:
        settings.agent_max_grading_rounds = old_rounds
        settings.context_keep_latest_render_images = old_keep


async def run_ablation_suite(input_dir: Path, gt_dir: Path | None, output_report: Path, run_judge: bool) -> None:
    await init_db()
    llm = get_llm_provider()
    async with AsyncSessionLocal() as db:
        await seed_builtin_styles(db, embed_fn=llm.embed)

    photos = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not photos:
        raise SystemExit(f"未在 {input_dir} 找到测试图片（支持 .jpg/.png/.webp）")

    variants = ["v1_zero_shot", "v2_rag_1round", "v3_full_no_pruner", "v4_full_pruned"]
    records: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
    failure_counter: dict[str, Counter] = {v: Counter() for v in variants}
    judge_wins = Counter()

    tmp_zero_dir = output_report.parent / "_eval_zero_shot_tmp"
    tmp_zero_dir.mkdir(parents=True, exist_ok=True)

    for idx, photo_path in enumerate(photos, start=1):
        print(f"[{idx}/{len(photos)}] 正在评测: {photo_path.name} ...")
        orig_arr, _, _ = load_image_normalized(photo_path, max_edge=1024)
        gt_arr = None
        if gt_dir and (gt_dir / photo_path.name).exists():
            gt_arr, _, _ = load_image_normalized(gt_dir / photo_path.name, max_edge=1024)

        raw_bytes = photo_path.read_bytes()

        # 1. Zero-shot Baseline
        z_out = tmp_zero_dir / f"zero_{photo_path.stem}.jpg"
        z_params, z_tok, z_lat = await _run_zero_shot_baseline(llm, photo_path, z_out)
        z_arr, _, _ = load_image_normalized(z_out, max_edge=1024)
        z_health = evaluate_technical_health(z_arr, lut=bake_3d_lut(z_params), orig_img=orig_arr)
        for reason in z_health.failure_reasons:
            failure_counter["v1_zero_shot"][reason] += 1

        # 2. + Style RAG (1-round, no Critic refine)
        r_res = await _run_agent_variant(llm, raw_bytes, photo_path.suffix, max_rounds=1, keep_renders=1)
        r_arr, _, _ = load_image_normalized(r_res["output_path"], max_edge=1024)
        r_health = evaluate_technical_health(r_arr, lut=bake_3d_lut(r_res["params"]), orig_img=orig_arr)
        for reason in r_health.failure_reasons:
            failure_counter["v2_rag_1round"][reason] += 1

        # 3. Full Harness (2-round Critic loop, Context Pruner OFF)
        np_res = await _run_agent_variant(llm, raw_bytes, photo_path.suffix, max_rounds=2, keep_renders=99)
        np_arr, _, _ = load_image_normalized(np_res["output_path"], max_edge=1024)
        np_health = evaluate_technical_health(np_arr, lut=bake_3d_lut(np_res["params"]), orig_img=orig_arr)
        for reason in np_health.failure_reasons:
            failure_counter["v3_full_no_pruner"][reason] += 1

        # 4. Full System (+ Multimodal Context Pruner ON)
        f_res = await _run_agent_variant(llm, raw_bytes, photo_path.suffix, max_rounds=2, keep_renders=1)
        f_arr, _, _ = load_image_normalized(f_res["output_path"], max_edge=1024)
        f_health = evaluate_technical_health(f_arr, lut=bake_3d_lut(f_res["params"]), orig_img=orig_arr)
        for reason in f_health.failure_reasons:
            failure_counter["v4_full_pruned"][reason] += 1

        style_ref_arr = None
        if f_res["style_sample_path"] and Path(f_res["style_sample_path"]).exists():
            style_ref_arr, _, _ = load_image_normalized(f_res["style_sample_path"], max_edge=512)

        for v_key, arr, health, tok, lat, rnds in [
            ("v1_zero_shot", z_arr, z_health, z_tok, z_lat, 1),
            ("v2_rag_1round", r_arr, r_health, r_res["tokens"], r_res["latency_sec"], r_res["rounds"]),
            ("v3_full_no_pruner", np_arr, np_health, np_res["tokens"], np_res["latency_sec"], np_res["rounds"]),
            ("v4_full_pruned", f_arr, f_health, f_res["tokens"], f_res["latency_sec"], f_res["rounds"]),
        ]:
            rec: dict[str, Any] = {
                "health_passed": 1.0 if health.passed else 0.0,
                "health_score": health.health_score,
                "style_emd": compute_style_alignment_emd(arr, style_ref_arr) if style_ref_arr is not None else 0.0,
                "delta_e00": compute_ciede2000(arr, gt_arr) if gt_arr is not None else None,
                "psnr": compute_psnr(arr, gt_arr) if gt_arr is not None else None,
                "tokens": tok,
                "latency": lat,
                "rounds": rnds,
            }
            records[v_key].append(rec)

        if run_judge:
            verdict = await run_debiased_pairwise_judge(
                llm=llm,
                original_path=str(photo_path),
                candidate_a_path=str(z_out),
                candidate_b_path=str(f_res["output_path"]),
                style_ref_path=str(f_res["style_sample_path"]) if f_res["style_sample_path"] else None,
            )
            judge_wins[verdict.winner] += 1

    def _avg(items: list[dict[str, Any]], key: str) -> str:
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        return f"{sum(vals) / len(vals):.3f}" if vals else "N/A"

    lines = [
        "# AI 调色 Agent — 三维评测与四档消融实验报告",
        "",
        f"- 测试集样本数：`{len(photos)}` 张",
        f"- 人类专家 Ground Truth 对标：`{'已启用 (' + str(gt_dir) + ')' if gt_dir else '未提供（使用无参考健康度 + OKLab 风格对齐距离）'}`",
        "",
        "## 1. 四档消融实验核心指标对比",
        "",
        "| 方案配置 | ΔE₀₀ (↓) | 风格对齐 EMD (↓) | 技术不翻车率 (↑) | 健康分 (↑) | 平均轮数 | 平均总 Tokens | 单张耗时 (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "v1_zero_shot": "① Zero-Shot 单次直出 (无 RAG/无闭环)",
        "v2_rag_1round": "② + 四路混合 Style RAG (单轮无质检)",
        "v3_full_no_pruner": "③ + Critic 子 Agent 闭环 (未开图片裁剪)",
        "v4_full_pruned": "④ 完整系统 (RAG + 2轮质检 + 多模态裁剪)",
    }
    for vk in variants:
        recs = records[vk]
        pass_rate = sum(x["health_passed"] for x in recs) / len(recs) * 100.0
        lines.append(
            f"| {labels[vk]} | {_avg(recs, 'delta_e00')} | {_avg(recs, 'style_emd')} | "
            f"{pass_rate:.1f}% | {_avg(recs, 'health_score')} | {_avg(recs, 'rounds')} | "
            f"{_avg(recs, 'tokens')} | {_avg(recs, 'latency')} |"
        )

    if run_judge:
        total_j = max(1, sum(judge_wins.values()))
        lines.extend(
            [
                "",
                "## 2. 双向位置交换消偏 VLM 双盲成对胜率 (Full System vs Zero-Shot)",
                "",
                f"- **完整系统胜出 (Win)**：`{judge_wins['B']}/{total_j}` (`{judge_wins['B']/total_j*100:.1f}%`)",
                f"- **持平 (Tie)**：`{judge_wins['TIE']}/{total_j}` (`{judge_wins['TIE']/total_j*100:.1f}%`)",
                f"- **Zero-Shot 胜出 (Loss)**：`{judge_wins['A']}/{total_j}` (`{judge_wins['A']/total_j*100:.1f}%`)",
            ]
        )

    lines.extend(["", "## 3. 技术翻车自动归因分布 (Failure Attribution)", ""])
    for vk in variants:
        lines.append(f"- **{labels[vk]}**: `{dict(failure_counter[vk]) or '零技术翻车'}`")

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n评测完成！完整 Markdown 报告已生成至: {output_report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way ablation benchmark for AI Color Grading Agent")
    parser.add_argument("--input-dir", type=Path, required=True, help="待测原图文件夹路径（如 FiveK input 子集）")
    parser.add_argument("--gt-dir", type=Path, default=None, help="可选：同名专家真值图文件夹（如 FiveK expert_c）")
    parser.add_argument("--output", type=Path, default=Path("./eval_ablation_report.md"), help="输出报告路径")
    parser.add_argument("--pairwise-judge", action="store_true", help="同时运行双向位置消偏 VLM 双盲成对比较")
    args = parser.parse_args()

    asyncio.run(run_ablation_suite(args.input_dir, args.gt_dir, args.output, args.pairwise_judge))


if __name__ == "__main__":
    main()
