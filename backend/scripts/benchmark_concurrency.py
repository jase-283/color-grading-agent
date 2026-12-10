from __future__ import annotations

import asyncio
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.engine.schema import ColorGradingParams, merge_grading_params
from app.engine.worker_pool import RenderWorkerPool


def _create_high_res_test_image(path: Path, width: int = 3200, height: int = 2400) -> None:
    """生成一张约 770 万像素的高分辨率测试原图，模拟真实手机相册大图计算负载。"""
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


async def _measure_event_loop_heartbeat(stop_event: asyncio.Event, interval_sec: float = 0.015) -> list[float]:
    """
    模拟并发 SSE 推送心跳 / 轻量 API 请求协程：
    每隔 15ms 唤醒一次，记录实际被事件循环延迟了多少毫秒（Jitter / Stall Latency）。
    若主线程被同步大图 NumPy 计算卡死，此处延迟会飙升至数百毫秒；进程池隔离后应稳定在 ~1ms 内。
    """
    stalls_ms: list[float] = []
    while not stop_event.is_set():
        t0 = time.perf_counter()
        await asyncio.sleep(interval_sec)
        elapsed = time.perf_counter() - t0
        stall = max(0.0, (elapsed - interval_sec) * 1000.0)
        stalls_ms.append(stall)
    return stalls_ms


async def _run_benchmark_case(
    pool: RenderWorkerPool,
    src_img: Path,
    out_dir: Path,
    params: ColorGradingParams,
    concurrency: int,
    run_inline: bool,
) -> dict[str, float]:
    stop_event = asyncio.Event()
    heartbeat_task = asyncio.create_task(_measure_event_loop_heartbeat(stop_event))

    t_start = time.perf_counter()
    tasks = [
        pool.render_image(
            input_path=str(src_img),
            output_path=str(out_dir / f"out_{'inline' if run_inline else 'pool'}_{i}.jpg"),
            params=params,
            max_edge=None,  # 原尺寸全像素高负载渲染
            run_inline=run_inline,
        )
        for i in range(concurrency)
    ]
    await asyncio.gather(*tasks)
    wall_sec = time.perf_counter() - t_start

    stop_event.set()
    stalls = await heartbeat_task
    stalls_sorted = sorted(stalls) if stalls else [0.0]

    def _pct(p: float) -> float:
        idx = min(len(stalls_sorted) - 1, int(round(p * (len(stalls_sorted) - 1))))
        return stalls_sorted[idx]

    return {
        "total_sec": wall_sec,
        "qps": concurrency / max(wall_sec, 1e-6),
        "stall_avg_ms": statistics.mean(stalls_sorted),
        "stall_p95_ms": _pct(0.95),
        "stall_p99_ms": _pct(0.99),
        "stall_max_ms": max(stalls_sorted),
    }


async def main() -> None:
    concurrency = 6
    workers = 3
    params = merge_grading_params(
        ColorGradingParams(),
        {
            "white_balance": {"temperature": 14.0, "tint": -4.0},
            "tone": {"exposure": 0.3, "contrast": 18.0, "highlights": -25.0, "shadows": 20.0, "vibrance": 16.0},
            "hsl": {"orange": {"hue": -4.0, "saturation": 10.0, "luminance": 12.0}},
            "color_wheels": {"shadows": {"r": -0.06, "g": 0.03, "b": 0.06}},
        },
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_img = tmp_path / "source_8mp.jpg"
        _create_high_res_test_image(src_img)

        pool = RenderWorkerPool(max_workers=workers)
        pool.start()
        # 预热子进程消除首次 import 抖动
        await pool.analyze_image(str(src_img))

        try:
            inline_metrics = await _run_benchmark_case(
                pool, src_img, tmp_path, params, concurrency=concurrency, run_inline=True
            )
            pool_metrics = await _run_benchmark_case(
                pool, src_img, tmp_path, params, concurrency=concurrency, run_inline=False
            )
        finally:
            pool.shutdown()

    print("\n" + "=" * 76)
    print(" AI Color Agent 后端高并发渲染压测报告 (3200x2400 大图 x 6 并发 + 15ms SSE 心跳探测)")
    print("=" * 76)
    print(f"{'指标':<28} | {'未隔离 (主线程直接渲染)':<20} | {'ProcessPool 多进程隔离 (3 Workers)':<22}")
    print("-" * 76)
    print(
        f"{'总耗时 (Wall Time)':<30} | {inline_metrics['total_sec']:>17.3f} s | {pool_metrics['total_sec']:>21.3f} s"
    )
    print(
        f"{'大图吞吐量 (Images/sec)':<29} | {inline_metrics['qps']:>15.2f} /s | {pool_metrics['qps']:>19.2f} /s"
    )
    print(
        f"{'SSE/API 事件循环阻塞 P95':<28} | {inline_metrics['stall_p95_ms']:>16.2f} ms | {pool_metrics['stall_p95_ms']:>20.2f} ms"
    )
    print(
        f"{'SSE/API 事件循环阻塞 P99':<28} | {inline_metrics['stall_p99_ms']:>16.2f} ms | {pool_metrics['stall_p99_ms']:>20.2f} ms"
    )
    print(
        f"{'最大单次主线程卡顿峰值':<27} | {inline_metrics['stall_max_ms']:>16.2f} ms | {pool_metrics['stall_max_ms']:>20.2f} ms"
    )
    print("=" * 76)


if __name__ == "__main__":
    asyncio.run(main())
