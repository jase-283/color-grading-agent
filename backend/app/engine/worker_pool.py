from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from app.config import settings
from app.engine.lut import analyze_image_stats_sync, render_graded_image_sync
from app.engine.schema import ColorGradingParams, ImageColorStats


class RenderWorkerPool:
    """
    多进程图像计算隔离池：
    将高分辨率图像解码、33^3 3D LUT 烘焙与三线性插值渲染投递至独立子进程池执行，
    彻底避免 CPU 密集型 NumPy 运算阻塞 FastAPI 主进程 asyncio 事件循环与 SSE 实时流推送。
    """

    def __init__(self, max_workers: int | None = None) -> None:
        self.max_workers = max_workers or settings.render_workers
        self._executor: ProcessPoolExecutor | None = None

    def start(self) -> None:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self.max_workers)

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

    async def analyze_image_full(self, image_path: str) -> dict[str, Any]:
        self.start()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, analyze_image_stats_sync, image_path, 512)

    async def analyze_image(self, image_path: str, run_inline: bool = False) -> ImageColorStats:
        if run_inline:
            raw = analyze_image_stats_sync(image_path)
            return ImageColorStats.model_validate(raw)

        self.start()
        loop = asyncio.get_running_loop()
        raw = await loop.run_in_executor(self._executor, analyze_image_stats_sync, image_path, 512)
        return ImageColorStats.model_validate(raw)

    async def render_image(
        self,
        input_path: str,
        output_path: str,
        params: ColorGradingParams,
        max_edge: int | None = 1024,
        cube_output_path: str | None = None,
        lut_title: str = "ColorAgent_Look",
        run_inline: bool = False,
    ) -> dict[str, Any]:
        """
        异步提交渲染任务到进程池。
        参数 `run_inline=True` 专供压测对照脚本（benchmark_concurrency.py）演示“不加进程池直接在事件循环同步跑”时的阻塞恶化现象。
        """
        params_dict = params.model_dump()
        if run_inline:
            return render_graded_image_sync(
                input_path,
                output_path,
                params_dict,
                max_edge,
                settings.lut_size,
                cube_output_path,
                lut_title,
            )

        self.start()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            render_graded_image_sync,
            input_path,
            output_path,
            params_dict,
            max_edge,
            settings.lut_size,
            cube_output_path,
            lut_title,
        )


render_pool = RenderWorkerPool()
