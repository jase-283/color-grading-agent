from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes_grading import router as grading_router
from app.api.routes_memory import router as memory_router
from app.api.routes_styles import router as styles_router
from app.config import Settings, settings
from app.engine.worker_pool import render_pool
from app.harness.llm import get_llm_provider
from app.infra.database import AsyncSessionLocal, init_db
from app.infra.storage import storage
from app.infra.style_rag import seed_builtin_styles


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    render_pool.start()

    live_cfg = Settings()
    llm = get_llm_provider()
    embed_fn = llm.embed if live_cfg.is_llm_configured else None
    async with AsyncSessionLocal() as db:
        await seed_builtin_styles(db, embed_fn=embed_fn)
    try:
        yield
    finally:
        render_pool.shutdown()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="AI 调色 Agent 后端服务：5 类参数化 3D LUT 引擎 + 从零自研多模态 Agent Harness + Style RAG",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings.storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(storage.resolve_path(""))), name="files")

app.include_router(grading_router)
app.include_router(styles_router)
app.include_router(memory_router)


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, object]:
    live_cfg = Settings()
    return {
        "status": "ok",
        "llm_configured": live_cfg.is_llm_configured,
        "vlm_model": live_cfg.vlm_model,
        "llm_base_url": live_cfg.llm_base_url,
        "database_mode": "postgresql_pgvector" if live_cfg.is_postgres else "sqlite_local",
        "render_workers": live_cfg.render_workers,
    }
