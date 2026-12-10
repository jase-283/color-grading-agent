from __future__ import annotations

from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent

PLACEHOLDER_KEYS = {"", "YOUR_API_KEY_HERE", "sk-YOUR_API_KEY_HERE"}


class Settings(BaseSettings):
    """全局配置中心：支持环境变量与 backend/.env 文件加载。"""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Color Agent API"
    debug: bool = True

    # 数据库与本地存储
    database_url: str = f"sqlite+aiosqlite:///{BACKEND_ROOT / 'data' / 'color_agent.db'}"
    storage_dir: Path = BACKEND_ROOT / "data" / "storage"

    # 多进程渲染池与代理分辨率
    render_workers: int = 2
    proxy_max_edge: int = 1024
    lut_size: int = 33

    # 真实云端多模态大模型 API（兼容 OpenAI 协议：通义千问 VL / Gemini / 火山豆包 / GPT-4o）
    llm_api_key: str = "YOUR_API_KEY_HERE"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vlm_model: str = "qwen-vl-max-latest"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 256

    # 自研 Agent Harness 策略参数
    agent_max_grading_rounds: int = 2
    agent_max_tool_steps: int = 8
    context_keep_latest_render_images: int = 1

    @model_validator(mode="after")
    def _anchor_relative_paths(self) -> "Settings":
        if not self.storage_dir.is_absolute():
            self.storage_dir = (BACKEND_ROOT / self.storage_dir).resolve()
        if self.database_url.startswith("sqlite+aiosqlite:///./"):
            rel = self.database_url.split("sqlite+aiosqlite:///./", 1)[1]
            abs_db = (BACKEND_ROOT / rel).resolve()
            self.database_url = f"sqlite+aiosqlite:///{abs_db}"
        return self

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def is_llm_configured(self) -> bool:
        key = self.llm_api_key.strip()
        return bool(key) and key not in PLACEHOLDER_KEYS and not key.startswith("YOUR_")


settings = Settings()
