from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import settings


class StorageBackend(ABC):
    """统一对象存储抽象层：本地开发走 LocalFileStorage，生产部署可无缝替换为 AliyunOSS / S3 实现。"""

    @abstractmethod
    def allocate_path(self, category: str, ext: str) -> tuple[str, Path]:
        """分配一个新的存储 key 与本地可写路径。"""

    @abstractmethod
    def save_bytes(self, category: str, data: bytes, ext: str, custom_name: str | None = None) -> str:
        """保存二进制内容并返回相对 storage_key。"""

    @abstractmethod
    def resolve_path(self, storage_key: str) -> Path:
        """将 storage_key 解析为本地文件路径。"""

    @abstractmethod
    def public_url(self, storage_key: str | None) -> str | None:
        """返回客户端可访问的静态资源 URL 路径。"""


class LocalFileStorage(StorageBackend):
    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir or settings.storage_dir).resolve()
        for sub in ("uploads", "renders", "luts", "styles"):
            (self.root_dir / sub).mkdir(parents=True, exist_ok=True)

    def allocate_path(self, category: str, ext: str) -> tuple[str, Path]:
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        filename = f"{uuid.uuid4().hex}{clean_ext}"
        key = f"{category}/{filename}"
        full_path = self.root_dir / key
        full_path.parent.mkdir(parents=True, exist_ok=True)
        return key, full_path

    def save_bytes(self, category: str, data: bytes, ext: str, custom_name: str | None = None) -> str:
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        filename = f"{custom_name}{clean_ext}" if custom_name else f"{uuid.uuid4().hex}{clean_ext}"
        key = f"{category}/{filename}"
        full_path = self.root_dir / key
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)
        return key

    def resolve_path(self, storage_key: str) -> Path:
        target = (self.root_dir / storage_key).resolve()
        if not str(target).startswith(str(self.root_dir)):
            raise ValueError("Invalid storage key outside storage root")
        return target

    def public_url(self, storage_key: str | None) -> str | None:
        if not storage_key:
            return None
        return f"/files/{storage_key}"


storage: StorageBackend = LocalFileStorage()
