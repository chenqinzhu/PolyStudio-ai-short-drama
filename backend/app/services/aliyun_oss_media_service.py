"""
阿里云 OSS 媒体上传服务。

TokenHub Seedance 需要公网可访问的媒体 URL。本服务负责把本地 /storage
文件上传到 OSS，并返回公网 URL，避免把 localhost、/storage 或 base64 传给远端。
"""
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
STORAGE_DIR = BASE_DIR / "storage"
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
OSS_CONFIG_MISSING_MESSAGE = (
    "Aliyun OSS config missing: ALIYUN_OSS_ACCESS_KEY_ID / "
    "ALIYUN_OSS_ACCESS_KEY_SECRET / ALIYUN_OSS_ENDPOINT / "
    "ALIYUN_OSS_BUCKET / ALIYUN_OSS_PUBLIC_BASE_URL"
)


class AliyunOssMediaConfig(BaseModel):
    access_key_id: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_ACCESS_KEY_ID", "").strip())
    access_key_secret: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_ACCESS_KEY_SECRET", "").strip())
    endpoint: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com").strip())
    bucket: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_BUCKET", "").strip())
    public_base_url: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_PUBLIC_BASE_URL", "").strip())
    prefix: str = Field(default_factory=lambda: os.getenv("ALIYUN_OSS_PREFIX", "polystudio/long-video").strip().strip("/"))
    timeout_sec: int = Field(default_factory=lambda: _parse_int(os.getenv("ALIYUN_OSS_UPLOAD_TIMEOUT_SEC"), 120))


def _parse_int(value: Optional[str], default: int) -> int:
    try:
        return int(value) if value is not None and str(value).strip() else default
    except (TypeError, ValueError):
        return default


def mask_secret(value: Optional[str]) -> str:
    if not value:
        return "<EMPTY>"
    value = str(value)
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}(len={len(value)})"


def _get_config() -> AliyunOssMediaConfig:
    config = AliyunOssMediaConfig()
    missing = [
        name
        for name, value in [
            ("ALIYUN_OSS_ACCESS_KEY_ID", config.access_key_id),
            ("ALIYUN_OSS_ACCESS_KEY_SECRET", config.access_key_secret),
            ("ALIYUN_OSS_ENDPOINT", config.endpoint),
            ("ALIYUN_OSS_BUCKET", config.bucket),
            ("ALIYUN_OSS_PUBLIC_BASE_URL", config.public_base_url),
        ]
        if not value
    ]
    if missing:
        raise ValueError(OSS_CONFIG_MISSING_MESSAGE)

    public_host = urlparse(config.public_base_url).hostname
    if public_host in LOCAL_HOSTNAMES:
        raise ValueError(f"ALIYUN_OSS_PUBLIC_BASE_URL must be publicly accessible, got localhost: {config.public_base_url}")
    return config


def is_public_http_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(str(url).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.hostname in LOCAL_HOSTNAMES:
        return False
    if parsed.scheme == "http":
        logger.warning("Public media URL uses http; https is recommended for production: %s", url)
    return True


def is_local_storage_url(url: str) -> bool:
    if not url:
        return False
    raw = str(url).strip()
    if raw.startswith("/storage/"):
        return True
    parsed = urlparse(raw)
    return (
        parsed.scheme in {"http", "https"}
        and parsed.hostname in LOCAL_HOSTNAMES
        and parsed.path.startswith("/storage/")
    )


def resolve_local_storage_path(url: str) -> Path:
    if not is_local_storage_url(url):
        raise ValueError("TokenHub Seedance requires publicly accessible media URL or local /storage path")

    raw = str(url).strip()
    path = raw if raw.startswith("/storage/") else urlparse(raw).path
    path = unquote(path)
    relative_path = path.lstrip("/")
    candidate = (BASE_DIR / relative_path).resolve()
    storage_root = STORAGE_DIR.resolve()

    try:
        candidate.relative_to(storage_root)
    except ValueError as exc:
        raise ValueError(f"Invalid local media path outside storage: {url}") from exc

    if not candidate.exists() or not candidate.is_file():
        raise ValueError(f"Local media file not found for TokenHub Seedance: {candidate}")
    return candidate


def guess_content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".mp4":
        return "video/mp4"
    if suffix == ".mp3":
        return "audio/mpeg"
    return "application/octet-stream"


def build_oss_object_key(project_id: Optional[str], local_path: Path) -> str:
    config = AliyunOssMediaConfig()
    date_part = datetime.now().strftime("%Y%m%d")
    project_part = (project_id or "common").strip().strip("/") or "common"
    filename = local_path.name.replace("/", "_")
    unique_id = uuid.uuid4().hex[:12]
    parts = [part for part in [config.prefix, project_part, date_part, f"{unique_id}_{filename}"] if part]
    return "/".join(parts)


def upload_local_file_to_oss(
    local_path: Path,
    project_id: Optional[str] = None,
    object_key: Optional[str] = None,
    content_type: Optional[str] = None,
) -> str:
    config = _get_config()
    resolved_path = Path(local_path).resolve()
    if not resolved_path.exists() or not resolved_path.is_file():
        raise ValueError(f"Local media file not found for TokenHub Seedance: {resolved_path}")

    try:
        import oss2
    except ImportError as exc:
        raise ImportError("Missing dependency oss2. Please install backend requirements.") from exc

    resolved_content_type = content_type or guess_content_type(resolved_path)
    resolved_object_key = (object_key or build_oss_object_key(project_id, resolved_path)).strip().lstrip("/")
    headers = {"Content-Type": resolved_content_type}
    auth = oss2.Auth(config.access_key_id, config.access_key_secret)
    bucket = oss2.Bucket(auth, config.endpoint, config.bucket)
    bucket.put_object_from_file(resolved_object_key, str(resolved_path), headers=headers)

    public_url = f"{config.public_base_url.rstrip('/')}/{resolved_object_key}"
    file_size = resolved_path.stat().st_size
    logger.info(
        "Aliyun OSS media uploaded: bucket=%s endpoint=%s object_key=%s content_type=%s public_url=%s file_size=%s access_key=%s timeout_sec=%s",
        config.bucket,
        config.endpoint,
        resolved_object_key,
        resolved_content_type,
        public_url,
        file_size,
        mask_secret(config.access_key_id),
        config.timeout_sec,
    )
    return public_url


def ensure_public_media_url(
    url: str,
    project_id: Optional[str] = None,
) -> str:
    if not url:
        raise ValueError("TokenHub Seedance requires publicly accessible media URL or local /storage path")

    raw = str(url).strip()
    if raw.startswith("data:image/") and ";base64," in raw:
        raise ValueError("TokenHub Seedance does not support base64 media input; use OSS/public URL")

    if is_public_http_url(raw):
        return raw

    if is_local_storage_url(raw):
        local_path = resolve_local_storage_path(raw)
        return upload_local_file_to_oss(local_path, project_id=project_id)

    raise ValueError("TokenHub Seedance requires publicly accessible media URL or local /storage path")
