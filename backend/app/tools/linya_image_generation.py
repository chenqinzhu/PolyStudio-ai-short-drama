"""
Linya (Lingya AI) 图片生成工具 - GPT-Image-2 API
"""
import base64
import json
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.tools.volcano_image_generation import IMAGES_DIR, download_and_save_image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

LINYA_API_KEY_ENV_NAMES = [
    "LINYA_IMAGE_API_KEY",
    "LINGYA_IMAGE_API_KEY",
    "LINYA_API_KEY",
    "LINGYA_API_KEY",
]
LINYA_IMAGE_BASE_URL = os.getenv("LINYA_IMAGE_BASE_URL", "https://api.lingyaai.cn").strip().rstrip("/")
LINYA_IMAGE_MODEL = os.getenv("LINYA_IMAGE_MODEL", "gpt-image-2").strip()
LINYA_IMAGE_DEFAULT_RESOLUTION = os.getenv("LINYA_IMAGE_DEFAULT_RESOLUTION", "2K").strip().upper()
LINYA_IMAGE_DEFAULT_ASPECT_RATIO = os.getenv("LINYA_IMAGE_DEFAULT_ASPECT_RATIO", "16:9").strip()
LINYA_IMAGE_RESPONSE_FORMAT = os.getenv("LINYA_IMAGE_RESPONSE_FORMAT", "url").strip()
LINYA_IMAGE_TIMEOUT_SEC = int(os.getenv("LINYA_IMAGE_TIMEOUT_SEC", "180"))

RESOLUTION_4K_ASPECT_RATIOS = {"16:9", "9:16", "4:3", "3:4"}
RESOLUTION_1K_ASPECT_RATIOS = {"1:1", "auto", ""}
SUPPORTED_REFERENCE_IMAGE_SUFFIXES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
MAX_REFERENCE_IMAGE_BYTES = 10 * 1024 * 1024
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def mask_secret(value: Optional[str]) -> str:
    if not value:
        return "<EMPTY>"
    value = str(value)
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}(len={len(value)})"


def _resolve_linya_api_key() -> tuple[str, str]:
    for env_name in LINYA_API_KEY_ENV_NAMES:
        value = os.getenv(env_name, "").strip()
        if value:
            return value, env_name
    return "", LINYA_API_KEY_ENV_NAMES[0]


def _sanitize_linya_body(body: str, api_key: str) -> str:
    sanitized = body or ""
    if api_key:
        sanitized = sanitized.replace(api_key, mask_secret(api_key))
    sanitized = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "***", sanitized)
    return sanitized[:2000]


def get_linya_config_summary(
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
) -> Dict[str, Any]:
    api_key, api_key_env_name = _resolve_linya_api_key()
    resolved_resolution, _ = resolve_linya_resolution(
        aspect_ratio or LINYA_IMAGE_DEFAULT_ASPECT_RATIO,
        resolution,
    )
    return {
        "base_url": LINYA_IMAGE_BASE_URL,
        "model": LINYA_IMAGE_MODEL or "gpt-image-2",
        "resolution": resolved_resolution,
        "api_key_env_name": api_key_env_name,
        "api_key_mask": mask_secret(api_key),
        "env_path": str(ENV_PATH),
        "env_file_exists": ENV_PATH.exists(),
        "cwd": os.getcwd(),
        "accepted_env_names": LINYA_API_KEY_ENV_NAMES,
    }


def log_linya_config_summary(
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
) -> None:
    summary = get_linya_config_summary(resolution=resolution, aspect_ratio=aspect_ratio)
    logger.info(
        "Linya image config: base_url=%s model=%s resolution=%s api_key_env=%s api_key_mask=%s cwd=%s env_path=%s env_file_exists=%s",
        summary["base_url"],
        summary["model"],
        summary["resolution"],
        summary["api_key_env_name"],
        summary["api_key_mask"],
        summary["cwd"],
        summary["env_path"],
        summary["env_file_exists"],
    )


def _is_linya_invalid_key_response(status_code: int, body: str) -> bool:
    body_lower = (body or "").lower()
    return (
        status_code == 401
        or "invalid_api_key" in body_lower
        or "upstream status 401" in body_lower
        or "incorrect api key" in body_lower
        or "accesskey" in body_lower
        or "签字校验失败" in body_lower
    )


def resolve_linya_resolution(
    aspect_ratio: str,
    resolution: Optional[str],
) -> tuple[str, Optional[str]]:
    """Return (resolution, warning)."""
    aspect_ratio = (aspect_ratio or LINYA_IMAGE_DEFAULT_ASPECT_RATIO).strip()
    warning: Optional[str] = None

    if resolution:
        resolved = resolution.strip().upper()
        if resolved == "4K" and aspect_ratio in RESOLUTION_1K_ASPECT_RATIOS:
            warning = (
                "resolution downgraded from 4K to 1K because aspect_ratio "
                f"'{aspect_ratio}' only supports 1K on Linya API"
            )
            return "1K", warning
        if resolved not in {"1K", "2K", "4K"}:
            raise ValueError(f"Unsupported resolution: {resolution}. Use 1K, 2K, or 4K.")
        return resolved, warning

    if aspect_ratio in RESOLUTION_1K_ASPECT_RATIOS:
        return "1K", None
    if aspect_ratio in RESOLUTION_4K_ASPECT_RATIOS:
        default = LINYA_IMAGE_DEFAULT_RESOLUTION or "4K"
        return default if default in {"1K", "2K", "4K"} else "4K", None
    return "1K", None


def _save_b64_image(b64_data: str, prompt: str) -> str:
    raw = b64_data.strip()
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    image_bytes = base64.b64decode(raw)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    safe_prompt = "".join(c if c.isalnum() or c in (" ", "-", "_") else "" for c in prompt[:30])
    safe_prompt = safe_prompt.replace(" ", "_")
    filename = (
        f"linya_{timestamp}_{unique_id}_{safe_prompt}.png"
        if safe_prompt
        else f"linya_{timestamp}_{unique_id}.png"
    )
    file_path = IMAGES_DIR / filename
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(image_bytes)

    http_path = f"/storage/images/{filename}"
    logger.info("Linya b64 image saved: %s", http_path)
    return http_path


def local_image_to_data_uri(path: Path) -> str:
    resolved_path = path.expanduser()
    if not resolved_path.exists() or not resolved_path.is_file():
        raise ValueError(f"Cannot resolve reference image path: {path}")

    suffix = resolved_path.suffix.lower()
    mime_type = SUPPORTED_REFERENCE_IMAGE_SUFFIXES.get(suffix)
    if not mime_type:
        supported = ", ".join(sorted(SUPPORTED_REFERENCE_IMAGE_SUFFIXES))
        raise ValueError(f"Unsupported reference image format: {suffix}. Supported: {supported}")

    file_size = resolved_path.stat().st_size
    if file_size > MAX_REFERENCE_IMAGE_BYTES:
        raise ValueError("Reference image exceeds 10MB limit")

    encoded = base64.b64encode(resolved_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _storage_url_to_path(path: str) -> Optional[Path]:
    normalized = path.split("?", 1)[0].split("#", 1)[0]
    prefix = "/storage/images/"
    if not normalized.startswith(prefix):
        return None
    filename = normalized[len(prefix):]
    if not filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid storage reference image path: {path}")
    return BASE_DIR / "storage" / "images" / filename


def _local_reference_to_path(image: str) -> Optional[Path]:
    parsed = urlparse(image)
    if parsed.scheme in {"http", "https"}:
        hostname = (parsed.hostname or "").lower()
        if hostname in LOCAL_HOSTNAMES:
            return _storage_url_to_path(parsed.path)
        return None

    if image.startswith("/storage/images/"):
        return _storage_url_to_path(image)

    candidate = Path(image).expanduser()
    candidates: List[Path] = []
    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.extend([
            Path.cwd() / candidate,
            BASE_DIR / candidate,
            BASE_DIR.parent / candidate,
        ])

    for path in candidates:
        if path.exists():
            return path

    if candidate.suffix.lower() in SUPPORTED_REFERENCE_IMAGE_SUFFIXES:
        return candidates[0] if candidates else candidate
    return None


def normalize_linya_reference_images(images: Optional[List[str]]) -> Optional[List[str]]:
    if images is None:
        return None
    if not isinstance(images, list) or len(images) < 1 or len(images) > 16:
        raise ValueError("image must be a list of 1 to 16 reference images")

    normalized_images: List[str] = []
    for original in images:
        if not isinstance(original, str) or not original.strip():
            raise ValueError("reference image must be a non-empty string")

        value = original.strip()
        if value.startswith("data:image/") and ";base64," in value:
            normalized_images.append(value)
            continue

        parsed = urlparse(value)
        if parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() not in LOCAL_HOSTNAMES:
            normalized_images.append(value)
            continue

        local_path = _local_reference_to_path(value)
        if local_path is None:
            raise ValueError(f"Cannot resolve reference image path: {original}")

        normalized_images.append(local_image_to_data_uri(local_path))
        logger.info("Converted local reference image to base64 for Linya: %s", original)

    return normalized_images


def generate_linya_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    response_format: str = "url",
    image: Optional[List[str]] = None,
) -> Dict[str, Any]:
    api_key, api_key_env_name = _resolve_linya_api_key()
    if not api_key:
        raise ValueError(
            "Linya image API key is not configured. "
            f"Accepted env names: {', '.join(LINYA_API_KEY_ENV_NAMES)}. "
            f"base_url={LINYA_IMAGE_BASE_URL} model={LINYA_IMAGE_MODEL or 'gpt-image-2'} "
            f"api_key_env={api_key_env_name} api_key={mask_secret(api_key)} "
            f"env_path={ENV_PATH} env_file_exists={ENV_PATH.exists()} cwd={os.getcwd()}"
        )

    aspect_ratio = (aspect_ratio or LINYA_IMAGE_DEFAULT_ASPECT_RATIO).strip()
    response_format = (response_format or LINYA_IMAGE_RESPONSE_FORMAT or "url").strip()
    resolved_resolution, warning = resolve_linya_resolution(aspect_ratio, resolution)

    normalized_images = normalize_linya_reference_images(image)

    payload: Dict[str, Any] = {
        "model": LINYA_IMAGE_MODEL or "gpt-image-2",
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "response_format": response_format,
        "resolution": resolved_resolution,
    }
    if normalized_images:
        payload["image"] = normalized_images

    url = f"{LINYA_IMAGE_BASE_URL}/v1/images/generations"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    logger.info(
        "Linya image generation: aspect_ratio=%s resolution=%s model=%s",
        aspect_ratio,
        resolved_resolution,
        payload["model"],
    )
    log_linya_config_summary(resolution=resolved_resolution, aspect_ratio=aspect_ratio)

    with httpx.Client(timeout=LINYA_IMAGE_TIMEOUT_SEC) as client:
        response = client.post(url, json=payload, headers=headers)

    if response.status_code < 200 or response.status_code >= 300:
        sanitized_body = _sanitize_linya_body(response.text, api_key)
        if _is_linya_invalid_key_response(response.status_code, response.text):
            raise ValueError(
                "Linya image API invalid key: "
                f"status={response.status_code} base_url={LINYA_IMAGE_BASE_URL} "
                f"model={payload['model']} api_key_env={api_key_env_name} "
                f"api_key={mask_secret(api_key)} body={sanitized_body}"
            )
        raise ValueError(
            f"Linya image API failed: status={response.status_code}, "
            f"base_url={LINYA_IMAGE_BASE_URL}, model={payload['model']}, "
            f"api_key_env={api_key_env_name}, api_key={mask_secret(api_key)}, body={sanitized_body}"
        )

    data = response.json()
    items = data.get("data")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Linya image API returned empty data: {data}")

    first = items[0] if isinstance(items[0], dict) else {}
    temporary_url = first.get("url")
    b64_json = first.get("b64_json")

    local_path: Optional[str] = None
    persistent_url: Optional[str] = None

    if temporary_url:
        local_path = download_and_save_image(temporary_url, prompt)
        persistent_url = local_path
    elif b64_json:
        local_path = _save_b64_image(b64_json, prompt)
        persistent_url = local_path
    else:
        raise ValueError(f"Linya image API response missing url and b64_json: {first}")

    result: Dict[str, Any] = {
        "success": True,
        "provider": "linya",
        "model": payload["model"],
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": resolved_resolution,
        "temporary_url": temporary_url,
        "url": persistent_url,
        "local_path": local_path,
        "image_url": persistent_url,
        "message": "图片已生成并保存到本地",
    }
    if warning:
        result["warning"] = warning
    return result


def _tool_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def _value_error(message: str) -> str:
    return json.dumps({"error": message, "type": "value_error"}, ensure_ascii=False)


def _internal_error(message: str) -> str:
    return json.dumps({"error": message, "type": "internal_error"}, ensure_ascii=False)


class GenerateLinyaImageInput(BaseModel):
    prompt: str = Field(description="图像生成提示词")
    aspect_ratio: str = Field(
        default="16:9",
        description="画幅：auto、1:1、9:16、16:9、4:3、3:4；默认 16:9（配合默认 4K）",
    )
    resolution: Optional[str] = Field(
        default=None,
        description="分辨率：1K、2K、4K；未指定时 16:9 等为 4K，1:1/auto 为 1K",
    )
    image: Optional[List[str]] = Field(
        default=None,
        description="可选，图生图参考图 URL 或 Base64，最多 16 张",
    )


@tool("generate_linya_image", args_schema=GenerateLinyaImageInput)
def generate_linya_image_tool(
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    image: Optional[List[str]] = None,
) -> str:
    """
    使用 Linya GPT-Image-2 生成图片。临时 URL 会立即下载保存到 /storage/images/。
    默认 aspect_ratio=16:9、resolution=4K（1:1/auto 仅支持 1K）。
    """
    try:
        result = generate_linya_image(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image=image,
        )
        return _tool_json(result)
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_linya_image failed")
        return _internal_error(str(exc))
