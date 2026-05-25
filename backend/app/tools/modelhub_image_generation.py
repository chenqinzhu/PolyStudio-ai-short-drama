"""
ModelHub / EasyArt GPT-Image-2 image generation and editing.
"""
import base64
import json
import logging
import mimetypes
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from app.tools.volcano_image_generation import IMAGES_DIR, download_and_save_image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

MODELHUB_IMAGE_API_KEY = os.getenv("MODELHUB_IMAGE_API_KEY", "").strip()
MODELHUB_IMAGE_BASE_URL = os.getenv("MODELHUB_IMAGE_BASE_URL", "https://api.easyart.cc").strip().rstrip("/")
MODELHUB_IMAGE_MODEL = os.getenv("MODELHUB_IMAGE_MODEL", "gpt-image-2").strip()
MODELHUB_IMAGE_DEFAULT_RESOLUTION = os.getenv("MODELHUB_IMAGE_DEFAULT_RESOLUTION", "4K").strip().upper()
MODELHUB_IMAGE_RESPONSE_FORMAT = os.getenv("MODELHUB_IMAGE_RESPONSE_FORMAT", "b64_json").strip()
MODELHUB_IMAGE_TIMEOUT_SEC = int(os.getenv("MODELHUB_IMAGE_TIMEOUT_SEC", "900"))
MODELHUB_IMAGE_MAX_RETRIES = int(os.getenv("MODELHUB_IMAGE_MAX_RETRIES", "2"))

MODELHUB_MAX_EDIT_IMAGES = 16
MODELHUB_MAX_EDIT_BYTES = 50 * 1024 * 1024
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
RETRYABLE_BODY_KEYWORDS = (
    "unexpected end of json input",
    "bad_response_body",
    "upstream",
    "timeout",
    "temporarily unavailable",
)
PROMPT_LENGTH_KEYWORDS = (
    "text length cannot exceed",
    "prompt too long",
    "maximum limit",
)
SUPPORTED_MODELHUB_SIZES = {
    "auto",
    "1024x1024",
    "1536x1024",
    "1024x1536",
    "2048x2048",
    "2048x1152",
    "1152x2048",
    "3072x1024",
    "1024x3072",
    "3840x2160",
}

SUPPORTED_IMAGE_SUFFIXES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def resolve_modelhub_size(aspect_ratio: str = "16:9", resolution: Optional[str] = None) -> Tuple[str, Optional[str]]:
    aspect = (aspect_ratio or "auto").strip().lower()
    resolved_resolution = (resolution or MODELHUB_IMAGE_DEFAULT_RESOLUTION or "4K").strip().upper()
    warning: Optional[str] = None

    explicit_size = resolved_resolution.lower()
    if explicit_size in SUPPORTED_MODELHUB_SIZES:
        return explicit_size, None

    if aspect == "auto":
        return "auto", None

    if resolved_resolution in {"1K", "1024"}:
        return "1024x1024", None

    if resolved_resolution in {"2K", "2048"}:
        if aspect in {"9:16", "3:4", "2:3"}:
            return "1152x2048", None
        if aspect in {"1:1", "1"}:
            return "2048x2048", None
        return "2048x1152", None

    if resolved_resolution == "1536":
        if aspect in {"9:16", "3:4", "2:3"}:
            return "1024x1536", None
        if aspect in {"1:1", "1"}:
            return "1024x1024", None
        return "1536x1024", None

    if aspect in {"1:1", "1"}:
        return "2048x2048", None
    if aspect == "16:9":
        return "3840x2160", None
    if aspect == "9:16":
        return "1152x2048", None
    if aspect in {"21:9", "3:1"}:
        return "3072x1024", None
    if aspect in {"9:21", "1:3"}:
        return "1024x3072", None
    if aspect in {"4:3", "3:2"}:
        warning = f"ModelHub does not expose exact {aspect_ratio}; using 1536x1024"
        return "1536x1024", warning
    if aspect in {"3:4", "2:3"}:
        warning = f"ModelHub does not expose exact {aspect_ratio}; using 1024x1536"
        return "1024x1536", warning

    warning = f"Unsupported aspect_ratio '{aspect_ratio}' for ModelHub; using auto"
    return "auto", warning


def _safe_filename(prompt: str, prefix: str = "modelhub") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    safe_prompt = "".join(c if c.isalnum() or c in (" ", "-", "_") else "" for c in prompt[:30])
    safe_prompt = safe_prompt.replace(" ", "_")
    filename = (
        f"{prefix}_{timestamp}_{unique_id}_{safe_prompt}.png"
        if safe_prompt
        else f"{prefix}_{timestamp}_{unique_id}.png"
    )
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    return IMAGES_DIR / filename


def _save_b64_image(b64_data: str, prompt: str) -> str:
    raw = (b64_data or "").strip()
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    if not raw:
        raise ValueError("ModelHub image API returned empty b64_json")

    image_bytes = base64.b64decode(raw)
    file_path = _safe_filename(prompt)
    with open(file_path, "wb") as f:
        f.write(image_bytes)

    http_path = f"/storage/images/{file_path.name}"
    logger.info("ModelHub b64 image saved: %s", http_path)
    return http_path


def _storage_url_to_path(path: str) -> Optional[Path]:
    normalized = path.split("?", 1)[0].split("#", 1)[0]
    prefix = "/storage/images/"
    if not normalized.startswith(prefix):
        return None
    filename = normalized[len(prefix):]
    if not filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid storage image path: {path}")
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

    if candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
        return candidates[0] if candidates else candidate
    return None


def _decode_data_uri(value: str) -> Tuple[str, bytes, str]:
    header, encoded = value.split(",", 1)
    mime_type = header.split(";", 1)[0].replace("data:", "") or "image/png"
    ext = mimetypes.guess_extension(mime_type) or ".png"
    return f"reference{ext}", base64.b64decode(encoded), mime_type


def _download_remote_image(url: str) -> Tuple[str, bytes, str]:
    with httpx.Client(timeout=120) as client:
        response = client.get(url)
    if response.status_code < 200 or response.status_code >= 300:
        raise ValueError(f"Failed to download remote reference image: status={response.status_code}")

    parsed = urlparse(url)
    filename = Path(parsed.path).name or f"reference-{uuid.uuid4().hex[:8]}.png"
    suffix = Path(filename).suffix.lower()
    mime_type = SUPPORTED_IMAGE_SUFFIXES.get(suffix)
    if not mime_type:
        mime_type = response.headers.get("content-type", "image/png").split(";", 1)[0]
    return filename, response.content, mime_type


def _read_reference_image(image: str, index: int) -> Tuple[str, bytes, str]:
    value = (image or "").strip()
    if not value:
        raise ValueError("reference image must be a non-empty string")

    if value.startswith("data:image/") and ";base64," in value:
        filename, content, mime_type = _decode_data_uri(value)
        return f"{index}_{filename}", content, mime_type

    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() not in LOCAL_HOSTNAMES:
        filename, content, mime_type = _download_remote_image(value)
        return f"{index}_{filename}", content, mime_type

    local_path = _local_reference_to_path(value)
    if local_path is None or not local_path.exists() or not local_path.is_file():
        raise ValueError(f"Cannot resolve reference image path: {image}")

    suffix = local_path.suffix.lower()
    mime_type = SUPPORTED_IMAGE_SUFFIXES.get(suffix)
    if not mime_type:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise ValueError(f"Unsupported reference image format: {suffix}. Supported: {supported}")

    return f"{index}_{local_path.name}", local_path.read_bytes(), mime_type


def _parse_modelhub_response(data: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    items = data.get("data")
    if not isinstance(items, list) or not items:
        raise ValueError(f"ModelHub image API returned empty data: {data}")

    first = items[0] if isinstance(items[0], dict) else {}
    temporary_url = first.get("url")
    b64_json = first.get("b64_json")
    revised_prompt = first.get("revised_prompt", "")

    if b64_json:
        local_path = _save_b64_image(b64_json, prompt)
        persistent_url = local_path
    elif temporary_url:
        local_path = download_and_save_image(temporary_url, prompt)
        if str(local_path).startswith("http://") or str(local_path).startswith("https://"):
            raise ValueError("ModelHub temporary image URL could not be saved locally")
        persistent_url = local_path
    else:
        raise ValueError(f"ModelHub image API response missing url and b64_json: {first}")

    return {
        "temporary_url": temporary_url,
        "url": persistent_url,
        "local_path": local_path,
        "image_url": persistent_url,
        "revised_prompt": revised_prompt,
    }


def _is_prompt_length_error(body: str) -> bool:
    normalized = (body or "").lower()
    return any(keyword in normalized for keyword in PROMPT_LENGTH_KEYWORDS)


def _is_retryable_body(body: str) -> bool:
    normalized = (body or "").lower()
    return any(keyword in normalized for keyword in RETRYABLE_BODY_KEYWORDS)


def _is_retryable_status(status_code: int, body: str) -> bool:
    if _is_prompt_length_error(body):
        return False
    return status_code >= 500 or _is_retryable_body(body)


def _retry_delay(attempt: int) -> int:
    return 1 if attempt == 1 else 3


def _request_modelhub_json(
    *,
    url: str,
    headers: Dict[str, str],
    model: str,
    size: str,
    prompt: str,
    json_payload: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    files: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    max_retries = max(0, MODELHUB_IMAGE_MAX_RETRIES)
    total_attempts = max_retries + 1
    last_status: Optional[int] = None
    last_body = ""
    last_error: Optional[Exception] = None

    for attempt in range(1, total_attempts + 1):
        try:
            with httpx.Client(timeout=MODELHUB_IMAGE_TIMEOUT_SEC) as client:
                if json_payload is not None:
                    response = client.post(url, json=json_payload, headers=headers)
                else:
                    response = client.post(url, data=data, files=files, headers=headers)

            last_status = response.status_code
            last_body = response.text or ""

            if response.status_code < 200 or response.status_code >= 300:
                body_preview = last_body[:1000]
                logger.warning(
                    "ModelHub image API non-2xx: status=%s body=%s attempt=%s/%s model=%s size=%s prompt_len=%s",
                    response.status_code,
                    body_preview,
                    attempt,
                    max_retries,
                    model,
                    size,
                    len(prompt or ""),
                )
                if _is_prompt_length_error(last_body):
                    raise ValueError(
                        f"ModelHub image API prompt length error: status={response.status_code}, body={last_body}"
                    )
                if attempt < total_attempts and _is_retryable_status(response.status_code, last_body):
                    time.sleep(_retry_delay(attempt))
                    continue
                raise ValueError(
                    f"ModelHub image API failed after retries: status={response.status_code}, body={last_body}"
                )

            try:
                return response.json()
            except json.JSONDecodeError as exc:
                last_error = exc
                logger.warning(
                    "ModelHub image API JSON decode failed: status=%s body=%s attempt=%s/%s model=%s size=%s prompt_len=%s",
                    response.status_code,
                    last_body[:1000],
                    attempt,
                    max_retries,
                    model,
                    size,
                    len(prompt or ""),
                )
                if attempt < total_attempts:
                    time.sleep(_retry_delay(attempt))
                    continue
                raise ValueError(
                    f"ModelHub image API failed after retries: status={response.status_code}, body={last_body}"
                ) from exc

        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
            last_error = exc
            logger.warning(
                "ModelHub image API retryable transport error: error=%s attempt=%s/%s model=%s size=%s prompt_len=%s",
                exc,
                attempt,
                max_retries,
                model,
                size,
                len(prompt or ""),
            )
            if attempt < total_attempts:
                time.sleep(_retry_delay(attempt))
                continue
            raise ValueError(
                f"ModelHub image API failed after retries: status={last_status}, body={last_body}, error={exc}"
            ) from exc

    raise ValueError(
        f"ModelHub image API failed after retries: status={last_status}, body={last_body}, error={last_error}"
    )


def generate_modelhub_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    response_format: Optional[str] = None,
    image: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if image:
        return edit_modelhub_image(
            prompt=prompt,
            image=image,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            response_format=response_format,
        )

    if not MODELHUB_IMAGE_API_KEY:
        raise ValueError(
            "MODELHUB_IMAGE_API_KEY is not configured. "
            "Please set MODELHUB_IMAGE_API_KEY in backend/.env."
        )

    size, warning = resolve_modelhub_size(aspect_ratio, resolution)
    final_response_format = (response_format or MODELHUB_IMAGE_RESPONSE_FORMAT or "b64_json").strip()
    payload = {
        "model": MODELHUB_IMAGE_MODEL or "gpt-image-2",
        "prompt": prompt,
        "size": size,
        "response_format": final_response_format,
    }
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {MODELHUB_IMAGE_API_KEY}",
        "Content-Type": "application/json",
    }

    url = f"{MODELHUB_IMAGE_BASE_URL}/v1/images/generations"
    logger.info("ModelHub image generation: size=%s model=%s", size, payload["model"])

    response_data = _request_modelhub_json(
        url=url,
        headers=headers,
        model=payload["model"],
        size=size,
        prompt=prompt,
        json_payload=payload,
    )
    parsed = _parse_modelhub_response(response_data, prompt)
    result: Dict[str, Any] = {
        "success": True,
        "provider": "modelhub",
        "model": payload["model"],
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution or MODELHUB_IMAGE_DEFAULT_RESOLUTION or "4K",
        "size": size,
        "response_format": final_response_format,
        "message": "图片已生成并保存到本地",
        **parsed,
    }
    if warning:
        result["warning"] = warning
    return result


def edit_modelhub_image(
    prompt: str,
    image: List[str],
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    response_format: Optional[str] = None,
) -> Dict[str, Any]:
    if not MODELHUB_IMAGE_API_KEY:
        raise ValueError(
            "MODELHUB_IMAGE_API_KEY is not configured. "
            "Please set MODELHUB_IMAGE_API_KEY in backend/.env."
        )
    if not isinstance(image, list) or len(image) < 1 or len(image) > MODELHUB_MAX_EDIT_IMAGES:
        raise ValueError("image must be a list of 1 to 16 reference images")

    size, warning = resolve_modelhub_size(aspect_ratio, resolution)
    final_response_format = (response_format or MODELHUB_IMAGE_RESPONSE_FORMAT or "b64_json").strip()

    files = []
    total_bytes = 0
    for index, image_item in enumerate(image, start=1):
        filename, content, mime_type = _read_reference_image(image_item, index)
        total_bytes += len(content)
        if total_bytes > MODELHUB_MAX_EDIT_BYTES:
            raise ValueError("ModelHub edit images exceed total 50MB limit")
        files.append(("image", (filename, content, mime_type)))

    data = {
        "model": MODELHUB_IMAGE_MODEL or "gpt-image-2",
        "prompt": prompt,
        "n": "1",
        "size": size,
        "response_format": final_response_format,
    }
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {MODELHUB_IMAGE_API_KEY}",
    }

    url = f"{MODELHUB_IMAGE_BASE_URL}/v1/images/edits"
    logger.info("ModelHub image edit: images=%s size=%s model=%s", len(files), size, data["model"])

    response_data = _request_modelhub_json(
        url=url,
        headers=headers,
        model=data["model"],
        size=size,
        prompt=prompt,
        data=data,
        files=files,
    )
    parsed = _parse_modelhub_response(response_data, prompt)
    result: Dict[str, Any] = {
        "success": True,
        "provider": "modelhub",
        "operation": "edit_image",
        "model": data["model"],
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution or MODELHUB_IMAGE_DEFAULT_RESOLUTION or "4K",
        "size": size,
        "response_format": final_response_format,
        "message": "图片已编辑并保存到本地",
        **parsed,
    }
    if warning:
        result["warning"] = warning
    return result
