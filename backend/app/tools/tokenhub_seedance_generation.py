"""
TokenHub Seedance 2.0 视频生成工具。

对齐 app.tools.volcano_video_generation 的任务创建、轮询、返回结构与日志风格。
"""
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.services.aliyun_oss_media_service import ensure_public_media_url

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

SUCCESS_STATUSES = {"succeeded", "success", "completed", "complete", "done", "finished"}
FAILED_STATUSES = {"failed", "failure", "error", "cancelled", "canceled", "expired", "timeout"}
TERMINAL_STATUSES = SUCCESS_STATUSES | FAILED_STATUSES
RUNNING_STATUSES = {"queued", "queueing", "pending", "running", "processing", "in_progress", "in_queue", "submitted"}
SAFETY_FILTER_KEYWORDS = {
    "copyright",
    "policy",
    "unsafe",
    "sensitive",
    "prohibited",
    "risk",
    "violation",
    "not allowed",
    "content policy",
}
CONTENT_MODE_ERROR_KEYWORDS = {
    "first/last frame content cannot be mixed with reference media content",
    "cannot be mixed with reference media",
}
TOKENHUB_INPUT_MODES = {"reference_only", "first_frame_only", "first_last_frame"}


class TokenHubSeedanceTaskError(ValueError):
    def __init__(
        self,
        message: str,
        task_id: Optional[str] = None,
        status: Optional[str] = None,
        raw_response: Optional[Dict[str, Any]] = None,
        error_category: Optional[str] = None,
        debug_request_path: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.status = status
        self.raw_response = raw_response or {}
        self.error_category = error_category
        self.debug_request_path = debug_request_path


class TokenHubSeedanceConfig(BaseModel):
    base_url: str = Field(default_factory=lambda: os.getenv("TOKENHUB_BASE_URL", "").strip())
    api_key: str = Field(default_factory=lambda: os.getenv("TOKENHUB_API_KEY", "").strip())
    model: str = Field(default_factory=lambda: os.getenv("TOKENHUB_SEEDANCE_MODEL", "doubao-seedance-2-0-fast-260128").strip())
    resolution: str = Field(default_factory=lambda: os.getenv("TOKENHUB_SEEDANCE_RESOLUTION", "720p").strip())
    ratio: str = Field(default_factory=lambda: os.getenv("TOKENHUB_SEEDANCE_RATIO", "16:9").strip())
    duration: int = Field(default_factory=lambda: _parse_int(os.getenv("TOKENHUB_SEEDANCE_DURATION"), 15))
    watermark: bool = Field(default_factory=lambda: _parse_bool(os.getenv("TOKENHUB_SEEDANCE_WATERMARK"), False))
    generate_audio: bool = Field(default_factory=lambda: _parse_bool(os.getenv("TOKENHUB_SEEDANCE_GENERATE_AUDIO"), True))
    timeout_sec: int = Field(default_factory=lambda: _parse_int(os.getenv("TOKENHUB_SEEDANCE_TIMEOUT_SEC"), 120))
    poll_interval_sec: int = Field(default_factory=lambda: _parse_int(os.getenv("TOKENHUB_SEEDANCE_POLL_INTERVAL_SEC"), 5))
    poll_timeout_sec: int = Field(default_factory=lambda: _parse_int(os.getenv("TOKENHUB_SEEDANCE_POLL_TIMEOUT_SEC"), 900))


def _parse_int(value: Optional[str], default: int) -> int:
    try:
        return int(value) if value is not None and str(value).strip() else default
    except (TypeError, ValueError):
        return default


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def mask_secret(value: Optional[str]) -> str:
    if not value:
        return "<EMPTY>"
    value = str(value)
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}(len={len(value)})"


def sanitize_tokenhub_body(body: Any, api_key: Optional[str] = None) -> str:
    if not isinstance(body, str):
        try:
            body = json.dumps(body, ensure_ascii=False)
        except Exception:
            body = str(body)
    sanitized = body or ""
    if api_key:
        sanitized = sanitized.replace(api_key, mask_secret(api_key))
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer ***", sanitized)
    sanitized = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "***", sanitized)
    return sanitized[:4000]


def classify_tokenhub_error(body: Any) -> Optional[str]:
    text = sanitize_tokenhub_body(body).lower()
    if any(keyword in text for keyword in CONTENT_MODE_ERROR_KEYWORDS):
        return "provider_content_mode_error"
    if any(keyword in text for keyword in SAFETY_FILTER_KEYWORDS):
        return "provider_safety_filter"
    return None


def _normalize_duration(duration: Optional[int], default: int) -> int:
    resolved = default if duration is None else int(duration)
    return max(4, min(15, resolved))


def normalize_tokenhub_status(status: Optional[Any]) -> str:
    return str(status or "").strip().lower()


def normalize_tokenhub_input_mode(input_mode: Optional[str] = None) -> str:
    resolved = (input_mode or os.getenv("LONG_VIDEO_SEEDANCE_INPUT_MODE") or "reference_only").strip().lower()
    if resolved not in TOKENHUB_INPUT_MODES:
        logger.warning("Unknown TokenHub Seedance input_mode=%s, fallback to reference_only", resolved)
        return "reference_only"
    return resolved


def get_tokenhub_seedance_config() -> TokenHubSeedanceConfig:
    config = TokenHubSeedanceConfig()
    logger.info(
        "TokenHub Seedance config: base_url=%s model=%s resolution=%s ratio=%s duration=%s api_key=%s",
        config.base_url,
        config.model,
        config.resolution,
        config.ratio,
        config.duration,
        mask_secret(config.api_key),
    )
    return config


def normalize_tokenhub_media_url(role: str, media_url: str, project_id: Optional[str] = None) -> str:
    normalized_url = ensure_public_media_url(media_url, project_id=project_id)
    logger.info(
        "TokenHub Seedance media normalized: role=%s original_url=%s normalized_url=%s",
        role,
        media_url,
        normalized_url,
    )
    return normalized_url


def _safe_path_part(value: Optional[str], default: str) -> str:
    raw = str(value or default).strip() or default
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:80]


def save_tokenhub_debug_request_payload(
    payload: Dict[str, Any],
    project_id: Optional[str] = None,
    sequence_id: Optional[str] = None,
    task_id: Optional[str] = None,
    input_mode: Optional[str] = None,
) -> str:
    debug_payload = json.loads(json.dumps(payload, ensure_ascii=False))
    debug_payload["input_mode"] = normalize_tokenhub_input_mode(input_mode)
    debug_payload["debug_saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    safe_project_id = _safe_path_part(project_id, "common")
    safe_sequence_id = _safe_path_part(sequence_id, "sequence")
    safe_task_id = _safe_path_part(task_id, "pending")
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    debug_dir = BASE_DIR / "storage" / "long_video_debug" / safe_project_id
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_path = debug_dir / f"tokenhub_request_{safe_sequence_id}_{timestamp}_{safe_task_id}.json"
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(debug_payload, f, ensure_ascii=False, indent=2)
    logger.info(
        "TokenHub Seedance debug request saved: project_id=%s sequence_id=%s task_id=%s path=%s",
        project_id,
        sequence_id,
        task_id or "pending",
        debug_path,
    )
    return str(debug_path)


def build_tokenhub_content(
    prompt: str,
    first_frame_url: Optional[str] = None,
    last_frame_url: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    reference_video_urls: Optional[List[str]] = None,
    reference_audio_urls: Optional[List[str]] = None,
    project_id: Optional[str] = None,
    input_mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not prompt or not prompt.strip():
        raise ValueError("prompt is required")

    reference_image_urls = [url for url in (reference_image_urls or []) if url]
    reference_video_urls = [url for url in (reference_video_urls or []) if url]
    reference_audio_urls = [url for url in (reference_audio_urls or []) if url]
    resolved_input_mode = normalize_tokenhub_input_mode(input_mode)

    using_both_frames = bool(first_frame_url and last_frame_url)
    if len(reference_video_urls) > 3:
        raise ValueError("reference_video_urls supports at most 3 videos")
    if len(reference_audio_urls) > 3:
        raise ValueError("reference_audio_urls supports at most 3 audios")
    if reference_audio_urls and not (first_frame_url or last_frame_url or reference_image_urls or reference_video_urls):
        raise ValueError("reference_audio_urls cannot be submitted without image or video media")

    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    image_count = 0

    if resolved_input_mode == "reference_only":
        reference_only_urls: List[str] = []
        for url in [first_frame_url, *reference_image_urls, last_frame_url]:
            if url and url not in reference_only_urls:
                reference_only_urls.append(url)
        if len(reference_only_urls) > 9:
            logger.warning(
                "TokenHub reference_only images truncated: original_count=%s allowed_count=9",
                len(reference_only_urls),
            )
        for url in reference_only_urls[:9]:
            content.append({
                "type": "image_url",
                "role": "reference_image",
                "image_url": {"url": normalize_tokenhub_media_url("reference_image", url, project_id=project_id)},
            })
            image_count += 1
    elif resolved_input_mode == "first_frame_only":
        if reference_image_urls or reference_video_urls or reference_audio_urls or last_frame_url:
            logger.warning(
                "TokenHub first_frame_only mode skips reference media: reference_images=%s reference_videos=%s reference_audios=%s last_frame=%s",
                len(reference_image_urls),
                len(reference_video_urls),
                len(reference_audio_urls),
                bool(last_frame_url),
            )
        if first_frame_url:
            content.append({
                "type": "image_url",
                "role": "first_frame",
                "image_url": {"url": normalize_tokenhub_media_url("first_frame", first_frame_url, project_id=project_id)},
            })
            image_count += 1
    else:
        if reference_image_urls or reference_video_urls or reference_audio_urls:
            logger.warning(
                "TokenHub first_last_frame mode skips reference media: reference_images=%s reference_videos=%s reference_audios=%s",
                len(reference_image_urls),
                len(reference_video_urls),
                len(reference_audio_urls),
            )
        if not using_both_frames:
            logger.warning(
                "TokenHub first_last_frame mode expects first_frame_url and last_frame_url: first_frame=%s last_frame=%s",
                bool(first_frame_url),
                bool(last_frame_url),
            )
        if first_frame_url:
            content.append({
                "type": "image_url",
                "role": "first_frame",
                "image_url": {"url": normalize_tokenhub_media_url("first_frame", first_frame_url, project_id=project_id)},
            })
            image_count += 1
        if last_frame_url:
            content.append({
                "type": "image_url",
                "role": "last_frame",
                "image_url": {"url": normalize_tokenhub_media_url("last_frame", last_frame_url, project_id=project_id)},
            })
            image_count += 1

    if image_count > 9:
        raise ValueError("image media supports at most 9 images")

    if resolved_input_mode == "reference_only":
        for url in reference_video_urls:
            content.append({
                "type": "video_url",
                "role": "reference_video",
                "video_url": {"url": normalize_tokenhub_media_url("reference_video", url, project_id=project_id)},
            })
        for url in reference_audio_urls:
            content.append({
                "type": "audio_url",
                "role": "reference_audio",
                "audio_url": {"url": normalize_tokenhub_media_url("reference_audio", url, project_id=project_id)},
            })

    image_roles = [
        item.get("role")
        for item in content
        if item.get("type") == "image_url"
    ]
    logger.info(
        "TokenHub Seedance content built: input_mode=%s prompt_len=%s image_count=%s roles=%s normalized_public_url_count=%s",
        resolved_input_mode,
        len(prompt),
        len(image_roles),
        image_roles,
        len(image_roles),
    )
    return content


def extract_tokenhub_task_id(response_json: Dict[str, Any]) -> Optional[str]:
    if not isinstance(response_json, dict):
        return None
    task_id = response_json.get("id") or response_json.get("task_id")
    if task_id:
        return str(task_id)
    data = response_json.get("data")
    if isinstance(data, dict) and data.get("task_id"):
        return str(data.get("task_id"))
    return None


def extract_tokenhub_video_url(response_json: Dict[str, Any]) -> Optional[str]:
    if not isinstance(response_json, dict):
        return None
    content = response_json.get("content")
    if isinstance(content, dict) and content.get("video_url"):
        return str(content.get("video_url"))
    if response_json.get("video_url"):
        return str(response_json.get("video_url"))
    if response_json.get("url"):
        return str(response_json.get("url"))
    metadata = response_json.get("metadata")
    if isinstance(metadata, dict) and metadata.get("url"):
        return str(metadata.get("url"))
    return None


def extract_tokenhub_last_frame_url(response_json: Dict[str, Any]) -> Optional[str]:
    if not isinstance(response_json, dict):
        return None
    content = response_json.get("content")
    if isinstance(content, dict) and content.get("last_frame_url"):
        return str(content.get("last_frame_url"))
    return None


def extract_tokenhub_content_media_urls(content: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    media_urls: Dict[str, List[str]] = {}
    for item in content:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("type") or "media")
        url = None
        if isinstance(item.get("image_url"), dict):
            url = item["image_url"].get("url")
        elif isinstance(item.get("video_url"), dict):
            url = item["video_url"].get("url")
        elif isinstance(item.get("audio_url"), dict):
            url = item["audio_url"].get("url")
        if url:
            media_urls.setdefault(role, []).append(str(url))
    return media_urls


def create_tokenhub_seedance_video_task(
    prompt: str,
    first_frame_url: Optional[str] = None,
    last_frame_url: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    reference_video_urls: Optional[List[str]] = None,
    reference_audio_urls: Optional[List[str]] = None,
    model: Optional[str] = None,
    resolution: Optional[str] = None,
    ratio: Optional[str] = None,
    duration: Optional[int] = None,
    watermark: Optional[bool] = None,
    generate_audio: Optional[bool] = None,
    project_id: Optional[str] = None,
    sequence_id: Optional[str] = None,
    input_mode: Optional[str] = None,
) -> Dict[str, Any]:
    config = get_tokenhub_seedance_config()
    if not config.base_url:
        raise ValueError("未配置 TOKENHUB_BASE_URL（请在 backend/.env 设置）")
    if not config.api_key:
        raise ValueError("未配置 TOKENHUB_API_KEY（请在 backend/.env 设置）")

    resolved_model = model or config.model
    resolved_resolution = resolution or config.resolution
    resolved_ratio = ratio or config.ratio
    resolved_duration = _normalize_duration(duration, config.duration)
    resolved_watermark = config.watermark if watermark is None else bool(watermark)
    resolved_generate_audio = config.generate_audio if generate_audio is None else bool(generate_audio)

    content = build_tokenhub_content(
        prompt=prompt,
        first_frame_url=first_frame_url,
        last_frame_url=last_frame_url,
        reference_image_urls=reference_image_urls,
        reference_video_urls=reference_video_urls,
        reference_audio_urls=reference_audio_urls,
        project_id=project_id,
        input_mode=input_mode,
    )
    payload = {
        "model": resolved_model,
        "content": content,
        "resolution": resolved_resolution,
        "ratio": resolved_ratio,
        "duration": resolved_duration,
        "watermark": resolved_watermark,
        "generate_audio": resolved_generate_audio,
    }
    debug_request_path = save_tokenhub_debug_request_payload(
        payload,
        project_id=project_id,
        sequence_id=sequence_id,
        task_id=None,
        input_mode=input_mode,
    )
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    url = f"{config.base_url.rstrip('/')}/v1/videos"

    logger.info(
        "🚀 提交 TokenHub Seedance 视频任务: base_url=%s model=%s resolution=%s ratio=%s duration=%s",
        config.base_url,
        resolved_model,
        resolved_resolution,
        resolved_ratio,
        resolved_duration,
    )
    logger.info("   请求参数: %s", sanitize_tokenhub_body(payload, config.api_key))
    response = requests.post(url, json=payload, headers=headers, timeout=config.timeout_sec)
    if response.status_code != 200:
        logger.error(
            "❌ TokenHub 创建任务失败: status=%s body=%s request=%s",
            response.status_code,
            sanitize_tokenhub_body(response.text, config.api_key),
            sanitize_tokenhub_body(payload, config.api_key),
        )
        raw_error = {"http_status": response.status_code, "body": sanitize_tokenhub_body(response.text, config.api_key)}
        raise TokenHubSeedanceTaskError(
            f"TokenHub API调用失败: status={response.status_code}, body={raw_error['body']}",
            status=str(response.status_code),
            raw_response=raw_error,
            error_category=classify_tokenhub_error(raw_error),
            debug_request_path=debug_request_path,
        )

    data = response.json()
    logger.info("📥 TokenHub API响应: %s", sanitize_tokenhub_body(data, config.api_key))
    task_id = extract_tokenhub_task_id(data)
    if not task_id:
        raise TokenHubSeedanceTaskError(
            f"TokenHub API响应中未找到任务ID: {json.dumps(data, ensure_ascii=False)}",
            raw_response=data,
            error_category=classify_tokenhub_error(data),
            debug_request_path=debug_request_path,
        )
    debug_request_path = save_tokenhub_debug_request_payload(
        payload,
        project_id=project_id,
        sequence_id=sequence_id,
        task_id=task_id,
        input_mode=input_mode,
    )
    status = str(data.get("status") or "queued")
    logger.info("✅ TokenHub Seedance 任务已提交: task_id=%s status=%s", task_id, status)
    if project_id or sequence_id:
        logger.info(
            "TokenHub Seedance task created for sequence: project_id=%s sequence_id=%s task_id=%s",
            project_id,
            sequence_id,
            task_id,
        )
    return {
        "task_id": task_id,
        "status": status,
        "raw_response": data,
        "input_media_urls": extract_tokenhub_content_media_urls(content),
        "debug_request_path": debug_request_path,
    }


def get_tokenhub_seedance_video_task(task_id: str) -> Dict[str, Any]:
    config = get_tokenhub_seedance_config()
    if not config.base_url:
        raise ValueError("未配置 TOKENHUB_BASE_URL")
    if not config.api_key:
        raise ValueError("未配置 TOKENHUB_API_KEY")

    url = f"{config.base_url.rstrip('/')}/v1/videos/{task_id}"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    response = requests.get(url, headers=headers, timeout=config.timeout_sec)
    if response.status_code != 200:
        logger.error(
            "❌ TokenHub 查询任务失败: task_id=%s status=%s body=%s",
            task_id,
            response.status_code,
            sanitize_tokenhub_body(response.text, config.api_key),
        )
        raise Exception(f"TokenHub 查询任务失败: status={response.status_code}, body={sanitize_tokenhub_body(response.text, config.api_key)}")

    data = response.json()
    provider_status = data.get("status") or ""
    status = normalize_tokenhub_status(provider_status)
    video_url = extract_tokenhub_video_url(data)
    last_frame_url = extract_tokenhub_last_frame_url(data)
    logger.info("📊 TokenHub 任务状态: task_id=%s status=%s video_url=%s", task_id, status, bool(video_url))
    return {
        "task_id": extract_tokenhub_task_id(data) or task_id,
        "status": status,
        "provider_status": provider_status,
        "video_url": video_url,
        "last_frame_url": last_frame_url,
        "raw_response": data,
    }


def wait_tokenhub_seedance_video_task(
    task_id: str,
    project_id: Optional[str] = None,
    sequence_id: Optional[str] = None,
) -> Dict[str, Any]:
    config = get_tokenhub_seedance_config()
    start_time = time.time()
    last_status = ""
    logger.info("🔄 开始轮询 TokenHub Seedance 任务: task_id=%s", task_id)

    while True:
        elapsed = time.time() - start_time
        if elapsed > config.poll_timeout_sec:
            raise TimeoutError(
                f"TokenHub Seedance 任务超时: task_id={task_id}, last_status={last_status}, "
                f"timeout={config.poll_timeout_sec}s"
            )

        result = get_tokenhub_seedance_video_task(task_id)
        raw_response = result.get("raw_response") or {}
        provider_status = result.get("provider_status") or raw_response.get("status") or result.get("status")
        status = normalize_tokenhub_status(provider_status)
        video_url = extract_tokenhub_video_url(raw_response) or result.get("video_url")
        last_frame_url = extract_tokenhub_last_frame_url(raw_response) or result.get("last_frame_url")
        last_status = status
        logger.info(
            "TokenHub task poll: project_id=%s sequence_id=%s task_id=%s status=%s video_url=%s",
            project_id,
            sequence_id,
            task_id,
            status,
            bool(video_url),
        )

        if video_url and status not in FAILED_STATUSES:
            logger.info("✅ TokenHub Seedance 任务完成: task_id=%s provider_status=%s", task_id, provider_status)
            return {
                "task_id": task_id,
                "status": "succeeded",
                "provider_status": provider_status,
                "video_url": video_url,
                "last_frame_url": last_frame_url,
                "raw_response": raw_response,
            }

        if status in SUCCESS_STATUSES:
            raise ValueError(f"TokenHub Seedance task completed but video_url missing: task_id={task_id}, status={provider_status}")

        if status in FAILED_STATUSES:
            raw = raw_response
            error_msg = raw.get("error") or raw.get("error_message") or raw.get("message") or status
            error_category = classify_tokenhub_error(raw)
            raise TokenHubSeedanceTaskError(
                f"TokenHub Seedance 任务失败: task_id={task_id}, status={status}, error={error_msg}",
                task_id=task_id,
                status=status,
                raw_response=raw,
                error_category=error_category,
            )

        if status not in RUNNING_STATUSES:
            logger.warning("⚠️ TokenHub 未知任务状态，按进行中处理: task_id=%s status=%s", task_id, status)

        time.sleep(max(1, config.poll_interval_sec))


def generate_tokenhub_seedance_video(
    prompt: str,
    first_frame_url: Optional[str] = None,
    last_frame_url: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    reference_video_urls: Optional[List[str]] = None,
    reference_audio_urls: Optional[List[str]] = None,
    model: Optional[str] = None,
    resolution: Optional[str] = None,
    ratio: Optional[str] = None,
    duration: Optional[int] = None,
    watermark: Optional[bool] = None,
    generate_audio: Optional[bool] = None,
    project_id: Optional[str] = None,
    sequence_id: Optional[str] = None,
    input_mode: Optional[str] = None,
) -> Dict[str, Any]:
    create_result = create_tokenhub_seedance_video_task(
        prompt=prompt,
        first_frame_url=first_frame_url,
        last_frame_url=last_frame_url,
        reference_image_urls=reference_image_urls,
        reference_video_urls=reference_video_urls,
        reference_audio_urls=reference_audio_urls,
        model=model,
        resolution=resolution,
        ratio=ratio,
        duration=duration,
        watermark=watermark,
        generate_audio=generate_audio,
        project_id=project_id,
        sequence_id=sequence_id,
        input_mode=input_mode,
    )
    task_id = create_result["task_id"]
    try:
        final_result = wait_tokenhub_seedance_video_task(task_id, project_id=project_id, sequence_id=sequence_id)
    except TokenHubSeedanceTaskError as exc:
        if not exc.debug_request_path:
            exc.debug_request_path = create_result.get("debug_request_path")
        raise
    except Exception as exc:
        wrapped = TokenHubSeedanceTaskError(
            str(exc),
            task_id=task_id,
            raw_response=getattr(exc, "raw_response", None),
            error_category=classify_tokenhub_error(str(exc)),
            debug_request_path=create_result.get("debug_request_path"),
        )
        raise wrapped from exc
    return {
        "task_id": task_id,
        "status": "succeeded",
        "provider_status": final_result.get("provider_status"),
        "video_url": final_result.get("video_url"),
        "last_frame_url": final_result.get("last_frame_url"),
        "provider": "tokenhub",
        "model": model or get_tokenhub_seedance_config().model,
        "raw_response": final_result.get("raw_response"),
        "create_response": create_result.get("raw_response"),
        "input_media_urls": create_result.get("input_media_urls") or {},
        "input_mode": normalize_tokenhub_input_mode(input_mode),
        "debug_request_path": create_result.get("debug_request_path"),
    }
