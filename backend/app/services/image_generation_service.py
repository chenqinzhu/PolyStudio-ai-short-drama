"""
统一图片生成服务 - 按 IMAGE_GENERATION_PROVIDER 切换 volcano / linya / modelhub
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from app.tools.linya_image_generation import generate_linya_image, log_linya_config_summary
from app.tools.modelhub_image_generation import edit_modelhub_image, generate_modelhub_image

logger = logging.getLogger(__name__)


def get_image_generation_provider() -> str:
    provider = os.getenv("IMAGE_GENERATION_PROVIDER", "volcano").strip().lower()
    logger.info("Image generation provider selected: provider=%s", provider)
    if provider == "linya":
        log_linya_config_summary()
    return provider


def generate_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    image: Optional[List[str]] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    selected = (provider or get_image_generation_provider() or "volcano").strip().lower()

    if selected == "linya":
        return generate_linya_image(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image=image,
        )

    if selected == "modelhub":
        return generate_modelhub_image(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image=image,
        )

    if selected == "volcano":
        from app.tools.volcano_image_generation import generate_volcano_image_tool

        raw = generate_volcano_image_tool.invoke({
            "prompt": prompt,
            "size": aspect_ratio,
        })
        if isinstance(raw, str) and raw.startswith("Error"):
            raise ValueError(raw)
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError(raw) from None
            if isinstance(parsed, dict):
                parsed.setdefault("provider", "volcano")
                parsed.setdefault("success", True)
                return parsed
            raise ValueError(raw)
        raise ValueError(f"Unexpected volcano image response: {raw}")

    raise ValueError(
        f"Unknown IMAGE_GENERATION_PROVIDER: {selected}. Supported: volcano, linya, modelhub."
    )


def edit_image(
    prompt: str,
    image: List[str],
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(image, list) or len(image) < 1 or len(image) > 16:
        raise ValueError("image must be a list of 1 to 16 reference images")

    selected = (provider or get_image_generation_provider() or "volcano").strip().lower()

    if selected == "linya":
        result = generate_linya_image(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image=image,
        )
        result["operation"] = "edit_image"
        result["provider"] = "linya"
        return result

    if selected == "modelhub":
        return edit_modelhub_image(
            prompt=prompt,
            image=image,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
        )

    if selected == "volcano":
        if len(image) != 1:
            raise ValueError("Unified edit_image for volcano is not implemented yet")

        from app.tools.volcano_image_generation import edit_volcano_image_tool

        raw = edit_volcano_image_tool.invoke({
            "prompt": prompt,
            "image_url": image[0],
            "size": aspect_ratio,
        })
        if isinstance(raw, str) and raw.startswith("Error"):
            raise ValueError(raw)
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError(raw) from None
            if isinstance(parsed, dict):
                parsed.setdefault("provider", "volcano")
                parsed.setdefault("success", True)
                parsed["operation"] = "edit_image"
                return parsed
            raise ValueError(raw)
        raise ValueError(f"Unexpected volcano image edit response: {raw}")

    raise ValueError(
        f"Unknown IMAGE_GENERATION_PROVIDER: {selected}. Supported: volcano, linya, modelhub."
    )
