"""
统一图片生成 / 编辑 LangChain 工具
"""
import json
import logging
from typing import List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.services.image_generation_service import edit_image, generate_image

logger = logging.getLogger(__name__)


def _tool_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def _value_error(message: str) -> str:
    return json.dumps({"error": message, "type": "value_error"}, ensure_ascii=False)


def _internal_error(message: str) -> str:
    return json.dumps({"error": message, "type": "internal_error"}, ensure_ascii=False)


class GenerateImageToolInput(BaseModel):
    prompt: str = Field(description="图像生成提示词")
    aspect_ratio: str = Field(
        default="16:9",
        description="画幅比例，默认 16:9",
    )
    resolution: Optional[str] = Field(
        default=None,
        description="分辨率：1K、2K、4K；未指定时由供应商默认策略决定",
    )
    image: Optional[List[str]] = Field(
        default=None,
        description="可选参考图 URL 或 Base64（图生图），最多 16 张",
    )


@tool("generate_image", args_schema=GenerateImageToolInput)
def generate_image_tool(
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
    image: Optional[List[str]] = None,
) -> str:
    """
    统一文生图 / 图生图入口。实际供应商由 IMAGE_GENERATION_PROVIDER 决定（volcano、linya 或 modelhub）。
    provider=linya 时使用 GPT-Image-2；默认 16:9 + 4K，1:1/auto 自动 1K。
    provider=modelhub 时使用 gpt-image-2，默认返回 b64_json 并保存到 /storage/images。
    """
    try:
        result = generate_image(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image=image,
        )
        return _tool_json(result)
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_image failed")
        return _internal_error(str(exc))


class EditImageToolInput(BaseModel):
    prompt: str = Field(description="图片编辑 / 图生图提示词")
    image: List[str] = Field(
        description="参考图 URL 或 Base64，1-16 张",
    )
    aspect_ratio: str = Field(
        default="16:9",
        description="画幅比例，默认 16:9",
    )
    resolution: Optional[str] = Field(
        default=None,
        description="分辨率：1K、2K、4K；未指定时由供应商默认策略决定",
    )


@tool("edit_image", args_schema=EditImageToolInput)
def edit_image_tool(
    prompt: str,
    image: List[str],
    aspect_ratio: str = "16:9",
    resolution: Optional[str] = None,
) -> str:
    """
    统一图片编辑 / 图生图入口。实际供应商由 IMAGE_GENERATION_PROVIDER 决定。
    provider=linya 时使用 GPT-Image-2 的 image 参数，支持 1-16 张参考图，默认 16:9 + 4K，1:1/auto 自动 1K。
    provider=modelhub 时使用 gpt-image-2 edits 接口，支持 1-16 张参考图，默认返回 b64_json 并保存到 /storage/images。
    """
    try:
        result = edit_image(
            prompt=prompt,
            image=image,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
        )
        return _tool_json(result)
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("edit_image failed")
        return _internal_error(str(exc))
