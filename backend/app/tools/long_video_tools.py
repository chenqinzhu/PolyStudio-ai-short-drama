"""
Long-video / 90s AI 短剧项目工具 — 供 LangGraph Agent 在聊天中创建与准备分镜总板。
"""
import json
import logging
from typing import Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.schemas.long_video import CreateLongVideoProjectRequest, PrepareLongVideoProjectRequest
from app.services.long_video_markdown_renderer import render_storyboard_markdown
from app.services.long_video_service import long_video_service
from app.services.long_video_style_policy import apply_create_project_style_policy

logger = logging.getLogger(__name__)


def _tool_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def _value_error(message: str) -> str:
    return _tool_json({"error": message, "type": "value_error"})


def _internal_error(message: str) -> str:
    return _tool_json({"error": message, "type": "internal_error"})


def _normalize_render_mode(mode: str) -> str:
    if (mode or "").strip().lower() == "summary":
        return "summary"
    return "full"


def _is_long_video_project_id(project_id: Optional[str]) -> bool:
    return bool(project_id and str(project_id).strip().startswith("lv-"))


def _visual_assets_payload(project) -> dict:
    return {
        key: [asset.model_dump(mode="json") for asset in assets]
        for key, assets in long_video_service.get_ready_visual_assets(project).items()
    }


def _visual_asset_image_urls(project) -> list:
    urls = []
    for assets in long_video_service.get_ready_visual_assets(project).values():
        for asset in assets:
            url = asset.url or asset.local_path
            if url:
                urls.append(url)
    return urls


def _sequence_board_images_payload(project) -> list:
    board = project.board
    sequence_lookup = {
        sequence.sequence_id: sequence
        for sequence in (board.sequences[:6] if board else [])
    }
    payload = []
    for asset in long_video_service.get_ready_sequence_board_images(project):
        sequence = sequence_lookup.get(asset.related_sequence_id or "")
        payload.append({
            "sequence_id": asset.related_sequence_id,
            "title": sequence.title if sequence else "",
            "time_range": sequence.time_range if sequence else "",
            "url": asset.url or asset.local_path,
            "asset_id": asset.asset_id,
            "status": asset.status,
        })
    return payload


def _sequence_board_image_urls(project) -> list:
    return [
        asset.url or asset.local_path
        for asset in long_video_service.get_ready_sequence_board_images(project)
        if asset.url or asset.local_path
    ]


def _sequence_board_images_markdown(project) -> str:
    images = _sequence_board_images_payload(project)
    expected_count = 6
    if len(images) < expected_count:
        return (
            f"⚠️ Sequence 分镜板图未完全就绪：ready_count={len(images)}/{expected_count}\n\n"
            "请先修复 StoryboardBoard，确保包含 S01-S06 六个 Sequence。"
        )
    lines = ["🎬 6 张 15s Sequence 分镜板图已生成", ""]
    for item in images:
        sequence_id = item.get("sequence_id") or ""
        time_range = item.get("time_range") or ""
        title = item.get("title") or ""
        url = item.get("url") or ""
        lines.append(f"**{sequence_id}｜{time_range}｜{title}**")
        lines.append(f"![{sequence_id} Sequence Board]({url})")
        lines.append("")
    lines.append("请确认这 6 张 Sequence 分镜板图是否可以作为 Seedance 视频生成依据。")
    return "\n".join(lines)


def _video_segments_payload(project) -> list:
    payload = []
    for asset in long_video_service.get_ready_video_segments(project):
        payload.append({
            "sequence_id": asset.related_sequence_id,
            "url": asset.url or asset.local_path,
            "asset_id": asset.asset_id,
            "task_id": asset.task_id or asset.metadata_json.get("task_id"),
            "status": asset.status,
            "provider": asset.provider,
            "model": asset.model,
        })
    return payload


def _video_segment_urls(project) -> list:
    return [
        asset.url or asset.local_path
        for asset in long_video_service.get_ready_video_segments(project)
        if asset.url or asset.local_path
    ]


def _video_segments_markdown(project) -> str:
    segments = _video_segments_payload(project)
    expected_count = 6
    if len(segments) < expected_count:
        return f"⚠️ 视频片段未完全就绪：ready_count={len(segments)}/{expected_count}"
    lines = ["🎬 6 个 15s Sequence 视频片段已生成", ""]
    for item in segments:
        sequence_id = item.get("sequence_id") or ""
        url = item.get("url") or ""
        lines.append(f"**{sequence_id}**")
        lines.append(url)
        lines.append("")
    lines.append("请确认这 6 个视频片段是否可以进入拼接阶段。")
    return "\n".join(lines)


def _final_video_markdown(result: dict) -> str:
    final_video_url = result.get("final_video_url") or ""
    lines = [
        "✅ 90s final video composed successfully:",
        f"[Open final video]({final_video_url})",
        "",
        "Source segments:",
    ]
    for item in result.get("source_segments", []):
        sequence_id = item.get("sequence_id") or ""
        lines.append(f"{sequence_id} ✅")
    return "\n".join(lines)


_INVALID_PROJECT_ID_MESSAGE = (
    "Invalid long-video project_id. Expected id starting with lv-. "
    "Use confirm_latest_long_video_storyboard for chat confirmation."
)


class CreateLongVideoProjectInput(BaseModel):
    prompt: str = Field(
        description="用户当前消息的短剧主题与创作要求原文；不要添加用户未明确要求的视觉风格词（如水墨、写实电影感、赛博朋克等）",
    )
    user_message: Optional[str] = Field(
        default=None,
        description="用户当前轮对话原文（推荐传入）；用于风格校验，应与用户输入一致",
    )
    extracted_style: Optional[str] = Field(
        default=None,
        description="仅当用户明确写出视觉风格时填写；不得根据题材推断",
    )
    style_source: Optional[str] = Field(
        default=None,
        description="explicit_user | history_requested | none；未传时由服务端根据 user_message 判定",
    )
    total_duration: int = Field(default=90, description="总时长（秒），默认 90")
    aspect_ratio: str = Field(default="16:9", description="画幅比例，默认 16:9")


@tool("create_long_video_project", args_schema=CreateLongVideoProjectInput)
def create_long_video_project_tool(
    prompt: str,
    total_duration: int = 90,
    aspect_ratio: str = "16:9",
    user_message: Optional[str] = None,
    extracted_style: Optional[str] = None,
    style_source: Optional[str] = None,
) -> str:
    """
    创建 90s AI 短剧 / 长视频项目。返回 project_id，供后续 prepare 与获取分镜 Markdown 使用。
    prompt 须保留用户原文，禁止自动补水墨/电影感等未指定风格。
    """
    try:
        sanitized_prompt, style_meta = apply_create_project_style_policy(
            prompt,
            user_message=user_message,
        )
        if extracted_style and style_meta.get("style_source") == "explicit_user":
            style_meta["extracted_style"] = extracted_style.strip()
        elif style_meta.get("extracted_style"):
            pass
        if style_source in ("explicit_user", "history_requested", "none"):
            style_meta["style_source"] = style_source

        req = CreateLongVideoProjectRequest(
            prompt=sanitized_prompt,
            total_duration=total_duration,
            aspect_ratio=aspect_ratio,
        )
        project = long_video_service.create_project(req)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "长视频项目已创建",
            "prompt_stored": sanitized_prompt,
            **style_meta,
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("create_long_video_project failed")
        return _internal_error(str(exc))


class PrepareLongVideoProjectInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID")
    regenerate: bool = Field(default=False, description="是否重新生成分镜总板")
    user_requirements: Optional[str] = Field(
        default=None,
        description="用户对分镜的额外要求（可选）；不要自动补用户未明确要求的视觉风格",
    )


@tool("prepare_long_video_project", args_schema=PrepareLongVideoProjectInput)
def prepare_long_video_project_tool(
    project_id: str,
    regenerate: bool = False,
    user_requirements: Optional[str] = None,
) -> str:
    """
    为长视频项目生成 90s 导演分镜总板（LLM StoryboardBoard）。耗时较长，请耐心等待。
    """
    try:
        sanitized_requirements = user_requirements
        if user_requirements:
            sanitized_requirements, _ = apply_create_project_style_policy(
                user_requirements,
                user_message=user_requirements,
            )
        req = PrepareLongVideoProjectRequest(
            regenerate=regenerate,
            user_requirements=sanitized_requirements,
        )
        project = long_video_service.prepare_project(project_id, req)
        change_summary = ""
        if project.versions:
            change_summary = project.versions[-1].change_summary or ""
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "current_version": project.current_version,
            "change_summary": change_summary,
            "metadata": long_video_service.get_prepare_metadata(project.project_id),
            "message": "90s 分镜总板已准备完成",
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("prepare_long_video_project failed: %s", project_id)
        return _internal_error(str(exc))


class GetLongVideoStoryboardMarkdownInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID")
    mode: str = Field(
        default="summary",
        description="渲染模式：summary（聊天气泡摘要，默认）或 full（完整分镜）",
    )


@tool("get_long_video_storyboard_markdown", args_schema=GetLongVideoStoryboardMarkdownInput)
def get_long_video_storyboard_markdown_tool(project_id: str, mode: str = "summary") -> str:
    """
    获取长视频项目的可读 Markdown 导演分镜总板。默认 summary 模式适合聊天展示；full 模式含完整 Shot 与提示词。
    需先调用 prepare_long_video_project。
    """
    try:
        project = long_video_service.get_project(project_id)
        if project is None:
            return _value_error("Project not found")
        markdown = render_storyboard_markdown(project, mode=mode)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "mode": _normalize_render_mode(mode),
            "markdown": markdown,
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("get_long_video_storyboard_markdown failed: %s", project_id)
        return _internal_error(str(exc))


class ConfirmLongVideoStoryboardInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID")


@tool("confirm_long_video_storyboard", args_schema=ConfirmLongVideoStoryboardInput)
def confirm_long_video_storyboard_tool(project_id: str) -> str:
    """
    用户确认分镜总板后调用，将项目状态设为 storyboard_confirmed，方可进入后续分镜图生成阶段。
    project_id 必须以 lv- 开头；聊天场景请优先使用 confirm_latest_long_video_storyboard。
    """
    try:
        if not _is_long_video_project_id(project_id):
            return _value_error(_INVALID_PROJECT_ID_MESSAGE)
        project = long_video_service.confirm_storyboard(project_id)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "storyboard_confirmed_at": project.storyboard_confirmed_at,
            "message": "分镜总板已确认",
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("confirm_long_video_storyboard failed: %s", project_id)
        return _internal_error(str(exc))


class ConfirmLatestLongVideoStoryboardInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description="可选。长视频项目 ID（lv- 开头）；不传则确认最近一个 storyboard_ready 项目",
    )


@tool("confirm_latest_long_video_storyboard", args_schema=ConfirmLatestLongVideoStoryboardInput)
def confirm_latest_long_video_storyboard_tool(project_id: Optional[str] = None) -> str:
    """
    确认最近一个待确认的长视频分镜总板。聊天中用户回复「确认」时优先使用此工具，无需传入 canvas_id 或 proj_ 开头 ID。
    若传入 project_id 且以 lv- 开头，则确认指定项目；否则自动查找最近 storyboard_ready 项目。
    """
    try:
        target_project_id: Optional[str] = None
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status(["storyboard_ready"])
            if latest is None:
                return _value_error("No storyboard_ready long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.confirm_storyboard(target_project_id)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "storyboard_confirmed_at": project.storyboard_confirmed_at,
            "message": "分镜总板已确认",
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("confirm_latest_long_video_storyboard failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class ConfirmLatestStoryboardBoardImageInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description=(
            "可选。长视频项目 ID（lv- 开头）；不传或非法则确认最近一个 "
            "storyboard_board_image_ready 项目"
        ),
    )


@tool("confirm_latest_storyboard_board_image", args_schema=ConfirmLatestStoryboardBoardImageInput)
def confirm_latest_storyboard_board_image_tool(project_id: Optional[str] = None) -> str:
    """
    用户确认 90s 总导演分镜故事板图后调用。确认后才允许生成 6 张 15s Sequence 分镜板图。
    若传入 project_id 且以 lv- 开头，则确认指定项目；否则自动查找最近 storyboard_board_image_ready 项目。
    """
    try:
        if _is_long_video_project_id(project_id):
            project = long_video_service.confirm_storyboard_board_image(str(project_id).strip())
        else:
            project = long_video_service.confirm_latest_storyboard_board_image()

        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "90s 总导演分镜故事板图已确认，可以开始生成 6 张 15s Sequence 分镜板图",
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("confirm_latest_storyboard_board_image failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoVisualAssetsInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description=(
            "可选。长视频项目 ID（lv- 开头）；不传或非法则使用最近一个 "
            "storyboard_confirmed 项目"
        ),
    )
    max_workers: Optional[int] = Field(
        default=None,
        description="可选。基础视觉资产并发数，默认读取 LONG_VIDEO_VISUAL_ASSET_CONCURRENCY",
    )


@tool("generate_long_video_visual_assets", args_schema=GenerateLongVideoVisualAssetsInput)
def generate_long_video_visual_assets_tool(
    project_id: Optional[str] = None,
    max_workers: Optional[int] = None,
) -> str:
    """
    为已确认文本分镜的 long-video 项目生成角色、场景、道具基础视觉资产。生成后必须等待用户确认基础资产。
    """
    try:
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status(["storyboard_confirmed"])
            if latest is None:
                return _value_error("No storyboard_confirmed long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.generate_visual_assets(target_project_id, max_workers=max_workers)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "基础视觉资产已生成，请用户确认角色、场景、道具参考图",
            "visual_assets": _visual_assets_payload(project),
            "image_urls": _visual_asset_image_urls(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_visual_assets failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class ConfirmLatestLongVideoVisualAssetsInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description="可选。长视频项目 ID（lv- 开头）；不传则确认最近一个 visual_assets_ready 项目",
    )


@tool("confirm_latest_long_video_visual_assets", args_schema=ConfirmLatestLongVideoVisualAssetsInput)
def confirm_latest_long_video_visual_assets_tool(project_id: Optional[str] = None) -> str:
    """
    用户确认基础视觉资产后调用。确认后才允许生成 90s 总导演视觉母板图。
    """
    try:
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status(["visual_assets_ready"])
            if latest is None:
                return _value_error("No visual_assets_ready long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.confirm_visual_assets(target_project_id)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "基础视觉资产已确认，可以生成 90s 总导演视觉母板图",
            "visual_assets": _visual_assets_payload(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("confirm_latest_long_video_visual_assets failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoStoryboardBoardImageInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description=(
            "可选。长视频项目 ID（lv- 开头）；不传或非法则使用最近一个 "
            "storyboard_confirmed 项目"
        ),
    )
    resolution: Optional[str] = Field(
        default=None,
        description="可选。总导演分镜故事板图清晰度/尺寸，例如 2K、4K、2048x1152；不传默认 2K",
    )
    force: bool = Field(
        default=False,
        description="是否强制重新生成。已有 ready 总图时默认不重生；用户明确要求重做/重试时使用 True",
    )


@tool("generate_long_video_storyboard_board_image", args_schema=GenerateLongVideoStoryboardBoardImageInput)
def generate_long_video_storyboard_board_image_tool(
    project_id: Optional[str] = None,
    resolution: Optional[str] = None,
    force: bool = False,
) -> str:
    """
    为已确认文本分镜的 long-video 项目生成 1 张 90s 总导演分镜故事板图。
    生成完成后项目停在 storyboard_board_image_ready，必须等待用户确认总图，不能自动生成 6 张 Sequence 分镜板图。
    """
    try:
        target_project_id: Optional[str] = None
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status([
                "visual_assets_confirmed",
                "storyboard_board_image_generating",
                "storyboard_board_image_ready",
            ])
            if latest is None:
                return _value_error("No visual_assets_confirmed, storyboard_board_image_generating, or storyboard_board_image_ready long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.generate_storyboard_board_image(
            target_project_id,
            resolution=resolution,
            force=force,
        )
        board_image = None
        image_resolution = None
        for asset in reversed(project.assets):
            if asset.asset_type == "storyboard_board_image" and asset.status == "ready":
                board_image = asset.url or asset.local_path
                image_resolution = resolution or None
                break

        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "90s 总导演分镜故事板图已生成，请用户确认总图",
            "storyboard_board_image": board_image,
            "image_url": board_image,
            "resolution": image_resolution or "2K",
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_storyboard_board_image failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoSequenceBoardImagesInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description="可选。长视频项目 ID（lv- 开头）；不传则使用最近 storyboard_board_image_confirmed 项目",
    )
    max_workers: Optional[int] = Field(
        default=None,
        description="可选。Sequence 分镜板图并发数，默认读取 LONG_VIDEO_SEQUENCE_BOARD_CONCURRENCY",
    )
    force: bool = Field(
        default=False,
        description="是否强制重新生成。默认 False；用户明确要求重做/重生/不满意时使用 True",
    )
    sequence_ids: Optional[List[str]] = Field(
        default=None,
        description="可选。只生成指定 Sequence，例如 ['S04'] 或 ['S01','S02']",
    )


@tool("generate_long_video_sequence_board_images", args_schema=GenerateLongVideoSequenceBoardImagesInput)
def generate_long_video_sequence_board_images_tool(
    project_id: Optional[str] = None,
    max_workers: Optional[int] = None,
    force: bool = False,
    sequence_ids: Optional[List[str]] = None,
) -> str:
    """
    基于已确认的 90s Visual Master Board、基础视觉资产和文本分镜，并发生成 6 张 15s Sequence 分镜板图。
    """
    try:
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status([
                "storyboard_board_image_confirmed",
                "sequence_board_images_ready",
            ])
            if latest is None:
                return _value_error("No storyboard_board_image_confirmed or sequence_board_images_ready long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.generate_sequence_board_images(
            target_project_id,
            max_workers=max_workers,
            force=force,
            sequence_ids=sequence_ids,
        )
        sequence_images = _sequence_board_images_payload(project)
        expected_count = 6
        if len(sequence_images) < expected_count:
            return _value_error(
                f"Sequence board images are not fully ready: ready_count={len(sequence_images)}/{expected_count}"
            )
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "6 张 15s Sequence 分镜板图已生成，请用户确认后再进入视频生成阶段",
            "sequence_board_images": sequence_images,
            "image_urls": _sequence_board_image_urls(project),
            "markdown": _sequence_board_images_markdown(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_sequence_board_images failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class ConfirmLatestLongVideoSequenceBoardImagesInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description="可选。长视频项目 ID（lv- 开头）；不传则确认最近 sequence_board_images_ready 项目",
    )


@tool("confirm_latest_long_video_sequence_board_images", args_schema=ConfirmLatestLongVideoSequenceBoardImagesInput)
def confirm_latest_long_video_sequence_board_images_tool(project_id: Optional[str] = None) -> str:
    """
    用户确认 6 张 15s Sequence 分镜板图后调用。确认后才允许进入视频生成阶段。
    """
    try:
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status(["sequence_board_images_ready"])
            if latest is None:
                return _value_error("No sequence_board_images_ready long-video project found")
            target_project_id = latest.project_id

        project = long_video_service.confirm_sequence_board_images(target_project_id)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "message": "15s Sequence 分镜板图已确认，可以进入视频生成阶段",
            "sequence_board_images": _sequence_board_images_payload(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("confirm_latest_long_video_sequence_board_images failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoVideoSegmentsInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description=(
            "可选。长视频项目 ID（lv- 开头）；不传则使用最近一个 "
            "sequence_board_images_confirmed 或 segments_ready 项目"
        ),
    )
    force: bool = Field(
        default=False,
        description="是否强制重新生成。默认 False；用户明确要求重生/重做某段时使用 True",
    )
    sequence_ids: Optional[List[str]] = Field(
        default=None,
        description="可选。只生成指定 Sequence，例如 ['S04'] 或 ['S01','S02']",
    )


@tool("generate_long_video_video_segments", args_schema=GenerateLongVideoVideoSegmentsInput)
def generate_long_video_video_segments_tool(
    project_id: Optional[str] = None,
    force: bool = False,
    sequence_ids: Optional[List[str]] = None,
) -> str:
    """
    用户确认 6 张 15s Sequence 分镜板图后，调用 long-video 专用流程生成 6 个 Seedance 视频片段。
    不要直接调用底层 tokenhub/volcano 视频工具。
    """
    try:
        if _is_long_video_project_id(project_id):
            target_project_id = str(project_id).strip()
        else:
            latest = long_video_service.get_latest_project_by_status([
                "sequence_board_images_confirmed",
                "segments_ready",
            ])
            if latest is None:
                return _value_error("No sequence_board_images_confirmed or segments_ready long-video project found")
            target_project_id = latest.project_id

        result = long_video_service.generate_video_segments(
            target_project_id,
            force=force,
            sequence_ids=sequence_ids,
        )
        project = result["project"]
        segments = _video_segments_payload(project)
        expected_count = result.get("expected_count", 6)
        ready_count = result.get("ready_count", len(segments))
        if ready_count < expected_count:
            return _tool_json({
                "success": False,
                "project_id": project.project_id,
                "status": project.status,
                "message": f"Video segments are not fully ready: ready_count={ready_count}/{expected_count}",
                "video_segments": segments,
                "video_urls": _video_segment_urls(project),
                "failed_assets": result.get("failed_assets", []),
                "markdown": _video_segments_markdown(project),
            })
        return _tool_json({
            "success": True,
            "project_id": project.project_id,
            "status": project.status,
            "message": "6 个视频片段已生成，请用户确认",
            "video_segments": segments,
            "video_urls": _video_segment_urls(project),
            "markdown": _video_segments_markdown(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_video_segments failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class RecoverLongVideoVideoSegmentInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID（lv- 开头）")
    sequence_id: str = Field(description="Sequence ID，例如 S01")
    task_id: str = Field(description="TokenHub Seedance task_id")
    force: bool = Field(default=False, description="是否即使已有同 task_id ready asset 也追加恢复")


@tool("recover_long_video_video_segment", args_schema=RecoverLongVideoVideoSegmentInput)
def recover_long_video_video_segment_tool(
    project_id: str,
    sequence_id: str,
    task_id: str,
    force: bool = False,
) -> str:
    """
    根据已有 TokenHub task_id 恢复单个 long-video Sequence 视频片段，不创建新 TokenHub 任务。
    """
    try:
        if not _is_long_video_project_id(project_id):
            return _value_error(_INVALID_PROJECT_ID_MESSAGE)
        result = long_video_service.recover_video_segment_from_tokenhub_task(
            project_id=project_id,
            sequence_id=sequence_id,
            task_id=task_id,
            force=force,
        )
        project = result["project"]
        return _tool_json({
            "success": result.get("success", False),
            "project_id": project.project_id,
            "status": project.status,
            "recovery_status": result.get("recovery_status"),
            "sequence_id": result.get("sequence_id"),
            "task_id": result.get("task_id"),
            "provider_status": result.get("provider_status"),
            "ready_count": result.get("ready_count"),
            "expected_count": result.get("expected_count"),
            "video_segments": result.get("video_segments", []),
            "video_urls": result.get("video_urls", []),
            "markdown": _video_segments_markdown(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("recover_long_video_video_segment failed: project_id=%s sequence_id=%s", project_id, sequence_id)
        return _internal_error(str(exc))


class RecoverLongVideoVideoSegmentsInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID（lv- 开头）")
    tasks: List[Dict[str, str]] = Field(description="任务映射列表，每项包含 sequence_id 和 task_id")
    force: bool = Field(default=False, description="是否即使已有同 task_id ready asset 也追加恢复")


@tool("recover_long_video_video_segments", args_schema=RecoverLongVideoVideoSegmentsInput)
def recover_long_video_video_segments_tool(
    project_id: str,
    tasks: List[Dict[str, str]],
    force: bool = False,
) -> str:
    """
    根据已有 TokenHub task_id 批量恢复 long-video Sequence 视频片段，不创建新 TokenHub 任务。
    """
    try:
        if not _is_long_video_project_id(project_id):
            return _value_error(_INVALID_PROJECT_ID_MESSAGE)
        result = long_video_service.recover_video_segments_from_tokenhub_tasks(
            project_id=project_id,
            task_mappings=tasks,
            force=force,
        )
        project = result["project"]
        return _tool_json({
            "success": True,
            "project_id": project.project_id,
            "status": project.status,
            "message": (
                "6 个视频片段已恢复"
                if project.status == "segments_ready"
                else f"Recovered {result.get('recovered_count', 0)} video segments, ready_count={result.get('ready_count', 0)}/{result.get('expected_count', 6)}"
            ),
            "recovered_count": result.get("recovered_count", 0),
            "pending_count": result.get("pending_count", 0),
            "failed_count": result.get("failed_count", 0),
            "skipped_count": result.get("skipped_count", 0),
            "ready_count": result.get("ready_count", 0),
            "expected_count": result.get("expected_count", 6),
            "video_segments": result.get("video_segments", []),
            "video_urls": result.get("video_urls", []),
            "errors": result.get("errors", []),
            "markdown": _video_segments_markdown(project),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("recover_long_video_video_segments failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class ComposeLongVideoFinalVideoInput(BaseModel):
    project_id: str = Field(description="长视频项目 ID（lv- 开头）")
    force: bool = Field(default=False, description="是否强制重新拼接。已有 final_video 时默认 False 返回已有结果")
    sequence_ids: Optional[List[str]] = Field(
        default=None,
        description="可选。只拼指定 Sequence，例如 ['S01','S02','S03']；默认拼 S01-S06",
    )


@tool("compose_long_video_final_video", args_schema=ComposeLongVideoFinalVideoInput)
def compose_long_video_final_video_tool(
    project_id: str,
    force: bool = False,
    sequence_ids: Optional[List[str]] = None,
) -> str:
    """
    将 long-video 项目的 ready video_segment 按 Sequence 顺序拼接为最终 90s 视频，并写回 final_video asset。
    long-video 项目必须使用本工具收口，不要直接调用通用 concatenate_videos。
    """
    try:
        if not _is_long_video_project_id(project_id):
            return _value_error(_INVALID_PROJECT_ID_MESSAGE)
        result = long_video_service.compose_final_video(
            project_id=project_id,
            force=force,
            sequence_ids=sequence_ids,
        )
        return _tool_json({
            "success": result.get("success", False),
            "project_id": result.get("project_id"),
            "status": result.get("status"),
            "message": (
                "Existing final video returned"
                if result.get("skipped_existing")
                else "90s final video composed successfully"
            ),
            "final_video_url": result.get("final_video_url"),
            "final_video_asset": result.get("final_video_asset"),
            "source_segments": result.get("source_segments", []),
            "skipped_existing": result.get("skipped_existing", False),
            "markdown": _final_video_markdown(result),
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("compose_long_video_final_video failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoStoryboardBoardPromptInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description="可选。长视频项目 ID（lv- 开头）；不传则使用最近 storyboard_confirmed 项目",
    )


@tool("generate_long_video_storyboard_board_prompt", args_schema=GenerateLongVideoStoryboardBoardPromptInput)
def generate_long_video_storyboard_board_prompt_tool(project_id: Optional[str] = None) -> str:
    """
    为已确认分镜的项目生成 1 张 90s 导演分镜故事板总图的图片提示词（不调用图片 API）。
    后续用于生成整板总览图，再据此生成 6 张 15s Sequence 分镜板图。
    """
    try:
        project = long_video_service.resolve_project_for_image_planning(
            project_id=project_id,
            allowed_statuses=["storyboard_confirmed", "storyboard_board_image_ready"],
            not_found_message="No storyboard_confirmed long-video project found",
        )
        board_image_prompt = long_video_service.build_storyboard_board_image_prompt(project)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "type": "storyboard_board_image",
            "message": "90s 导演分镜故事板总图提示词已生成",
            "board_image_prompt": board_image_prompt,
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_storyboard_board_prompt failed: project_id=%s", project_id)
        return _internal_error(str(exc))


class GenerateLongVideoSequenceBoardPromptsInput(BaseModel):
    project_id: Optional[str] = Field(
        default=None,
        description=(
            "可选。长视频项目 ID（lv- 开头）；不传则使用最近 storyboard_confirmed、"
            "storyboard_board_image_ready 或 storyboard_board_image_confirmed 项目。"
            "该工具只生成 prompt 预览，不执行图片生成。"
        ),
    )


@tool("generate_long_video_sequence_board_prompts", args_schema=GenerateLongVideoSequenceBoardPromptsInput)
def generate_long_video_sequence_board_prompts_tool(project_id: Optional[str] = None) -> str:
    """
    为已确认分镜的项目生成 6 张 15s Sequence 分镜板图的图片提示词列表（不调用图片 API）。
    每张 Sequence 分镜板图将用于后续 Seedance 图生视频生成对应 15s 片段；不要逐 Shot 生成分镜图。
    注意：真正执行 Sequence 分镜板图生成必须在 storyboard_board_image_confirmed 后进行。
    """
    try:
        project = long_video_service.resolve_project_for_image_planning(
            project_id=project_id,
            allowed_statuses=[
                "storyboard_confirmed",
                "storyboard_board_image_ready",
                "storyboard_board_image_confirmed",
            ],
            not_found_message=(
                "No storyboard_confirmed, storyboard_board_image_ready, or "
                "storyboard_board_image_confirmed long-video project found"
            ),
        )
        sequence_board_prompts = long_video_service.build_sequence_board_prompts(project)
        return _tool_json({
            "project_id": project.project_id,
            "status": project.status,
            "type": "sequence_board_images",
            "message": f"{len(sequence_board_prompts)} 张 15s Sequence 分镜板提示词已生成",
            "execution_gate": (
                "真正生成 Sequence 分镜板图前，项目状态必须是 "
                "storyboard_board_image_confirmed；storyboard_board_image_ready 时必须等待用户确认总板图。"
            ),
            "sequence_board_prompts": sequence_board_prompts,
        })
    except ValueError as exc:
        return _value_error(str(exc))
    except Exception as exc:
        logger.exception("generate_long_video_sequence_board_prompts failed: project_id=%s", project_id)
        return _internal_error(str(exc))
