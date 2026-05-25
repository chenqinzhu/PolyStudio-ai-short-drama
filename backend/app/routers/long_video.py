import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.schemas.long_video import (
    CreateLongVideoProjectRequest,
    LongVideoActionResponse,
    LongVideoProject,
    PrepareLongVideoProjectRequest,
)
from app.services.long_video_markdown_renderer import render_storyboard_markdown
from app.services.long_video_service import long_video_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/long-video", tags=["long-video"])


class RecoverVideoSegmentRequest(BaseModel):
    sequence_id: str = Field(description="Sequence ID，例如 S01")
    task_id: str = Field(description="TokenHub Seedance task_id")
    force: bool = Field(default=False, description="是否即使已有同 task_id ready asset 也追加恢复")


class RecoverVideoSegmentsRequest(BaseModel):
    tasks: List[RecoverVideoSegmentRequest] = Field(default_factory=list)
    force: bool = Field(default=False, description="是否即使已有同 task_id ready asset 也追加恢复")


def _visual_assets_payload(project: LongVideoProject):
    return {
        key: [asset.model_dump(mode="json") for asset in assets]
        for key, assets in long_video_service.get_ready_visual_assets(project).items()
    }


def _sequence_board_images_payload(project: LongVideoProject):
    return [
        asset.model_dump(mode="json")
        for asset in long_video_service.get_ready_sequence_board_images(project)
    ]


def _sequence_board_image_urls(project: LongVideoProject) -> List[str]:
    urls: List[str] = []
    for asset in long_video_service.get_ready_sequence_board_images(project):
        url = asset.url or asset.local_path
        if url:
            urls.append(url)
    return urls


def _sequence_board_images_markdown(project: LongVideoProject) -> str:
    ready_assets = long_video_service.get_ready_sequence_board_images(project)
    expected_count = 6
    sequence_lookup = {
        sequence.sequence_id: sequence
        for sequence in (project.board.sequences[:6] if project.board else [])
    }
    is_complete = len(ready_assets) >= expected_count
    if is_complete:
        lines = ["🎬 6 张 15s Sequence 分镜板图已生成", ""]
    else:
        lines = [f"⚠️ Sequence 分镜板图未完全就绪：ready_count={len(ready_assets)}/{expected_count}", ""]
    for asset in ready_assets:
        sequence = sequence_lookup.get(asset.related_sequence_id or "")
        title = sequence.title if sequence else ""
        time_range = sequence.time_range if sequence else ""
        url = asset.url or asset.local_path
        lines.append(f"**{asset.related_sequence_id}｜{time_range}｜{title}**")
        lines.append(f"![{asset.related_sequence_id} Sequence Board]({url})")
        lines.append("")
    if is_complete:
        lines.append("请确认这 6 张 Sequence 分镜板图是否可以作为 Seedance 视频生成依据。")
    else:
        lines.append("请先修复 StoryboardBoard，确保包含 S01-S06 六个 Sequence。")
    return "\n".join(lines)


def _video_segments_payload(project: LongVideoProject) -> List[dict]:
    return [
        {
            "sequence_id": asset.related_sequence_id,
            "url": asset.url or asset.local_path,
            "asset_id": asset.asset_id,
            "task_id": asset.task_id or asset.metadata_json.get("task_id"),
            "status": asset.status,
            "provider": asset.provider,
            "model": asset.model,
        }
        for asset in long_video_service.get_ready_video_segments(project)
    ]


def _video_segment_urls(project: LongVideoProject) -> List[str]:
    return [
        asset.url or asset.local_path
        for asset in long_video_service.get_ready_video_segments(project)
        if asset.url or asset.local_path
    ]


def _parse_statuses(statuses: Optional[str]) -> Optional[List[str]]:
    if not statuses:
        return None
    values = [item.strip() for item in statuses.split(",") if item.strip()]
    return values or None


def _parse_sequence_ids(sequence_ids: Optional[str]) -> Optional[List[str]]:
    if not sequence_ids:
        return None
    values = [item.strip() for item in sequence_ids.split(",") if item.strip()]
    return values or None


@router.post("/projects", response_model=LongVideoActionResponse)
async def create_project(req: CreateLongVideoProjectRequest):
    try:
        project = long_video_service.create_project(req)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="长视频项目已创建",
            data={"project": project.model_dump(mode="json")},
        )
    except Exception:
        logger.exception("Failed to create long video project")
        raise HTTPException(status_code=500, detail="创建长视频项目失败")


@router.get("/projects")
async def list_projects(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
    summary: bool = False,
):
    try:
        status_list = _parse_statuses(statuses)
        if summary:
            items = long_video_service.list_project_summaries(
                status=status,
                statuses=status_list,
                limit=limit,
                offset=offset,
            )
            return {
                "success": True,
                "items": items,
                "count": len(items),
                "limit": max(1, min(100, limit)),
                "offset": max(0, offset),
            }
        return long_video_service.list_projects(
            status=status,
            statuses=status_list,
            limit=limit,
            offset=offset,
        )
    except Exception:
        logger.exception("Failed to list long video projects")
        raise HTTPException(status_code=500, detail="查询长视频项目列表失败")


@router.get("/projects/summary")
async def list_project_summaries(
    status: Optional[str] = None,
    statuses: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
):
    try:
        items = long_video_service.list_project_summaries(
            status=status,
            statuses=_parse_statuses(statuses),
            limit=limit,
            offset=offset,
        )
        return {
            "success": True,
            "items": items,
            "count": len(items),
            "limit": max(1, min(100, limit)),
            "offset": max(0, offset),
        }
    except Exception:
        logger.exception("Failed to list long video project summaries")
        raise HTTPException(status_code=500, detail="查询长视频项目摘要失败")


@router.get("/projects/{project_id}", response_model=LongVideoProject)
async def get_project(project_id: str):
    try:
        project = long_video_service.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="长视频项目不存在")
        return project
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to get long video project: %s", project_id)
        raise HTTPException(status_code=500, detail="查询长视频项目失败")


@router.get("/projects/{project_id}/video-segments/{sequence_id}/debug-request")
async def get_video_segment_debug_request(project_id: str, sequence_id: str):
    try:
        return {
            "success": True,
            **long_video_service.get_video_segment_debug_request(project_id, sequence_id),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception(
            "Failed to get video segment debug request: project_id=%s sequence_id=%s",
            project_id,
            sequence_id,
        )
        raise HTTPException(status_code=500, detail="查询视频片段调试请求失败")


@router.get("/projects/{project_id}/sequence-continuity-plan")
async def get_sequence_continuity_plan(project_id: str):
    try:
        return {
            "success": True,
            **long_video_service.get_sequence_continuity_plan(project_id),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to get sequence continuity plan: %s", project_id)
        raise HTTPException(status_code=500, detail="查询 Sequence 连续性计划失败")


@router.get("/projects/{project_id}/video-segment-plan")
async def get_video_segment_plan(project_id: str, sequence_id: Optional[str] = None):
    try:
        return {
            "success": True,
            **long_video_service.get_video_segment_plan(project_id, sequence_id=sequence_id),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception(
            "Failed to get video segment plan: project_id=%s sequence_id=%s",
            project_id,
            sequence_id,
        )
        raise HTTPException(status_code=500, detail="预览视频片段计划失败")


@router.post("/projects/{project_id}/prepare", response_model=LongVideoActionResponse)
async def prepare_project(project_id: str, req: PrepareLongVideoProjectRequest):
    try:
        project = long_video_service.prepare_project(project_id, req)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="90s 分镜总板已准备完成",
            data={
                "project": project.model_dump(mode="json"),
                "metadata": long_video_service.get_prepare_metadata(project.project_id),
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to prepare long video project: %s", project_id)
        raise HTTPException(status_code=500, detail="准备长视频分镜总板失败")


@router.get("/projects/{project_id}/storyboard-markdown", response_model=LongVideoActionResponse)
async def get_storyboard_markdown(project_id: str, mode: str = "full"):
    try:
        project = long_video_service.get_project(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="长视频项目不存在")
        markdown = render_storyboard_markdown(project, mode=mode)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="分镜总板 Markdown 已生成",
            data={"markdown": markdown},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to render storyboard markdown: %s", project_id)
        raise HTTPException(status_code=500, detail="生成分镜总板 Markdown 失败")


@router.get("/projects/{project_id}/sequence-board-plan")
async def preview_sequence_board_plan(project_id: str, sequence_id: Optional[str] = None):
    try:
        plan = long_video_service.preview_sequence_board_plan(
            project_id,
            sequence_id=sequence_id,
        )
        return {
            "success": True,
            **plan,
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to preview sequence board plan: %s", project_id)
        raise HTTPException(status_code=500, detail="预览 Sequence 分镜板图计划失败")


@router.post("/projects/{project_id}/confirm-storyboard", response_model=LongVideoActionResponse)
async def confirm_storyboard(project_id: str):
    try:
        project = long_video_service.confirm_storyboard(project_id)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="分镜总板已确认",
            data={"project": project.model_dump(mode="json")},
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to confirm storyboard: %s", project_id)
        raise HTTPException(status_code=500, detail="确认分镜总板失败")


@router.post("/projects/{project_id}/generate-visual-assets", response_model=LongVideoActionResponse)
async def generate_visual_assets(project_id: str, max_workers: Optional[int] = None):
    try:
        project = long_video_service.generate_visual_assets(project_id, max_workers=max_workers)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="基础视觉资产已生成，请确认角色、场景、道具参考图后再生成 90s 总导演视觉母板图",
            data={
                "project": project.model_dump(mode="json"),
                "visual_assets": _visual_assets_payload(project),
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to generate visual assets: %s", project_id)
        raise HTTPException(status_code=500, detail="生成基础视觉资产失败")


@router.post("/projects/{project_id}/confirm-visual-assets", response_model=LongVideoActionResponse)
async def confirm_visual_assets(project_id: str):
    try:
        project = long_video_service.confirm_visual_assets(project_id)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="基础视觉资产已确认，可以生成 90s 总导演视觉母板图",
            data={
                "project": project.model_dump(mode="json"),
                "visual_assets": _visual_assets_payload(project),
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to confirm visual assets: %s", project_id)
        raise HTTPException(status_code=500, detail="确认基础视觉资产失败")


@router.post("/projects/{project_id}/generate-storyboard-board-image", response_model=LongVideoActionResponse)
async def generate_storyboard_board_image(
    project_id: str,
    resolution: Optional[str] = None,
    force: bool = False,
):
    try:
        project = long_video_service.generate_storyboard_board_image(
            project_id,
            resolution=resolution,
            force=force,
        )
        board_image = None
        for asset in reversed(project.assets):
            if asset.asset_type == "storyboard_board_image" and asset.status == "ready":
                board_image = asset.url or asset.local_path
                break

        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="90s 总导演分镜故事板图已生成，请确认总图后再生成 6 张 Sequence 分镜板图",
            data={
                "project": project.model_dump(mode="json"),
                "storyboard_board_image": board_image,
                "image_url": board_image,
                "resolution": resolution or "2K",
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to generate storyboard board image: %s", project_id)
        raise HTTPException(status_code=500, detail="生成 90s 总导演分镜故事板图失败")


@router.post("/projects/{project_id}/confirm-storyboard-board-image", response_model=LongVideoActionResponse)
async def confirm_storyboard_board_image(project_id: str):
    try:
        project = long_video_service.confirm_storyboard_board_image(project_id)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="90s 总导演分镜故事板图已确认，可以开始生成 6 张 15s Sequence 分镜板图",
            data={"project": project.model_dump(mode="json")},
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to confirm storyboard board image: %s", project_id)
        raise HTTPException(status_code=500, detail="确认 90s 总导演分镜故事板图失败")


@router.post("/projects/{project_id}/generate-sequence-board-images", response_model=LongVideoActionResponse)
async def generate_sequence_board_images(
    project_id: str,
    max_workers: Optional[int] = None,
    force: bool = False,
    sequence_ids: Optional[str] = None,
):
    try:
        project = long_video_service.generate_sequence_board_images(
            project_id,
            max_workers=max_workers,
            force=force,
            sequence_ids=_parse_sequence_ids(sequence_ids),
        )
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="6 张 15s Sequence 分镜板图已生成，请确认后再生成视频片段",
            data={
                "project": project.model_dump(mode="json"),
                "sequence_board_images": _sequence_board_images_payload(project),
                "image_urls": _sequence_board_image_urls(project),
                "markdown": _sequence_board_images_markdown(project),
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to generate sequence board images: %s", project_id)
        raise HTTPException(status_code=500, detail="生成 15s Sequence 分镜板图失败")


@router.post("/projects/{project_id}/confirm-sequence-board-images", response_model=LongVideoActionResponse)
async def confirm_sequence_board_images(project_id: str):
    try:
        project = long_video_service.confirm_sequence_board_images(project_id)
        return LongVideoActionResponse(
            success=True,
            project_id=project.project_id,
            status=project.status,
            message="15s Sequence 分镜板图已确认，可以进入视频生成阶段",
            data={
                "project": project.model_dump(mode="json"),
                "sequence_board_images": _sequence_board_images_payload(project),
                "image_urls": _sequence_board_image_urls(project),
                "markdown": _sequence_board_images_markdown(project),
            },
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to confirm sequence board images: %s", project_id)
        raise HTTPException(status_code=500, detail="确认 15s Sequence 分镜板图失败")


@router.post("/projects/{project_id}/generate-video-segments")
async def generate_video_segments(
    project_id: str,
    force: bool = False,
    sequence_ids: Optional[str] = None,
):
    try:
        result = long_video_service.generate_video_segments(
            project_id,
            force=force,
            sequence_ids=_parse_sequence_ids(sequence_ids),
        )
        project = result["project"]
        video_segments = _video_segments_payload(project)
        video_urls = _video_segment_urls(project)
        expected_count = result.get("expected_count", 6)
        ready_count = result.get("ready_count", len(video_segments))
        success = ready_count >= expected_count and project.status == "segments_ready"
        message = (
            "6 个视频片段已生成，请用户确认"
            if success
            else f"Video segments are not fully ready: ready_count={ready_count}/{expected_count}"
        )
        return {
            "success": success,
            "project_id": project.project_id,
            "status": project.status,
            "message": message,
            "video_segments": video_segments,
            "video_urls": video_urls,
            "ready_count": ready_count,
            "expected_count": expected_count,
            "failed_assets": result.get("failed_assets", []),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to generate video segments: %s", project_id)
        raise HTTPException(status_code=500, detail="生成 Sequence 视频片段失败")


@router.post("/projects/{project_id}/recover-video-segment")
async def recover_video_segment(project_id: str, req: RecoverVideoSegmentRequest):
    try:
        result = long_video_service.recover_video_segment_from_tokenhub_task(
            project_id=project_id,
            sequence_id=req.sequence_id,
            task_id=req.task_id,
            force=req.force,
        )
        project = result["project"]
        ready_count = result.get("ready_count", 0)
        expected_count = result.get("expected_count", 6)
        message = (
            "Recovered video segment"
            if result.get("recovery_status") in {"recovered", "skipped"}
            else f"TokenHub task is not ready: status={result.get('provider_status')}"
        )
        if project.status != "segments_ready":
            message = f"{message}, ready_count={ready_count}/{expected_count}"
        return {
            "success": result.get("success", False),
            "project_id": project.project_id,
            "status": project.status,
            "message": message,
            "recovery_status": result.get("recovery_status"),
            "sequence_id": result.get("sequence_id"),
            "task_id": result.get("task_id"),
            "provider_status": result.get("provider_status"),
            "ready_count": ready_count,
            "expected_count": expected_count,
            "video_segments": result.get("video_segments", []),
            "video_urls": result.get("video_urls", []),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to recover video segment: %s", project_id)
        raise HTTPException(status_code=500, detail="恢复 Sequence 视频片段失败")


@router.post("/projects/{project_id}/recover-video-segments")
async def recover_video_segments(project_id: str, req: RecoverVideoSegmentsRequest):
    try:
        task_mappings = [
            {"sequence_id": item.sequence_id, "task_id": item.task_id}
            for item in req.tasks
        ]
        result = long_video_service.recover_video_segments_from_tokenhub_tasks(
            project_id=project_id,
            task_mappings=task_mappings,
            force=req.force,
        )
        project = result["project"]
        ready_count = result.get("ready_count", 0)
        expected_count = result.get("expected_count", 6)
        message = (
            "Recovered 6 video segments"
            if project.status == "segments_ready"
            else f"Recovered {result.get('recovered_count', 0)} video segments, ready_count={ready_count}/{expected_count}"
        )
        return {
            "success": True,
            "project_id": project.project_id,
            "status": project.status,
            "message": message,
            "recovered_count": result.get("recovered_count", 0),
            "pending_count": result.get("pending_count", 0),
            "failed_count": result.get("failed_count", 0),
            "skipped_count": result.get("skipped_count", 0),
            "ready_count": ready_count,
            "expected_count": expected_count,
            "video_segments": result.get("video_segments", []),
            "video_urls": result.get("video_urls", []),
            "errors": result.get("errors", []),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to recover video segments: %s", project_id)
        raise HTTPException(status_code=500, detail="批量恢复 Sequence 视频片段失败")


@router.post("/projects/{project_id}/compose-final-video")
async def compose_final_video(
    project_id: str,
    force: bool = False,
    sequence_ids: Optional[str] = None,
):
    try:
        result = long_video_service.compose_final_video(
            project_id=project_id,
            force=force,
            sequence_ids=_parse_sequence_ids(sequence_ids),
        )
        return {
            "success": result.get("success", False),
            "project_id": result.get("project_id"),
            "status": result.get("status"),
            "message": (
                "90s final video composed successfully"
                if not result.get("skipped_existing")
                else "Existing final video returned"
            ),
            "final_video_url": result.get("final_video_url"),
            "final_video_asset": result.get("final_video_asset"),
            "source_segments": result.get("source_segments", []),
            "skipped_existing": result.get("skipped_existing", False),
        }
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message.lower() else 400
        raise HTTPException(status_code=status_code, detail=message)
    except Exception:
        logger.exception("Failed to compose final video: %s", project_id)
        raise HTTPException(status_code=500, detail="合成 long-video 最终视频失败")
