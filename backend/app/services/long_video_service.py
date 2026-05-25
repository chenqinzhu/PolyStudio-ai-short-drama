import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.schemas.long_video import (
    BoardNotes,
    CharacterBible,
    CharacterViewPrompt,
    CreateLongVideoProjectRequest,
    DialogueCue,
    GeneratedAsset,
    LongVideoProject,
    PrepareLongVideoProjectRequest,
    ProjectInfo,
    PropBible,
    SceneBible,
    SeedanceSegmentPlan,
    Sequence,
    SequenceBeat,
    Shot,
    ShotPrompt,
    StoryboardBoard,
    StoryboardVersion,
)
from app.services.image_generation_service import edit_image, generate_image, get_image_generation_provider
from app.services.long_video_reference_policy import (
    REFERENCE_POLICY_SEQUENCE_BOARD,
    REFERENCE_POLICY_VISUAL_ASSET_GENERATION,
    get_sequence_board_generation_references,
    get_sequence_video_generation_references,
    get_sequence_video_reference_metadata,
    get_visual_asset_generation_references,
)
from app.services.long_video_storyboard_generator import long_video_storyboard_generator
from app.tools.video_concatenation import concatenate_videos
from app.tools.tokenhub_seedance_generation import (
    FAILED_STATUSES,
    RUNNING_STATUSES,
    SUCCESS_STATUSES,
    classify_tokenhub_error,
    extract_tokenhub_last_frame_url,
    extract_tokenhub_video_url,
    generate_tokenhub_seedance_video,
    get_tokenhub_seedance_config,
    get_tokenhub_seedance_video_task,
    normalize_tokenhub_input_mode,
    normalize_tokenhub_status,
)

logger = logging.getLogger(__name__)


def _get_long_video_resolution(env_name: str, legacy_env_name: Optional[str] = None) -> str:
    value = (
        os.getenv(env_name)
        or (os.getenv(legacy_env_name) if legacy_env_name else None)
        or os.getenv("LONG_VIDEO_IMAGE_RESOLUTION")
        or "2K"
    ).strip()
    return value.upper() if value.lower().endswith("k") else value


LONG_VIDEO_STORYBOARD_BOARD_IMAGE_SIZE = os.getenv(
    "LONG_VIDEO_STORYBOARD_BOARD_IMAGE_SIZE",
    "2048x1152",
).strip()
LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO = os.getenv(
    "LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO",
    "16:9",
).strip()
LONG_VIDEO_VISUAL_ASSET_RESOLUTION = _get_long_video_resolution(
    "LONG_VIDEO_VISUAL_ASSET_RESOLUTION",
    "LONG_VIDEO_VISUAL_ASSET_IMAGE_RESOLUTION",
)
LONG_VIDEO_STORYBOARD_BOARD_RESOLUTION = _get_long_video_resolution(
    "LONG_VIDEO_STORYBOARD_BOARD_RESOLUTION",
    "LONG_VIDEO_STORYBOARD_BOARD_IMAGE_RESOLUTION",
)
LONG_VIDEO_SEQUENCE_BOARD_RESOLUTION = _get_long_video_resolution(
    "LONG_VIDEO_SEQUENCE_BOARD_RESOLUTION",
    "LONG_VIDEO_SEQUENCE_BOARD_IMAGE_RESOLUTION",
)


def get_long_video_video_provider() -> str:
    return (
        os.getenv("LONG_VIDEO_VIDEO_PROVIDER")
        or os.getenv("VIDEO_GENERATION_PROVIDER")
        or "tokenhub_seedance"
    ).strip().lower()


def get_long_video_seedance_input_mode() -> str:
    return normalize_tokenhub_input_mode(os.getenv("LONG_VIDEO_SEEDANCE_INPUT_MODE") or "reference_only")


def _parse_bounded_int(value: Optional[object], default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _parse_bool_env(value: Optional[str], default: bool = False) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


class LongVideoService:
    def __init__(self) -> None:
        self.base_dir = Path(__file__).parent.parent.parent
        self.storage_dir = self.base_dir / "storage"
        self.projects_file = self.storage_dir / "long_video_projects.json"
        self.last_prepare_metadata: Dict[str, dict] = {}
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_projects_file()

    def _now(self) -> str:
        return datetime.now().isoformat()

    def _ensure_projects_file(self) -> None:
        if not self.projects_file.exists():
            self._write_raw_projects({})

    def _write_raw_projects(self, data: Dict[str, dict]) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = self.projects_file.with_suffix(".json.tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_file, self.projects_file)

    def _load_projects(self) -> Dict[str, LongVideoProject]:
        if not self.projects_file.exists():
            self._ensure_projects_file()
            return {}

        try:
            if self.projects_file.stat().st_size == 0:
                return {}

            with open(self.projects_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                logger.warning("Long video projects file root is not a dict")
                return {}

            projects: Dict[str, LongVideoProject] = {}
            for project_id, payload in data.items():
                try:
                    projects[project_id] = LongVideoProject.model_validate(payload)
                except Exception:
                    logger.exception("Failed to parse long video project: %s", project_id)

            return projects
        except json.JSONDecodeError:
            logger.exception("Long video projects JSON is corrupted")
            return {}
        except Exception:
            logger.exception("Failed to load long video projects")
            return {}

    def _save_projects(self, projects: Dict[str, LongVideoProject]) -> None:
        data = {
            project_id: project.model_dump(mode="json")
            for project_id, project in projects.items()
        }
        self._write_raw_projects(data)

    def list_projects(
        self,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[LongVideoProject]:
        projects = self._load_projects()
        filtered = self._filter_projects_by_status(projects.values(), status=status, statuses=statuses)
        sorted_projects = sorted(
            filtered,
            key=lambda project: project.updated_at or project.created_at or "",
            reverse=True,
        )
        return sorted_projects[self._normalize_offset(offset): self._normalize_offset(offset) + self._normalize_limit(limit)]

    def list_project_summaries(
        self,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[dict]:
        projects = self._load_projects()
        filtered = self._filter_projects_by_status(projects.values(), status=status, statuses=statuses)
        sorted_projects = sorted(
            filtered,
            key=lambda project: project.updated_at or project.created_at or "",
            reverse=True,
        )
        start = self._normalize_offset(offset)
        end = start + self._normalize_limit(limit)
        return [
            self._build_project_summary(project)
            for project in sorted_projects[start:end]
        ]

    def _filter_projects_by_status(
        self,
        projects,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
    ) -> List[LongVideoProject]:
        active_statuses = [item for item in (statuses or []) if item]
        if active_statuses:
            status_set = set(active_statuses)
            return [project for project in projects if project.status in status_set]
        if status:
            return [project for project in projects if project.status == status]
        return list(projects)

    def _normalize_limit(self, limit: int) -> int:
        return _parse_bounded_int(limit, 20, 1, 100)

    def _normalize_offset(self, offset: int) -> int:
        return max(0, _parse_bounded_int(offset, 0, 0, 1_000_000))

    def _build_project_summary(self, project: LongVideoProject) -> dict:
        info = project.board.project_info if project.board else None
        asset_counts: Dict[str, int] = {}
        ready_asset_counts: Dict[str, int] = {}
        failed_asset_count = 0
        latest_storyboard_board_image = None
        latest_updated_asset_type = None
        latest_asset_updated_at = ""

        for asset in project.assets:
            asset_counts[asset.asset_type] = asset_counts.get(asset.asset_type, 0) + 1
            if asset.status == "ready":
                ready_asset_counts[asset.asset_type] = ready_asset_counts.get(asset.asset_type, 0) + 1
            if asset.status == "failed":
                failed_asset_count += 1
            if (
                asset.asset_type == "storyboard_board_image"
                and asset.status == "ready"
                and (asset.url or asset.local_path)
            ):
                latest_storyboard_board_image = asset.url or asset.local_path
            if (asset.updated_at or asset.created_at or "") >= latest_asset_updated_at:
                latest_asset_updated_at = asset.updated_at or asset.created_at or ""
                latest_updated_asset_type = asset.asset_type

        return {
            "project_id": project.project_id,
            "status": project.status,
            "title": info.project_title if info else "",
            "genre": info.genre if info else "",
            "total_duration_sec": info.total_duration if info else project.requested_total_duration,
            "aspect_ratio": info.aspect_ratio if info else project.requested_aspect_ratio,
            "current_version": project.current_version,
            "created_at": project.created_at,
            "updated_at": project.updated_at,
            "asset_counts": asset_counts,
            "ready_asset_counts": ready_asset_counts,
            "failed_asset_count": failed_asset_count,
            "latest_storyboard_board_image": latest_storyboard_board_image,
            "latest_updated_asset_type": latest_updated_asset_type,
        }

    def get_project(self, project_id: str) -> Optional[LongVideoProject]:
        projects = self._load_projects()
        return projects.get(project_id)

    def get_video_segment_debug_request(self, project_id: str, sequence_id: str) -> Dict[str, Any]:
        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Project not found")
        normalized_sequence_id = str(sequence_id or "").strip()
        matched_assets = [
            asset
            for asset in project.assets
            if asset.asset_type == "video_segment"
            and asset.related_sequence_id == normalized_sequence_id
            and asset.metadata_json.get("debug_request_path")
        ]
        if not matched_assets:
            raise ValueError(f"Debug request not found for sequence_id={normalized_sequence_id}")
        matched_assets.sort(key=lambda asset: asset.updated_at or asset.created_at or "", reverse=True)
        asset = matched_assets[0]
        debug_request_path = str(asset.metadata_json.get("debug_request_path") or "")
        path = Path(debug_request_path)
        if not path.is_absolute():
            path = self.base_dir / path
        resolved_path = path.resolve()
        storage_root = self.storage_dir.resolve()
        if not str(resolved_path).startswith(str(storage_root)):
            raise ValueError("Debug request path is outside backend storage")
        if not resolved_path.exists():
            raise ValueError(f"Debug request file not found: {debug_request_path}")
        with open(resolved_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return {
            "project_id": project.project_id,
            "sequence_id": normalized_sequence_id,
            "asset_id": asset.asset_id,
            "asset_status": asset.status,
            "task_id": asset.task_id or asset.metadata_json.get("task_id"),
            "debug_request_path": str(resolved_path),
            "payload": payload,
        }

    def get_sequence_continuity_plan(self, project_id: str) -> Dict[str, Any]:
        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        board = project.board
        sequences = list(board.sequences or [])[:6]
        sequence_items: List[Dict[str, Any]] = []
        bridges: List[Dict[str, Any]] = []

        for index, sequence in enumerate(sequences):
            previous_sequence = sequences[index - 1] if index > 0 else None
            next_sequence = sequences[index + 1] if index + 1 < len(sequences) else None
            start_info = self._extract_sequence_continuity_state(sequence, "start")
            end_info = self._extract_sequence_continuity_state(sequence, "end")
            start_state = start_info["state"]
            end_state = end_info["state"]
            reference_items = get_sequence_video_generation_references(project, sequence.sequence_id)
            missing_reference_kinds = self._missing_video_reference_kinds(reference_items)
            risk = self._score_sequence_continuity_risk(
                sequence=sequence,
                next_sequence=next_sequence,
                start_state=start_state,
                end_state=end_state,
                missing_reference_kinds=missing_reference_kinds,
            )
            recommended_refs = [
                "current_sequence_board",
                "character_refs",
                "scene_refs",
                "prop_refs",
                "next_bridge_frame_if_available",
            ]
            if missing_reference_kinds:
                recommended_refs.append("text_continuity_context")

            sequence_items.append({
                "sequence_id": sequence.sequence_id,
                "title": sequence.title,
                "time_range": sequence.time_range or self._format_time_range(sequence.start_sec, sequence.end_sec),
                "start_state": start_state,
                "end_state": end_state,
                "previous_context": self._build_clean_previous_context(previous_sequence),
                "next_bridge": self._build_clean_next_bridge(sequence, next_sequence),
                "continuity_risk": risk["level"],
                "risk_reasons": risk["reasons"],
                "raw_start_source": start_info["source"],
                "raw_end_source": end_info["source"],
                "cleaning_removed_template_text": bool(start_info["removed_template"] or end_info["removed_template"]),
                "recommended_video_references": recommended_refs,
                "reference_debug": reference_items,
                "missing_reference_kinds": missing_reference_kinds,
            })

            if next_sequence is not None:
                next_start_info = self._extract_sequence_continuity_state(next_sequence, "start")
                bridge_state = self._build_sequence_bridge_state(sequence, next_sequence)
                bridge_too_generic = self._is_generic_bridge_state(bridge_state)
                should_generate_bridge_frame = (
                    risk["level"] in {"medium", "high"}
                    or bridge_too_generic
                    or _parse_bool_env(os.getenv("LONG_VIDEO_FORCE_BRIDGE_FRAME"), False)
                )
                bridges.append({
                    "bridge_id": f"{sequence.sequence_id}_to_{next_sequence.sequence_id}",
                    "from_sequence_id": sequence.sequence_id,
                    "to_sequence_id": next_sequence.sequence_id,
                    "bridge_state": bridge_state,
                    "from_end_state_clean": end_state,
                    "to_start_state_clean": next_start_info["state"],
                    "risk_reasons": risk["reasons"],
                    "should_generate_bridge_frame": should_generate_bridge_frame,
                    "bridge_frame_prompt": self._build_bridge_frame_prompt(sequence, next_sequence, bridge_state),
                })

        return {
            "project_id": project.project_id,
            "status": project.status,
            "use_90s_master_for_video": False,
            "reason": (
                "90s Master Board is useful for generating Sequence Boards, but may distract single-segment video generation. "
                "For video generation, prefer current sequence board + character/scene/prop refs + bridge frame. "
                "If bridge frame does not exist, use text continuity only."
            ),
            "sequences": sequence_items,
            "bridges": bridges,
        }

    def get_video_segment_plan(
        self,
        project_id: str,
        sequence_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        sequences = list(project.board.sequences or [])[:6]
        if sequence_id:
            normalized_sequence_id = str(sequence_id).strip()
            matched = [
                sequence
                for sequence in sequences
                if sequence.sequence_id == normalized_sequence_id
            ]
            if not matched:
                raise ValueError(f"Sequence not found: {normalized_sequence_id}")
            return self._build_video_segment_plan_item(project, matched[0])

        return {
            "project_id": project.project_id,
            "status": project.status,
            "items": [
                self._build_video_segment_plan_item(project, sequence)
                for sequence in sequences
            ],
        }

    def _build_video_segment_plan_item(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> Dict[str, Any]:
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        board = project.board
        sequence_index = self._get_sequence_index(board, sequence)
        previous_sequence = board.sequences[sequence_index - 1] if sequence_index > 0 else None
        next_sequence = board.sequences[sequence_index + 1] if sequence_index + 1 < len(board.sequences or []) else None
        start_info = self._extract_sequence_continuity_state(sequence, "start")
        end_info = self._extract_sequence_continuity_state(sequence, "end")
        refs = self._get_video_segment_reference_images(project, sequence)
        missing_reference_kinds = self._missing_video_reference_kinds(
            get_sequence_video_generation_references(project, sequence.sequence_id)
        )
        continuity_risk = self._score_sequence_continuity_risk(
            sequence=sequence,
            next_sequence=next_sequence,
            start_state=start_info["state"],
            end_state=end_info["state"],
            missing_reference_kinds=missing_reference_kinds,
        )
        timeline_beats = self.build_sequence_timeline_action_script(
            sequence,
            board,
            duration_sec=sequence.duration_sec,
        )
        audio_plan = self.build_sequence_audio_dialogue_plan(sequence, board, timeline_beats)
        prompt = self.build_sequence_seedance_video_prompt(project, sequence)
        prompt_metadata = self.build_sequence_seedance_video_prompt_metadata(project, sequence)
        prompt_lower = prompt.lower()
        dirty_template_phrases = (
            "use this storyboard image as the first frame",
            "maintain character identity",
            "prevent extra limbs",
            "prevent weapon disappearing",
        )
        fixed_timeline_phrases = (
            "Every 2 seconds",
            "0.0-2.0s\n2.0-4.0s\n4.0-6.0s",
            "0.0-2.0s:\n2.0-4.0s:\n4.0-6.0s:",
            "0.0s-2.0s\n2.0s-4.0s\n4.0s-6.0s",
            "0.0s-2.0s:\n2.0s-4.0s:\n4.0s-6.0s:",
        )
        contains_dirty_template_text = any(phrase in prompt_lower for phrase in dirty_template_phrases)
        has_fixed_2s_template = any(phrase.lower() in prompt_lower for phrase in fixed_timeline_phrases)
        planned_references = []
        if refs["first_frame_url"]:
            planned_references.append({
                "kind": "current_sequence_board",
                "related_id": sequence.sequence_id,
                "role_in_reference_only_mode": "reference_image:first",
                "url": refs["first_frame_url"],
            })
        planned_references.extend(refs["reference_debug"])
        actual_uses_master = any(
            item.get("kind") == "global_90s_storyboard_board"
            for item in refs["reference_debug"]
        )

        return {
            "project_id": project.project_id,
            "status": project.status,
            "sequence_id": sequence.sequence_id,
            "title": sequence.title,
            "time_range": sequence.time_range or self._format_time_range(sequence.start_sec, sequence.end_sec),
            "prompt_version": prompt_metadata.get("prompt_version", "dynamic_timeline_dialogue_continuity_v3"),
            "prompt": prompt,
            "prompt_len": len(prompt),
            "timeline_duration_strategy": prompt_metadata.get("timeline_duration_strategy"),
            "timeline_fixed_2s_segments": prompt_metadata.get("timeline_fixed_2s_segments"),
            "timeline_beat_count": len(timeline_beats),
            "timeline_beats": timeline_beats,
            "continuity": {
                "previous": self._build_clean_previous_context(previous_sequence),
                "current_start": start_info["state"],
                "current_end": end_info["state"],
                "next_bridge": self._build_clean_next_bridge(sequence, next_sequence),
                "continuity_risk": continuity_risk["level"],
                "risk_reasons": continuity_risk["reasons"],
            },
            "audio_dialogue_plan": {
                "narration_lines": audio_plan.get("narration_lines", []),
                "dialogue_lines": audio_plan.get("dialogue_lines", []),
                "subtitle_lines": audio_plan.get("subtitle_lines", []),
                "audio_sfx": audio_plan.get("audio_sfx", []),
            },
            "reference_plan": {
                "input_mode": get_long_video_seedance_input_mode(),
                **refs["reference_metadata"],
                "use_90s_master_for_video": actual_uses_master,
                "recommended_use_90s_master_for_video": False,
                "reason": (
                    "90s Master Board is useful for generating Sequence Boards, but may distract single-segment video generation. "
                    "For video generation, preview the current sequence board + character/scene/prop refs without OSS normalization."
                ),
                "first_frame_url": refs["first_frame_url"],
                "reference_image_urls": refs["reference_image_urls"],
                "references": planned_references,
                "missing_references": refs["missing_references"],
                "will_normalize_or_upload_oss": False,
            },
            "checks": {
                "has_continuity": "Continuity" in prompt,
                "has_timeline_action_script": "Timeline Action Script" in prompt,
                "has_audio_dialogue_subtitle_plan": "Audio / Dialogue / Subtitle Plan" in prompt,
                "has_dynamic_timeline": (
                    prompt_metadata.get("timeline_duration_strategy") == "dynamic_from_sequence"
                    and prompt_metadata.get("timeline_fixed_2s_segments") is False
                ),
                "has_fixed_2s_template": has_fixed_2s_template,
                "contains_dirty_template_text": contains_dirty_template_text,
                "has_dialogue_or_narration": bool(audio_plan.get("dialogue_lines") or audio_plan.get("narration_lines")),
                "has_subtitles": bool(audio_plan.get("subtitle_lines")),
                "has_sfx": bool(audio_plan.get("audio_sfx")),
            },
        }

    def get_latest_project_by_status(self, statuses: List[str]) -> Optional[LongVideoProject]:
        if not statuses:
            return None

        status_set = set(statuses)
        projects = self._load_projects()
        matched = [
            project
            for project in projects.values()
            if project.status in status_set
        ]
        if not matched:
            return None

        matched.sort(key=lambda project: project.updated_at, reverse=True)
        return matched[0]

    def create_project(self, req: CreateLongVideoProjectRequest) -> LongVideoProject:
        projects = self._load_projects()
        now = self._now()
        project_id = f"lv-{int(time.time() * 1000)}"

        project = LongVideoProject(
            project_id=project_id,
            status="draft",
            user_prompt=req.prompt,
            requested_total_duration=req.total_duration,
            requested_aspect_ratio=req.aspect_ratio,
            board=None,
            created_at=now,
            updated_at=now,
        )

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def prepare_project(
        self,
        project_id: str,
        req: PrepareLongVideoProjectRequest,
    ) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")

        if project.status != "draft" and not req.regenerate:
            return project

        now = self._now()
        board = long_video_storyboard_generator.generate_board(
            user_prompt=project.user_prompt,
            total_duration=project.requested_total_duration,
            aspect_ratio=project.requested_aspect_ratio,
            user_requirements=req.user_requirements,
        )
        metadata = dict(getattr(long_video_storyboard_generator, "last_generation_metadata", {}) or {})
        change_summary = "生成 90s 导演分镜总板"
        if board is None:
            original_sequence_count = int(metadata.get("sequence_count_before_repair") or 0)
            fatal_errors = metadata.get("fatal_errors") or []
            recoverable_errors = metadata.get("recoverable_errors") or []
            logger.error(
                "Long-video storyboard generation failed without mock fallback: project_id=%s fatal_errors=%s "
                "recoverable_errors=%s original_sequence_count=%s",
                project_id,
                fatal_errors,
                recoverable_errors,
                original_sequence_count,
            )
            metadata.update({
                "used_mock_fallback": False,
                "fallback_reason": metadata.get("fallback_reason") or "llm_generation_failed",
                "original_sequence_count": original_sequence_count,
            })
            self._write_prepare_debug(project_id, metadata)
            self.last_prepare_metadata[project_id] = metadata
            raise ValueError(
                "LLM storyboard generation failed and code-authored storyboard fallback is disabled. "
                "Please regenerate with clearer requirements."
            )
        else:
            metadata.update({
                "used_mock_fallback": False,
                "sequence_count": len(board.sequences),
            })
        self.last_prepare_metadata[project_id] = metadata

        next_version = 1
        if project.versions:
            next_version = max(version.version for version in project.versions) + 1

        project.board = board
        project.status = "storyboard_ready"
        project.current_version = next_version
        project.versions.append(
            StoryboardVersion(
                version=next_version,
                board=board,
                change_summary=change_summary,
                created_at=now,
            )
        )
        project.updated_at = now

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def get_prepare_metadata(self, project_id: str) -> dict:
        return self.last_prepare_metadata.get(project_id, {})

    def _write_prepare_debug(self, project_id: str, metadata: dict) -> None:
        try:
            debug_dir = self.storage_dir / "long_video_debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_id = metadata.get("debug_id") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = debug_dir / f"prepare_fallback_{project_id}_{debug_id}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            logger.warning("Long-video prepare fallback debug file: %s", path)
        except Exception:
            logger.warning("Failed to write long-video prepare fallback debug file", exc_info=True)

    def confirm_storyboard(self, project_id: str) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        now = self._now()
        project.status = "storyboard_confirmed"
        project.storyboard_confirmed_at = now
        project.updated_at = now

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def generate_visual_assets(
        self,
        project_id: str,
        max_workers: Optional[int] = None,
    ) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        if project.status not in {
            "storyboard_confirmed",
            "visual_assets_ready",
            "visual_assets_confirmed",
        }:
            raise ValueError("Storyboard must be confirmed before generating visual assets")

        now = self._now()
        project.status = "visual_assets_generating"
        project.updated_at = now
        projects[project_id] = project
        self._save_projects(projects)

        workers = self._get_visual_asset_concurrency(max_workers)
        tasks = []
        board = project.board

        for character in board.characters:
            if not self._has_ready_asset(
                project,
                "character_reference_image",
                "related_character_id",
                character.character_id,
            ):
                tasks.append(("character", character))

        for scene in board.scenes:
            if not self._has_ready_asset(
                project,
                "scene_reference_image",
                "related_scene_id",
                scene.scene_id,
            ):
                tasks.append(("scene", scene))

        for prop in board.props:
            if not self._has_ready_asset(
                project,
                "prop_reference_image",
                "related_prop_id",
                prop.prop_id,
            ):
                tasks.append(("prop", prop))

        generated_assets: List[GeneratedAsset] = []
        if tasks:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(self._generate_one_visual_asset, project, asset_kind, item)
                    for asset_kind, item in tasks
                ]
                for future in as_completed(futures):
                    generated_assets.append(future.result())

        projects = self._load_projects()
        project = projects.get(project_id, project)
        project.assets.extend(generated_assets)
        project.updated_at = self._now()
        failed_assets = [asset for asset in generated_assets if asset.status == "failed"]
        project.status = "storyboard_confirmed" if failed_assets else "visual_assets_ready"

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def confirm_visual_assets(self, project_id: str) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        if project.status != "visual_assets_ready":
            raise ValueError("Visual assets must be ready before confirmation")

        ready_assets = self.get_ready_visual_assets(project)
        if not ready_assets["characters"]:
            raise ValueError("At least one ready character_reference_image is required")
        if not ready_assets["scenes"]:
            raise ValueError("At least one ready scene_reference_image is required")
        if project.board.props and not ready_assets["props"]:
            raise ValueError("At least one ready prop_reference_image is required")

        project.status = "visual_assets_confirmed"
        project.updated_at = self._now()
        projects[project_id] = project
        self._save_projects(projects)
        return project

    def get_ready_visual_assets(self, project: LongVideoProject) -> Dict[str, List[GeneratedAsset]]:
        assets = {
            "characters": [],
            "scenes": [],
            "props": [],
        }
        for asset in project.assets:
            if asset.status != "ready":
                continue
            if asset.asset_type == "character_reference_image":
                assets["characters"].append(asset)
            elif asset.asset_type == "scene_reference_image":
                assets["scenes"].append(asset)
            elif asset.asset_type == "prop_reference_image":
                assets["props"].append(asset)
        return assets

    def _get_storyboard_board_reference_images(self, project: LongVideoProject) -> List[str]:
        return [
            item["url"]
            for item in self._get_storyboard_board_reference_items(project)
            if item.get("url")
        ]

    def _get_storyboard_board_reference_debug(self, project: LongVideoProject) -> List[str]:
        return [
            f"{item['kind']}:{item['related_id']}:{item['url']}"
            for item in self._get_storyboard_board_reference_items(project)
        ]

    def _get_storyboard_board_reference_items(self, project: LongVideoProject) -> List[dict]:
        refs = self.get_ready_visual_assets(project)
        items: List[dict] = []

        for asset in refs["characters"][:4]:
            url = asset.url or asset.local_path
            if url:
                items.append({
                    "kind": "character",
                    "related_id": asset.related_character_id or "",
                    "url": url,
                })

        for asset in refs["scenes"][:2]:
            url = asset.url or asset.local_path
            if url:
                items.append({
                    "kind": "scene",
                    "related_id": asset.related_scene_id or "",
                    "url": url,
                })

        for asset in refs["props"][:4]:
            url = asset.url or asset.local_path
            if url:
                items.append({
                    "kind": "prop",
                    "related_id": asset.related_prop_id or "",
                    "url": url,
                })

        return items[:8]

    def _get_latest_ready_storyboard_board_image(self, project: LongVideoProject) -> Optional[GeneratedAsset]:
        ready_assets = [
            (index, asset)
            for index, asset in enumerate(project.assets)
            if asset.asset_type == "storyboard_board_image"
            and asset.status == "ready"
            and (asset.url or asset.local_path)
        ]
        if not ready_assets:
            return None
        return max(
            ready_assets,
            key=lambda item: (item[1].updated_at or item[1].created_at or "", item[0]),
        )[1]

    def _count_storyboard_board_image_assets(self, project: LongVideoProject) -> Dict[str, int]:
        counts = {"ready": 0, "failed": 0}
        for asset in project.assets:
            if asset.asset_type != "storyboard_board_image":
                continue
            if asset.status == "ready":
                counts["ready"] += 1
            elif asset.status == "failed":
                counts["failed"] += 1
        return counts

    def _visual_asset_ready_summary(self, project: LongVideoProject) -> Dict[str, int]:
        ready_assets = self.get_ready_visual_assets(project)
        return {
            "characters": len(ready_assets["characters"]),
            "scenes": len(ready_assets["scenes"]),
            "props": len(ready_assets["props"]),
        }

    def _validate_visual_assets_ready_for_storyboard_board(self, project: LongVideoProject) -> None:
        summary = self._visual_asset_ready_summary(project)
        missing = []
        if summary["characters"] < 1:
            missing.append("character")
        if summary["scenes"] < 1:
            missing.append("scene")
        if project.board and project.board.props and summary["props"] < 1:
            missing.append("prop")
        if missing:
            raise ValueError(
                "Visual assets are not fully ready: missing "
                + "/".join(missing)
                + " references"
            )

    def get_ready_sequence_board_images(self, project: LongVideoProject) -> List[GeneratedAsset]:
        latest_by_sequence: Dict[str, GeneratedAsset] = {}
        for asset in project.assets:
            if (
                asset.asset_type != "sequence_board_image"
                or asset.status != "ready"
                or not asset.related_sequence_id
                or not (asset.url or asset.local_path)
            ):
                continue
            existing = latest_by_sequence.get(asset.related_sequence_id)
            if existing is None:
                latest_by_sequence[asset.related_sequence_id] = asset
                continue
            existing_time = existing.updated_at or existing.created_at or ""
            asset_time = asset.updated_at or asset.created_at or ""
            if asset_time >= existing_time:
                latest_by_sequence[asset.related_sequence_id] = asset

        def sequence_sort_key(asset: GeneratedAsset) -> str:
            return asset.related_sequence_id or ""

        return sorted(latest_by_sequence.values(), key=sequence_sort_key)

    def get_ready_video_segments(self, project: LongVideoProject) -> List[GeneratedAsset]:
        latest_by_sequence: Dict[str, GeneratedAsset] = {}
        for asset in project.assets:
            if (
                asset.asset_type != "video_segment"
                or asset.status != "ready"
                or not asset.related_sequence_id
                or not (asset.url or asset.local_path)
            ):
                continue
            existing = latest_by_sequence.get(asset.related_sequence_id)
            if existing is None:
                latest_by_sequence[asset.related_sequence_id] = asset
                continue
            existing_time = existing.updated_at or existing.created_at or ""
            asset_time = asset.updated_at or asset.created_at or ""
            if asset_time >= existing_time:
                latest_by_sequence[asset.related_sequence_id] = asset
        return sorted(latest_by_sequence.values(), key=lambda asset: asset.related_sequence_id or "")

    def get_video_segment_urls(self, project: LongVideoProject) -> List[str]:
        return [
            asset.url or asset.local_path
            for asset in self.get_ready_video_segments(project)
            if asset.url or asset.local_path
        ]

    def get_latest_ready_final_video(self, project: LongVideoProject) -> Optional[GeneratedAsset]:
        ready_assets = [
            (index, asset)
            for index, asset in enumerate(project.assets)
            if asset.asset_type == "final_video"
            and asset.status == "ready"
            and (asset.url or asset.local_path)
        ]
        if not ready_assets:
            return None
        return max(
            ready_assets,
            key=lambda item: (item[1].updated_at or item[1].created_at or "", item[0]),
        )[1]

    def compose_final_video(
        self,
        project_id: str,
        force: bool = False,
        sequence_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        selected_sequence_ids = sequence_ids or [f"S{i:02d}" for i in range(1, 7)]
        selected_sequence_ids = [str(sequence_id).strip() for sequence_id in selected_sequence_ids if str(sequence_id).strip()]
        if len(selected_sequence_ids) < 2:
            raise ValueError("At least 2 ready video segments are required to compose final video")

        existing_final_asset = self.get_latest_ready_final_video(project)
        if existing_final_asset is not None and not force:
            logger.info(
                "Long-video final compose skipped existing final_video: project_id=%s asset_id=%s",
                project_id,
                existing_final_asset.asset_id,
            )
            return {
                "success": True,
                "project": project,
                "project_id": project.project_id,
                "status": project.status,
                "final_video_url": existing_final_asset.url or existing_final_asset.local_path,
                "final_video_asset": existing_final_asset.model_dump(mode="json"),
                "source_segments": existing_final_asset.metadata_json.get("source_segments", []),
                "skipped_existing": True,
            }

        latest_by_sequence: Dict[str, tuple] = {}
        for index, asset in enumerate(project.assets):
            if (
                asset.asset_type != "video_segment"
                or asset.status != "ready"
                or asset.related_sequence_id not in selected_sequence_ids
                or not (asset.url or asset.local_path)
            ):
                continue
            key = (asset.updated_at or asset.created_at or "", index)
            existing = latest_by_sequence.get(asset.related_sequence_id)
            if existing is None or key >= existing[0]:
                latest_by_sequence[asset.related_sequence_id] = (key, asset)

        missing = [
            sequence_id for sequence_id in selected_sequence_ids
            if sequence_id not in latest_by_sequence
        ]
        if missing:
            raise ValueError(f"Cannot compose final video: missing ready segments: {','.join(missing)}")

        source_assets = [latest_by_sequence[sequence_id][1] for sequence_id in selected_sequence_ids]
        source_video_urls = [asset.url or asset.local_path for asset in source_assets]
        source_segments = [self._video_segment_payload(asset) for asset in source_assets]
        output_filename = (
            f"{project_id}_final.mp4"
            if selected_sequence_ids == [f"S{i:02d}" for i in range(1, 7)]
            else f"{project_id}_{'-'.join(selected_sequence_ids)}_final.mp4"
        )
        previous_final_asset = existing_final_asset

        logger.info(
            "Long-video final compose request: project_id=%s force=%s sequence_ids=%s video_count=%s output_filename=%s",
            project_id,
            force,
            selected_sequence_ids,
            len(source_video_urls),
            output_filename,
        )

        project.status = "composing"
        project.updated_at = self._now()
        projects[project_id] = project
        self._save_projects(projects)

        try:
            compose_result = concatenate_videos(
                video_urls=source_video_urls,
                output_filename=output_filename,
            )
        except Exception as exc:
            logger.exception("Long-video final compose failed: project_id=%s", project_id)
            project.status = "segments_ready"
            project.error_message = (
                "Final video compose failed, source video URL may be expired. "
                "Please regenerate or recover the segment URL. "
                f"detail={exc}"
            )
            project.updated_at = self._now()
            projects = self._load_projects()
            projects[project_id] = project
            self._save_projects(projects)
            raise ValueError(project.error_message) from exc

        if isinstance(compose_result, dict):
            final_video_url = compose_result.get("video_url") or compose_result.get("local_path")
            local_path = compose_result.get("local_path") or final_video_url
        else:
            final_video_url = str(compose_result)
            local_path = final_video_url
        if not final_video_url:
            raise ValueError(f"Final video compose result missing video_url: {compose_result}")

        now = self._now()
        source_url_may_expire = any(
            "X-Tos-Expires=" in url or "X-Tos-Signature=" in url
            for url in source_video_urls
        )
        final_asset = GeneratedAsset(
            asset_id=f"asset-{int(time.time() * 1000)}-final-video",
            asset_type="final_video",
            status="ready",
            url=final_video_url,
            local_path=local_path,
            source_prompt="Compose long-video final video from ready video_segment assets",
            generation_mode="video_concat",
            provider="video_concatenation",
            model="moviepy",
            metadata_json={
                "source_sequence_ids": selected_sequence_ids,
                "source_video_segment_asset_ids": [asset.asset_id for asset in source_assets],
                "source_video_segment_task_ids": [
                    asset.task_id or asset.metadata_json.get("task_id")
                    for asset in source_assets
                ],
                "source_video_urls": source_video_urls,
                "source_segments": source_segments,
                "compose_tool": "video_concatenation.concatenate_videos",
                "output_filename": output_filename,
                "video_count": len(source_video_urls),
                "force_composed": force,
                "previous_final_video_asset_id": previous_final_asset.asset_id if previous_final_asset else None,
                "previous_final_video_url": (previous_final_asset.url or previous_final_asset.local_path) if previous_final_asset else None,
                "source_url_may_expire": source_url_may_expire,
                "compose_time": now,
            },
            created_at=now,
            updated_at=now,
        )

        projects = self._load_projects()
        project = projects.get(project_id, project)
        project.assets.append(final_asset)
        project.final_video_url = final_video_url
        project.status = "completed"
        project.error_message = None
        project.updated_at = now
        projects[project_id] = project
        self._save_projects(projects)

        return {
            "success": True,
            "project": project,
            "project_id": project.project_id,
            "status": project.status,
            "final_video_url": final_video_url,
            "final_video_asset": final_asset.model_dump(mode="json"),
            "source_segments": source_segments,
            "skipped_existing": False,
        }

    def _get_sequence_reference_images(self, project: LongVideoProject, sequence: Sequence) -> List[str]:
        return [
            item["url"]
            for item in self._get_sequence_reference_items(project, sequence)
            if item.get("url")
        ]

    def _get_sequence_reference_debug(self, project: LongVideoProject, sequence: Sequence) -> List[str]:
        return [
            f"{item['kind']}:{item['related_id']}:{item['url']}"
            for item in self._get_sequence_reference_items(project, sequence)
        ]

    def _get_sequence_reference_items(self, project: LongVideoProject, sequence: Sequence) -> List[dict]:
        return get_sequence_board_generation_references(project, sequence.sequence_id)

    def _collect_sequence_reference_ids(self, sequence: Sequence) -> tuple:
        character_ids: List[str] = []
        scene_ids: List[str] = []
        prop_ids: List[str] = []
        for shot in sequence.shots or []:
            for character_id in shot.referenced_character_ids:
                normalized = str(character_id).strip()
                if normalized and normalized not in character_ids:
                    character_ids.append(normalized)
            if shot.referenced_scene_id:
                normalized_scene = str(shot.referenced_scene_id).strip()
                if normalized_scene and normalized_scene not in scene_ids:
                    scene_ids.append(normalized_scene)
            for prop_id in shot.referenced_prop_ids:
                normalized = str(prop_id).strip()
                if normalized and normalized not in prop_ids:
                    prop_ids.append(normalized)
        return character_ids, scene_ids, prop_ids

    def _get_sequence_missing_references(self, project: LongVideoProject, sequence: Sequence) -> dict:
        character_ids, scene_ids, prop_ids = self._collect_sequence_reference_ids(sequence)
        ready = self.get_ready_visual_assets(project)
        ready_character_ids = {
            asset.related_character_id
            for asset in ready["characters"]
            if asset.related_character_id and (asset.url or asset.local_path)
        }
        ready_scene_ids = {
            asset.related_scene_id
            for asset in ready["scenes"]
            if asset.related_scene_id and (asset.url or asset.local_path)
        }
        ready_prop_ids = {
            asset.related_prop_id
            for asset in ready["props"]
            if asset.related_prop_id and (asset.url or asset.local_path)
        }
        return {
            "missing_character_refs": [
                character_id for character_id in character_ids
                if character_id not in ready_character_ids
            ],
            "missing_scene_refs": [
                scene_id for scene_id in scene_ids
                if scene_id not in ready_scene_ids
            ],
            "missing_prop_refs": [
                prop_id for prop_id in prop_ids
                if prop_id not in ready_prop_ids
            ],
        }

    def _get_video_segment_reference_images(self, project: LongVideoProject, sequence: Sequence) -> dict:
        reference_items = get_sequence_video_generation_references(project, sequence.sequence_id)
        board_items = [
            item for item in reference_items
            if item.get("kind") == "current_sequence_storyboard_board" and item.get("url")
        ]
        first_frame_url = board_items[0]["url"] if board_items else None
        reference_image_urls = [
            item["url"]
            for item in reference_items
            if item.get("url") and item.get("url") != first_frame_url
        ][:8]
        reference_debug = [
            {
                "kind": item.get("kind"),
                "related_id": item.get("related_id"),
                "url": item.get("url"),
            }
            for item in reference_items
            if item.get("url")
        ]
        missing_references = self._get_sequence_missing_references(project, sequence)
        reference_metadata = get_sequence_video_reference_metadata(reference_items)
        if not first_frame_url:
            logger.warning(
                "Current sequence storyboard board image missing for video generation; global board will not be used as fallback",
                extra={
                    "project_id": project.project_id,
                    "sequence_id": sequence.sequence_id,
                },
            )
        if not reference_image_urls:
            logger.warning(
                "Video segment references empty: project_id=%s sequence_id=%s first_frame=%s",
                project.project_id,
                sequence.sequence_id,
                first_frame_url,
            )
        logger.info(
            "Video segment references: project_id=%s sequence_id=%s first_frame=%s reference_count=%s references=%s missing=%s",
            project.project_id,
            sequence.sequence_id,
            first_frame_url,
            len(reference_image_urls),
            reference_debug,
            missing_references,
        )
        return {
            "first_frame_url": first_frame_url,
            "reference_image_urls": reference_image_urls,
            "reference_debug": reference_debug,
            "missing_references": missing_references,
            "reference_metadata": reference_metadata,
        }

    def _get_visual_asset_concurrency(self, max_workers: Optional[int]) -> int:
        env_value = os.getenv("LONG_VIDEO_VISUAL_ASSET_CONCURRENCY", "3")
        return _parse_bounded_int(max_workers if max_workers is not None else env_value, 3, 1, 6)

    def _has_ready_asset(
        self,
        project: LongVideoProject,
        asset_type: str,
        related_id_field: str,
        related_id: str,
    ) -> bool:
        for asset in project.assets:
            if (
                asset.asset_type == asset_type
                and asset.status == "ready"
                and getattr(asset, related_id_field) == related_id
            ):
                return True
        return False

    def _generate_one_visual_asset(
        self,
        project: LongVideoProject,
        asset_kind: str,
        item,
    ) -> GeneratedAsset:
        now = self._now()
        provider = get_image_generation_provider()

        if asset_kind == "character":
            asset_type = "character_reference_image"
            prompt = self.build_character_reference_image_prompt(project, item)
            related_kwargs = {"related_character_id": item.character_id}
            related_id = item.character_id
        elif asset_kind == "scene":
            asset_type = "scene_reference_image"
            prompt = self.build_scene_reference_image_prompt(project, item)
            related_kwargs = {"related_scene_id": item.scene_id}
            related_id = item.scene_id
        else:
            asset_type = "prop_reference_image"
            prompt = self.build_prop_reference_image_prompt(project, item)
            related_kwargs = {"related_prop_id": item.prop_id}
            related_id = item.prop_id

        asset_id = f"asset-{int(time.time() * 1000)}-{asset_kind}-{related_id}-ref"
        reference_items = get_visual_asset_generation_references(project)
        reference_images = [
            item["url"]
            for item in reference_items
            if item.get("url")
        ]
        generation_mode = "image_to_image" if reference_images else "text_to_image"

        try:
            logger.info(
                "Long-video image request: project_id=%s asset_type=%s provider=%s aspect_ratio=%s resolution=%s reference_count=%s reference_policy=%s",
                project.project_id,
                asset_type,
                provider,
                "16:9",
                LONG_VIDEO_VISUAL_ASSET_RESOLUTION,
                len(reference_images),
                REFERENCE_POLICY_VISUAL_ASSET_GENERATION,
            )
            if reference_images:
                result = edit_image(
                    prompt=prompt,
                    image=reference_images[:1],
                    aspect_ratio="16:9",
                    resolution=LONG_VIDEO_VISUAL_ASSET_RESOLUTION,
                )
            else:
                result = generate_image(
                    prompt=prompt,
                    aspect_ratio="16:9",
                    resolution=LONG_VIDEO_VISUAL_ASSET_RESOLUTION,
                )
            image_url = result.get("url") or result.get("image_url") or result.get("local_path")
            local_path = result.get("local_path") or result.get("url") or result.get("image_url")
            if not image_url:
                raise ValueError(f"Image generation result missing url: {result}")
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type=asset_type,
                status="ready",
                url=image_url,
                local_path=local_path,
                source_prompt=prompt,
                generation_mode=generation_mode,
                provider=result.get("provider") or provider,
                metadata_json={
                    "reference_policy": REFERENCE_POLICY_VISUAL_ASSET_GENERATION,
                    "reference_debug": reference_items,
                    "reference_count": len(reference_images),
                },
                created_at=now,
                updated_at=self._now(),
                **related_kwargs,
            )
        except Exception as exc:
            logger.exception("Failed to generate long-video visual asset: %s", asset_id)
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type=asset_type,
                status="failed",
                source_prompt=prompt,
                generation_mode=generation_mode,
                provider=provider,
                metadata_json={
                    "reference_policy": REFERENCE_POLICY_VISUAL_ASSET_GENERATION,
                    "reference_debug": reference_items,
                    "reference_count": len(reference_images),
                },
                error_message=str(exc),
                created_at=now,
                updated_at=self._now(),
                **related_kwargs,
            )

    def generate_storyboard_board_image(
        self,
        project_id: str,
        resolution: Optional[str] = None,
        force: bool = False,
    ) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        original_status = project.status
        image_counts = self._count_storyboard_board_image_assets(project)
        ready_asset = self._get_latest_ready_storyboard_board_image(project)
        visual_asset_summary = self._visual_asset_ready_summary(project)
        logger.info(
            "Storyboard board image generation request: project_id=%s status=%s force=%s ready_count=%s failed_count=%s visual_asset_ready_summary=%s",
            project_id,
            project.status,
            force,
            image_counts["ready"],
            image_counts["failed"],
            visual_asset_summary,
        )

        if project.status == "storyboard_board_image_ready" and ready_asset is not None and not force:
            return project

        allowed_statuses = {
            "visual_assets_confirmed",
            "storyboard_board_image_generating",
        }
        if force:
            allowed_statuses.update({"storyboard_board_image_ready", "failed"})

        if project.status not in allowed_statuses:
            raise ValueError(
                "Visual assets must be confirmed before generating storyboard board image. "
                f"current_status={project.status}"
            )

        self._validate_visual_assets_ready_for_storyboard_board(project)

        if project.status == "storyboard_board_image_generating":
            logger.warning(
                "Recover stale storyboard board generation: project_id=%s old_status=%s failed_count=%s",
                project_id,
                project.status,
                image_counts["failed"],
            )

        full_prompt = self.build_storyboard_board_image_prompt(project)
        board_image_prompt = self.build_storyboard_board_image_api_prompt(project)
        reference_images = self._get_storyboard_board_reference_images(project)
        generation_mode = "image_to_image" if reference_images else "text_to_image"
        if reference_images and generation_mode != "image_to_image":
            raise RuntimeError("Storyboard board reference images found but generation_mode is not image_to_image")
        image_resolution = (resolution or LONG_VIDEO_STORYBOARD_BOARD_RESOLUTION).strip()
        logger.info(
            "Storyboard board generation: project_id=%s status=%s prompt_full_len=%s prompt_api_len=%s resolution=%s reference_count=%s generation_mode=%s references=%s",
            project_id,
            project.status,
            len(full_prompt),
            len(board_image_prompt),
            image_resolution,
            len(reference_images),
            generation_mode,
            self._get_storyboard_board_reference_debug(project),
        )
        logger.info(
            "Storyboard board image generation config: project_id=%s resolution=%s aspect_ratio=%s reference_count=%s generation_mode=%s",
            project_id,
            image_resolution,
            LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO,
            len(reference_images),
            generation_mode,
        )
        logger.info(
            "Long-video image request: project_id=%s asset_type=%s provider=%s aspect_ratio=%s resolution=%s",
            project_id,
            "storyboard_board_image",
            get_image_generation_provider(),
            LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO,
            image_resolution,
        )
        if image_resolution.strip().upper() == "4K":
            logger.warning(
                "4K generation may be unstable for this provider; consider LONG_VIDEO_*_RESOLUTION=2K"
            )
        now = self._now()
        project.status = "storyboard_board_image_generating"
        project.updated_at = now
        projects[project_id] = project
        self._save_projects(projects)

        asset_id = f"asset-{int(time.time() * 1000)}-storyboard-board"
        provider = get_image_generation_provider()
        try:
            if reference_images:
                result = edit_image(
                    prompt=board_image_prompt,
                    image=reference_images,
                    aspect_ratio=LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO,
                    resolution=image_resolution,
                )
            else:
                result = generate_image(
                    prompt=board_image_prompt,
                    aspect_ratio=LONG_VIDEO_STORYBOARD_BOARD_IMAGE_ASPECT_RATIO,
                    resolution=image_resolution,
                )
            now = self._now()
            image_url = result.get("url") or result.get("image_url") or result.get("local_path")
            local_path = result.get("local_path") or result.get("url") or result.get("image_url")
            if not image_url:
                raise ValueError(f"Image generation result missing url: {result}")

            project.assets.append(
                GeneratedAsset(
                    asset_id=asset_id,
                    asset_type="storyboard_board_image",
                    status="ready",
                    url=image_url,
                    local_path=local_path,
                    source_prompt=board_image_prompt,
                    generation_mode=generation_mode,
                    provider=result.get("provider") or provider,
                    related_sequence_id=None,
                    related_shot_id=None,
                    related_segment_id=None,
                    metadata_json={
                        "prompt_policy": "visual_master_board_v2_3",
                        "board_prompt_style": "sequence_first_no_visible_asset_panels",
                        "designed_as_global_visual_bible": True,
                        "sequence_area_priority": "80_90_percent",
                        "visible_asset_panels": False,
                        "uses_references_as_hidden_anchors": True,
                        "includes_sequence_overview": True,
                        "includes_director_notes_strip": True,
                        "text_density": "minimal_short_labels",
                        "layout_policy": "structured_storyboard_master_board_no_asset_panels",
                        "quality_hint": "4k_8k_level_detail",
                    },
                    created_at=now,
                    updated_at=now,
                )
            )
            project.status = "storyboard_board_image_ready"
            project.updated_at = now
            projects[project_id] = project
            self._save_projects(projects)
            return project
        except Exception as exc:
            logger.exception(
                "Storyboard board image generation failed: project_id=%s status_before=%s error=%s",
                project_id,
                original_status,
                exc,
            )
            now = self._now()
            projects = self._load_projects()
            project = projects.get(project_id, project)
            project.assets.append(
                GeneratedAsset(
                    asset_id=asset_id,
                    asset_type="storyboard_board_image",
                    status="failed",
                    source_prompt=board_image_prompt,
                    generation_mode=generation_mode,
                    provider=provider,
                    metadata_json={
                        "prompt_policy": "visual_master_board_v2_3",
                        "board_prompt_style": "sequence_first_no_visible_asset_panels",
                        "designed_as_global_visual_bible": True,
                        "sequence_area_priority": "80_90_percent",
                        "visible_asset_panels": False,
                        "uses_references_as_hidden_anchors": True,
                        "includes_sequence_overview": True,
                        "includes_director_notes_strip": True,
                        "text_density": "minimal_short_labels",
                        "layout_policy": "structured_storyboard_master_board_no_asset_panels",
                        "quality_hint": "4k_8k_level_detail",
                    },
                    error_message=str(exc),
                    created_at=now,
                    updated_at=now,
                )
            )
            project.status = "visual_assets_confirmed"
            project.updated_at = now
            projects[project_id] = project
            self._save_projects(projects)
            raise ValueError(f"90s storyboard board image generation failed: {exc}") from exc

    def confirm_storyboard_board_image(self, project_id: str) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.status != "storyboard_board_image_ready":
            raise ValueError("Project status must be storyboard_board_image_ready")

        has_ready_board_image = any(
            asset.asset_type == "storyboard_board_image" and asset.status == "ready"
            for asset in project.assets
        )
        if not has_ready_board_image:
            raise ValueError("Ready storyboard_board_image asset not found")

        project.status = "storyboard_board_image_confirmed"
        project.updated_at = self._now()

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def confirm_latest_storyboard_board_image(self) -> LongVideoProject:
        latest = self.get_latest_project_by_status(["storyboard_board_image_ready"])
        if latest is None:
            raise ValueError("No storyboard_board_image_ready project found")
        return self.confirm_storyboard_board_image(latest.project_id)

    def preview_sequence_board_plan(
        self,
        project_id: str,
        sequence_id: Optional[str] = None,
    ) -> dict:
        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")

        master_asset = self._get_latest_ready_storyboard_board_image(project)
        if master_asset is None:
            raise ValueError("Ready 90s visual master board image not found")

        sequences = list(project.board.sequences[:6])
        if sequence_id:
            sequences = [
                sequence
                for sequence in sequences
                if sequence.sequence_id == sequence_id
            ]
            if not sequences:
                raise ValueError(f"Sequence not found: {sequence_id}")

        return {
            "project_id": project.project_id,
            "status": project.status,
            "concurrency": {
                "env": "LONG_VIDEO_SEQUENCE_BOARD_CONCURRENCY",
                "value": self._get_sequence_board_concurrency(None),
                "default": 6,
                "min": 1,
                "max": 8,
            },
            "items": [
                self._build_sequence_board_plan_item(project, sequence)
                for sequence in sequences
            ],
        }

    def _build_sequence_board_plan_item(self, project: LongVideoProject, sequence: Sequence) -> dict:
        prompt = self.build_sequence_board_image_prompt(project, sequence)
        reference_images = self._get_sequence_reference_images(project, sequence)
        reference_debug = self._get_sequence_reference_debug(project, sequence)
        prompt_lower = prompt.lower()
        return {
            "sequence_id": sequence.sequence_id,
            "title": sequence.title,
            "time_range": sequence.time_range or self._format_time_range(sequence.start_sec, sequence.end_sec),
            "prompt": prompt,
            "prompt_len": len(prompt),
            "reference_images": reference_images,
            "reference_count": len(reference_images),
            "reference_debug": reference_debug,
            "missing_references": self._get_sequence_missing_references(project, sequence),
            "checks": {
                "has_master_board": any(item.startswith("global_90s_storyboard_board:") for item in reference_debug),
                "has_character_refs": any(item.startswith("character:") for item in reference_debug),
                "has_scene_refs": any(item.startswith("scene:") for item in reference_debug),
                "has_prop_refs": any(item.startswith("prop:") for item in reference_debug),
                "has_reference_priority": "Reference Priority" in prompt,
                "has_prev_next_context": "Previous / Next Context" in prompt,
                "has_beat_panels": "Visual Beat Panels" in prompt or "B1" in prompt or "B2" in prompt or "B3" in prompt,
                "has_camera": "camera" in prompt_lower or "镜" in prompt,
                "has_action": "action" in prompt_lower or "动作" in prompt,
                "has_lighting": "lighting" in prompt_lower or "光" in prompt,
                "has_sound": "sound" in prompt_lower or "音" in prompt,
                "has_subtitle": "subtitle" in prompt_lower or "字" in prompt,
                "has_video_cue": "video cue" in prompt_lower or "V=" in prompt,
                "has_video_model_friendly_style": "video-model-friendly cinematic storyboard board" in prompt,
                "has_minimal_text_rule": "minimal text" in prompt_lower,
                "has_per_beat_action": "动作=" in prompt,
            },
        }

    def generate_sequence_board_images(
        self,
        project_id: str,
        max_workers: Optional[int] = None,
        force: bool = False,
        sequence_ids: Optional[List[str]] = None,
    ) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        self._ensure_six_sequences(project)
        allowed_statuses = {"storyboard_board_image_confirmed", "sequence_board_images_ready"}
        if project.status not in allowed_statuses:
            raise ValueError(
                "90s visual master board must be confirmed before generating sequence board images. "
                f"current_status={project.status}"
            )

        master_asset = self._get_latest_ready_storyboard_board_image(project)
        if master_asset is None:
            raise ValueError("Ready 90s visual master board image not found")

        now = self._now()
        original_status = project.status
        project.status = "sequence_board_images_generating"
        project.updated_at = now
        projects[project_id] = project
        self._save_projects(projects)

        sequences = self._select_sequence_board_targets(project, sequence_ids)
        tasks = [
            sequence
            for sequence in sequences
            if force or not self._has_ready_asset(
                project,
                "sequence_board_image",
                "related_sequence_id",
                sequence.sequence_id,
            )
        ]

        generated_assets: List[GeneratedAsset] = []
        if tasks:
            workers = self._get_sequence_board_concurrency(max_workers)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(self._generate_one_sequence_board_image, project, sequence)
                    for sequence in tasks
                ]
                for future in as_completed(futures):
                    generated_assets.append(future.result())

        projects = self._load_projects()
        project = projects.get(project_id, project)
        project.assets.extend(generated_assets)
        project.updated_at = self._now()

        failed_assets = [asset for asset in generated_assets if asset.status == "failed"]
        all_ready = all(
            self._has_ready_asset(
                project,
                "sequence_board_image",
                "related_sequence_id",
                sequence.sequence_id,
            )
            for sequence in project.board.sequences[:6]
        )
        if all_ready and not failed_assets:
            project.status = "sequence_board_images_ready"
        elif original_status == "sequence_board_images_ready" and not failed_assets:
            project.status = "sequence_board_images_ready"
        else:
            project.status = "storyboard_board_image_confirmed"

        projects[project_id] = project
        self._save_projects(projects)
        return project

    def confirm_sequence_board_images(self, project_id: str) -> LongVideoProject:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        self._ensure_six_sequences(project)
        if project.status != "sequence_board_images_ready":
            raise ValueError("Sequence board images must be ready before confirmation")

        missing = [
            sequence.sequence_id
            for sequence in project.board.sequences[:6]
            if not self._has_ready_asset(
                project,
                "sequence_board_image",
                "related_sequence_id",
                sequence.sequence_id,
            )
        ]
        if missing:
            raise ValueError(f"Missing ready sequence_board_image for: {', '.join(missing)}")

        project.status = "sequence_board_images_confirmed"
        project.updated_at = self._now()
        projects[project_id] = project
        self._save_projects(projects)
        return project

    def generate_video_segments(
        self,
        project_id: str,
        force: bool = False,
        sequence_ids: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        self._ensure_six_sequences(project)

        allowed_statuses = {"sequence_board_images_confirmed", "segments_generating", "segments_ready"}
        if force:
            allowed_statuses.add("failed")
        if project.status not in allowed_statuses:
            raise ValueError(
                "Sequence board images must be confirmed before generating video segments. "
                f"current_status={project.status}"
            )

        sequences = self._select_sequence_board_targets(project, sequence_ids)
        provider = get_long_video_video_provider()
        if provider != "tokenhub_seedance":
            raise ValueError(
                f"Unknown LONG_VIDEO_VIDEO_PROVIDER: {provider}. Supported: tokenhub_seedance."
            )

        tasks = [
            sequence
            for sequence in sequences
            if force or not self._has_ready_asset(
                project,
                "video_segment",
                "related_sequence_id",
                sequence.sequence_id,
            )
        ]

        logger.info(
            "Long-video video segment generation request: project_id=%s status=%s provider=%s force=%s sequence_ids=%s task_count=%s",
            project_id,
            project.status,
            provider,
            force,
            [sequence.sequence_id for sequence in sequences],
            len(tasks),
        )

        now = self._now()
        project.status = "segments_generating"
        project.updated_at = now
        projects[project_id] = project
        self._save_projects(projects)

        generated_assets: List[GeneratedAsset] = []
        if tasks:
            workers = self._get_video_segment_concurrency(max_workers)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(self._generate_one_video_segment, project, sequence)
                    for sequence in tasks
                ]
                for future in as_completed(futures):
                    generated_assets.append(future.result())

        projects = self._load_projects()
        project = projects.get(project_id, project)
        project.assets.extend(generated_assets)
        project.updated_at = self._now()

        ready_segments = self.get_ready_video_segments(project)
        ready_sequence_ids = {asset.related_sequence_id for asset in ready_segments}
        expected_sequence_ids = {
            sequence.sequence_id
            for sequence in project.board.sequences[:6]
        }
        failed_assets = [asset for asset in generated_assets if asset.status == "failed"]
        all_ready = expected_sequence_ids.issubset(ready_sequence_ids)

        if all_ready and not failed_assets:
            project.status = "segments_ready"
        elif failed_assets:
            project.status = "failed"
            project.error_message = (
                "Video segments are not fully ready: "
                f"ready_count={len(ready_sequence_ids & expected_sequence_ids)}/{len(expected_sequence_ids)}"
            )
        elif all_ready:
            project.status = "segments_ready"
        else:
            project.status = "sequence_board_images_confirmed"

        projects[project_id] = project
        self._save_projects(projects)

        latest_ready_segments = self.get_ready_video_segments(project)
        return {
            "success": all_ready and not failed_assets,
            "project": project,
            "project_id": project.project_id,
            "status": project.status,
            "ready_count": len(ready_sequence_ids & expected_sequence_ids),
            "expected_count": len(expected_sequence_ids),
            "video_segments": [
                self._video_segment_payload(asset)
                for asset in latest_ready_segments
            ],
            "video_urls": [
                asset.url or asset.local_path
                for asset in latest_ready_segments
                if asset.url or asset.local_path
            ],
            "generated_assets": [
                asset.model_dump(mode="json")
                for asset in generated_assets
            ],
            "failed_assets": [
                asset.model_dump(mode="json")
                for asset in failed_assets
            ],
        }

    def recover_video_segment_from_tokenhub_task(
        self,
        project_id: str,
        sequence_id: str,
        task_id: str,
        force: bool = False,
    ) -> Dict[str, Any]:
        projects = self._load_projects()
        project = projects.get(project_id)
        if project is None:
            raise ValueError("Project not found")
        if project.board is None:
            raise ValueError("Storyboard board is empty")
        self._ensure_six_sequences(project)

        normalized_sequence_id = str(sequence_id or "").strip()
        normalized_task_id = str(task_id or "").strip()
        if not normalized_sequence_id or not normalized_task_id:
            raise ValueError("sequence_id and task_id are required")

        sequence_lookup = {
            sequence.sequence_id: sequence
            for sequence in project.board.sequences[:6]
        }
        sequence = sequence_lookup.get(normalized_sequence_id)
        if sequence is None:
            raise ValueError(f"Sequence not found: {normalized_sequence_id}")

        existing = self._find_ready_video_segment_by_task_id(project, normalized_sequence_id, normalized_task_id)
        if existing is not None and not force:
            logger.info(
                "Recover TokenHub video segment skipped existing ready asset: project_id=%s sequence_id=%s task_id=%s asset_id=%s",
                project_id,
                normalized_sequence_id,
                normalized_task_id,
                existing.asset_id,
            )
            self._update_video_segment_status_after_recovery(project)
            projects[project_id] = project
            self._save_projects(projects)
            return self._build_recovery_result(project, "skipped", existing, provider_status=existing.metadata_json.get("provider_status"))

        task_result = get_tokenhub_seedance_video_task(normalized_task_id)
        raw_response = task_result.get("raw_response") or {}
        provider_status = task_result.get("provider_status") or raw_response.get("status") or task_result.get("status")
        status = normalize_tokenhub_status(provider_status)
        video_url = extract_tokenhub_video_url(raw_response) or task_result.get("video_url")
        last_frame_url = extract_tokenhub_last_frame_url(raw_response) or task_result.get("last_frame_url")
        logger.info(
            "Recover TokenHub video segment: project_id=%s sequence_id=%s task_id=%s provider_status=%s video_url=%s",
            project_id,
            normalized_sequence_id,
            normalized_task_id,
            provider_status,
            bool(video_url),
        )

        if video_url and status not in FAILED_STATUSES:
            now = self._now()
            config = get_tokenhub_seedance_config()
            prompt = self.build_sequence_seedance_video_prompt(project, sequence)
            asset = GeneratedAsset(
                asset_id=f"asset-{int(time.time() * 1000)}-{normalized_sequence_id}-video-segment-recovered",
                asset_type="video_segment",
                status="ready",
                url=video_url,
                local_path=video_url,
                source_prompt=prompt,
                generation_mode="image_to_video",
                provider="tokenhub",
                model=raw_response.get("model") or config.model,
                task_id=normalized_task_id,
                related_sequence_id=normalized_sequence_id,
                metadata_json={
                    "task_id": normalized_task_id,
                    "provider_status": provider_status,
                    "last_frame_url": last_frame_url,
                    "raw_response": self._summarize_raw_response(raw_response),
                },
                created_at=now,
                updated_at=now,
            )
            project.assets.append(asset)
            self._update_video_segment_status_after_recovery(project)
            projects[project_id] = project
            self._save_projects(projects)
            return self._build_recovery_result(project, "recovered", asset, provider_status=provider_status)

        if status in SUCCESS_STATUSES:
            raise ValueError(f"TokenHub Seedance task completed but video_url missing: task_id={normalized_task_id}, status={provider_status}")

        if status in RUNNING_STATUSES or status not in FAILED_STATUSES:
            self._update_video_segment_status_after_recovery(project)
            projects[project_id] = project
            self._save_projects(projects)
            return self._build_recovery_result(
                project,
                "pending",
                None,
                provider_status=provider_status,
                task_id=normalized_task_id,
                sequence_id=normalized_sequence_id,
            )

        now = self._now()
        failed_asset = GeneratedAsset(
            asset_id=f"asset-{int(time.time() * 1000)}-{normalized_sequence_id}-video-segment-recovered-failed",
            asset_type="video_segment",
            status="failed",
            source_prompt=self.build_sequence_seedance_video_prompt(project, sequence),
            generation_mode="image_to_video",
            provider="tokenhub",
            model=raw_response.get("model") or get_tokenhub_seedance_config().model,
            task_id=normalized_task_id,
            related_sequence_id=normalized_sequence_id,
            error_message=raw_response.get("error") or raw_response.get("error_message") or raw_response.get("message") or status,
            metadata_json={
                "task_id": normalized_task_id,
                "provider_status": provider_status,
                "raw_response": self._summarize_raw_response(raw_response),
            },
            created_at=now,
            updated_at=now,
        )
        project.assets.append(failed_asset)
        self._update_video_segment_status_after_recovery(project)
        projects[project_id] = project
        self._save_projects(projects)
        return self._build_recovery_result(project, "failed", failed_asset, provider_status=provider_status)

    def recover_video_segments_from_tokenhub_tasks(
        self,
        project_id: str,
        task_mappings: List[dict],
        force: bool = False,
    ) -> Dict[str, Any]:
        if not task_mappings:
            raise ValueError("tasks are required")

        recovered_count = 0
        pending_count = 0
        failed_count = 0
        skipped_count = 0
        errors: List[dict] = []

        for mapping in task_mappings:
            sequence_id = str((mapping or {}).get("sequence_id") or "").strip()
            task_id = str((mapping or {}).get("task_id") or "").strip()
            try:
                result = self.recover_video_segment_from_tokenhub_task(
                    project_id=project_id,
                    sequence_id=sequence_id,
                    task_id=task_id,
                    force=force,
                )
                recovery_status = result.get("recovery_status")
                if recovery_status == "recovered":
                    recovered_count += 1
                elif recovery_status == "pending":
                    pending_count += 1
                elif recovery_status == "failed":
                    failed_count += 1
                elif recovery_status == "skipped":
                    skipped_count += 1
            except Exception as exc:
                failed_count += 1
                errors.append({
                    "sequence_id": sequence_id,
                    "task_id": task_id,
                    "error": str(exc),
                })
                logger.exception(
                    "Recover TokenHub video segment failed: project_id=%s sequence_id=%s task_id=%s",
                    project_id,
                    sequence_id,
                    task_id,
                )

        project = self.get_project(project_id)
        if project is None:
            raise ValueError("Project not found")
        ready_segments = self.get_ready_video_segments(project)
        expected_count = len(project.board.sequences[:6]) if project.board else 6
        ready_count = len({
            asset.related_sequence_id
            for asset in ready_segments
            if asset.related_sequence_id
        })
        return {
            "success": True,
            "project": project,
            "project_id": project.project_id,
            "status": project.status,
            "recovered_count": recovered_count,
            "pending_count": pending_count,
            "failed_count": failed_count,
            "skipped_count": skipped_count,
            "ready_count": ready_count,
            "expected_count": expected_count,
            "video_segments": [self._video_segment_payload(asset) for asset in ready_segments],
            "video_urls": [asset.url or asset.local_path for asset in ready_segments if asset.url or asset.local_path],
            "errors": errors,
        }

    def _find_ready_video_segment_by_task_id(
        self,
        project: LongVideoProject,
        sequence_id: str,
        task_id: str,
    ) -> Optional[GeneratedAsset]:
        for asset in project.assets:
            if (
                asset.asset_type == "video_segment"
                and asset.status == "ready"
                and asset.related_sequence_id == sequence_id
                and (asset.task_id == task_id or asset.metadata_json.get("task_id") == task_id)
            ):
                return asset
        return None

    def _update_video_segment_status_after_recovery(self, project: LongVideoProject) -> None:
        ready_segments = self.get_ready_video_segments(project)
        ready_sequence_ids = {
            asset.related_sequence_id
            for asset in ready_segments
            if asset.related_sequence_id
        }
        expected_sequence_ids = {
            sequence.sequence_id
            for sequence in (project.board.sequences[:6] if project.board else [])
        }
        if expected_sequence_ids and expected_sequence_ids.issubset(ready_sequence_ids):
            project.status = "segments_ready"
            project.error_message = None
        elif project.status in {"segments_generating", "segments_ready", "failed"}:
            project.status = "sequence_board_images_confirmed"
        project.updated_at = self._now()

    def _build_recovery_result(
        self,
        project: LongVideoProject,
        recovery_status: str,
        asset: Optional[GeneratedAsset],
        provider_status: Optional[object] = None,
        task_id: Optional[str] = None,
        sequence_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ready_segments = self.get_ready_video_segments(project)
        expected_count = len(project.board.sequences[:6]) if project.board else 6
        ready_count = len({
            item.related_sequence_id
            for item in ready_segments
            if item.related_sequence_id
        })
        return {
            "success": recovery_status in {"recovered", "skipped"},
            "project": project,
            "project_id": project.project_id,
            "status": project.status,
            "recovery_status": recovery_status,
            "sequence_id": asset.related_sequence_id if asset else sequence_id,
            "task_id": (asset.task_id or asset.metadata_json.get("task_id")) if asset else task_id,
            "provider_status": provider_status,
            "asset": asset.model_dump(mode="json") if asset else None,
            "ready_count": ready_count,
            "expected_count": expected_count,
            "video_segments": [self._video_segment_payload(item) for item in ready_segments],
            "video_urls": [item.url or item.local_path for item in ready_segments if item.url or item.local_path],
        }

    def _get_latest_ready_sequence_board_image(
        self,
        project: LongVideoProject,
        sequence_id: str,
    ) -> Optional[GeneratedAsset]:
        ready_assets = [
            (index, asset)
            for index, asset in enumerate(project.assets)
            if asset.asset_type == "sequence_board_image"
            and asset.status == "ready"
            and asset.related_sequence_id == sequence_id
            and (asset.url or asset.local_path)
        ]
        if not ready_assets:
            return None
        return max(
            ready_assets,
            key=lambda item: (item[1].updated_at or item[1].created_at or "", item[0]),
        )[1]

    def _get_video_segment_concurrency(self, max_workers: Optional[int]) -> int:
        env_value = os.getenv("LONG_VIDEO_VIDEO_SEGMENT_CONCURRENCY", "3")
        return _parse_bounded_int(max_workers if max_workers is not None else env_value, 3, 1, 6)

    def _generate_one_video_segment(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> GeneratedAsset:
        now = self._now()
        config = get_tokenhub_seedance_config()
        provider = "tokenhub"
        model = config.model
        input_mode = get_long_video_seedance_input_mode()
        asset_id = f"asset-{int(time.time() * 1000)}-{sequence.sequence_id}-video-segment"
        prompt = self.build_sequence_seedance_video_prompt(project, sequence)
        prompt_metadata = self.build_sequence_seedance_video_prompt_metadata(project, sequence)
        refs = self._get_video_segment_reference_images(project, sequence)
        first_frame_url = refs["first_frame_url"]
        reference_image_urls = refs["reference_image_urls"]
        duration = _parse_bounded_int(round(sequence.duration_sec), 15, 4, 15)
        ratio = (
            project.board.project_info.aspect_ratio
            if project.board and project.board.project_info and project.board.project_info.aspect_ratio
            else project.requested_aspect_ratio
        ) or "16:9"

        logger.info(
            "Long-video video request: project_id=%s sequence_id=%s provider=%s model=%s ratio=%s duration=%s first_frame=%s prompt_len=%s",
            project.project_id,
            sequence.sequence_id,
            provider,
            model,
            ratio,
            duration,
            first_frame_url,
            len(prompt),
        )

        try:
            result = generate_tokenhub_seedance_video(
                prompt=prompt,
                first_frame_url=first_frame_url,
                reference_image_urls=reference_image_urls,
                input_mode=input_mode,
                ratio=ratio,
                duration=duration,
                project_id=project.project_id,
                sequence_id=sequence.sequence_id,
            )
            video_url = result.get("video_url")
            if not video_url:
                raise ValueError(f"Video generation result missing video_url: {result}")
            input_media_urls = result.get("input_media_urls") or {}
            first_frame_public_urls = input_media_urls.get("first_frame") or []
            reference_image_public_urls = input_media_urls.get("reference_image") or []
            sequence_board_public_url = (
                reference_image_public_urls[0]
                if input_mode == "reference_only" and reference_image_public_urls
                else (first_frame_public_urls[0] if first_frame_public_urls else None)
            )
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type="video_segment",
                status="ready",
                url=video_url,
                local_path=video_url,
                source_prompt=prompt,
                generation_mode="image_to_video",
                provider=result.get("provider") or provider,
                model=result.get("model") or model,
                task_id=result.get("task_id"),
                related_sequence_id=sequence.sequence_id,
                metadata_json={
                    "task_id": result.get("task_id"),
                    **prompt_metadata,
                    **refs["reference_metadata"],
                    "provider_status": result.get("provider_status"),
                    "last_frame_url": result.get("last_frame_url"),
                    "seedance_input_mode": result.get("input_mode") or input_mode,
                    "debug_request_path": result.get("debug_request_path"),
                    "input_first_frame_original_url": first_frame_url,
                    "input_first_frame_public_url": first_frame_public_urls[0] if first_frame_public_urls else None,
                    "input_sequence_board_public_url": sequence_board_public_url,
                    "input_reference_image_original_urls": reference_image_urls,
                    "input_reference_image_public_urls": reference_image_public_urls,
                    "skipped_reference_images_due_to_mode": reference_image_urls if input_mode != "reference_only" else [],
                    "reference_debug": refs["reference_debug"],
                    "missing_references": refs["missing_references"],
                    "raw_response": self._summarize_raw_response(result.get("raw_response")),
                },
                created_at=now,
                updated_at=self._now(),
            )
        except Exception as exc:
            error_category = getattr(exc, "error_category", None) or classify_tokenhub_error(str(exc))
            provider_status = getattr(exc, "status", None)
            failed_task_id = getattr(exc, "task_id", None)
            raw_response = getattr(exc, "raw_response", None)
            debug_request_path = getattr(exc, "debug_request_path", None)
            metadata_json = {
                "task_id": failed_task_id,
                **prompt_metadata,
                **refs["reference_metadata"],
                "provider_status": provider_status,
                "error_category": error_category,
                "seedance_input_mode": input_mode,
                "debug_request_path": debug_request_path,
                "reference_debug": refs["reference_debug"],
                "missing_references": refs["missing_references"],
                "input_first_frame_original_url": first_frame_url,
                "input_reference_image_original_urls": reference_image_urls,
            }
            if error_category == "provider_content_mode_error":
                metadata_json["suggested_fix"] = (
                    "Use reference_only mode or first_frame_only mode; do not mix first_frame with reference_image."
                )
            if raw_response:
                metadata_json["raw_response"] = self._summarize_raw_response(raw_response)
                if error_category == "provider_safety_filter":
                    metadata_json["provider_body"] = self._summarize_raw_response(raw_response)
            elif error_category == "provider_safety_filter":
                metadata_json["provider_body"] = str(exc)[:4000]
            logger.exception(
                "Failed to generate long-video video segment: project_id=%s sequence_id=%s",
                project.project_id,
                sequence.sequence_id,
            )
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type="video_segment",
                status="failed",
                source_prompt=prompt,
                generation_mode="image_to_video",
                provider=provider,
                model=model,
                task_id=failed_task_id,
                related_sequence_id=sequence.sequence_id,
                error_message=str(exc),
                metadata_json=metadata_json,
                created_at=now,
                updated_at=self._now(),
            )

    def build_sequence_seedance_video_prompt(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> str:
        board = project.board
        info = board.project_info if board else None
        if board is None:
            raise ValueError("Storyboard board is empty")
        sequence_index = self._get_sequence_index(board, sequence)
        previous_sequence = board.sequences[sequence_index - 1] if sequence_index > 0 else None
        next_sequence = board.sequences[sequence_index + 1] if sequence_index + 1 < len(board.sequences or []) else None
        start_info = self._extract_sequence_continuity_state(sequence, "start")
        end_info = self._extract_sequence_continuity_state(sequence, "end")
        video_reference_items = get_sequence_video_generation_references(project, sequence.sequence_id)
        missing_reference_kinds = self._missing_video_reference_kinds(video_reference_items)
        continuity_risk = self._score_sequence_continuity_risk(
            sequence=sequence,
            next_sequence=next_sequence,
            start_state=start_info["state"],
            end_state=end_info["state"],
            missing_reference_kinds=missing_reference_kinds,
        )
        timeline_beats = self.build_sequence_timeline_action_script(sequence, board, duration_sec=sequence.duration_sec)
        audio_plan = self.build_sequence_audio_dialogue_plan(sequence, board, timeline_beats)
        beat_cue_lookup = self._dialogue_cues_lookup_by_beat(board, sequence.sequence_id)
        dialogue_cues_block = self._build_sequence_dialogue_cues_prompt_block(board, sequence)
        time_range = sequence.time_range or self._format_time_range(sequence.start_sec, sequence.end_sec)
        duration = round(sequence.duration_sec)
        style_parts = []
        if info:
            style_parts = [
                info.genre,
                info.visual_style,
                info.color_tone,
                info.rhythm_design,
            ]
        project_style = ", ".join([part for part in style_parts if part]) or "follow the supplied storyboard style"
        target_feeling = info.target_feeling if info and info.target_feeling else "follow the current sequence emotion"
        drama_core_context = self._format_drama_core_video_context(board, sequence)
        timeline_lines = []
        for beat in timeline_beats:
            timeline_line = (
                f"{beat['time_range']} | {beat['beat_id']} | "
                f"{beat.get('shot_size') or ''} | {beat.get('camera_movement') or beat.get('camera') or ''} | "
                f"{beat.get('action') or ''}"
            )
            if beat.get("emotion"):
                timeline_line += f" | emotion: {beat['emotion']}"
            linked_cue = beat_cue_lookup.get(beat.get("beat_id") or "")
            if linked_cue and linked_cue.text:
                timeline_line += f" | cue: {self._compact_text(self._format_dialogue_cue_video_line(linked_cue), 72)}"
            elif beat.get("dialogue_or_narration"):
                timeline_line += f" | dialogue: {beat['dialogue_or_narration']}"
            if beat.get("transition"):
                timeline_line += f" | transition: {beat['transition']}"
            if beat.get("sfx"):
                timeline_line += f" | sfx cue: {beat['sfx']}"
            timeline_lines.append(timeline_line)
        timeline_source = self._get_sequence_video_timeline_source(sequence)
        if timeline_source == "none":
            logger.warning(
                "Sequence video timeline missing; no creative fallback will be generated.",
                extra={
                    "project_id": project.project_id,
                    "sequence_id": sequence.sequence_id,
                },
            )
        narration_lines = audio_plan["narration_lines"]
        dialogue_lines = audio_plan["dialogue_lines"]
        subtitle_lines = audio_plan["subtitle_lines"]
        audio_sfx = audio_plan["audio_sfx"]
        has_sequence_board_reference = any(
            item.get("kind") == "current_sequence_storyboard_board"
            for item in video_reference_items
        )
        if not has_sequence_board_reference:
            logger.warning(
                "Current sequence storyboard board image missing; video prompt will continue without using global board fallback.",
                extra={
                    "project_id": project.project_id,
                    "sequence_id": sequence.sequence_id,
                },
            )
        primary_reference_instruction = (
            "The storyboard board reference image is ONLY a director reference for this 15-second sequence. "
            "Use it to understand shot order, action rhythm, character positions, camera movement, spatial continuity, and key compositions."
            if has_sequence_board_reference
            else
            "Current sequence storyboard board image missing; video prompt will continue without using global board fallback. "
            "Use the supplied active character, scene, prop, and effect references plus this prompt; do not substitute the 90s master board or another Sequence board."
        )
        opening_continuity_lines = []
        if sequence.opening_frame_description:
            opening_continuity_lines.append(
                f"- opening_frame_description: {self._compact_text(sequence.opening_frame_description, 220)}"
            )
        if sequence.continuity_from_previous:
            opening_continuity_lines.append(
                f"- continuity_from_previous: {self._compact_text(sequence.continuity_from_previous, 220)}"
            )
        if sequence.ending_frame_description:
            opening_continuity_lines.append(
                f"- ending_frame_description: {self._compact_text(sequence.ending_frame_description, 220)}"
            )
        if sequence.continuity_to_next:
            opening_continuity_lines.append(
                f"- continuity_to_next: {self._compact_text(sequence.continuity_to_next, 220)}"
            )
        parts = [
            "Prompt policy: seedance_sequence_video_v1.",
            primary_reference_instruction,
            "The final output must be a full-screen cinematic video, not an animation of the storyboard board itself. "
            "Do NOT make the video look like a moving storyboard sheet. "
            "Do NOT generate storyboard panel borders, panel numbers, labels, captions, text, tables, UI elements, poster layout, presentation slide layout, PPT layout, or grid frames. "
            "Do NOT generate fake interface elements, storyboard labels, or visible layout marks from the reference image. "
            "分镜板图只是导演参考，不是视频画面本身；最终视频必须是全屏电影画面；禁止生成分镜边框、编号、文字、标签、表格、UI、PPT、海报排版和网格。",
            f"Create a single {duration}s cinematic video segment for {sequence.sequence_id}: {sequence.title}.",
            f"Time range: {time_range}.",
            f"Story purpose: {sequence.story_purpose}.",
            f"Sequence summary: {sequence.summary or sequence.story_purpose}.",
            ("Opening / Ending / Continuity Fields:\n" + "\n".join(opening_continuity_lines)) if opening_continuity_lines else "",
            f"Visual style: {project_style}.",
            f"Tone / feeling: {target_feeling}.",
            ("Drama Core:\n" + drama_core_context) if drama_core_context else "",
            "Continuity:\n"
            f"- Previous: {self._build_clean_previous_context(previous_sequence)}\n"
            f"- Current Start: {start_info['state']}\n"
            f"- Current End: {end_info['state']}\n"
            f"- Next Bridge: {self._build_clean_next_bridge(sequence, next_sequence)}\n"
            f"- Continuity Risk: {continuity_risk['level']} ({', '.join(continuity_risk['reasons']) if continuity_risk['reasons'] else 'clear storyboard continuity'})\n"
            "- First 1-2 seconds should visually start from opening_frame_description when provided and continue continuity_from_previous when provided.\n"
            "- Final 1-2 seconds should visually land on ending_frame_description when provided and prepare continuity_to_next when provided.\n"
            "- Preserve character identity, costume, props, weapons, scene style, lighting, and spatial direction across the full 15 seconds.",
            "Timeline Action Script:\n"
            f"timeline_source={timeline_source}; timeline_duration_strategy=dynamic_from_sequence; timeline_fixed_2s_segments=false.\n"
            "Follow the beats in chronological order according to the Timeline Action Script. "
            "Each beat action must connect continuously into the next beat; do not skip, reshuffle, or merge the beat order. "
            f"The beat durations follow the story rhythm and must cover the full {duration}s segment.\n"
            + ("\n".join(timeline_lines) if timeline_lines else "No beats or shots are available; do not generate a default timeline or default actions."),
            dialogue_cues_block,
            self._build_audio_dialogue_subtitle_plan_block(
                narration_lines=narration_lines,
                dialogue_lines=dialogue_lines,
                subtitle_lines=subtitle_lines,
                audio_sfx=audio_sfx,
            ),
            "Dynamic motion requirements:\n"
            "- Prioritize continuous dynamic action over static posing.\n"
            "- Prioritize clear motion, interaction, camera movement, or visual state change.\n"
            "- Each timeline beat should introduce a meaningful new visual or narrative development.\n"
            "- Avoid holding the same pose for too long.\n"
            "- Avoid filling time only with idle drifting, repeated glow, or static atmosphere.\n"
            "- Maintain identity and key object stability while allowing large, clear movement.",
            "Audio and subtitle requirements:\n"
            "- Dialogue/subtitle cues are story rhythm hints for post subtitle/TTS; do not render them as storyboard panel text, labels, borders, tables, or UI.\n"
            "- When narration or dialogue is present in the plan above, prefer clear spoken Chinese and readable Simplified Chinese subtitles.\n"
            "- Distribute subtitles across timeline beats; keep them short and readable.\n"
            "- Do not invent lines that are not in the supplied dialogue/subtitle plan.\n"
            "- Do not add random extra text.\n"
            "- Do not add watermark or logo.",
            "Originality / reference use:\n"
            "- Use only the supplied project reference images for identity, scene, props, costume, color, and motion consistency.\n"
            "- Follow only the current sequence storyboard board and active character / scene / prop references. Do not use the global 90s visual board as a direct video reference.\n"
            "- Avoid resemblance to recognizable existing films, animation, games, public figures, brands, logos, or commercial characters.",
        ]
        return "\n".join([part for part in parts if part])

    def build_sequence_seedance_video_prompt_metadata(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> Dict[str, Any]:
        board = project.board
        if board is None:
            return {}
        timeline_beats = self.build_sequence_timeline_action_script(sequence, board, duration_sec=sequence.duration_sec)
        audio_plan = self.build_sequence_audio_dialogue_plan(sequence, board, timeline_beats)
        line_count = len(audio_plan.get("dialogue_lines", [])) + len(audio_plan.get("narration_lines", []))
        timeline_source = self._get_sequence_video_timeline_source(sequence)
        sequence_beats = self._get_sequence_beats(sequence)
        return {
            "prompt_policy": "seedance_sequence_video_v1",
            "prompt_version": "dynamic_timeline_dialogue_continuity_v3",
            "has_timeline_action_script": bool(timeline_beats),
            "timeline_beat_count": len(timeline_beats),
            "beat_count": len(sequence_beats),
            "timeline_duration_strategy": "dynamic_from_sequence",
            "timeline_fixed_2s_segments": False,
            "timeline_total_duration_sec": float(sequence.duration_sec or 15),
            "timeline_source": timeline_source,
            "expanded_single_state_sequence": timeline_source == "sequence.shots" and len(sequence.shots or []) < 4,
            "has_dynamic_continuity_prompt": True,
            "storyboard_board_as_director_reference_only": True,
            "forbid_storyboard_layout_in_video": True,
            "has_dialogue_or_narration_plan": bool(line_count),
            "actual_dialogue_or_narration_line_count": line_count,
            "has_subtitle_plan": bool(audio_plan.get("subtitle_lines")),
            "has_audio_sfx_plan": bool(audio_plan.get("audio_sfx")),
            "continuity_source": "storyboard_board_sequences",
            "dialogue_source": audio_plan.get("dialogue_source", "none"),
            "dynamic_action_constraints": True,
            **self._board_dialogue_cue_metadata(board, sequence),
            **get_sequence_video_reference_metadata(
                get_sequence_video_generation_references(project, sequence.sequence_id)
            ),
        }

    def _get_sequence_video_timeline_source(self, sequence: Sequence) -> str:
        if self._get_sequence_beats(sequence):
            return "sequence.beats"
        if sequence.shots:
            return "sequence.shots"
        return "none"

    def _get_sequence_index(self, board: StoryboardBoard, sequence: Sequence) -> int:
        for index, item in enumerate(board.sequences or []):
            if item.sequence_id == sequence.sequence_id:
                return index
        return 0

    def _format_drama_core_context(self, board: StoryboardBoard) -> str:
        drama_core = getattr(board, "drama_core", None)
        if drama_core is None:
            return ""
        lines = []
        field_labels = (
            ("logline", "Logline"),
            ("core_conflict", "Core conflict"),
            ("character_relationship", "Character relationship"),
            ("protagonist_goal", "Protagonist goal"),
            ("antagonist_goal", "Antagonist goal"),
            ("hidden_truth", "Hidden truth"),
            ("emotional_arc", "Emotional arc"),
            ("opening_hook", "Opening hook"),
            ("midpoint_turn", "Midpoint turn"),
            ("climax_choice", "Climax choice"),
            ("ending_memory_point", "Ending memory point"),
        )
        for field_name, label in field_labels:
            value = self._compact_text(getattr(drama_core, field_name, ""), 180)
            if value:
                lines.append(f"- {label}: {value}")
        key_lines = [
            self._compact_text(line, 80)
            for line in (drama_core.key_lines or [])
            if self._compact_text(line, 80)
        ]
        if key_lines:
            lines.append("- Key lines: " + " / ".join(key_lines[:6]))
        return "\n".join(lines)

    def _format_drama_core_video_context(self, board: StoryboardBoard, sequence: Sequence) -> str:
        drama_core = getattr(board, "drama_core", None)
        if drama_core is None:
            return ""
        lines = []
        for field_name, label in (
            ("core_conflict", "Core conflict"),
            ("emotional_arc", "Emotional arc"),
        ):
            value = self._compact_text(getattr(drama_core, field_name, ""), 140)
            if value:
                lines.append(f"- {label}: {value}")
        if sequence.summary:
            lines.append(f"- Current sequence summary: {self._compact_text(sequence.summary, 140)}")
        sequence_text = " ".join([
            sequence.story_purpose or "",
            sequence.summary or "",
            " ".join(beat.dialogue_or_subtitle or "" for beat in sequence.beats or []),
            " ".join(shot.dialogue_or_subtitle or "" for shot in sequence.shots or []),
        ])
        key_lines = [
            self._compact_text(line, 70)
            for line in (drama_core.key_lines or [])
            if line and line in sequence_text
        ]
        if key_lines:
            lines.append("- Relevant key lines: " + " / ".join(key_lines[:3]))
        return "\n".join(lines)

    def build_sequence_continuity_context(self, board: StoryboardBoard, sequence_index: int) -> Dict[str, str]:
        sequences = list(board.sequences or [])
        if not sequences:
            return {
                "previous_context": "This is the opening segment. Establish the world, main subjects, spatial relationship, and initial dramatic situation based on the current storyboard.",
                "current_start": "The current segment starts according to the current sequence storyboard.",
                "current_end": "The current segment should end according to the current sequence transition.",
                "next_bridge": "This is the final segment. Resolve or close the current visual action according to the storyboard.",
            }
        sequence_index = max(0, min(sequence_index, len(sequences) - 1))
        current = sequences[sequence_index]
        previous = sequences[sequence_index - 1] if sequence_index > 0 else None
        next_sequence = sequences[sequence_index + 1] if sequence_index + 1 < len(sequences) else None

        if previous:
            last_shot = (previous.shots or [])[-1] if previous.shots else None
            previous_detail = self._compact_text(
                self._shot_motion_text(last_shot) if last_shot else previous.story_purpose,
                180,
            )
            previous_context = f"The previous segment ended with: {previous.sequence_id} {previous.title}; {previous.story_purpose}; {previous_detail}."
        else:
            previous_context = "This is the opening segment. Establish the world, main subjects, spatial relationship, and initial dramatic situation based on the current storyboard."

        first_shot = (current.shots or [None])[0] if current.shots else None
        last_shot = (current.shots or [])[-1] if current.shots else None
        current_start = (
            "The current segment starts with: "
            f"{current.sequence_id} {current.title}; {current.story_purpose}; "
            f"{self._compact_text(self._shot_motion_text(first_shot) if first_shot else current.story_purpose, 180)}."
        )
        current_end = (
            "The current segment should end with: "
            f"{self._compact_text(self._shot_motion_text(last_shot) if last_shot else current.story_purpose, 180)}"
            f"; transition: {self._compact_text(last_shot.transition, 60) if last_shot and last_shot.transition else self._select_sequence_transition_cue(current)}."
        )
        if next_sequence:
            next_first = (next_sequence.shots or [None])[0] if next_sequence.shots else None
            next_bridge = (
                "The ending should naturally lead into the next segment: "
                f"{next_sequence.sequence_id} {next_sequence.title}; {next_sequence.story_purpose}; "
                f"{self._compact_text(self._shot_motion_text(next_first) if next_first else next_sequence.story_purpose, 180)}."
            )
        else:
            next_bridge = "This is the final segment. Resolve or close the current visual action according to the storyboard."
        return {
            "previous_context": previous_context,
            "current_start": current_start,
            "current_end": current_end,
            "next_bridge": next_bridge,
        }

    def build_sequence_timeline_action_script(
        self,
        sequence: Sequence,
        board: StoryboardBoard,
        duration_sec: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        duration = max(4.0, float(duration_sec or sequence.duration_sec or 15))
        sequence_beats = self._get_sequence_beats(sequence)
        if sequence_beats:
            return [
                self._format_sequence_beat_as_timeline_item(index, beat, len(sequence_beats), duration)
                for index, beat in enumerate(sequence_beats[:10], start=1)
            ]
        shots = list(sequence.shots or [])
        if not shots:
            return []
        beat_count = min(10, len(shots))
        breakpoints = self._build_shot_based_timeline_breakpoints(sequence, shots[:beat_count], duration)
        if not breakpoints:
            breakpoints = self._build_weighted_timeline_breakpoints(duration, [1.0] * beat_count)
        return [
            self._format_shot_as_timeline_item(index, shot, breakpoints[index - 1], breakpoints[index])
            for index, shot in enumerate(shots[:beat_count], start=1)
        ]

    def _format_shot_as_timeline_item(
        self,
        index: int,
        shot: Shot,
        start_sec: float,
        end_sec: float,
    ) -> Dict[str, str]:
        dialogue = self._compact_text(shot.dialogue_or_subtitle, 44) if shot.dialogue_or_subtitle else ""
        return {
            "beat_id": f"B{index}",
            "time_range": f"{self._format_timeline_seconds(start_sec)}-{self._format_timeline_seconds(end_sec)}",
            "shot_size": self._compact_text(shot.camera_shot_size, 40),
            "camera_movement": self._compact_text(shot.camera_movement, 60),
            "camera": self._compact_text(self._shot_camera_text(shot), 80),
            "action": self._compact_text(self._shot_action_text(shot), 130),
            "environment_reaction": self._compact_text(self._shot_environment_text(shot), 110),
            "emotion": self._compact_text(shot.emotion, 44),
            "dialogue_or_narration": dialogue,
            "subtitle": dialogue,
            "sfx": self._compact_text(self._shot_sfx_text(shot), 90),
            "transition": self._compact_text(shot.transition, 60),
        }

    def _get_sequence_beats(self, sequence: Sequence) -> List[SequenceBeat]:
        return [
            beat for beat in (sequence.beats or [])
            if beat and (beat.visual_action or beat.character_action or beat.video_prompt)
        ]

    def _format_sequence_beat_as_timeline_item(
        self,
        index: int,
        beat: SequenceBeat,
        total: int,
        duration_sec: float,
    ) -> Dict[str, str]:
        return {
            "beat_id": beat.beat_id or f"B{index}",
            "time_range": beat.time_range or self._format_beat_time_range_for_index(index, total, duration_sec),
            "shot_size": self._compact_text(beat.shot_size, 40),
            "camera_movement": self._compact_text(beat.camera_movement, 60),
            "camera": self._compact_text(" ".join([beat.shot_size, beat.camera_movement]).strip(), 80),
            "action": self._compact_text(beat.visual_action or beat.character_action or beat.video_prompt, 120),
            "environment_reaction": self._compact_text(beat.visual_action or beat.video_prompt, 100),
            "emotion": self._compact_text(beat.emotion, 44),
            "dialogue_or_narration": self._compact_text(beat.dialogue_or_subtitle, 44),
            "subtitle": self._compact_text(beat.dialogue_or_subtitle, 44),
            "sfx": self._compact_text(beat.sfx, 60),
            "transition": self._compact_text(beat.transition, 60),
            "video_prompt": self._compact_text(beat.video_prompt, 80),
        }

    def _format_beat_time_range_for_index(self, index: int, total: int, duration_sec: float) -> str:
        total = max(1, total)
        start = duration_sec * (index - 1) / total
        end = duration_sec * index / total
        return f"{self._format_timeline_seconds(start)}-{self._format_timeline_seconds(end)}"

    def _infer_timeline_beat_count(self, sequence: Sequence, board: StoryboardBoard) -> int:
        shots = list(sequence.shots or [])
        text = " ".join([
            sequence.title or "",
            sequence.story_purpose or "",
            " ".join(self._shot_motion_text(shot) for shot in shots),
            board.project_info.rhythm_design if board and board.project_info else "",
        ]).lower()
        explicit_dialogue_count = len([
            shot for shot in shots
            if self._compact_text(shot.dialogue_or_subtitle, 36) and self._compact_text(shot.dialogue_or_subtitle, 36) != "无"
        ])
        action_markers = (
            "冲", "撞", "追", "跑", "转", "变", "爆", "切", "推", "拉", "靠近", "离开",
            "dash", "run", "move", "reveal", "rotate", "switch", "impact", "chase", "transition",
        )
        action_density = sum(1 for marker in action_markers if marker in text)
        if len(shots) >= 4:
            return min(10, max(4, len(shots)))
        quiet_or_showcase = any(keyword in text for keyword in ("产品", "展示", "旅行", "氛围", "情绪", "showcase", "travel", "mood", "ambient"))
        if explicit_dialogue_count >= 4 or action_density >= 6:
            return 8
        if action_density >= 4 or explicit_dialogue_count >= 2:
            return 7
        if quiet_or_showcase:
            return 4 if len(shots) <= 1 else 5
        return 5 if len(shots) <= 1 else 6

    def _build_shot_based_timeline_breakpoints(
        self,
        sequence: Sequence,
        shots: List[Shot],
        duration: float,
    ) -> Optional[List[float]]:
        points: List[float] = []
        sequence_start = float(sequence.start_sec or 0)
        sequence_end = float(sequence.end_sec or sequence_start + duration)
        sequence_duration = max(0.01, sequence_end - sequence_start)
        for index, shot in enumerate(shots):
            start = max(0.0, float(shot.start_sec or sequence_start) - sequence_start)
            end = max(start, float(shot.end_sec or sequence_start) - sequence_start)
            if sequence_duration and abs(sequence_duration - duration) > 0.01:
                start = start * duration / sequence_duration
                end = end * duration / sequence_duration
            if index == 0:
                points.append(round(start, 1))
            points.append(round(end, 1))
        if not points:
            return None
        points[0] = 0.0
        points[-1] = round(duration, 1)
        for index in range(1, len(points)):
            if points[index] <= points[index - 1]:
                return None
        return points

    def _shot_timeline_weight(self, shot: Shot) -> float:
        text = " ".join([
            shot.screen_content or "",
            shot.character_action or "",
            shot.camera_movement or "",
            shot.dialogue_or_subtitle or "",
            " ".join(shot.sound_effects or []),
        ]).lower()
        weight = 1.0
        if shot.dialogue_or_subtitle and shot.dialogue_or_subtitle != "无":
            weight += 0.3
        if any(keyword in text for keyword in ("close", "特写", "情绪", "展示", "reveal", "showcase")):
            weight += 0.4
        if any(keyword in text for keyword in ("冲", "撞", "切", "爆", "impact", "dash", "switch")):
            weight -= 0.2
        return max(0.6, min(1.8, weight))

    def _expanded_timeline_weights(self, sequence: Sequence, board: StoryboardBoard, beat_count: int) -> List[float]:
        text = " ".join([
            sequence.title or "",
            sequence.story_purpose or "",
            " ".join(self._shot_motion_text(shot) for shot in sequence.shots or []),
            board.project_info.genre if board and board.project_info else "",
        ]).lower()
        quiet_or_showcase = any(keyword in text for keyword in ("产品", "展示", "旅行", "氛围", "情绪", "showcase", "travel", "mood", "ambient"))
        if quiet_or_showcase:
            base = [1.3, 1.6, 1.4, 1.1, 0.9, 0.8, 0.7, 0.7, 0.6, 0.6]
        else:
            base = [0.9, 1.0, 0.9, 1.1, 0.9, 0.8, 0.7, 0.7, 0.6, 0.6]
        return base[:beat_count]

    def _build_weighted_timeline_breakpoints(self, duration: float, weights: List[float]) -> List[float]:
        if not weights:
            weights = [1.0]
        total = sum(max(0.1, weight) for weight in weights)
        points = [0.0]
        elapsed = 0.0
        for weight in weights[:-1]:
            elapsed += duration * max(0.1, weight) / total
            points.append(round(elapsed, 1))
        points.append(round(duration, 1))
        points[0] = 0.0
        return points

    def _format_timeline_seconds(self, value: float) -> str:
        return f"{value:.1f}s"

    def _get_board_dialogue_cues(self, board: StoryboardBoard) -> List[DialogueCue]:
        return list(board.dialogue_cues or [])

    def _get_sequence_dialogue_cues(self, board: StoryboardBoard, sequence_id: str) -> List[DialogueCue]:
        target = (sequence_id or "").strip()
        return [
            cue
            for cue in self._get_board_dialogue_cues(board)
            if (cue.sequence_id or "").strip() == target
        ]

    def _dialogue_cues_lookup_by_beat(
        self,
        board: StoryboardBoard,
        sequence_id: str,
    ) -> Dict[str, DialogueCue]:
        lookup: Dict[str, DialogueCue] = {}
        for cue in self._get_sequence_dialogue_cues(board, sequence_id):
            beat_id = (cue.beat_id or "").strip()
            if beat_id and beat_id not in lookup:
                lookup[beat_id] = cue
        return lookup

    def _format_dialogue_cue_video_line(self, cue: DialogueCue) -> str:
        text = self._compact_text(cue.text, 48)
        if not text:
            return ""
        cue_type = (cue.cue_type or "dialogue").strip()
        time_range = (cue.time_range or "").strip()
        if cue_type == "dialogue":
            speaker = (cue.speaker or "").strip()
            body = f"{speaker}: {text}" if speaker else text
        elif cue_type == "narration":
            speaker = (cue.speaker or "narrator").strip()
            body = f"{speaker}: {text}"
        elif cue_type == "inner_voice":
            speaker = (cue.speaker or "").strip()
            body = f"{speaker} (inner): {text}" if speaker else f"(inner): {text}"
        else:
            body = text
        if time_range:
            return f"{time_range} | {cue_type} | {body}"
        return f"{cue_type} | {body}"

    def _build_sequence_dialogue_cues_prompt_block(
        self,
        board: StoryboardBoard,
        sequence: Sequence,
    ) -> str:
        cues = self._get_sequence_dialogue_cues(board, sequence.sequence_id)
        if not cues:
            return ""
        lines = [
            "Dialogue / Subtitle Cues for this sequence:",
            "Story rhythm hints for subtitle/TTS/post editing only; do not render as storyboard layout text, panel labels, tables, or large on-screen typography.",
        ]
        for cue in cues[:4]:
            formatted = self._format_dialogue_cue_video_line(cue)
            if formatted:
                lines.append(f"- {formatted}")
        return "\n".join(lines)

    def _format_audio_line_from_cue(self, cue: DialogueCue) -> str:
        text = self._compact_text(cue.text, 36)
        if not text:
            return ""
        if cue.cue_type in ("dialogue", "inner_voice"):
            speaker = (cue.speaker or "").strip() or "角色"
            return f"{speaker}：“{text}”"
        if cue.cue_type == "narration":
            speaker = (cue.speaker or "旁白").strip()
            return f"{speaker}：{text}"
        return text

    def _build_audio_dialogue_subtitle_plan_block(
        self,
        narration_lines: List[str],
        dialogue_lines: List[str],
        subtitle_lines: List[str],
        audio_sfx: List[str],
    ) -> str:
        sections: List[str] = []
        if narration_lines:
            sections.append("Narration:\n" + "\n".join(f"- {line}" for line in narration_lines))
        if dialogue_lines:
            sections.append("Dialogue:\n" + "\n".join(f"- {line}" for line in dialogue_lines))
        if subtitle_lines:
            sections.append("Subtitles:\n" + "\n".join(f"- {line}" for line in subtitle_lines))
        if audio_sfx:
            sections.append("Audio:\n" + "\n".join(f"- {line}" for line in audio_sfx))
        if not sections:
            return ""
        return "Audio / Dialogue / Subtitle Plan:\n" + "\n".join(sections) + "\n"

    def _board_dialogue_cue_metadata(
        self,
        board: StoryboardBoard,
        sequence: Optional[Sequence] = None,
    ) -> Dict[str, Any]:
        cues = self._get_board_dialogue_cues(board)
        sequence_cues = (
            self._get_sequence_dialogue_cues(board, sequence.sequence_id)
            if sequence is not None
            else []
        )
        return {
            "dialogue_cue_count": len(cues),
            "sequence_dialogue_cue_count": len(sequence_cues),
            "dialogue_cue_source": (
                "storyboard.dialogue_cues"
                if sequence_cues or cues
                else "none"
            ),
            "has_opening_hook_cue": any(
                "opening" in (cue.intent or "").lower() or "hook" in (cue.intent or "").lower()
                for cue in cues
            ),
            "has_ending_memory_cue": any(
                "ending" in (cue.intent or "").lower() or "memory" in (cue.intent or "").lower()
                for cue in cues
            ),
        }

    def build_sequence_audio_dialogue_plan(
        self,
        sequence: Sequence,
        board: StoryboardBoard,
        timeline_beats: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        sequence_cues = self._get_sequence_dialogue_cues(board, sequence.sequence_id)
        dialogue_lines: List[str] = []
        narration_lines: List[str] = []
        subtitle_lines: List[str] = []
        dialogue_source = "none"

        if sequence_cues:
            dialogue_source = "storyboard.dialogue_cues"
            for cue in sequence_cues:
                if cue.cue_type == "narration":
                    line = self._format_audio_line_from_cue(cue)
                    if line:
                        narration_lines.append(line)
                elif cue.cue_type in ("dialogue", "inner_voice"):
                    line = self._format_audio_line_from_cue(cue)
                    if line:
                        dialogue_lines.append(line)
                elif cue.cue_type == "subtitle" and cue.text:
                    subtitle_lines.append(self._compact_text(cue.text, 36))
            if not subtitle_lines:
                subtitle_lines = [
                    self._compact_text(cue.text, 36)
                    for cue in sequence_cues
                    if cue.text
                ]
        else:
            beat_lines: List[str] = []
            for beat in sequence.beats or []:
                line = self._compact_text(beat.dialogue_or_subtitle, 36)
                if line and line not in beat_lines and line != "无":
                    beat_lines.append(line)
            for shot in sequence.shots or []:
                line = self._compact_text(shot.dialogue_or_subtitle, 36)
                if line and line not in beat_lines and line != "无":
                    beat_lines.append(line)
            subtitle_lines = beat_lines
            if beat_lines:
                dialogue_source = "storyboard.beats"

        audio_sfx: List[str] = []
        for beat in timeline_beats:
            sfx = beat.get("sfx")
            if sfx and sfx not in audio_sfx:
                audio_sfx.append(sfx)

        return {
            "narration_lines": narration_lines,
            "dialogue_lines": dialogue_lines,
            "subtitle_lines": subtitle_lines,
            "audio_sfx": audio_sfx,
            "dialogue_source": dialogue_source,
        }

    def _shot_motion_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        values = [
            getattr(shot.prompts, "seedance_prompt", "") if shot.prompts else "",
            shot.screen_content,
            shot.character_action,
            shot.transition,
        ]
        return "; ".join([value for value in values if value])

    def _shot_action_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        return shot.character_action or (shot.prompts.seedance_prompt if shot.prompts else "") or shot.screen_content

    def _shot_screen_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        return shot.screen_content or shot.storyboard_image_description or self._shot_action_text(shot)

    def _shot_camera_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        return " ".join([value for value in [shot.camera_shot_size, shot.camera_movement] if value])

    def _shot_environment_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        values = [shot.lighting, shot.screen_content, shot.emotion]
        return "; ".join([value for value in values if value])

    def _shot_sfx_text(self, shot: Optional[Shot]) -> str:
        if shot is None:
            return ""
        return ", ".join(shot.sound_effects or [])

    def _build_environment_from_board(self, board: StoryboardBoard) -> str:
        scene = board.scenes[0] if board.scenes else None
        notes = board.notes
        return self._compact_text(
            "; ".join([
                scene.name if scene else "",
                scene.lighting if scene else "",
                scene.weather_and_atmosphere if scene else "",
                notes.lighting_design if notes else "",
                notes.audio_design if notes else "",
            ]),
            120,
        )

    CONTINUITY_TEMPLATE_PATTERNS = (
        "use this storyboard image as the first frame",
        "maintain character identity",
        "prevent extra limbs",
        "prevent weapon disappearing",
        "avoid face deformation",
        "avoid watermark",
        "keep character identity",
        "use the provided reference images",
        "cinematic video segment",
        "generate_audio",
        "first reference image",
        "reference image",
        "storyboard labels",
        "no random text",
        "no logo",
        "保持角色一致",
        "防止多手多脚",
        "防止武器消失",
        "不要水印",
        "不要随机文字",
        "参考图",
        "分镜图作为首帧",
    )

    CONTINUITY_ACTION_STATE_WORDS = (
        "走", "跑", "冲", "撞", "推", "拉", "转", "落", "升", "爆", "爆发", "亮", "发光", "暗", "靠近", "远离",
        "打开", "关闭", "拿起", "放下", "出现", "消失", "切入", "切出", "转场", "对峙", "碰撞",
        "进入", "离开", "站", "立", "坐", "看", "回头", "移动", "变化", "聚焦", "压下", "散开", "吹拂", "涌动", "交错",
        "move", "enter", "exit", "turn", "rise", "fall", "open", "close", "reveal", "hide",
        "impact", "shift", "transition", "approach", "leave", "stand", "look", "focus", "change",
    )

    def _clean_continuity_text(self, text: str) -> str:
        return self._clean_continuity_text_with_flag(text)[0]

    def _clean_continuity_text_with_flag(self, text: str) -> tuple:
        if not text:
            return "", False
        removed = False
        normalized = " ".join(str(text).replace("\n", " ").split())
        chunks = re.split(r"(?<=[。！？.!?])\s+|[；;]\s*|\s+-\s+", normalized)
        kept: List[str] = []
        for chunk in chunks:
            value = chunk.strip(" -•\t")
            if not value:
                continue
            lower = value.lower()
            if any(pattern in lower or pattern in value for pattern in self.CONTINUITY_TEMPLATE_PATTERNS):
                removed = True
                continue
            kept.append(value)
        if not kept and normalized:
            lower = normalized.lower()
            if any(pattern in lower or pattern in normalized for pattern in self.CONTINUITY_TEMPLATE_PATTERNS):
                return "", True
        return self._compact_text("；".join(kept), 260), removed

    def _extract_sequence_continuity_state(self, sequence: Sequence, position: str) -> Dict[str, Any]:
        shots = list(sequence.shots or [])
        shot = shots[0] if position == "start" and shots else (shots[-1] if shots else None)
        candidates: List[tuple] = []
        if position == "start":
            if sequence.opening_frame_description:
                candidates.append(("sequence.opening_frame_description", sequence.opening_frame_description))
            if sequence.continuity_from_previous:
                candidates.append(("sequence.continuity_from_previous", sequence.continuity_from_previous))
            if sequence.beats:
                first_beat = sequence.beats[0]
                candidates.append(("sequence.beats[0].visual_action", first_beat.visual_action))
                candidates.append(("sequence.beats[0].character_action", first_beat.character_action))
        else:
            if sequence.ending_frame_description:
                candidates.append(("sequence.ending_frame_description", sequence.ending_frame_description))
            if sequence.continuity_to_next:
                candidates.append(("sequence.continuity_to_next", sequence.continuity_to_next))
            if sequence.beats:
                last_beat = sequence.beats[-1]
                candidates.append(("sequence.beats[-1].visual_action", last_beat.visual_action))
                candidates.append(("sequence.beats[-1].character_action", last_beat.character_action))
                candidates.append(("sequence.beats[-1].transition", last_beat.transition))
        if shot is not None:
            if shot.screen_content:
                candidates.append(("shot.screen_content", shot.screen_content))
            if shot.character_action:
                candidates.append(("shot.character_action", shot.character_action))
            if position == "end" and shot.transition:
                candidates.append(("shot.transition", shot.transition))
        if sequence.story_purpose:
            candidates.append(("story_purpose", sequence.story_purpose))
        if sequence.title:
            candidates.append(("title", sequence.title))
        if shot is not None and shot.prompts and shot.prompts.seedance_prompt:
            candidates.append(("video_prompt", shot.prompts.seedance_prompt))

        fallback = ""
        fallback_source = ""
        fallback_removed = False
        removed_any = False
        for source, raw in candidates:
            cleaned, removed = self._clean_continuity_text_with_flag(raw)
            removed_any = removed_any or removed
            if cleaned and not fallback:
                fallback = cleaned
                fallback_source = source
                fallback_removed = removed
            if self._has_continuity_action_state(cleaned) or len(cleaned) >= 16:
                return {
                    "state": cleaned,
                    "source": source,
                    "removed_template": removed_any,
                }
        return {
            "state": fallback,
            "source": fallback_source or "empty",
            "removed_template": removed_any or fallback_removed,
        }

    def _has_continuity_action_state(self, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        return any(word in lower or word in text for word in self.CONTINUITY_ACTION_STATE_WORDS)

    def _sequence_start_state(self, sequence: Sequence) -> str:
        return self._extract_sequence_continuity_state(sequence, "start")["state"]

    def _sequence_end_state(self, sequence: Sequence) -> str:
        return self._extract_sequence_continuity_state(sequence, "end")["state"]

    def _score_sequence_continuity_risk(
        self,
        sequence: Sequence,
        next_sequence: Optional[Sequence],
        start_state: str,
        end_state: str,
        missing_reference_kinds: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        start_state = self._clean_continuity_text(start_state)
        end_state = self._clean_continuity_text(end_state)
        if not end_state or len(end_state) < 8:
            reasons.append("clean_end_state_missing_or_too_short")
        if not start_state or len(start_state) < 8:
            reasons.append("clean_start_state_missing_or_too_short")
        if self._contains_continuity_template_text(end_state) or self._contains_continuity_template_text(start_state):
            reasons.append("template_text_remaining")
        if not self._has_continuity_action_state(end_state):
            reasons.append("end_state_lacks_action_position_or_state")
        if not self._has_continuity_action_state(start_state):
            reasons.append("start_state_lacks_action_position_or_state")
        current_ids = self._sequence_reference_id_set(sequence)
        if not current_ids:
            reasons.append("sequence_lacks_character_scene_prop_references")
        if missing_reference_kinds:
            reasons.append("missing_ready_reference_assets:" + ",".join(missing_reference_kinds))
        if next_sequence is None:
            return {"level": "high" if reasons else "low", "reasons": reasons}
        next_start = self._sequence_start_state(next_sequence)
        if not next_start or len(next_start) < 8:
            reasons.append("next_start_state_missing_or_too_short")
        if not self._has_continuity_action_state(next_start):
            reasons.append("next_start_lacks_action_position_or_state")
        next_ids = self._sequence_reference_id_set(next_sequence)
        shared_ids = current_ids & next_ids
        if not shared_ids:
            reasons.append("from_to_subject_or_anchor_mismatch")
        has_transition = bool((sequence.shots or []) and (sequence.shots[-1].transition or "").strip())
        if not has_transition:
            reasons.append("missing_explicit_transition")
        generic_bridge = self._is_generic_bridge_state(
            f"{sequence.sequence_id} ends with: {end_state}. {next_sequence.sequence_id} starts with: {next_start}."
        )
        if generic_bridge:
            reasons.append("bridge_state_too_generic")
        high_reason_keys = {
            "clean_end_state_missing_or_too_short",
            "clean_start_state_missing_or_too_short",
            "template_text_remaining",
            "end_state_lacks_action_position_or_state",
            "start_state_lacks_action_position_or_state",
            "from_to_subject_or_anchor_mismatch",
            "sequence_lacks_character_scene_prop_references",
        }
        if any(reason in high_reason_keys or reason.startswith("missing_ready_reference_assets") for reason in reasons):
            return {"level": "high", "reasons": reasons}
        medium_reason_keys = {
            "next_start_state_missing_or_too_short",
            "next_start_lacks_action_position_or_state",
            "missing_explicit_transition",
            "bridge_state_too_generic",
        }
        if any(reason in medium_reason_keys for reason in reasons):
            return {"level": "medium", "reasons": reasons}
        return {"level": "low", "reasons": reasons}

    def _contains_continuity_template_text(self, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        return any(pattern in lower or pattern in text for pattern in self.CONTINUITY_TEMPLATE_PATTERNS)

    def _sequence_reference_id_set(self, sequence: Sequence) -> set:
        character_ids, scene_ids, prop_ids = self._collect_sequence_reference_ids(sequence)
        return {
            *[f"character:{item}" for item in character_ids],
            *[f"scene:{item}" for item in scene_ids],
            *[f"prop:{item}" for item in prop_ids],
        }

    def _missing_video_reference_kinds(self, reference_items: List[dict]) -> List[str]:
        present = {item.get("kind") for item in reference_items if item.get("url")}
        missing = []
        for kind, label in (
            ("character", "character_refs"),
            ("scene", "scene_refs"),
            ("prop", "prop_refs"),
        ):
            if kind not in present:
                missing.append(label)
        return missing

    def _build_clean_previous_context(self, previous_sequence: Optional[Sequence]) -> str:
        if previous_sequence is None:
            return (
                "This is the opening segment. Establish the world, main subjects, spatial relationship, "
                "and initial dramatic situation based on the current storyboard."
            )
        previous_end = self._sequence_end_state(previous_sequence) or previous_sequence.story_purpose
        return self._compact_text(
            f"The previous segment ended with: {previous_sequence.sequence_id} {previous_sequence.title}; {previous_end}.",
            300,
        )

    def _build_clean_next_bridge(self, sequence: Sequence, next_sequence: Optional[Sequence]) -> str:
        if next_sequence is None:
            return "This is the final segment. Resolve or close the current visual action according to the storyboard."
        current_end = self._sequence_end_state(sequence) or sequence.story_purpose
        next_start = self._sequence_start_state(next_sequence) or next_sequence.story_purpose
        return self._compact_text(
            f"The ending should naturally lead into the next segment: {next_sequence.sequence_id} {next_sequence.title}; "
            f"{sequence.sequence_id} ends with {current_end}; {next_sequence.sequence_id} starts with {next_start}.",
            360,
        )

    def _build_sequence_bridge_state(self, sequence: Sequence, next_sequence: Sequence) -> str:
        end_state = self._sequence_end_state(sequence) or sequence.story_purpose
        next_start = self._sequence_start_state(next_sequence)
        return self._compact_text(
            f"{sequence.sequence_id} ends with: {end_state}. {next_sequence.sequence_id} starts with: {next_start}.",
            420,
        )

    def _is_generic_bridge_state(self, bridge_state: str) -> bool:
        if not bridge_state or len(bridge_state) < 32:
            return True
        lower = bridge_state.lower()
        generic_markers = (
            "story purpose",
            "according to the storyboard",
            "current visual action",
            "starts with: .",
            "ends with: .",
            "建立",
            "推进",
        )
        if any(marker in lower or marker in bridge_state for marker in generic_markers):
            return not self._has_continuity_action_state(bridge_state)
        return False

    def _build_bridge_frame_prompt(self, sequence: Sequence, next_sequence: Sequence, bridge_state: str) -> str:
        character_ids = sorted(self._sequence_reference_id_set(sequence) | self._sequence_reference_id_set(next_sequence))
        return (
            "Create one optional bridge frame between two adjacent long-video Sequence segments. "
            f"From: {sequence.sequence_id} {sequence.title}. "
            f"To: {next_sequence.sequence_id} {next_sequence.title}. "
            f"Bridge state: {bridge_state} "
            f"Continuity anchors: {', '.join(character_ids) if character_ids else 'use current storyboard anchors'}. "
            "Do not introduce new story events; only clarify the visual transition between the two existing sequences."
        )

    def _video_segment_payload(self, asset: GeneratedAsset) -> dict:
        return {
            "sequence_id": asset.related_sequence_id,
            "url": asset.url or asset.local_path,
            "asset_id": asset.asset_id,
            "task_id": asset.task_id or asset.metadata_json.get("task_id"),
            "status": asset.status,
            "provider": asset.provider,
            "model": asset.model,
        }

    def _summarize_raw_response(self, raw_response: Any) -> Any:
        if not isinstance(raw_response, dict):
            return raw_response
        summary: Dict[str, Any] = {}
        for key in ("id", "task_id", "status", "video_url", "url", "error", "error_message", "message"):
            if key in raw_response:
                summary[key] = raw_response.get(key)
        content = raw_response.get("content")
        if isinstance(content, dict):
            summary["content"] = {
                key: content.get(key)
                for key in ("video_url", "last_frame_url")
                if key in content
            }
        metadata = raw_response.get("metadata")
        if isinstance(metadata, dict):
            summary["metadata"] = {
                key: metadata.get(key)
                for key in ("url",)
                if key in metadata
            }
        return summary or raw_response

    def _ensure_six_sequences(self, project: LongVideoProject) -> None:
        sequence_count = len(project.board.sequences[:6]) if project.board else 0
        if sequence_count < 6:
            raise ValueError(
                "StoryboardBoard must contain 6 sequences before generating sequence board images. "
                f"current_sequence_count={sequence_count}. Please regenerate the 90s StoryboardBoard first."
            )

    def _get_sequence_board_concurrency(self, max_workers: Optional[int]) -> int:
        env_value = os.getenv("LONG_VIDEO_SEQUENCE_BOARD_CONCURRENCY", "6")
        return _parse_bounded_int(max_workers if max_workers is not None else env_value, 6, 1, 8)

    def _select_sequence_board_targets(
        self,
        project: LongVideoProject,
        sequence_ids: Optional[List[str]] = None,
    ) -> List[Sequence]:
        sequences = list(project.board.sequences[:6]) if project.board else []
        if not sequence_ids:
            return sequences

        requested_ids: List[str] = []
        for sequence_id in sequence_ids:
            normalized = str(sequence_id).strip()
            if normalized and normalized not in requested_ids:
                requested_ids.append(normalized)

        lookup = {sequence.sequence_id: sequence for sequence in sequences}
        missing = [sequence_id for sequence_id in requested_ids if sequence_id not in lookup]
        if missing:
            raise ValueError(f"Sequence not found: {', '.join(missing)}")
        return [lookup[sequence_id] for sequence_id in requested_ids]

    def _generate_one_sequence_board_image(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> GeneratedAsset:
        now = self._now()
        provider = get_image_generation_provider()
        asset_id = f"asset-{int(time.time() * 1000)}-{sequence.sequence_id}-sequence-board"
        sequence_prompt = self.build_sequence_board_image_prompt(project, sequence)
        reference_images = self._get_sequence_reference_images(project, sequence)
        logger.info(
            "Sequence board generation: project_id=%s sequence_id=%s prompt_len=%s reference_count=%s references=%s",
            project.project_id,
            sequence.sequence_id,
            len(sequence_prompt),
            len(reference_images),
            self._get_sequence_reference_debug(project, sequence),
        )
        logger.info(
            "Sequence board image generation config: project_id=%s sequence_id=%s resolution=%s aspect_ratio=%s reference_count=%s generation_mode=%s",
            project.project_id,
            sequence.sequence_id,
            LONG_VIDEO_SEQUENCE_BOARD_RESOLUTION,
            "16:9",
            len(reference_images),
            "image_to_image",
        )
        if LONG_VIDEO_SEQUENCE_BOARD_RESOLUTION.strip().upper() == "4K":
            logger.warning(
                "4K generation may be unstable for this provider; consider LONG_VIDEO_*_RESOLUTION=2K"
            )

        try:
            if not reference_images:
                raise ValueError("Sequence board image generation requires at least the 90s visual master board reference")
            result = edit_image(
                prompt=sequence_prompt,
                image=reference_images,
                aspect_ratio="16:9",
                resolution=LONG_VIDEO_SEQUENCE_BOARD_RESOLUTION,
            )
            image_url = result.get("url") or result.get("image_url") or result.get("local_path")
            local_path = result.get("local_path") or result.get("url") or result.get("image_url")
            if not image_url:
                raise ValueError(f"Image generation result missing url: {result}")
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type="sequence_board_image",
                status="ready",
                url=image_url,
                local_path=local_path,
                source_prompt=sequence_prompt,
                generation_mode="image_to_image",
                provider=result.get("provider") or provider,
                related_sequence_id=sequence.sequence_id,
                metadata_json={
                    "reference_policy": REFERENCE_POLICY_SEQUENCE_BOARD,
                    "reference_debug": self._get_sequence_reference_debug(project, sequence),
                    "reference_count": len(reference_images),
                    "board_prompt_style": "video_model_friendly_cinematic_storyboard",
                    "includes_asset_anchor_strip": True,
                        "includes_sequence_overview": True,
                        "includes_director_notes_strip": True,
                        "text_density": "minimal_short_labels",
                    "panel_count_source": self._get_sequence_board_panel_count_source(sequence),
                    "designed_for_video_reference": True,
                    "layout_version": "video_model_friendly_panels_v1",
                    "panel_count": len(self._build_sequence_video_board_beats(sequence, project.board)[0]) if project.board else 0,
                    "notes_embedded_per_card": False,
                },
                created_at=now,
                updated_at=self._now(),
            )
        except Exception as exc:
            logger.exception("Failed to generate sequence board image: %s %s", project.project_id, sequence.sequence_id)
            return GeneratedAsset(
                asset_id=asset_id,
                asset_type="sequence_board_image",
                status="failed",
                source_prompt=sequence_prompt,
                generation_mode="image_to_image",
                provider=provider,
                related_sequence_id=sequence.sequence_id,
                metadata_json={
                    "reference_policy": REFERENCE_POLICY_SEQUENCE_BOARD,
                    "reference_debug": self._get_sequence_reference_debug(project, sequence),
                    "reference_count": len(reference_images),
                    "board_prompt_style": "video_model_friendly_cinematic_storyboard",
                    "includes_asset_anchor_strip": True,
                        "includes_sequence_overview": True,
                        "includes_director_notes_strip": True,
                        "text_density": "minimal_short_labels",
                    "panel_count_source": self._get_sequence_board_panel_count_source(sequence),
                    "designed_for_video_reference": True,
                },
                error_message=str(exc),
                created_at=now,
                updated_at=self._now(),
            )

    def resolve_project_for_image_planning(
        self,
        project_id: Optional[str],
        allowed_statuses: List[str],
        not_found_message: str,
    ) -> LongVideoProject:
        if project_id and str(project_id).strip().startswith("lv-"):
            project = self.get_project(str(project_id).strip())
            if project is None:
                raise ValueError("Project not found")
        else:
            project = self.get_latest_project_by_status(allowed_statuses)
            if project is None:
                raise ValueError(not_found_message)

        if project.board is None:
            raise ValueError("Storyboard board is empty")
        if project.status not in set(allowed_statuses):
            raise ValueError(
                f"Project status must be one of: {', '.join(allowed_statuses)}"
            )
        return project

    def build_character_reference_image_prompt(
        self,
        project: LongVideoProject,
        character: CharacterBible,
    ) -> str:
        signature = self._compact_list(character.signature_elements, 6, 18)
        rules = self._compact_list(character.consistency_rules, 6, 22)
        lines = [
            f"Project: {project.board.project_info.project_title if project.board else project.project_id}",
            f"Character ID: {character.character_id}",
        ]
        for label, value in (
            ("Name", character.name),
            ("Identity", character.identity),
            ("Appearance", character.appearance),
            ("Face features", character.face_features),
            ("Body shape", character.body_shape),
            ("Costume", character.costume),
            ("Costume detail", character.costume_detail),
            ("Hairstyle", character.hairstyle),
            ("Weapon", character.weapon),
            ("Color palette", character.color_palette),
            ("Signature elements", signature),
            ("Action style", character.action_style),
            ("Expression style", character.expression_style),
            ("Consistency rules", rules),
            ("Front view prompt", character.multi_view_prompts.front),
            ("Side view prompt", character.multi_view_prompts.side),
            ("Back view prompt", character.multi_view_prompts.back),
            ("Close-up prompt", character.multi_view_prompts.close_up),
            ("Natural pose prompt", character.multi_view_prompts.natural_pose),
            ("Action pose prompt", character.multi_view_prompts.action_pose),
        ):
            if value:
                lines.append(f"{label}: {value}")
        return (
            "16:9 professional character reference sheet, clean production design sheet, not poster, not single portrait. "
            "Show full body front view, side view, back view, 3/4 view, close-up face expression row, "
            "2-3 key emotional expressions, one action pose, costume details, hairstyle, weapon, color palette, signature marks. "
            "Use short readable labels only, no watermark, no logo, consistent identity.\n"
            + "\n".join(lines)
        )

    def build_scene_reference_image_prompt(
        self,
        project: LongVideoProject,
        scene: SceneBible,
    ) -> str:
        elements = self._compact_list(scene.key_visual_elements, 8, 18)
        lines = [
            f"Project: {project.board.project_info.project_title if project.board else project.project_id}",
            f"Scene ID: {scene.scene_id}",
        ]
        for label, value in (
            ("Name", scene.name),
            ("Scene type", scene.scene_type),
            ("Spatial structure", scene.spatial_structure),
            ("Time of day", scene.time_of_day),
            ("Weather / atmosphere", scene.weather_and_atmosphere),
            ("Key visual elements", elements),
            ("Lighting", scene.lighting),
            ("Color palette", scene.color_palette),
            ("Character positioning zones", scene.character_positioning),
            ("Camera movement space", scene.camera_movement_space),
            ("Reusable scene prompt", scene.reusable_scene_prompt),
        ):
            if value:
                lines.append(f"{label}: {value}")
        return (
            "16:9 professional scene design sheet, not landscape poster. "
            "Show wide establishing view, secondary camera angle, spatial layout / geography hint, "
            "key environment elements, lighting atmosphere, weather atmosphere, character positioning zones, "
            "cinematic production design. Use short readable labels only, no watermark, no logo.\n"
            + "\n".join(lines)
        )

    def build_prop_reference_image_prompt(
        self,
        project: LongVideoProject,
        prop: PropBible,
    ) -> str:
        lines = [
            f"Project: {project.board.project_info.project_title if project.board else project.project_id}",
            f"Prop ID: {prop.prop_id}",
        ]
        for label, value in (
            ("Name", prop.name),
            ("Owner character ID", prop.owner_character_id),
            ("Appearance", prop.appearance),
            ("Material", prop.material),
            ("Glow / effect state", prop.glow_or_effect_state),
            ("Story function", prop.story_function),
            ("Scale", prop.scale),
            ("Silhouette", prop.silhouette),
            ("Consistency prompt", prop.consistency_prompt),
        ):
            if value:
                lines.append(f"{label}: {value}")
        return (
            "16:9 professional prop reference sheet, not product poster. "
            "Show front view, side view, back view, detail close-up, material sample, normal state and effect/glow state, "
            "use-state with hand or character silhouette if appropriate, story function cue, consistent scale and design. "
            "Use short readable labels only, no watermark, no logo.\n"
            + "\n".join(lines)
        )

    def _infer_character_voice_cue(self, character: CharacterBible) -> str:
        text = f"{character.identity} {character.personality} {character.expression_style}"
        if any(keyword in text for keyword in ("魔", "怨", "低", "demonic", "dark")):
            return "low demonic voice"
        if any(keyword in text for keyword in ("少年", "bright", "youth")):
            return "youthful clear voice"
        if any(keyword in text for keyword in ("冷", "克制", "calm")):
            return "cold calm voice"
        return "cinematic character voice cue"

    def build_storyboard_board_image_prompt(self, project: LongVideoProject) -> str:
        board = project.board
        if board is None:
            raise ValueError("Storyboard board is empty")

        info = board.project_info
        style_hint = self._infer_visual_style_hint(info.genre, info.visual_style)
        drama_core_context = self._format_drama_core_context(board)

        notes = board.notes
        board_constraints = self._sanitize_board_image_constraints(info.constraints)
        board_continuity_rules = self._sanitize_board_image_continuity_rules(notes.continuity_rules)
        character_lines = [
            self._format_character_visual_anchor_for_master_board(character, limit=980)
            for character in board.characters[:4]
        ]
        scene_lines = [
            self._format_scene_visual_anchor_for_master_board(scene, limit=980)
            for scene in board.scenes[:4]
        ]
        prop_lines = [
            self._format_prop_visual_anchor_for_master_board(prop, limit=700)
            for prop in board.props[:6]
        ]
        sequence_blocks = [
            self._format_sequence_keyframe_for_master_board(sequence, board, tight=False)
            for sequence in board.sequences[:6]
        ]
        project_style = "; ".join(
            item for item in (
                f"genre={info.genre}" if info.genre else "",
                f"visual_style={info.visual_style}" if info.visual_style else "",
                f"color_tone={info.color_tone}" if info.color_tone else "",
                f"target_feeling={info.target_feeling}" if info.target_feeling else "",
                f"style_hint={style_hint}" if style_hint else "",
            )
            if item
        )
        continuity = self._truncate_text("; ".join(board_continuity_rules), 260)
        constraints = self._truncate_text("; ".join(board_constraints), 220)

        return "\n\n".join([
            "Task:\n"
            "Create a high-information-density 16:9 sequence-first director storyboard master board for a 90-second AI short drama. "
            "The board must focus on S01-S06 story sequence visuals. "
            "Do not create visible character reference panels, scene reference panels, or prop reference panels. "
            "Character, scene, and prop references are only used as hidden visual anchors to keep consistency. "
            "It should look like a premium director storyboard master board with clear story flow, clean hierarchy, and minimal readable text.",

            "Image quality:\n"
            "ultra-detailed 4K/8K-level visual detail; high-resolution concept board quality; "
            "premium animation pre-production board; sharp character silhouettes; "
            "rich costume and prop material detail; coherent color and lighting design; "
            "clean hierarchy; high information density but not cluttered.",

            "Board Composition:\n"
            "- Canvas priority: 80%-90% S01-S06 sequence overview; 5%-10% compact header summary; 5%-10% compact director notes / color / emotion / camera / sound cues.\n"
            "- No visible asset panels. No character model sheet area. No scene design sheet area. No prop sheet area.\n"
            "- Allowed modules only: compact header summary, S01-S06 sequence overview, small color palette strip, small emotional arc line, compact director notes strip.\n"
            "- Header Summary Strip: very narrow project summary strip with project title, genre, visual style, tone, duration, and aspect ratio; tiny short labels only.\n"
            "- S01-S06 Sequence Overview Main Area must be the absolute subject: each Sequence block contains one large cinematic keyframe occupying 75%-85% of that sequence block, "
            "one or two small supporting action insets, three or four ultra-short keywords only, clear time range, and clear sequence title. "
            "Use sequence title, summary, opening frame, ending frame, and 2-3 key visual / character actions from beats. Do not draw only one frame per sequence.\n"
            "- Small Color Palette strip and small Emotional Arc line may exist, but they must not compete with the S01-S06 story images.\n"
            "- Director Notes Strip: compact bottom visual notes with icon-like short labels for Visual & Light, Motion Story, Camera Language, Sound Design, and Prop Continuity.\n"
            "- Use clean visual board layout, visual sections, compact module strips, sequence overview blocks, small readable labels, thin dividers, and high information density.\n"
            "- Forbidden Modules: Character Anchor Strip, Scene Anchor Strip, Prop Anchor Strip, Visual Asset Anchor Strip, character model sheet, scene design sheet, prop reference sheet, "
            "asset reference thumbnails occupying canvas, full-body character turnaround, prop close-up display panel, scene atmosphere thumbnail strip.\n"
            "- Avoid spreadsheet look, PowerPoint slide look, UI dashboard look, dense text document, huge black empty background, only six tiny panels and nothing else, oversized labels, long subtitles, and dialogue text filling the image.",

            "Project visual intent:\n"
            f"{project_style or 'genre-aware natural visual style; do not inject a specific style that is not specified.'}\n"
            f"Project title: {info.project_title}; duration: {info.total_duration}s; aspect: {info.aspect_ratio}; sequences: {info.sequence_count}.\n"
            + (f"Board-safe constraints from project: {constraints}\n" if constraints else "")
            + (f"Continuity notes from board: {continuity}\n" if continuity else ""),

            ("Drama Core:\n" + drama_core_context) if drama_core_context else "",

            "Hidden Reference Anchors - use for consistency, do not display as separate asset panels:\n"
            "Characters must be integrated naturally into S01-S06 story keyframes, not shown as model sheets or turnaround displays.\n"
            + ("\n".join(line for line in character_lines if line) or "- Use only existing character information from the board.")
            + "\nScenes must be integrated naturally into S01-S06 story keyframes, not shown as scene design sheets or atmosphere thumbnail strips.\n"
            + ("\n".join(line for line in scene_lines if line) or "- Use only existing scene information from the board.")
            + "\nProps must be integrated naturally into S01-S06 story keyframes, not shown as prop sheets or prop close-up display panels.\n"
            + ("\n".join(line for line in prop_lines if line) or "- Use only existing prop information from the board."),

            "Color Palette and Emotional Arc:\n"
            f"- Color Palette: {self._truncate_text(info.color_tone, 180)}; character palettes: "
            f"{self._truncate_text('; '.join(character.color_palette for character in board.characters if character.color_palette), 220)}; scene palettes: "
            f"{self._truncate_text('; '.join(scene.color_palette for scene in board.scenes if scene.color_palette), 220)}.\n"
            f"- Emotional Arc: {self._truncate_text(notes.emotion_curve or info.target_feeling, 260)}",

            "S01-S06 Sequence Overview:\n"
            "Represent S01-S06 as high-information sequence overview blocks occupying 80%-90% of the canvas. "
            "Each block must include 1 large cinematic keyframe occupying 75%-85% of that sequence block, "
            "1-2 small supporting action moments, and 3-4 ultra-short keywords. "
            "Show the story's visual direction, main subject, action moment, camera feeling, lighting, emotion, and continuity target. "
            "Each main sequence image must be clear and large enough to guide later Sequence Board generation. "
            "Do not copy every beat as text; use only a few key visual beats as image guidance.\n\n"
            + "\n\n".join(sequence_blocks),

            "Reference Usage:\n"
            "Use provided character reference images to preserve identity, face, hairstyle, costume silhouette, signature elements, and weapons. "
            "Use provided scene reference images to preserve environment, architecture, lighting, and atmosphere. "
            "Use provided prop reference images to preserve prop shape, material, scale, and glow/effect language. "
            "However, do not display these references as separate asset sheets or anchor strips. "
            "Integrate them naturally into the S01-S06 story keyframes.",

            "Director Notes Strip:\n"
            f"- Visual & Light: {self._truncate_text(notes.lighting_design or info.color_tone, 160)}\n"
            f"- Motion Story: {self._truncate_text(notes.emotion_curve or info.rhythm_design, 160)}\n"
            f"- Camera Language: {self._truncate_text(notes.cinematography_design, 160)}\n"
            f"- Sound Design: {self._truncate_text(notes.audio_design, 160)}\n"
            f"- Prop Continuity: {self._truncate_text('; '.join(prop.consistency_prompt for prop in board.props if prop.consistency_prompt) or continuity, 180)}",

            "Avoid:\n"
            "visible character reference panels, visible scene reference panels, visible prop reference panels, asset anchor strip, "
            "character model sheet, scene design sheet, prop sheet, full-body turnaround display, prop close-up display panel, "
            "asset thumbnails dominating the canvas, pure asset board, UI dashboard, spreadsheet, PowerPoint slide, dense text, "
            "long annotations, oversized labels, speech bubbles, subtitles, watermark, logo, inconsistent character faces, "
            "changed costumes, changed weapons, tiny unreadable sequence images, low-resolution, blurry details.",
        ]).replace("\n\n\n\n", "\n\n")

    def _format_character_visual_anchor_for_master_board(self, character: CharacterBible, limit: int = 120) -> str:
        view_prompts = character.multi_view_prompts
        parts = [
            f"{character.character_id} {character.name}".strip(),
            self._label_value("identity", character.identity),
            self._label_value("appearance", character.appearance),
            self._label_value("face_features", character.face_features),
            self._label_value("body_shape", character.body_shape),
            self._label_value("costume", character.costume),
            self._label_value("costume_detail", character.costume_detail),
            self._label_value("hairstyle", character.hairstyle),
            self._label_value("weapon", character.weapon),
            self._label_value("signature_elements", self._compact_list(character.signature_elements, 5, 18)),
            self._label_value("color_palette", character.color_palette),
            self._label_value("action_style", character.action_style),
            self._label_value("expression_style", character.expression_style),
            self._label_value("consistency_rules", self._compact_list(character.consistency_rules, 5, 22)),
            self._label_value("front", view_prompts.front),
            self._label_value("side", view_prompts.side),
            self._label_value("back", view_prompts.back),
            self._label_value("close_up", view_prompts.close_up),
            self._label_value("natural_pose", view_prompts.natural_pose),
            self._label_value("action_pose", view_prompts.action_pose),
        ]
        return "- " + self._compact_text("; ".join(part for part in parts if part), limit)

    def _format_scene_visual_anchor_for_master_board(self, scene: SceneBible, limit: int = 120) -> str:
        parts = [
            f"{scene.scene_id} {scene.name}".strip(),
            self._label_value("scene_type", scene.scene_type),
            self._label_value("spatial_structure", scene.spatial_structure),
            self._label_value("time_of_day", scene.time_of_day),
            self._label_value("weather_and_atmosphere", scene.weather_and_atmosphere),
            self._label_value("key_visual_elements", self._compact_list(scene.key_visual_elements, 6, 18)),
            self._label_value("lighting", scene.lighting),
            self._label_value("color_palette", scene.color_palette),
            self._label_value("character_positioning", scene.character_positioning),
            self._label_value("camera_movement_space", scene.camera_movement_space),
            self._label_value("reusable_scene_prompt", scene.reusable_scene_prompt),
        ]
        return "- " + self._compact_text("; ".join(part for part in parts if part), limit)

    def _format_prop_visual_anchor_for_master_board(self, prop: PropBible, limit: int = 120) -> str:
        parts = [
            f"{prop.prop_id} {prop.name}".strip(),
            self._label_value("owner_character_id", prop.owner_character_id),
            self._label_value("appearance", prop.appearance),
            self._label_value("material", prop.material),
            self._label_value("glow_or_effect_state", prop.glow_or_effect_state),
            self._label_value("story_function", prop.story_function),
            self._label_value("scale", prop.scale),
            self._label_value("silhouette", prop.silhouette),
            self._label_value("consistency_prompt", prop.consistency_prompt),
        ]
        return "- " + self._compact_text("; ".join(part for part in parts if part), limit)

    def _format_sequence_keyframe_for_master_board(self, sequence: Sequence, board: StoryboardBoard, tight: bool = False) -> str:
        limit = 42 if tight else 58
        beats = self._select_key_visual_beats_for_master_board(sequence, max_count=3)
        beat_lines = []
        for beat in beats:
            action = beat.visual_action or beat.character_action
            beat_lines.append(
                self._compact_text(
                    " ".join(part for part in (
                        beat.beat_id,
                        action,
                    ) if part),
                    40 if not tight else 34,
                )
            )

        composition_parts = [
            self._label_value("summary", sequence.summary),
            self._label_value("opening_frame_description", sequence.opening_frame_description),
            self._label_value("ending_frame_description", sequence.ending_frame_description),
            self._label_value("continuity_from_previous", sequence.continuity_from_previous),
            self._label_value("continuity_to_next", sequence.continuity_to_next),
        ]
        lighting = self._select_sequence_lighting_cue(sequence, board)
        emotion = self._select_sequence_emotion_cue(sequence, board)
        keywords = self._format_sequence_keywords_for_master_board(sequence, beats)
        return "\n".join([
            f"{sequence.sequence_id} visual keyframe | {self._format_time_range(sequence.start_sec, sequence.end_sec)} | {sequence.title}",
            f"- large keyframe: {self._compact_text('; '.join(part for part in composition_parts if part), limit)}",
            f"- supporting insets: {self._compact_text(' | '.join(beat.visual_action or beat.character_action for beat in beats[1:] if (beat.visual_action or beat.character_action)), limit)}",
            f"- keywords: {keywords}",
            f"- light/emotion: {self._compact_text(lighting, 24)}; {self._compact_text(emotion, 18)}",
            f"- key beats: {' | '.join(beat_lines) if beat_lines else 'use existing sequence summary only'}",
        ])

    def _format_sequence_keywords_for_master_board(self, sequence: Sequence, beats: List[SequenceBeat]) -> str:
        candidates = [
            sequence.title,
            sequence.story_purpose,
            sequence.summary,
        ]
        for beat in beats:
            candidates.extend([
                beat.visual_action,
                beat.character_action,
                beat.emotion,
            ])
        keywords: List[str] = []
        for candidate in candidates:
            for chunk in re.split(r"[，,、;；/｜|。\s]+", str(candidate or "")):
                value = chunk.strip()
                if len(value) < 2 or value in keywords:
                    continue
                keywords.append(self._compact_text(value, 12))
                if len(keywords) >= 4:
                    return " / ".join(keywords)
        return ""

    def _select_key_visual_beats_for_master_board(self, sequence: Sequence, max_count: int = 3) -> List[SequenceBeat]:
        beats = [beat for beat in sequence.beats or [] if isinstance(beat, SequenceBeat)]
        if len(beats) <= max_count:
            return beats[:max_count]
        selected = [beats[0], beats[len(beats) // 2], beats[-1]]
        unique: List[SequenceBeat] = []
        seen = set()
        for beat in selected:
            key = beat.beat_id or id(beat)
            if key not in seen:
                unique.append(beat)
                seen.add(key)
        return unique[:max_count]

    def _label_value(self, label: str, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            text = ", ".join(str(item).strip() for item in value if str(item).strip())
        else:
            text = str(value).strip()
        return f"{label}: {text}" if text else ""

    def _sanitize_board_image_constraints(self, constraints: List[str]) -> List[str]:
        blocked_keywords = (
            "无文字",
            "no text",
            "不要生成文字",
            "text",
            "storyboard number",
            "编号",
        )
        sanitized = []
        for constraint in constraints or []:
            value = str(constraint).strip()
            if not value:
                continue
            lowered = value.lower()
            if any(keyword in lowered for keyword in blocked_keywords):
                continue
            sanitized.append(value)
        return sanitized

    def _sanitize_board_image_continuity_rules(self, continuity_rules: List[str]) -> List[str]:
        sanitized = []
        replacement_added = False
        blocked_keywords = (
            "无文字",
            "no text",
            "不要生成文字",
            "text",
            "storyboard number",
            "编号",
            "文字",
        )
        for rule in continuity_rules or []:
            value = str(rule).strip()
            if not value:
                continue
            lowered = value.lower()
            if any(keyword in lowered for keyword in blocked_keywords):
                if not replacement_added:
                    sanitized.append(
                        "no watermark, no logo, no random fake text, keep labels short and readable"
                    )
                    replacement_added = True
                continue
            sanitized.append(value)
        return sanitized

    def build_storyboard_board_image_api_prompt(self, project: LongVideoProject) -> str:
        prompt = self._build_storyboard_board_image_api_prompt(project, tight=False)
        if len(prompt) <= 9000:
            return prompt
        prompt = self._build_storyboard_board_image_api_prompt(project, tight=True)
        if len(prompt) <= 9000:
            return prompt
        return self._trim_api_prompt_preserving_sequences(prompt, 9000)

    def _build_storyboard_board_image_api_prompt(
        self,
        project: LongVideoProject,
        tight: bool = False,
    ) -> str:
        board = project.board
        if board is None:
            raise ValueError("Storyboard board is empty")

        info = board.project_info
        notes = board.notes
        style_hint = self._infer_visual_style_hint(info.genre, info.visual_style)
        anchor_len = 760 if tight else 980
        chars = [
            self._format_character_visual_anchor_for_master_board(character, limit=anchor_len)
            for character in board.characters[:3]
        ]
        scenes = [
            self._format_scene_visual_anchor_for_master_board(scene, limit=anchor_len)
            for scene in board.scenes[:3]
        ]
        props = [
            self._format_prop_visual_anchor_for_master_board(prop, limit=520 if tight else 700)
            for prop in board.props[:5]
        ]

        visual_asset_refs = self._format_ready_visual_asset_reference_hints(project)

        seq_lines = []
        for sequence in board.sequences[:6]:
            seq_lines.append(self._format_sequence_keyframe_for_master_board(sequence, board, tight=tight))

        board_constraints = self._sanitize_board_image_constraints(info.constraints)
        board_continuity_rules = self._sanitize_board_image_continuity_rules(notes.continuity_rules)
        continuity = self._compact_list(board_continuity_rules, 6, 24)
        constraints = self._compact_list(board_constraints, 6, 20)
        project_style = "; ".join(
            item for item in (
                f"genre={self._compact_text(info.genre, 22)}" if info.genre else "",
                f"visual_style={self._compact_text(info.visual_style, 36)}" if info.visual_style else "",
                f"color_tone={self._compact_text(info.color_tone, 30)}" if info.color_tone else "",
                f"target_feeling={self._compact_text(info.target_feeling, 30)}" if info.target_feeling else "",
                f"style_hint={self._compact_text(style_hint, 36)}" if style_hint else "",
            )
            if item
        )

        sections = [
            "[Task]\n"
            "Create a high-information-density 16:9 sequence-first director storyboard master board for a 90-second AI short drama. "
            "The board must focus on S01-S06 story sequence visuals. "
            "Do not create visible character reference panels, scene reference panels, or prop reference panels. "
            "Character, scene, and prop references are only used as hidden visual anchors to keep consistency.",
            "[Quality]\n"
            "ultra-detailed 4K/8K-level visual detail; high-resolution concept board quality; premium animation pre-production board; "
            "sharp character silhouettes; rich costume and prop material detail; coherent color and lighting design; "
            "clean hierarchy; high information density but not cluttered.",
            "[Board Composition]\n"
            "Canvas priority: 80%-90% S01-S06 sequence overview; 5%-10% compact header summary; "
            "5%-10% compact director notes / color / emotion / camera / sound cues. "
            "No visible asset panels. No character model sheet area. No scene design sheet area. No prop sheet area. "
            "Allowed modules only: compact header summary, S01-S06 sequence overview, small color palette strip, small emotional arc line, compact director notes strip. "
            "Header Summary Strip: very narrow project summary strip with title, genre, style, tone, duration, aspect ratio, tiny short labels only. "
            "S01-S06 Sequence Overview Main Area: each block has one large cinematic keyframe occupying 75%-85% of that sequence block, "
            "one or two small supporting action insets, three or four ultra-short keywords only, clear time range, clear sequence title. "
            "Director Notes Strip: compact bottom visual notes with Visual & Light, Motion Story, Camera Language, Sound Design, Prop Continuity. "
            "Use clean visual board layout, visual sections, compact module strips, sequence overview blocks, small readable labels, thin dividers, high information density. "
            "Forbidden Modules: Character Anchor Strip, Scene Anchor Strip, Prop Anchor Strip, Visual Asset Anchor Strip, character model sheet, scene design sheet, prop reference sheet, "
            "asset reference thumbnails occupying canvas, full-body character turnaround, prop close-up display panel, scene atmosphere thumbnail strip. "
            "Avoid spreadsheet look, PowerPoint slide look, UI dashboard look, dense text document, huge black empty background, tiny unreadable sequence images.",
            "[Project]\n"
            f"title={self._compact_text(info.project_title, 28)}; genre={self._compact_text(info.genre, 22)}; "
            f"style={self._compact_text(info.visual_style, 38)}; style_policy={project_style}; tone={self._compact_text(info.color_tone, 38)}; "
            f"feeling={self._compact_text(info.target_feeling, 32)}; constraints={constraints}",
            "[Hidden Reference Anchors - do not display as separate asset panels]\n"
            "Characters, scenes, and props below are consistency anchors only. Integrate them naturally into S01-S06 story keyframes.\n"
            "Character hidden anchors:\n" + ("\n".join(chars) if chars else "none") + "\n"
            "Scene hidden anchors:\n" + ("\n".join(scenes) if scenes else "none") + "\n"
            "Prop hidden anchors:\n" + ("\n".join(props) if props else "none"),
            "[Color Palette]\n"
            f"color_tone={self._compact_text(info.color_tone, 56)}; character_palettes="
            f"{self._compact_text('; '.join(character.color_palette for character in board.characters if character.color_palette), 90 if not tight else 60)}; "
            f"scene_palettes={self._compact_text('; '.join(scene.color_palette for scene in board.scenes if scene.color_palette), 90 if not tight else 60)}",
            "[Emotional Arc]\n"
            f"{self._compact_text(notes.emotion_curve or info.target_feeling, 120 if not tight else 76)}",
            "[Reference Visual Assets]\n" + (visual_asset_refs or "none"),
            "[Asset Lock]\n"
            "Use provided character reference images to preserve identity, face, hairstyle, costume silhouette, signature elements, and weapons. "
            "Use provided scene reference images to preserve environment, architecture, lighting, and atmosphere. "
            "Use provided prop reference images to preserve prop shape, material, scale, and glow/effect language. "
            "However, do not display these references as separate asset sheets or anchor strips. "
            "Integrate them naturally into the S01-S06 story keyframes.",
            "[Continuity Lock]\n"
            "Same character identity, costume, hairstyle, weapon across S01-S06. "
            "Same scene geography, spatial direction, and camera axis. "
            "Same key object state, prop design, effect language, color palette, and lighting logic. "
            "S01-S06 must feel like one continuous 90s scene, not six unrelated illustrations. "
            "Preserve spatial direction and action flow.",
            "[S01-S06 Sequence Overview]\n"
            "S01-S06 must occupy 80%-90% of the canvas. "
            "Each Sequence block must include 1 large cinematic keyframe occupying 75%-85% of that sequence block + 1-2 supporting action moments + 3-4 ultra-short keywords; "
            "use sequence title, summary, opening frame, ending frame, and 2-3 key visual / character actions from beats; do not dump all beats as text.\n"
            + "\n".join(seq_lines),
            "[Director Notes Strip]\n"
            f"Visual & Light={self._compact_text(notes.lighting_design or info.color_tone, 60 if not tight else 38)}\n"
            f"Motion Story={self._compact_text(notes.emotion_curve or info.rhythm_design, 60 if not tight else 38)}\n"
            f"Camera Language={self._compact_text(notes.cinematography_design, 60 if not tight else 38)}\n"
            f"Sound Design={self._compact_text(notes.audio_design, 42 if not tight else 28)}\n"
            f"Prop Continuity={self._compact_text('; '.join(prop.consistency_prompt for prop in board.props if prop.consistency_prompt) or continuity, 70 if not tight else 44)}",
            "[Text Density]\n"
            "minimal tiny labels only if necessary; no readable long text; no dialogue text; no subtitles; "
            "no dense annotations; structured visual board is allowed; clean visual board layout and thin dividers are allowed; "
            "no table-like data fields; no large UI panels; no asset labels dominating the image.",
            "[Negative]\n"
            "Avoid: visible character reference panels, visible scene reference panels, visible prop reference panels, asset anchor strip, "
            "character model sheet, scene design sheet, prop sheet, full-body turnaround display, prop close-up display panel, "
            "asset thumbnails dominating the canvas, pure asset board, UI dashboard, spreadsheet, PowerPoint slide, dense text, "
            "long annotations, oversized labels, speech bubbles, subtitles, watermark, logo, inconsistent character faces, "
            "changed costumes, changed weapons, tiny unreadable sequence images, low-resolution, blurry details.",
        ]
        return "\n\n".join(sections)

    def _build_sequence_overview_lines(self, sequence, board, tight: bool = False) -> str:
        key_frames = self._extract_sequence_key_frames(sequence, board, tight=tight)
        action = self._compact_text(
            self._select_sequence_action_summary(sequence),
            48 if not tight else 34,
        )
        lighting = self._compact_text(
            self._select_sequence_lighting_cue(sequence, board),
            42 if not tight else 30,
        )
        emotion = self._compact_text(
            self._select_sequence_emotion_cue(sequence, board),
            34 if not tight else 24,
        )
        transition = self._compact_text(
            self._select_sequence_transition_cue(sequence),
            34 if not tight else 24,
        )
        return (
            f"{sequence.sequence_id} {self._format_time_range(sequence.start_sec, sequence.end_sec)} "
            f"{self._compact_text(sequence.title, 18)}\n"
            f"Key frames: {' / '.join(key_frames)}\n"
            f"Action: {action}\n"
            f"Light: {lighting}\n"
            f"Emotion: {emotion}\n"
            f"Transition: {transition}"
        )

    def _extract_sequence_key_frames(self, sequence, board, tight: bool = False) -> List[str]:
        shots = list(sequence.shots or [])
        max_len = 34 if not tight else 24
        if len(shots) >= 3:
            selected = [shots[0], shots[len(shots) // 2], shots[-1]]
        elif len(shots) == 2:
            selected = [shots[0], shots[1]]
        elif len(shots) == 1:
            selected = [shots[0]]
        else:
            selected = []

        frames = []
        for shot in selected:
            visual = shot.screen_content or shot.storyboard_image_description or shot.character_action
            compacted = self._compact_text(visual, max_len)
            if compacted:
                frames.append(compacted)

        return frames[:3]

    def _infer_sequence_visual_moments(self, sequence, board, max_len: int) -> List[str]:
        return []

    def _select_sequence_action_summary(self, sequence) -> str:
        shots = list(sequence.shots or [])
        if shots:
            actions = [shot.character_action for shot in shots if shot.character_action]
            if actions:
                return " / ".join(actions[:2])
        return sequence.story_purpose or sequence.title

    def _select_sequence_lighting_cue(self, sequence, board) -> str:
        shots = list(sequence.shots or [])
        lights = [shot.lighting for shot in shots if shot.lighting]
        if lights:
            return " -> ".join(lights[:2])
        if board.scenes:
            return board.scenes[0].lighting
        return board.notes.lighting_design

    def _select_sequence_emotion_cue(self, sequence, board) -> str:
        shots = list(sequence.shots or [])
        emotions = [shot.emotion for shot in shots if shot.emotion]
        if emotions:
            return " -> ".join(emotions[:2])
        return board.project_info.target_feeling

    def _select_sequence_transition_cue(self, sequence) -> str:
        shots = list(sequence.shots or [])
        transitions = [shot.transition for shot in shots if shot.transition]
        if transitions:
            return transitions[-1]
        return "visual flow into next Sequence"

    def _format_ready_visual_asset_reference_hints(self, project: LongVideoProject) -> str:
        refs = self.get_ready_visual_assets(project)
        lines = []
        for asset in refs["characters"][:6]:
            url = asset.url or asset.local_path or ""
            lines.append(f"- Character {asset.related_character_id} reference: {url}")
        for asset in refs["scenes"][:4]:
            url = asset.url or asset.local_path or ""
            lines.append(f"- Scene {asset.related_scene_id} reference: {url}")
        for asset in refs["props"][:6]:
            url = asset.url or asset.local_path or ""
            lines.append(f"- Prop {asset.related_prop_id} reference: {url}")
        return "\n".join(lines)

    def _format_visual_beat_compact(self, index: int, beat_line: str, value_len: int) -> str:
        parts = [part.strip() for part in beat_line.lstrip("- ").split(" | ")]
        beat_id = f"B{index}"
        time_label = parts[1] if len(parts) > 1 else ""
        shot_size = self._compact_shot_size(parts[2] if len(parts) > 2 else "")
        fields = {}
        for part in parts[3:]:
            if ":" not in part:
                continue
            key, value = part.split(":", 1)
            fields[key.strip().lower()] = value.strip().rstrip(".")

        camera = self._compact_camera_movement(fields.get("camera movement", ""))
        content = fields.get("screen content", "")
        action = fields.get("character action", "")
        visual_action = action or content
        if content and action and content != action:
            visual_action = f"{content}; {action}"
        lighting = fields.get("lighting", "")
        sound = fields.get("sound effect", "")
        subtitle = fields.get("subtitle/dialogue cue", "")
        assets = fields.get("referenced assets", "")
        video_cue = self._build_short_video_cue(visual_action, subtitle)
        return (
            f"{beat_id} {time_label}｜景={shot_size}｜镜={self._compact_text(camera, 14)}｜"
            f"动作={self._compact_text(visual_action, value_len)}｜"
            f"光={self._compact_text(lighting, 18)}｜"
            f"音={self._compact_text(sound, 16)}｜"
            f"字={self._compact_text(subtitle, 14) or '无'}｜"
            f"V={self._compact_text(video_cue, 14)}｜"
            f"资产={self._compact_text(assets, 24)}"
        )

    def _build_short_video_cue(self, action: str, subtitle: str) -> str:
        text = f"{action} {subtitle}"
        if any(keyword in text for keyword in ("对峙", "confront", "stance")):
            return "对峙起势"
        if any(keyword in text for keyword in ("拔剑", "前冲", "strike", "launch")):
            return "拔剑冲刺"
        if any(keyword in text for keyword in ("格挡", "反击", "counter", "dodge")):
            return "格挡反击"
        if any(keyword in text for keyword in ("爆", "碰撞", "burst", "impact", "energy")):
            return "能量冲撞"
        if any(keyword in text for keyword in ("转场", "separate", "prepare next", "next")):
            return "收势转场"
        return self._compact_text(action, 14) or "动作推进"

    def _compact_text(self, text: str, max_len: int) -> str:
        if text is None:
            return ""
        compacted = " ".join(str(text).replace("\n", " ").split())
        if len(compacted) <= max_len:
            return compacted
        return compacted[: max(0, max_len - 1)] + "…"

    def _compact_list(self, items: List[str], max_items: int, item_len: int) -> str:
        values = []
        for item in (items or [])[:max_items]:
            compacted = self._compact_text(str(item), item_len)
            if compacted:
                values.append(compacted)
        return "/".join(values)

    def _compact_shot_size(self, value: str) -> str:
        normalized = (value or "").lower()
        if any(keyword in normalized for keyword in ("远景", "wide", "establishing")):
            return "WS 大全景"
        if any(keyword in normalized for keyword in ("全景", "full")):
            return "FS 全景"
        if any(keyword in normalized for keyword in ("中景", "medium")):
            return "MS 中景"
        if any(keyword in normalized for keyword in ("近景", "close", "特写")):
            return "CU 特写"
        if any(keyword in normalized for keyword in ("insert", "插入", "道具")):
            return "INS 插入"
        if any(keyword in normalized for keyword in ("action", "动作")):
            return "ACT 动作"
        return self._compact_text(value, 12) or "Panel"

    def _compact_camera_movement(self, value: str) -> str:
        normalized = (value or "").lower()
        if any(keyword in normalized for keyword in ("push", "推")):
            return "推近/push"
        if any(keyword in normalized for keyword in ("pull", "拉")):
            return "拉远/pull"
        if any(keyword in normalized for keyword in ("track", "横移", "lateral")):
            return "跟拍/track"
        if any(keyword in normalized for keyword in ("follow", "跟拍")):
            return "跟拍/follow"
        if any(keyword in normalized for keyword in ("orbit", "环绕")):
            return "环绕/orbit"
        if any(keyword in normalized for keyword in ("whip", "甩")):
            return "甩镜/whip"
        if any(keyword in normalized for keyword in ("zoom", "变焦")):
            return "变焦/zoom"
        if any(keyword in normalized for keyword in ("pan", "摇")):
            return "摇镜/pan"
        if any(keyword in normalized for keyword in ("tilt", "俯仰")):
            return "俯仰/tilt"
        return self._compact_text(value, 12) or "静镜/static"

    def _trim_api_prompt_preserving_sequences(self, prompt: str, max_len: int) -> str:
        if len(prompt) <= max_len:
            return prompt
        marker = "\n\n[S01-S06 Sequence Overview]\n"
        if marker not in prompt:
            return prompt[: max_len - 1] + "…"
        prefix, rest = prompt.split(marker, 1)
        notes_marker = "\n\n[Director Notes Strip]\n"
        if notes_marker not in rest:
            return prompt[: max_len - 1] + "…"
        seq_text, suffix = rest.split(notes_marker, 1)
        available = max_len - len(prefix) - len(marker) - len(notes_marker) - len(suffix) - 1
        if available <= 0:
            return prompt[: max_len - 1] + "…"
        return prefix + marker + seq_text[:available] + "…" + notes_marker + suffix

    def _build_sequence_visual_beats(self, sequence, board) -> List[str]:
        sequence_beats = self._get_sequence_beats(sequence)
        if sequence_beats:
            return [
                self._format_sequence_beat_as_visual_beat(index, sequence, beat)
                for index, beat in enumerate(sequence_beats[:8], start=1)
            ]
        shots = list(sequence.shots or [])
        return [
            self._format_shot_as_visual_beat(
                index=index,
                total=len(shots),
                sequence=sequence,
                shot=shot,
            )
            for index, shot in enumerate(shots[:8], start=1)
        ]

    def _format_sequence_beat_as_visual_beat(self, index: int, sequence: Sequence, beat: SequenceBeat) -> str:
        return (
            f"- Beat {index} | {beat.time_range or self._format_beat_time_range_for_index(index, 6, sequence.duration_sec or 15)} | "
            f"{beat.shot_size} | "
            f"camera movement: {beat.camera_movement} | "
            f"screen content: {self._truncate_text(beat.visual_action or beat.video_prompt, 95)} | "
            f"character action: {self._truncate_text(beat.character_action or beat.visual_action, 85)} | "
            f"emotion: {self._truncate_text(beat.emotion, 45)} | "
            f"sound effect: {self._truncate_text(beat.sfx, 55)} | "
            f"subtitle/dialogue cue: {self._truncate_text(beat.dialogue_or_subtitle, 55)} | "
            f"transition: {self._truncate_text(beat.transition, 45)}."
        )

    def _format_shot_as_visual_beat(self, index: int, total: int, sequence, shot) -> str:
        time_label = self._format_beat_time_range(
            sequence.start_sec,
            sequence.end_sec,
            index,
            total,
        )
        sound_label = ", ".join(shot.sound_effects[:3]) if shot.sound_effects else ""
        referenced_assets = []
        if shot.referenced_character_ids:
            referenced_assets.append("chars " + "/".join(shot.referenced_character_ids))
        if shot.referenced_scene_id:
            referenced_assets.append("scene " + shot.referenced_scene_id)
        if shot.referenced_prop_ids:
            referenced_assets.append("props " + "/".join(shot.referenced_prop_ids))
        return (
            f"- Beat {index} | {time_label} | {shot.camera_shot_size} | "
            f"camera movement: {shot.camera_movement} | "
            f"screen content: {self._truncate_text(shot.screen_content or shot.storyboard_image_description, 95)} | "
            f"character action: {self._truncate_text(shot.character_action, 85)} | "
            f"lighting: {self._truncate_text(shot.lighting, 70)} | "
            f"emotion: {self._truncate_text(shot.emotion, 45)} | "
            f"sound effect: {self._truncate_text(sound_label, 55)} | "
            f"subtitle/dialogue cue: {self._truncate_text(shot.dialogue_or_subtitle, 55)} | "
            f"referenced assets: {', '.join(referenced_assets)}."
        )

    def _format_beat_time_range(self, start_sec: float, end_sec: float, index: int, total: int) -> str:
        total = max(1, total)
        duration = max(0.0, end_sec - start_sec)
        beat_start = start_sec + duration * (index - 1) / total
        beat_end = start_sec + duration * index / total
        return self._format_time_range(beat_start, beat_end)

    def build_sequence_board_image_prompt(
        self,
        project: LongVideoProject,
        sequence: Sequence,
    ) -> str:
        board = project.board
        if board is None:
            raise ValueError("Storyboard board is empty")

        visual_beats, panel_count_source = self._build_sequence_video_board_beats(sequence, board)
        if panel_count_source != "sequence.beats" or len(visual_beats) < 6:
            logger.warning(
                "Sequence beats missing or insufficient for sequence board image prompt; no creative fallback will be generated.",
                extra={
                    "project_id": project.project_id,
                    "sequence_id": sequence.sequence_id,
                    "panel_count_source": panel_count_source,
                    "panel_count": len(visual_beats),
                },
            )
        references = self._get_sequence_reference_debug(project, sequence)
        prev_next = self._build_previous_next_context(sequence, board)
        character_ids, scene_ids, prop_ids = self._collect_sequence_reference_ids(sequence)
        drama_core_context = self._format_drama_core_context(board)
        opening = self._compact_text(sequence.opening_frame_description, 180)
        ending = self._compact_text(sequence.ending_frame_description, 180)
        continuity_from_previous = self._compact_text(sequence.continuity_from_previous, 180)
        continuity_to_next = self._compact_text(sequence.continuity_to_next, 180)

        return "\n\n".join([
            "[Task]\n"
            "Create a video-model-friendly cinematic storyboard board for one 15-second sequence. "
            "This image is used to help the video generation model understand shot order, character motion, camera motion, spatial continuity, and action rhythm. "
            "It is not a poster, not a UI design, not a presentation slide, not a text-heavy director note, and not a production document.",
            "[Reference Priority]\n"
            "The supplied images are mandatory visual anchors. Do not generate this Sequence board from text alone. "
            "Do not ignore character/scene/prop reference images.\n"
            "1. 90s Visual Master Board controls global style, lighting, world continuity, sequence continuity.\n"
            "2. Character reference images control exact face, hairstyle, costume, weapon, identity.\n"
            "3. Scene reference images control environment, architecture, spatial geography.\n"
            "4. Prop reference images control weapon/prop silhouette, material, glow/effect language.\n"
            "When text conflicts with images, prioritize the supplied images.",
            "[Layout]\n"
            "Create 6-8 large cinematic panels, one panel per beat when beats are provided. "
            "Use clear left-to-right, top-to-bottom reading order. "
            "Each panel should be a large movie frame that communicates composition, action direction, camera progression, and spatial relationship. "
            "No dense layout, no complex table, no UI widgets, no poster typography, no explanatory blocks, no big title block, and no decorative frame that may be mistaken as video content. "
            "6-8 格电影分镜；每格对应一个 Beat；从左到右、从上到下阅读；每格画面尽量大；不要密集排版；不要复杂表格；不要 UI 控件；不要海报字体设计；不要长段说明；不要大标题区域；不要重边框网格。",
            "[Text Limit]\n"
            "Use minimal text. Each panel may contain only one tiny label, such as B1 wide confrontation, B2 push-in draw sword, or B3 tracking strike. "
            "Do not render long sentences, long Chinese paragraphs, English paragraphs, detailed captions, full dialogue, full sound effects, full video prompts, subtitle bars, UI cards, table headers, or director notes. "
            "Detailed information belongs to the text prompt and metadata, not inside the image.",
            "[Sequence]\n"
            f"{sequence.sequence_id} | {self._format_time_range(sequence.start_sec, sequence.end_sec)} | {sequence.title}\n"
            f"Purpose: {sequence.story_purpose}\n"
            f"Used characters: {', '.join(character_ids)}\n"
            f"Used scenes: {', '.join(scene_ids)}\n"
            f"Used props: {', '.join(prop_ids)}",
            "[Reference Images]\n" + ("\n".join(references) if references else "none"),
            ("[Drama Core]\n" + drama_core_context) if drama_core_context else "",
            "[Previous / Next Context]\n" + prev_next,
            "[Continuity]\n"
            "Follow the confirmed 90s Visual Master Board. Keep same character identity, costume, hairstyle, key objects, scene geography, camera axis, prop design, and effect language. "
            "Character positions must be spatially continuous across panels. Action direction must be consistent. Camera progression must be clear. Motion path must be readable. "
            "The opening panel should match opening_frame_description. The ending panel should match ending_frame_description. "
            "If continuity_from_previous exists, the first panel should visually continue it. If continuity_to_next exists, the last panel should prepare for it.\n"
            f"opening_frame_description: {opening}\n"
            f"ending_frame_description: {ending}\n"
            f"continuity_from_previous: {continuity_from_previous}\n"
            f"continuity_to_next: {continuity_to_next}",
            "[Visual Beat Panels]\n"
            f"panel_count_source: {panel_count_source}. Use these existing visual beats only; do not invent extra beats.\n"
            + ("\n".join(visual_beats) if visual_beats else "No beat or shot panels are available; do not generate default numbered template panels."),
            "[Visual Execution]\n"
            "Each beat visual should show a distinct action moment. Keep character identity, costume, weapons, props, scene, "
            "lighting, and spatial direction continuous. Each panel must be large enough to clearly show character action, "
            "props, scene geography, and camera movement such as tracking, push-in, low angle, wide shot, close-up, or whip pan. "
            "Avoid repeated images, extra limbs, duplicated hands, missing weapons, face distortion, costume changes, random text, and watermark.",
            "[Negative]\n"
            "text-heavy storyboard sheet; UI layout; infographic; poster design; comic page with speech bubbles; presentation slide; table layout; screenplay page; director note document; "
            "visible long Chinese paragraphs; visible English paragraphs; detailed captions; excessive labels; watermark; logo; QR code; fake interface; border-heavy grid.\n"
            "do not change character identity; do not redesign faces; do not redesign costumes; do not change weapon silhouettes; "
            "do not change scene geography; do not create unrelated scenes; do not use skinny panoramic panels; "
            "do not make beat panels tiny thumbnails; do not overload with unreadable text; no table-heavy layout; no UI cards; "
            "do not place notes below visual panels; do not use a shared notes column; do not stretch beat panels into panoramic strips; "
            "do not sacrifice visual panel size for text; do not ignore supplied character references; "
            "do not ignore supplied scene references; do not ignore supplied prop references; "
            "do not include full dialogue; do not include full sfx; do not include video_prompt text; "
            "do not sacrifice visual panel proportions; do not make beat panels skinny strips; no watermark; no logo; "
            "no extra limbs; no missing weapons; no duplicated hands; no broken anatomy.",
        ]).replace("\n\n\n\n", "\n\n")

    def _build_visual_panel_labels(self, beats: List[str]) -> List[str]:
        labels: List[str] = []
        for beat in beats:
            parts = beat.split("｜")
            head = parts[0].strip()
            shot_size = self._extract_beat_field(parts, "景")
            camera = self._extract_beat_field(parts, "镜")
            labels.append(
                f"{head}｜{shot_size or 'MS'}｜{camera or 'static'}"
            )
        return labels

    def _build_beat_execution_notes(self, beats: List[str]) -> List[str]:
        notes: List[str] = []
        for beat in beats:
            parts = beat.split("｜")
            head = parts[0].split(" ", 1)[0].strip()
            notes.append(
                f"{head}｜动作={self._extract_beat_field(parts, '动作') or '角色动作'}"
                f"｜画面={self._extract_beat_field(parts, '画面') or '画面内容'}"
                f"｜光={self._extract_beat_field(parts, '光') or '光线'}"
                f"｜情绪={self._extract_beat_field(parts, '情绪') or '情绪'}"
                f"｜音={self._extract_beat_field(parts, '音') or '音效'}"
                f"｜字={self._extract_beat_field(parts, '字') or '无'}"
                f"｜转={self._extract_beat_field(parts, '转') or '转场'}"
                f"｜V={self._extract_beat_field(parts, 'V') or '动作提示'}"
            )
        return notes

    def _get_sequence_board_panel_count_source(self, sequence: Sequence) -> str:
        if self._get_sequence_beats(sequence):
            return "sequence.beats"
        if sequence.shots:
            return "sequence.shots"
        return "none"

    def _build_sequence_video_board_beats(self, sequence: Sequence, board: StoryboardBoard) -> tuple:
        sequence_beats = self._get_sequence_beats(sequence)
        if sequence_beats:
            return [
                self._format_sequence_beat_as_video_board_panel(index, beat)
                for index, beat in enumerate(sequence_beats[:8], start=1)
            ], "sequence.beats"

        shots = list(sequence.shots or [])
        if shots:
            total = min(len(shots), 8)
            return [
                self._format_shot_as_video_board_panel(index, total, sequence, shot)
                for index, shot in enumerate(shots[:8], start=1)
            ], "sequence.shots"

        return [], "none"

    def _format_sequence_beat_as_video_board_panel(self, index: int, beat: SequenceBeat) -> str:
        visual_action = self._compact_text(
            beat.visual_action or beat.character_action,
            90,
        )
        parts = [
            beat.beat_id or f"B{index}",
            beat.time_range,
            self._compact_shot_size(beat.shot_size),
            self._compact_camera_movement(beat.camera_movement),
            f"动作={visual_action}" if visual_action else "",
        ]
        return " | ".join([part for part in parts if part])

    def _format_shot_as_video_board_panel(self, index: int, total: int, sequence: Sequence, shot: Shot) -> str:
        visual_action = self._compact_text(
            shot.screen_content or shot.character_action or shot.storyboard_image_description,
            90,
        )
        parts = [
            f"B{index}",
            self._format_precise_beat_time_range(sequence.start_sec, sequence.end_sec, index, total),
            self._compact_shot_size(shot.camera_shot_size),
            self._compact_camera_movement(shot.camera_movement),
            f"动作={visual_action}" if visual_action else "",
        ]
        return " | ".join([part for part in parts if part])

    def _extract_beat_field(self, parts: List[str], key: str) -> str:
        prefix = f"{key}="
        for part in parts:
            value = part.strip()
            if value.startswith(prefix):
                return value[len(prefix):].strip()
        return ""

    def _build_previous_next_context(self, sequence: Sequence, board: StoryboardBoard) -> str:
        sequences = list(board.sequences or [])
        index = next(
            (idx for idx, item in enumerate(sequences) if item.sequence_id == sequence.sequence_id),
            -1,
        )
        lines = []
        if index > 0:
            previous = sequences[index - 1]
            lines.append(
                f"Previous: {previous.sequence_id} {previous.title} / ending transition: "
                f"{self._select_sequence_transition_cue(previous)} / ending emotion: {self._select_sequence_emotion_cue(previous, board)}"
            )
        else:
            lines.append("Previous: opening / establish world and visual tone")
        if index >= 0 and index + 1 < len(sequences):
            next_sequence = sequences[index + 1]
            lines.append(
                f"Next: {next_sequence.sequence_id} {next_sequence.title} / expected transition: "
                f"{self._select_sequence_transition_cue(sequence)} / next emotion: {self._select_sequence_emotion_cue(next_sequence, board)}"
            )
        else:
            lines.append("Next: final transition / resolve toward ending")
        return "\n".join(lines)

    def _build_sequence_detailed_beats(self, sequence: Sequence, board: StoryboardBoard) -> List[str]:
        sequence_beats = self._get_sequence_beats(sequence)
        if sequence_beats:
            return [
                self._format_sequence_beat_as_detailed_beat(index, beat)
                for index, beat in enumerate(sequence_beats[:8], start=1)
            ]
        shots = list(sequence.shots or [])
        if len(shots) >= 8:
            return [
                self._format_shot_as_detailed_beat(index, 8, sequence, shot)
                for index, shot in enumerate(shots[:8], start=1)
            ]
        return [
            self._format_shot_as_detailed_beat(index, len(shots), sequence, shot)
            for index, shot in enumerate(shots, start=1)
        ]

    def _format_sequence_beat_as_detailed_beat(self, index: int, beat: SequenceBeat) -> str:
        return (
            f"{beat.beat_id or f'B{index}'} {beat.time_range}"
            f"｜景={self._compact_shot_size(beat.shot_size)}"
            f"｜镜={self._compact_camera_movement(beat.camera_movement)}"
            f"｜动作={self._compact_text(beat.character_action or beat.visual_action, 52)}"
            f"｜画面={self._compact_text(beat.visual_action, 52)}"
            f"｜光={self._compact_text(beat.video_prompt, 32)}"
            f"｜情绪={self._compact_text(beat.emotion, 24)}"
            f"｜音={self._compact_text(beat.sfx, 28)}"
            f"｜字={self._compact_text(beat.dialogue_or_subtitle, 24)}"
            f"｜转={self._compact_text(beat.transition, 24)}"
            f"｜V={self._compact_text(beat.video_prompt or beat.visual_action, 22)}"
        )

    def _format_shot_as_detailed_beat(self, index: int, total: int, sequence: Sequence, shot: Shot) -> str:
        sound_label = ", ".join(shot.sound_effects[:3]) if shot.sound_effects else "ambient sound"
        visual_action = shot.character_action or shot.screen_content or shot.storyboard_image_description
        return (
            f"B{index} {self._format_precise_beat_time_range(sequence.start_sec, sequence.end_sec, index, total)}"
            f"｜景={self._compact_shot_size(shot.camera_shot_size)}"
            f"｜镜={self._compact_camera_movement(shot.camera_movement)}"
            f"｜动作={self._compact_text(shot.character_action, 52)}"
            f"｜画面={self._compact_text(shot.screen_content or shot.storyboard_image_description, 52)}"
            f"｜光={self._compact_text(shot.lighting, 32)}"
            f"｜情绪={self._compact_text(shot.emotion, 24)}"
            f"｜音={self._compact_text(sound_label, 28)}"
            f"｜字={self._compact_text(shot.dialogue_or_subtitle, 24)}"
            f"｜转={self._compact_text(shot.transition, 24)}"
            f"｜V={self._compact_text(self._build_short_video_cue(visual_action, shot.dialogue_or_subtitle), 22)}"
        )

    def _expand_sequence_to_detailed_beats(self, sequence: Sequence, board: StoryboardBoard, total: int = 6) -> List[str]:
        return []

    def _format_precise_beat_time_range(self, start_sec: float, end_sec: float, index: int, total: int) -> str:
        total = max(1, total)
        duration = max(0.0, end_sec - start_sec)
        beat_start = start_sec + duration * (index - 1) / total
        beat_end = start_sec + duration * index / total
        return f"{self._format_seconds_label(beat_start)}-{self._format_seconds_label(beat_end)}"

    def _format_seconds_label(self, value: float) -> str:
        minutes = int(value) // 60
        seconds = value - minutes * 60
        if abs(seconds - round(seconds)) < 0.01:
            return f"{minutes}:{int(round(seconds)):02d}"
        return f"{minutes}:{seconds:04.1f}".replace(".0", "")

    def build_sequence_board_prompts(self, project: LongVideoProject) -> List[dict]:
        board = project.board
        if board is None:
            raise ValueError("Storyboard board is empty")

        info = board.project_info
        style_hint = self._infer_visual_style_hint(info.genre, info.visual_style)
        character_lookup = {c.character_id: c for c in board.characters}
        scene_lookup = {s.scene_id: s for s in board.scenes}
        prop_lookup = {p.prop_id: p for p in board.props}
        board_image_refs = [
            asset.url or asset.local_path
            for asset in project.assets
            if asset.asset_type == "storyboard_board_image" and asset.status == "ready"
        ]

        results: List[dict] = []
        for sequence in board.sequences:
            time_range = self._format_time_range(sequence.start_sec, sequence.end_sec)
            panel_descriptions = []
            camera_notes = []
            for shot in sequence.shots:
                if shot.storyboard_image_description:
                    panel_descriptions.append(shot.storyboard_image_description)
                if shot.camera_shot_size or shot.camera_movement:
                    camera_notes.append(
                        f"{shot.camera_shot_size} {shot.camera_movement}".strip()
                    )
                if shot.character_action:
                    panel_descriptions.append(shot.character_action)
                if shot.screen_content:
                    panel_descriptions.append(shot.screen_content)

            if not panel_descriptions and sequence.story_purpose:
                panel_descriptions.append(sequence.story_purpose)

            char_ids = set()
            scene_ids = set()
            prop_ids = set()
            for shot in sequence.shots:
                char_ids.update(shot.referenced_character_ids or [])
                if shot.referenced_scene_id:
                    scene_ids.add(shot.referenced_scene_id)
                prop_ids.update(shot.referenced_prop_ids or [])

            character_refs = []
            for char_id in sorted(char_ids):
                character = character_lookup.get(char_id)
                if character:
                    character_refs.append(
                        f"{char_id} {character.name}: "
                        f"{self._truncate_text(character.appearance, 80)}"
                    )

            scene_refs = []
            for scene_id in sorted(scene_ids):
                scene = scene_lookup.get(scene_id)
                if scene:
                    scene_refs.append(
                        f"{scene_id} {scene.name}: "
                        f"{self._truncate_text(scene.spatial_structure or scene.name, 80)}"
                    )

            prop_refs = []
            for prop_id in sorted(prop_ids):
                prop = prop_lookup.get(prop_id)
                if prop:
                    prop_refs.append(
                        f"{prop_id} {prop.name}: "
                        f"{self._truncate_text(prop.appearance or prop.story_function, 80)}"
                    )

            prompt_parts = [
                "one 15-second sequence storyboard board",
                f"{info.aspect_ratio} horizontal storyboard sheet",
                "6-8 mini panels comic strip layout",
                "must visually inherit the confirmed 90s master storyboard board image as global reference",
                "expand visually according to story purpose even if script has fewer shots",
                "show camera movement, character action, lighting, mood across panels",
                "show complete 15s action rhythm for this sequence block",
                "suitable as image reference for Seedance 15s image-to-video",
                "no watermark",
                "avoid random unreadable text",
                "keep characters consistent with Character Bible",
                "keep scene consistent with Scene Bible",
                "keep props consistent with Prop Bible",
                *([style_hint] if style_hint else []),
                f"sequence {sequence.sequence_id} {time_range} {sequence.title}",
                f"story purpose: {sequence.story_purpose}",
            ]
            if board_image_refs:
                prompt_parts.append(
                    "use confirmed 90s master storyboard board image reference: "
                    + ", ".join(board_image_refs[:1])
                )
            if panel_descriptions:
                prompt_parts.append(
                    "panel beats: " + "; ".join(
                        self._truncate_text(item, 100) for item in panel_descriptions[:8]
                    )
                )
            if camera_notes:
                prompt_parts.append("camera: " + "; ".join(camera_notes[:6]))
            if character_refs:
                prompt_parts.append("character refs: " + "; ".join(character_refs))
            if scene_refs:
                prompt_parts.append("scene refs: " + "; ".join(scene_refs))
            if prop_refs:
                prompt_parts.append("prop refs: " + "; ".join(prop_refs))
            if info.color_tone:
                prompt_parts.append(f"color tone: {info.color_tone}")

            results.append({
                "sequence_id": sequence.sequence_id,
                "time_range": time_range,
                "title": sequence.title,
                "reference_storyboard_board_image": board_image_refs[0] if board_image_refs else None,
                "prompt": ", ".join(prompt_parts),
            })

        return results

    def _infer_visual_style_hint(self, genre: str, visual_style: str) -> str:
        """Return only user/LLM-specified visual_style; never infer ink wash or genre-based style."""
        stripped = (visual_style or "").strip()
        if not stripped or stripped in ("未指定", "未指定，按题材自然生成"):
            return ""
        return stripped

    def _format_time_range(self, start_sec: float, end_sec: float) -> str:
        start_min = max(0, int(start_sec)) // 60
        start_rem = max(0, int(start_sec)) % 60
        end_min = max(0, int(end_sec)) // 60
        end_rem = max(0, int(end_sec)) % 60
        return f"{start_min}:{start_rem:02d}-{end_min}:{end_rem:02d}"

    def _truncate_text(self, text: str, max_len: int) -> str:
        stripped = (text or "").strip()
        if len(stripped) <= max_len:
            return stripped
        return stripped[: max_len - 1] + "…"

    def _build_mock_board(self, project: LongVideoProject) -> StoryboardBoard:
        raise RuntimeError("Code-authored mock storyboard fallback is disabled")


long_video_service = LongVideoService()
