from typing import Dict, List, Optional, Set, Tuple

from app.schemas.long_video import GeneratedAsset, LongVideoProject, Sequence


REFERENCE_POLICY_SEQUENCE_BOARD = "sequence_board_v1"
REFERENCE_POLICY_SEQUENCE_VIDEO = "sequence_video_v1"
REFERENCE_POLICY_VISUAL_ASSET_GENERATION = "visual_asset_generation_v1"

VIDEO_REFERENCE_INCLUDES = [
    "current_sequence_storyboard_board",
    "active_character_refs",
    "active_scene_refs",
    "active_prop_refs",
    "active_effect_refs",
]

VIDEO_REFERENCE_EXCLUDES = [
    "global_90s_storyboard_board",
    "other_sequence_storyboard_boards",
    "inactive_character_reference_images",
    "inactive_scene_reference_images",
    "inactive_prop_reference_images",
]


_VISUAL_ASSET_TYPES: Tuple[str, ...] = (
    "character_reference_image",
    "scene_reference_image",
    "prop_reference_image",
    "effect_reference_image",
)

_KIND_BY_ASSET_TYPE = {
    "storyboard_board_image": "global_90s_storyboard_board",
    "sequence_board_image": "current_sequence_storyboard_board",
    "character_reference_image": "character",
    "scene_reference_image": "scene",
    "prop_reference_image": "prop",
    "effect_reference_image": "effect",
}


def get_visual_asset_generation_references(project: LongVideoProject) -> List[dict]:
    """
    References for generating stable character / scene / prop / effect assets.
    The 90s visual bible image may be used when it already exists.
    """
    master = _latest_ready_asset(project, "storyboard_board_image")
    if master is None:
        return []
    return [_asset_to_reference(master, "global_90s_storyboard_board", "visual_bible")]


def get_sequence_board_generation_references(
    project: LongVideoProject,
    sequence_id: str,
    max_items: int = 8,
) -> List[dict]:
    """
    References for generating one 15s Sequence storyboard board.
    Allows the 90s visual bible and current Sequence visual assets.
    Never includes other Sequence boards or video outputs.
    """
    sequence = _find_sequence(project, sequence_id)
    items: List[dict] = []

    master = _latest_ready_asset(project, "storyboard_board_image")
    if master is not None:
        _append_reference(items, master, "global_90s_storyboard_board", "visual_bible")

    for asset in _active_visual_assets(project, sequence, sequence_id):
        _append_reference(
            items,
            asset,
            _KIND_BY_ASSET_TYPE.get(str(asset.asset_type), str(asset.asset_type)),
            "active_visual_asset",
        )
        if len(items) >= max_items:
            break

    return items[:max_items]


def get_sequence_video_generation_references(
    project: LongVideoProject,
    sequence_id: str,
    max_items: int = 9,
) -> List[dict]:
    """
    References for generating one 15s Seedance video segment.
    Includes only the current Sequence board and current Sequence visual assets.
    Explicitly excludes the 90s master board, other Sequence boards, video outputs,
    and unrelated visual assets when relationship metadata is available.
    """
    sequence = _find_sequence(project, sequence_id)
    items: List[dict] = []

    sequence_board = _latest_ready_asset(
        project,
        "sequence_board_image",
        related_sequence_id=sequence_id,
    )
    if sequence_board is not None:
        _append_reference(
            items,
            sequence_board,
            "current_sequence_storyboard_board",
            "primary_sequence_board",
        )

    for asset in _active_visual_assets(project, sequence, sequence_id):
        _append_reference(
            items,
            asset,
            _KIND_BY_ASSET_TYPE.get(str(asset.asset_type), str(asset.asset_type)),
            "active_visual_asset",
        )
        if len(items) >= max_items:
            break

    return items[:max_items]


def get_sequence_video_reference_metadata(references: List[dict]) -> Dict[str, object]:
    return {
        "reference_policy": REFERENCE_POLICY_SEQUENCE_VIDEO,
        "reference_includes": VIDEO_REFERENCE_INCLUDES,
        "reference_excludes": VIDEO_REFERENCE_EXCLUDES,
        "used_global_board_as_video_reference": False,
        "reference_count": len([item for item in references if item.get("url")]),
    }


def _find_sequence(project: LongVideoProject, sequence_id: str) -> Optional[Sequence]:
    if project.board is None:
        return None
    for sequence in project.board.sequences or []:
        if sequence.sequence_id == sequence_id:
            return sequence
    return None


def _latest_ready_asset(
    project: LongVideoProject,
    asset_type: str,
    related_sequence_id: Optional[str] = None,
) -> Optional[GeneratedAsset]:
    ready_assets = []
    for index, asset in enumerate(project.assets or []):
        if str(asset.asset_type) != asset_type:
            continue
        if asset.status != "ready" or not _asset_url(asset):
            continue
        if related_sequence_id is not None and asset.related_sequence_id != related_sequence_id:
            continue
        ready_assets.append((index, asset))
    if not ready_assets:
        return None
    return max(
        ready_assets,
        key=lambda item: (item[1].updated_at or item[1].created_at or "", item[0]),
    )[1]


def _active_visual_assets(
    project: LongVideoProject,
    sequence: Optional[Sequence],
    sequence_id: str,
) -> List[GeneratedAsset]:
    wanted_character_ids, wanted_scene_ids, wanted_prop_ids = _collect_sequence_reference_ids(sequence)
    wanted_by_type: Dict[str, Set[str]] = {
        "character_reference_image": wanted_character_ids,
        "scene_reference_image": wanted_scene_ids,
        "prop_reference_image": wanted_prop_ids,
        "effect_reference_image": set(),
    }
    related_field_by_type = {
        "character_reference_image": "related_character_id",
        "scene_reference_image": "related_scene_id",
        "prop_reference_image": "related_prop_id",
        "effect_reference_image": "related_prop_id",
    }

    selected: List[GeneratedAsset] = []
    for asset_type in _VISUAL_ASSET_TYPES:
        wanted_ids = wanted_by_type.get(asset_type, set())
        related_field = related_field_by_type[asset_type]
        candidates = [
            asset
            for asset in project.assets or []
            if _is_ready_visual_asset(asset, asset_type)
            and _is_asset_active_for_sequence(
                asset=asset,
                sequence_id=sequence_id,
                wanted_ids=wanted_ids,
                related_field=related_field,
            )
        ]
        selected.extend(_latest_by_identity(candidates, related_field))
    return selected


def _is_ready_visual_asset(asset: GeneratedAsset, asset_type: str) -> bool:
    return str(asset.asset_type) == asset_type and asset.status == "ready" and bool(_asset_url(asset))


def _is_asset_active_for_sequence(
    asset: GeneratedAsset,
    sequence_id: str,
    wanted_ids: Set[str],
    related_field: str,
) -> bool:
    if asset.related_sequence_id:
        return asset.related_sequence_id == sequence_id

    related_id = getattr(asset, related_field, None)
    if wanted_ids:
        return bool(related_id and related_id in wanted_ids)

    return True


def _latest_by_identity(assets: List[GeneratedAsset], related_field: str) -> List[GeneratedAsset]:
    latest: Dict[Tuple[str, str], Tuple[str, int, GeneratedAsset]] = {}
    for index, asset in enumerate(assets):
        key = (str(asset.asset_type), str(getattr(asset, related_field, None) or asset.asset_id))
        sort_time = asset.updated_at or asset.created_at or ""
        existing = latest.get(key)
        if existing is None or (sort_time, index) >= (existing[0], existing[1]):
            latest[key] = (sort_time, index, asset)
    return [item[2] for item in sorted(latest.values(), key=lambda item: item[1])]


def _collect_sequence_reference_ids(sequence: Optional[Sequence]) -> Tuple[Set[str], Set[str], Set[str]]:
    character_ids: Set[str] = set()
    scene_ids: Set[str] = set()
    prop_ids: Set[str] = set()
    if sequence is None:
        return character_ids, scene_ids, prop_ids

    for shot in sequence.shots or []:
        for character_id in shot.referenced_character_ids or []:
            normalized = str(character_id).strip()
            if normalized:
                character_ids.add(normalized)
        if shot.referenced_scene_id:
            scene_id = str(shot.referenced_scene_id).strip()
            if scene_id:
                scene_ids.add(scene_id)
        for prop_id in shot.referenced_prop_ids or []:
            normalized = str(prop_id).strip()
            if normalized:
                prop_ids.add(normalized)
    return character_ids, scene_ids, prop_ids


def _asset_to_reference(asset: GeneratedAsset, kind: str, role: str) -> dict:
    return {
        "kind": kind,
        "asset_type": str(asset.asset_type),
        "asset_id": asset.asset_id,
        "related_id": _asset_related_id(asset),
        "related_sequence_id": asset.related_sequence_id,
        "role": role,
        "url": _asset_url(asset),
    }


def _append_reference(items: List[dict], asset: GeneratedAsset, kind: str, role: str) -> None:
    url = _asset_url(asset)
    if not url:
        return
    if any(item.get("url") == url for item in items):
        return
    items.append(_asset_to_reference(asset, kind, role))


def _asset_url(asset: GeneratedAsset) -> Optional[str]:
    return asset.url or asset.local_path


def _asset_related_id(asset: GeneratedAsset) -> str:
    return (
        asset.related_character_id
        or asset.related_scene_id
        or asset.related_prop_id
        or asset.related_sequence_id
        or asset.related_segment_id
        or ""
    )
