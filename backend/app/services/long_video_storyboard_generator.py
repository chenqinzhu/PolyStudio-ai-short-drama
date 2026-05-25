import copy
import json
import logging
import os
import re
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from app.schemas.long_video import StoryboardBoard
from app.services.long_video_style_policy import build_storyboard_visual_style_rules

logger = logging.getLogger(__name__)

VALID_SHOT_TYPES = {
    "action",
    "dialogue",
    "establishing",
    "reaction",
    "transition",
    "insert",
    "closeup",
    "environment",
}

VALID_DIALOGUE_CUE_TYPES = {
    "dialogue",
    "narration",
    "subtitle",
    "inner_voice",
}

DIALOGUE_INTENT_GROUPS = {
    "opening hook": ("opening hook", "opening_hook", "hook", "开头钩子"),
    "midpoint reveal": ("midpoint reveal", "midpoint_reveal", "midpoint turn", "midpoint_turn", "reveal", "中段反转"),
    "climax choice": ("climax choice", "climax_choice", "climax", "高潮选择"),
    "ending memory": ("ending memory", "ending_memory", "memory point", "结尾记忆"),
}

BASE_DIR = Path(__file__).parent.parent.parent
DEBUG_DIR = BASE_DIR / "storage" / "long_video_debug"


STORYBOARD_MAX_TOKENS_DEFAULT = 32768


def _parse_positive_int(raw_value: Optional[str], fallback: int) -> int:
    try:
        value = int(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return value if value > 0 else fallback


def get_storyboard_max_tokens() -> int:
    """Configured max output tokens for prepare-storyboard LLM call."""
    return _parse_positive_int(
        os.getenv("LONG_VIDEO_STORYBOARD_MAX_TOKENS"),
        STORYBOARD_MAX_TOKENS_DEFAULT,
    )


def _get_provider_storyboard_max_tokens_cap(provider: Optional[str] = None) -> Optional[int]:
    selected = (provider or os.getenv("LLM_PROVIDER", "volcano") or "volcano").lower().strip()
    env_name = f"LONG_VIDEO_STORYBOARD_MAX_TOKENS_{selected.upper()}"
    raw = os.getenv(env_name) or os.getenv("LONG_VIDEO_STORYBOARD_PROVIDER_MAX_TOKENS")
    if not raw:
        return None
    return _parse_positive_int(raw, STORYBOARD_MAX_TOKENS_DEFAULT)


def resolve_storyboard_max_tokens(provider: Optional[str] = None) -> int:
    configured = get_storyboard_max_tokens()
    cap = _get_provider_storyboard_max_tokens_cap(provider)
    if cap is None:
        return configured
    return min(configured, cap)


def _storyboard_max_tokens_retry_candidates(requested: int) -> List[int]:
    candidates: List[int] = []
    for value in (requested, 16384, 8192, 4096):
        if value > 0 and value not in candidates:
            candidates.append(value)
    return candidates


def _is_max_tokens_limit_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "max_tokens",
        "maximum tokens",
        "max output",
        "output tokens",
        "token limit",
        "too large",
        "exceed",
        "context length",
        "maximum context",
        "invalidparameter",
        "invalid parameter",
    )
    return any(marker in text for marker in markers)


def _get_storyboard_max_tokens() -> int:
    """Backward-compatible alias."""
    return resolve_storyboard_max_tokens()


def _write_debug_text(filename: str, content: str) -> Path:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = DEBUG_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def _write_debug_json(filename: str, data: dict) -> Path:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = DEBUG_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def _safe_repr(value: Any, limit: int = 5000) -> str:
    try:
        return repr(value)[:limit]
    except Exception as exc:
        return f"<repr failed: {exc}>"


def _write_response_debug(debug_id: str, response: Any) -> Optional[Path]:
    try:
        lines = [
            f"type(response): {type(response)}",
            "",
            "repr(response)[:5000]:",
            _safe_repr(response),
            "",
        ]

        if hasattr(response, "__dict__"):
            lines.extend([
                "response.__dict__ repr[:5000]:",
                _safe_repr(response.__dict__),
                "",
            ])

        for attr in (
            "content",
            "text",
            "message",
            "generations",
            "choices",
            "output",
            "raw_response",
            "response_metadata",
            "usage_metadata",
        ):
            if hasattr(response, attr):
                lines.extend([
                    f"response.{attr} repr[:5000]:",
                    _safe_repr(getattr(response, attr)),
                    "",
                ])

        return _write_debug_text(
            f"storyboard_response_repr_{debug_id}.txt",
            "\n".join(lines),
        )
    except Exception:
        logger.warning("Failed to write LLM response debug file", exc_info=True)
        return None


def extract_json_from_text(text: str) -> Optional[dict]:
    if not text:
        return None

    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    return None


def ensure_string_list(value) -> List[str]:
    if value is None:
        return []

    if isinstance(value, list):
        items = [str(item).strip() for item in value]
        return [item for item in items if item]

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []

        parts = re.split(r"[，,;；、\n]+", stripped)
        items = [part.strip() for part in parts if part.strip()]
        if items:
            return items
        return [stripped]

    return [str(value).strip()] if str(value).strip() else []


def _normalize_palette_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "、".join(item for item in ensure_string_list(value))
    if isinstance(value, tuple):
        return "、".join(item for item in ensure_string_list(list(value)))
    return str(value).strip()


def _normalize_color_palette_fields(payload: dict) -> None:
    if not isinstance(payload, dict):
        return
    if "color_palette" in payload:
        payload["color_palette"] = _normalize_palette_text(payload.get("color_palette"))


def _normalize_multi_view_prompt_key(key: str) -> str:
    text = str(key or "").strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    mapping = {
        "front": "front",
        "front_view": "front",
        "正面": "front",
        "正脸": "front",
        "side": "side",
        "side_view": "side",
        "侧面": "side",
        "侧脸": "side",
        "back": "back",
        "back_view": "back",
        "背面": "back",
        "背后": "back",
        "closeup": "close_up",
        "close_up": "close_up",
        "close_up_view": "close_up",
        "close": "close_up",
        "特写": "close_up",
        "近景": "close_up",
        "natural_pose": "natural_pose",
        "neutral_pose": "natural_pose",
        "standing_pose": "natural_pose",
        "自然姿势": "natural_pose",
        "站姿": "natural_pose",
        "action_pose": "action_pose",
        "dynamic_pose": "action_pose",
        "动作姿势": "action_pose",
        "动作": "action_pose",
    }
    return mapping.get(text, "")


def _empty_multi_view_prompts() -> dict:
    return {
        "front": "",
        "side": "",
        "back": "",
        "close_up": "",
        "natural_pose": "",
        "action_pose": "",
    }


def _normalize_multi_view_prompts(value) -> dict:
    normalized = _empty_multi_view_prompts()
    if value is None:
        return normalized

    if isinstance(value, dict):
        for key, item in value.items():
            target_key = _normalize_multi_view_prompt_key(key)
            if target_key:
                normalized[target_key] = str(item or "").strip()
        return normalized

    text = str(value).strip()
    if not text:
        return normalized

    labels = (
        "front",
        "side",
        "back",
        "close_up",
        "closeup",
        "natural_pose",
        "action_pose",
        "正面",
        "正脸",
        "侧面",
        "侧脸",
        "背面",
        "背后",
        "特写",
        "近景",
        "自然姿势",
        "站姿",
        "动作姿势",
        "动作",
    )
    label_pattern = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    pattern = re.compile(
        rf"(?P<label>{label_pattern})\s*[：:]\s*(?P<body>.*?)(?=(?:[；;\n]\s*)?(?:{label_pattern})\s*[：:]|$)",
        re.IGNORECASE | re.DOTALL,
    )
    matched = False
    for match in pattern.finditer(text):
        target_key = _normalize_multi_view_prompt_key(match.group("label"))
        body = match.group("body").strip(" \t\r\n；;")
        if target_key and body:
            normalized[target_key] = body
            matched = True

    if not matched:
        normalized["natural_pose"] = text
    return normalized


def _is_empty(value) -> bool:
    return value is None or value == "" or value == [] or value == {}


def apply_aliases(target: dict, aliases: dict) -> None:
    if not isinstance(target, dict):
        return

    for schema_field, alias_names in aliases.items():
        if not _is_empty(target.get(schema_field)):
            continue
        for alias_name in alias_names:
            alias_value = target.get(alias_name)
            if not _is_empty(alias_value):
                target[schema_field] = alias_value
                break


def normalize_shot_type(value: str) -> str:
    if value is None:
        return "action"

    normalized = str(value).strip()
    if not normalized:
        return "action"
    if normalized in VALID_SHOT_TYPES:
        return normalized

    keyword_mapping = [
        (("远景", "开场", "氛围", "建立", "亮相", "登场"), "establishing"),
        (("对话", "对白", "台词"), "dialogue"),
        (("特写", "近景", "表情"), "closeup"),
        (("反应", "受击", "震惊", "回望", "凝视"), "reaction"),
        (("转场", "过渡"), "transition"),
        (("空镜", "环境", "场景"), "environment"),
        (("插入", "道具", "细节"), "insert"),
    ]

    for keywords, shot_type in keyword_mapping:
        if any(keyword in normalized for keyword in keywords):
            return shot_type

    return "action"


def normalize_generation_mode(value) -> str:
    valid_modes = {
        "text_to_image",
        "image_to_image",
        "text_to_video",
        "image_to_video",
        "start_end_frame_video",
    }
    if value in valid_modes:
        return value
    if value is None:
        return "image_to_video"

    text = str(value).strip()
    if "图生视频" in text:
        return "image_to_video"
    if "文生视频" in text:
        return "text_to_video"
    if "首尾帧" in text:
        return "start_end_frame_video"
    if text in valid_modes:
        return text
    return "image_to_video"


def _format_beat_time_range(index: int, total: int, duration_sec: float = 15) -> str:
    total = max(1, total)
    start = duration_sec * (index - 1) / total
    end = duration_sec * index / total

    def fmt(value: float) -> str:
        return f"{int(value)}s" if abs(value - round(value)) < 0.01 else f"{value:.1f}s"

    return f"{fmt(start)}-{fmt(end)}"


def _normalize_dialogue_cue_type(value) -> str:
    text = str(value or "").strip().lower()
    if text in VALID_DIALOGUE_CUE_TYPES:
        return text
    alias_map = {
        "line": "dialogue",
        "speech": "dialogue",
        "voiceover": "narration",
        "voice_over": "narration",
        "vo": "narration",
        "caption": "subtitle",
        "subtitles": "subtitle",
        "inner voice": "inner_voice",
        "inner monologue": "inner_voice",
        "monologue": "inner_voice",
    }
    return alias_map.get(text, text if text in VALID_DIALOGUE_CUE_TYPES else "")


def _normalize_dialogue_cue(cue: dict, index: int) -> dict:
    apply_aliases(cue, {
        "cue_id": ["id", "cue", "编号"],
        "sequence_id": ["sequence", "seq_id", "sequenceId"],
        "beat_id": ["beat", "related_beat_id", "beatId"],
        "time_range": ["time", "timestamp", "时间段"],
        "cue_type": ["type", "kind", "cueType"],
        "speaker": ["role", "character", "name", "角色"],
        "text": ["line", "content", "dialogue", "subtitle_text", "台词"],
        "intent": ["purpose", "dramatic_purpose", "dramatic_intent"],
        "emotion": ["mood", "feeling", "情绪"],
        "delivery_hint": ["delivery", "style_hint", "performance_hint", "subtitle_style"],
    })
    cue_type = _normalize_dialogue_cue_type(cue.get("cue_type"))
    return {
        "cue_id": str(cue.get("cue_id") or f"C{index}"),
        "sequence_id": str(cue.get("sequence_id") or ""),
        "beat_id": str(cue.get("beat_id") or ""),
        "time_range": str(cue.get("time_range") or ""),
        "cue_type": cue_type,
        "speaker": str(cue.get("speaker") or ""),
        "text": str(cue.get("text") or ""),
        "intent": str(cue.get("intent") or ""),
        "emotion": str(cue.get("emotion") or ""),
        "delivery_hint": str(cue.get("delivery_hint") or ""),
    }


def _extract_dialogue_cues_payload(normalized: dict) -> list:
    raw = normalized.get("dialogue_cues")
    if not isinstance(raw, list):
        for alias in (
            "dialoguePlan",
            "dialogue_plan",
            "subtitle_plan",
            "caption_plan",
            "lines",
            "cues",
        ):
            candidate = normalized.get(alias)
            if isinstance(candidate, list):
                raw = candidate
                break
    if not isinstance(raw, list):
        return []
    normalized_cues = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            normalized_cues.append(_normalize_dialogue_cue(item, index))
    return normalized_cues


def _dialogue_intent_matches(intent: str, markers: tuple) -> bool:
    lower = (intent or "").strip().lower()
    if not lower:
        return False
    return any(marker in lower for marker in markers)


def _normalize_beat(beat: dict, index: int, total: int, sequence: dict) -> dict:
    apply_aliases(beat, {
        "beat_id": ["id", "beat", "编号"],
        "time_range": ["time", "timestamp", "时间", "时间段"],
        "shot_size": ["camera_shot_size", "shot", "景别"],
        "camera_movement": ["camera", "movement", "运镜"],
        "visual_action": ["screen_content", "visual", "画面", "画面动作"],
        "character_action": ["action", "角色动作"],
        "dialogue_or_subtitle": ["dialogue", "subtitle", "台词", "字幕"],
        "sfx": ["sound", "sound_effects", "audio", "音效"],
        "transition": ["transition_to_next", "转场"],
        "video_prompt": ["seedance_prompt", "prompt", "视频提示词"],
    })
    beat["beat_id"] = str(beat.get("beat_id") or f"B{index}")
    beat["time_range"] = str(beat.get("time_range") or "")
    beat["shot_size"] = str(beat.get("shot_size") or "")
    beat["camera_movement"] = str(beat.get("camera_movement") or "")
    beat["visual_action"] = str(beat.get("visual_action") or "")
    beat["character_action"] = str(beat.get("character_action") or "")
    beat["emotion"] = str(beat.get("emotion") or "")
    beat["dialogue_or_subtitle"] = str(beat.get("dialogue_or_subtitle") or "")
    if isinstance(beat.get("sfx"), list):
        beat["sfx"] = ", ".join(str(item).strip() for item in beat["sfx"] if str(item).strip())
    else:
        beat["sfx"] = str(beat.get("sfx") or "")
    beat["transition"] = str(beat.get("transition") or "")
    beat["video_prompt"] = str(beat.get("video_prompt") or "")
    return beat


def _first_string(value) -> Optional[str]:
    if isinstance(value, list):
        for item in value:
            text = str(item).strip()
            if text:
                return text
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _safe_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _default_notes() -> dict:
    return {
        "lighting_design": "",
        "emotion_curve": "",
        "art_style": "",
        "audio_design": "",
        "cinematography_design": "",
        "continuity_rules": [],
    }


def ensure_storyboard_root(data: dict) -> dict:
    copied = copy.deepcopy(data)
    if "project_info" in copied:
        return copied

    project_info_keys = {
        "project_title",
        "total_duration",
        "aspect_ratio",
        "genre",
        "visual_style",
        "color_tone",
        "rhythm_design",
        "target_feeling",
    }
    if not any(key in copied for key in project_info_keys):
        return copied

    repaired_project_info = {
        "project_title": copied.get("project_title") or "未命名长视频项目",
        "total_duration": copied.get("total_duration") or 90,
        "aspect_ratio": copied.get("aspect_ratio") or "16:9",
        "genre": copied.get("genre") or "AI 短剧",
        "visual_style": copied.get("visual_style") or "",
        "color_tone": copied.get("color_tone") or "统一色调",
        "rhythm_design": copied.get("rhythm_design") or "起承转合",
        "target_feeling": copied.get("target_feeling") or "沉浸、连贯",
        "sequence_count": copied.get("sequence_count") or 6,
        "shot_count": copied.get("shot_count") or 0,
        "character_count": copied.get("character_count") or 0,
        "scene_count": copied.get("scene_count") or 0,
        "constraints": copied.get("constraints")
        or ["无文字", "无水印", "角色一致", "风格统一"],
    }

    return {
        "project_info": repaired_project_info,
        "drama_core": copied.get("drama_core") or {},
        "dialogue_cues": copied.get("dialogue_cues") or [],
        "characters": copied.get("characters", []),
        "scenes": copied.get("scenes", []),
        "props": copied.get("props", []),
        "sequences": copied.get("sequences", []),
        "seedance_segments": copied.get("seedance_segments", []),
        "notes": copied.get("notes", _default_notes()),
    }


def normalize_storyboard_data(data: dict) -> dict:
    normalized = ensure_storyboard_root(data)
    if "drama_core" not in normalized:
        for alias in ("dramaCore", "story_core", "storyCore", "dramatic_core", "dramaticCore"):
            if isinstance(normalized.get(alias), dict):
                normalized["drama_core"] = normalized[alias]
                break

    project_info = normalized.get("project_info")
    if isinstance(project_info, dict):
        project_info["constraints"] = ensure_string_list(project_info.get("constraints"))

    drama_core = normalized.get("drama_core")
    if drama_core is None:
        normalized["drama_core"] = {}
    elif isinstance(drama_core, dict):
        apply_aliases(drama_core, {
            "logline": ["one_sentence_story", "story_logline", "一句话故事"],
            "genre": ["style", "type", "类型", "风格"],
            "core_conflict": ["conflict", "main_conflict", "核心矛盾"],
            "character_relationship": ["relationship", "人物关系"],
            "protagonist_goal": ["hero_goal", "main_character_goal", "主角目标"],
            "antagonist_goal": ["opponent_goal", "villain_goal", "反派目标", "对手目标"],
            "hidden_truth": ["twist", "reversal", "secret", "隐藏真相", "反转"],
            "emotional_arc": ["emotion_curve", "情绪曲线"],
            "opening_hook": ["hook", "first_3_seconds_hook", "开头钩子"],
            "midpoint_turn": ["midpoint", "middle_turn", "中段转折"],
            "climax_choice": ["climax", "choice", "高潮选择"],
            "ending_memory_point": ["ending", "memory_point", "结尾记忆点"],
            "key_lines": ["key_dialogue", "signature_lines", "关键台词"],
        })
        for key in (
            "logline",
            "genre",
            "core_conflict",
            "character_relationship",
            "protagonist_goal",
            "antagonist_goal",
            "hidden_truth",
            "emotional_arc",
            "opening_hook",
            "midpoint_turn",
            "climax_choice",
            "ending_memory_point",
        ):
            drama_core[key] = str(drama_core.get(key) or "")
        drama_core["key_lines"] = ensure_string_list(drama_core.get("key_lines"))
        normalized["drama_core"] = {
            "logline": drama_core["logline"],
            "genre": drama_core["genre"],
            "core_conflict": drama_core["core_conflict"],
            "character_relationship": drama_core["character_relationship"],
            "protagonist_goal": drama_core["protagonist_goal"],
            "antagonist_goal": drama_core["antagonist_goal"],
            "hidden_truth": drama_core["hidden_truth"],
            "emotional_arc": drama_core["emotional_arc"],
            "opening_hook": drama_core["opening_hook"],
            "midpoint_turn": drama_core["midpoint_turn"],
            "climax_choice": drama_core["climax_choice"],
            "ending_memory_point": drama_core["ending_memory_point"],
            "key_lines": drama_core["key_lines"],
        }
    else:
        normalized["drama_core"] = {}

    characters = normalized.get("characters")
    if isinstance(characters, list):
        for character in characters:
            if not isinstance(character, dict):
                continue

            apply_aliases(character, {
                "name": [
                    "character_name",
                    "role_name",
                    "title",
                    "角色名",
                ],
                "identity": [
                    "character_identity",
                    "role",
                    "character_role",
                    "身份",
                ],
                "appearance": [
                    "character_description",
                    "description",
                    "look",
                    "visual_description",
                    "外观",
                ],
                "face_features": [
                    "face",
                    "facial_features",
                    "脸部特征",
                    "五官",
                ],
                "body_shape": [
                    "body",
                    "body_type",
                    "body_build",
                    "身形",
                    "体型",
                ],
                "costume": [
                    "clothing",
                    "outfit",
                    "robe",
                    "costume_description",
                    "服装",
                ],
                "costume_detail": [
                    "costume_details",
                    "clothing_detail",
                    "outfit_detail",
                    "服装细节",
                ],
                "hairstyle": [
                    "hair",
                    "hair_style",
                    "发型",
                ],
                "weapon": [
                    "weapon_name",
                    "main_weapon",
                    "武器",
                ],
                "color_palette": [
                    "colors",
                    "palette",
                    "色彩",
                ],
                "personality": [
                    "character_personality",
                    "性格",
                ],
                "action_style": [
                    "fighting_style",
                    "movement_style",
                    "动作风格",
                ],
                "expression_style": [
                    "expression",
                    "表情基调",
                ],
                "signature_elements": [
                    "marks",
                    "visual_marks",
                    "signature_marks",
                    "key_visual_marks",
                    "标志元素",
                ],
                "consistency_rules": [
                    "consistency",
                    "visual_consistency_rules",
                    "consistency_notes",
                    "一致性规则",
                ],
            })

            character["signature_elements"] = ensure_string_list(character.get("signature_elements"))
            character["consistency_rules"] = ensure_string_list(character.get("consistency_rules"))
            _normalize_color_palette_fields(character)
            character["multi_view_prompts"] = _normalize_multi_view_prompts(character.get("multi_view_prompts"))

    scenes = normalized.get("scenes")
    if isinstance(scenes, list):
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            apply_aliases(scene, {
                "name": [
                    "scene_name",
                    "location_name",
                    "title",
                    "场景名",
                ],
                "scene_type": [
                    "type",
                    "location_type",
                    "environment_type",
                    "场景类型",
                ],
                "spatial_structure": [
                    "scene_description",
                    "description",
                    "environment_description",
                    "structure",
                    "space",
                    "spatial_description",
                    "场景描述",
                    "环境描述",
                    "空间结构",
                ],
                "time_of_day": [
                    "time",
                    "time_setting",
                    "时间",
                ],
                "weather_and_atmosphere": [
                    "atmosphere",
                    "weather",
                    "mood",
                    "天气氛围",
                ],
                "key_visual_elements": [
                    "visual_elements",
                    "landmarks",
                    "key_elements",
                    "environment_elements",
                    "视觉元素",
                ],
                "lighting": [
                    "light",
                    "lighting_design",
                    "光线",
                ],
                "color_palette": [
                    "colors",
                    "palette",
                    "色彩",
                ],
                "character_positioning": [
                    "positioning",
                    "character_positions",
                    "角色位置关系",
                ],
                "camera_movement_space": [
                    "camera_space",
                    "movement_space",
                    "镜头运动空间",
                ],
                "reusable_scene_prompt": [
                    "scene_prompt",
                    "reusable_prompt",
                    "image_prompt",
                    "environment_prompt",
                    "prompt",
                    "可复用提示词",
                    "可复用场景提示词",
                ],
            })
            scene["key_visual_elements"] = ensure_string_list(scene.get("key_visual_elements"))
            _normalize_color_palette_fields(scene)

    props = normalized.get("props")
    if isinstance(props, list):
        for prop in props:
            if not isinstance(prop, dict):
                continue
            apply_aliases(prop, {
                "name": [
                    "prop_name",
                    "item_name",
                    "title",
                    "道具名",
                ],
                "owner_character_id": [
                    "owner",
                    "user_character_id",
                    "使用者",
                ],
                "appearance": [
                    "prop_description",
                    "description",
                    "look",
                    "外观",
                ],
                "material": [
                    "material_description",
                    "material_state",
                    "材质",
                ],
                "glow_or_effect_state": [
                    "effect",
                    "effect_state",
                    "special_effect",
                    "发光特效",
                ],
                "story_function": [
                    "function",
                    "story_role",
                    "剧情作用",
                ],
                "scale": [
                    "size",
                    "proportion",
                    "比例",
                    "尺度",
                ],
                "silhouette": [
                    "shape",
                    "outline",
                    "轮廓",
                ],
                "consistency_prompt": [
                    "prompt",
                    "consistency",
                    "一致性提示词",
                ],
            })
            _normalize_color_palette_fields(prop)

    sequences = normalized.get("sequences")
    if isinstance(sequences, list):
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            if not sequence.get("story_purpose"):
                sequence["story_purpose"] = ""
            apply_aliases(sequence, {
                "summary": ["description", "synopsis", "概述", "摘要"],
                "opening_frame_description": ["opening_frame", "start_state", "开头画面", "起始画面"],
                "ending_frame_description": ["ending_frame", "end_state", "结尾画面", "结束画面"],
                "continuity_from_previous": ["previous_context", "from_previous", "承接上一段"],
                "continuity_to_next": ["next_bridge", "to_next", "衔接下一段"],
                "beats": ["beat_list", "sequence_beats", "子分镜", "节拍"],
            })
            if not sequence.get("summary"):
                sequence["summary"] = ""
            if _is_empty(sequence.get("duration_sec")):
                start_sec = _safe_float(sequence.get("start_sec"))
                end_sec = _safe_float(sequence.get("end_sec"))
                if start_sec is not None and end_sec is not None and end_sec > start_sec:
                    sequence["duration_sec"] = end_sec - start_sec
                else:
                    sequence["duration_sec"] = 15

            shots = sequence.get("shots")
            if not isinstance(shots, list):
                continue
            for shot in shots:
                if not isinstance(shot, dict):
                    continue
                apply_aliases(shot, {
                    "storyboard_image_description": [
                        "image_description",
                        "visual_description",
                        "frame_description",
                        "画面描述",
                    ],
                    "referenced_character_ids": [
                        "character_ids",
                        "characters",
                        "角色",
                    ],
                    "referenced_scene_id": [
                        "scene_id",
                        "scene",
                        "场景",
                    ],
                    "referenced_prop_ids": [
                        "prop_ids",
                        "props",
                        "道具",
                    ],
                    "camera_shot_size": [
                        "shot_size",
                        "camera_size",
                        "镜别",
                    ],
                    "camera_movement": [
                        "movement",
                        "camera_motion",
                        "运镜",
                    ],
                    "screen_content": [
                        "content",
                        "screen_action",
                        "画面内容",
                    ],
                    "character_action": [
                        "action",
                        "character_movement",
                        "角色动作",
                    ],
                    "dialogue_or_subtitle": [
                        "dialogue",
                        "subtitle",
                        "对白字幕",
                    ],
                })
                shot["shot_type"] = normalize_shot_type(shot.get("shot_type"))
                shot["sound_effects"] = ensure_string_list(shot.get("sound_effects"))
                shot["referenced_character_ids"] = ensure_string_list(shot.get("referenced_character_ids"))
                shot["referenced_prop_ids"] = ensure_string_list(shot.get("referenced_prop_ids"))
                shot["referenced_scene_id"] = _first_string(shot.get("referenced_scene_id"))

                shot.setdefault("storyboard_image_description", "")
                shot.setdefault("camera_shot_size", "")
                shot.setdefault("camera_movement", "")
                shot.setdefault("screen_content", "")
                shot.setdefault("character_action", "")
                shot.setdefault("emotion", "")

                if not isinstance(shot.get("prompts"), dict):
                    shot["prompts"] = {}
                prompts = shot["prompts"]
                prompts["gpt_image_prompt"] = ""
                prompts["seedance_prompt"] = ""
                prompts["negative_prompt"] = ""

            beats = sequence.get("beats")
            if isinstance(beats, list):
                normalized_beats = []
                total = min(8, max(6, len(beats) or 6))
                for index, beat in enumerate(beats[:8], start=1):
                    if isinstance(beat, dict):
                        normalized_beats.append(_normalize_beat(beat, index, total, sequence))
                sequence["beats"] = normalized_beats
            else:
                sequence["beats"] = []
            sequence.setdefault("opening_frame_description", "")
            sequence.setdefault("ending_frame_description", "")
            sequence.setdefault("continuity_from_previous", "")
            sequence.setdefault("continuity_to_next", "")

    seedance_segments = normalized.get("seedance_segments")
    if isinstance(seedance_segments, list):
        for segment in seedance_segments:
            if not isinstance(segment, dict):
                continue
            apply_aliases(segment, {
                "included_shot_ids": [
                    "shot_ids",
                    "shots",
                    "包含Shot",
                ],
                "input_storyboard_image_urls": [
                    "image_urls",
                    "storyboard_images",
                    "输入分镜图",
                ],
                "generation_mode": [
                    "mode",
                    "生成模式",
                ],
                "transition_to_next": [
                    "transition",
                    "转场到下一段",
                ],
                "risk_notes": [
                    "risks",
                    "risk",
                    "风险提示",
                ],
            })
            segment["included_shot_ids"] = ensure_string_list(segment.get("included_shot_ids"))
            segment["input_storyboard_image_urls"] = ensure_string_list(segment.get("input_storyboard_image_urls"))
            segment["risk_notes"] = ensure_string_list(segment.get("risk_notes"))
            segment["generation_mode"] = normalize_generation_mode(segment.get("generation_mode"))
            if not segment.get("seedance_prompt"):
                segment["seedance_prompt"] = ""
            if _is_empty(segment.get("duration_sec")):
                start_sec = _safe_float(segment.get("start_sec"))
                end_sec = _safe_float(segment.get("end_sec"))
                if start_sec is not None and end_sec is not None and end_sec > start_sec:
                    segment["duration_sec"] = end_sec - start_sec
                else:
                    segment["duration_sec"] = 5
            if not segment.get("status"):
                segment["status"] = "pending"

    notes = normalized.get("notes")
    if isinstance(notes, dict):
        notes["continuity_rules"] = ensure_string_list(notes.get("continuity_rules"))

    normalized["dialogue_cues"] = _extract_dialogue_cues_payload(normalized)

    return normalized


def has_minimum_storyboard_content(board: StoryboardBoard) -> bool:
    return bool(board.characters and board.scenes and board.sequences)


def _is_nonempty_text(value: Optional[str]) -> bool:
    return bool(value and str(value).strip())


def validate_storyboard_quality(board: StoryboardBoard) -> List[str]:
    """Return a list of quality issues; empty list means pass."""
    errors: List[str] = []
    aspect_ratio = (board.project_info.aspect_ratio or "16:9").strip()

    # 0. drama core
    drama_core = board.drama_core
    if drama_core is None:
        errors.append("drama_core: missing")
    else:
        required_drama_fields = (
            "logline",
            "core_conflict",
            "character_relationship",
            "emotional_arc",
            "opening_hook",
            "ending_memory_point",
        )
        for field_name in required_drama_fields:
            if not _is_nonempty_text(getattr(drama_core, field_name, "")):
                errors.append(f"drama_core.{field_name}: empty")
        if len(drama_core.key_lines or []) < 3:
            errors.append(f"drama_core.key_lines: need at least 3, got {len(drama_core.key_lines or [])}")

    dialogue_cues = list(board.dialogue_cues or [])
    if not dialogue_cues:
        errors.append("dialogue_cues: recommended for 90s short drama; missing or empty")
    else:
        if len(dialogue_cues) < 4:
            errors.append(
                f"dialogue_cues: recommended at least 4 cues for opening/midpoint/climax/ending, got {len(dialogue_cues)}"
            )
        covered_intents = {
            group
            for group, markers in DIALOGUE_INTENT_GROUPS.items()
            if any(_dialogue_intent_matches(cue.intent, markers) for cue in dialogue_cues)
        }
        for group in DIALOGUE_INTENT_GROUPS:
            if group not in covered_intents:
                errors.append(f"dialogue_cues: missing intent coverage for {group}")
        for cue in dialogue_cues:
            label = cue.cue_id or "unknown"
            if cue.cue_type and cue.cue_type not in VALID_DIALOGUE_CUE_TYPES:
                errors.append(f"dialogue_cues[{label}].cue_type: invalid value '{cue.cue_type}'")
            if cue.cue_type and not _is_nonempty_text(cue.text):
                errors.append(f"dialogue_cues[{label}].text: empty")
            if _is_nonempty_text(cue.text) and len(cue.text.strip()) > 40 and cue.cue_type != "narration":
                errors.append(
                    f"dialogue_cues[{label}].text: too long for short-video subtitle ({len(cue.text.strip())} chars)"
                )
        key_lines = [
            line.strip()
            for line in (drama_core.key_lines or [] if drama_core else [])
            if line and str(line).strip()
        ]
        if key_lines:
            cue_texts = {cue.text.strip() for cue in dialogue_cues if _is_nonempty_text(cue.text)}
            matched = sum(1 for line in key_lines if line in cue_texts)
            if matched < min(2, len(key_lines)):
                errors.append(
                    "dialogue_cues: key_lines should appear in dialogue_cues text when cues are present"
                )
        ending_memory = (
            drama_core.ending_memory_point.strip()
            if drama_core and drama_core.ending_memory_point
            else ""
        )
        if ending_memory and dialogue_cues:
            has_ending_cue = any(
                _dialogue_intent_matches(cue.intent, DIALOGUE_INTENT_GROUPS["ending memory"])
                for cue in dialogue_cues
            )
            if not has_ending_cue:
                errors.append("dialogue_cues: missing ending memory cue aligned with drama_core.ending_memory_point")

    # 1. characters
    if len(board.characters) < 1:
        errors.append(f"characters: need at least 1, got {len(board.characters)}")
    for character in board.characters:
        label = character.character_id or "unknown"
        if character.name.strip() == "角色":
            errors.append(f"characters[{label}].name: placeholder value '角色'")
        if not _is_nonempty_text(character.appearance):
            errors.append(f"characters[{label}].appearance: empty")
        if "未指定" in character.appearance:
            errors.append(f"characters[{label}].appearance: contains placeholder '未指定'")
        if not _is_nonempty_text(character.costume):
            errors.append(f"characters[{label}].costume: empty")
        if "未指定" in character.costume:
            errors.append(f"characters[{label}].costume: contains placeholder '未指定'")
        if not _is_nonempty_text(character.hairstyle):
            combined_visual = f"{character.appearance} {character.costume} {character.costume_detail}"
            if not any(marker in combined_visual for marker in ("发", "hair", "hairstyle")):
                errors.append(f"characters[{label}].hairstyle: empty")
        if not _is_nonempty_text(character.weapon):
            errors.append(f"characters[{label}].weapon: empty or not explicitly marked as no-weapon")
        if len(character.signature_elements or []) < 2:
            errors.append(
                f"characters[{label}].signature_elements: need at least 2, got {len(character.signature_elements or [])}"
            )
        if not _is_nonempty_text(character.color_palette):
            errors.append(f"characters[{label}].color_palette: empty")
        if len(character.consistency_rules or []) < 2:
            errors.append(
                f"characters[{label}].consistency_rules: need at least 2, got {len(character.consistency_rules or [])}"
            )

    # 2. scenes
    if len(board.scenes) < 1:
        errors.append(f"scenes: need at least 1, got {len(board.scenes)}")
    for scene in board.scenes:
        label = scene.scene_id or "unknown"
        if scene.name.strip() == "场景":
            errors.append(f"scenes[{label}].name: placeholder value '场景'")
        if not _is_nonempty_text(scene.spatial_structure):
            errors.append(f"scenes[{label}].spatial_structure: empty")
        if len(scene.key_visual_elements or []) < 3:
            errors.append(
                f"scenes[{label}].key_visual_elements: need at least 3, got {len(scene.key_visual_elements or [])}"
            )
        if not _is_nonempty_text(scene.lighting):
            errors.append(f"scenes[{label}].lighting: empty")
        if not _is_nonempty_text(scene.color_palette):
            errors.append(f"scenes[{label}].color_palette: empty")
        if not _is_nonempty_text(scene.character_positioning):
            errors.append(f"scenes[{label}].character_positioning: empty")
        if not _is_nonempty_text(scene.camera_movement_space):
            errors.append(f"scenes[{label}].camera_movement_space: empty")
        if not _is_nonempty_text(scene.reusable_scene_prompt):
            errors.append(f"scenes[{label}].reusable_scene_prompt: empty")

    # 3. props
    for prop in board.props:
        label = prop.prop_id or "unknown"
        if prop.name.strip() == "道具":
            errors.append(f"props[{label}].name: placeholder value '道具'")
        if not _is_nonempty_text(prop.appearance):
            errors.append(f"props[{label}].appearance: empty")
        if not _is_nonempty_text(prop.material):
            errors.append(f"props[{label}].material: empty")
        if not _is_nonempty_text(prop.glow_or_effect_state):
            errors.append(f"props[{label}].glow_or_effect_state: empty")
        if not _is_nonempty_text(prop.story_function):
            errors.append(f"props[{label}].story_function: empty")
        if not _is_nonempty_text(prop.consistency_prompt):
            errors.append(f"props[{label}].consistency_prompt: empty")

    # 4. sequences
    if len(board.sequences) != 6:
        errors.append(f"sequences: expected 6, got {len(board.sequences)}")
    for sequence in board.sequences:
        label = sequence.sequence_id or "unknown"
        if not sequence.beats:
            errors.append(f"sequences[{label}].beats: need 6-8 beats")
        elif not 6 <= len(sequence.beats) <= 8:
            errors.append(f"sequences[{label}].beats: expected 6-8 beats, got {len(sequence.beats)}")
        for beat in sequence.beats:
            beat_label = beat.beat_id or f"{label}-beat"
            if not _is_nonempty_text(beat.time_range):
                errors.append(f"beats[{label}.{beat_label}].time_range: empty")
            if not _is_nonempty_text(beat.visual_action):
                errors.append(f"beats[{label}.{beat_label}].visual_action: empty")
            if not _is_nonempty_text(beat.character_action):
                errors.append(f"beats[{label}.{beat_label}].character_action: empty")
            if not _is_nonempty_text(beat.video_prompt):
                errors.append(f"beats[{label}.{beat_label}].video_prompt: empty")

        # 5. shots
        for shot in sequence.shots:
            shot_label = shot.shot_id or f"{label}-shot"
            if not _is_nonempty_text(shot.storyboard_image_description):
                errors.append(f"shots[{shot_label}].storyboard_image_description: empty")
            if not _is_nonempty_text(shot.camera_shot_size):
                errors.append(f"shots[{shot_label}].camera_shot_size: empty")
            if not _is_nonempty_text(shot.camera_movement):
                errors.append(f"shots[{shot_label}].camera_movement: empty")
            if not _is_nonempty_text(shot.screen_content):
                errors.append(f"shots[{shot_label}].screen_content: empty")
            if not _is_nonempty_text(shot.character_action):
                errors.append(f"shots[{shot_label}].character_action: empty")
            if not _is_nonempty_text(shot.emotion):
                errors.append(f"shots[{shot_label}].emotion: empty")

    # 6. legacy seedance_segments
    if board.seedance_segments:
        errors.append(
            "seedance_segments should not be generated during prepare; later sequence video generation should use sequences and beats"
        )

    return errors


def classify_quality_errors(errors: List[str]) -> dict:
    recoverable: List[str] = []
    fatal: List[str] = []
    for error in errors:
        lower = error.lower()
        is_recoverable = any(
            marker in lower
            for marker in (
                "spatial_structure",
                "reusable_scene_prompt",
                "appearance",
                "costume",
                "hairstyle",
                "weapon",
                "signature_elements",
                "color_palette",
                "consistency_rules",
                "key_visual_elements",
                "character_positioning",
                "camera_movement_space",
                "material",
                "glow_or_effect_state",
                "story_function",
                "consistency_prompt",
                "camera_movement",
                "lighting",
                "sound_effects",
                "dialogue",
                "subtitle",
                "seedance_segments",
                "must contain",
                "must not be identical",
                "drama_core",
                "dialogue_cues",
            )
        )
        is_fatal = any(
            marker in lower
            for marker in (
                "characters: need at least",
                "scenes: need at least",
                "sequences: expected 6",
                "storyboard_image_description: empty",
                "screen_content: empty",
                "character_action: empty",
                "emotion: empty",
            )
        )
        if is_fatal:
            fatal.append(error)
        elif is_recoverable:
            recoverable.append(error)
        else:
            # Unknown quality issues should not silently discard an otherwise usable board.
            recoverable.append(error)
    return {"recoverable_errors": recoverable, "fatal_errors": fatal}


def build_storyboard_asset_repair_prompt(board: StoryboardBoard, quality_errors: List[str]) -> str:
    board_json = board.model_dump_json(indent=2)
    issue_text = "\n".join(f"- {error}" for error in quality_errors)
    return f"""
You are repairing a long-video StoryboardBoard JSON.

Fill missing production asset details for characters, scenes, and props.
Do not change IDs.
Do not change story structure.
Do not add new characters unless necessary.
Do not add new sequences.
Only enrich empty or weak asset fields.
All new creative asset details must come from your reasoning over the existing user story and board context.

Focus only on these asset fields:
- characters: appearance, face_features, body_shape, costume, costume_detail, hairstyle, weapon, signature_elements, color_palette, action_style, expression_style, consistency_rules, multi_view_prompts
- scenes: scene_type, spatial_structure, time_of_day, weather_and_atmosphere, key_visual_elements, lighting, color_palette, character_positioning, camera_movement_space, reusable_scene_prompt
- props: owner_character_id, appearance, material, glow_or_effect_state, story_function, scale, silhouette, consistency_prompt

Known recoverable issues:
{issue_text}

Return only the repaired StoryboardBoard JSON.

Current StoryboardBoard JSON:
{board_json}
""".strip()


def repair_storyboard_board(board: StoryboardBoard) -> StoryboardBoard:
    repaired = board.model_copy(deep=True)

    for sequence in repaired.sequences:
        if not _is_nonempty_text(sequence.summary):
            sequence.summary = sequence.story_purpose or sequence.title
        for shot in sequence.shots:
            shot.prompts.gpt_image_prompt = ""
            shot.prompts.seedance_prompt = ""
            shot.prompts.negative_prompt = ""
        if len(sequence.beats) > 8:
            sequence.beats = sequence.beats[:8]

    for segment in repaired.seedance_segments:
        segment.seedance_prompt = ""

    return repaired


def build_storyboard_prompt(
    user_prompt: str,
    total_duration: int = 90,
    aspect_ratio: str = "16:9",
    user_requirements: Optional[str] = None,
) -> str:
    requirements_text = user_requirements or "无额外要求"
    return f"""
你是专业 AI 短剧导演分镜设计师。
请根据用户主题生成 {total_duration}s AI 短剧导演分镜总板。

只输出合法 JSON，不要 Markdown，不要代码块，不要解释，不要前后缀说明。
JSON 必须能直接被 Python json.loads 解析。

用户主题：
{user_prompt}

用户额外要求：
{requirements_text}

{build_storyboard_visual_style_rules()}

硬性参数：
- total_duration: {total_duration}
- aspect_ratio: {aspect_ratio}
- 90s 默认固定 6 个 Sequence
- 每个 Sequence 仍是 15s，但必须包含 6-8 个 beats 子分镜，覆盖完整 15s
- prepare 阶段只输出紧凑故事板规划 JSON。
- 不要输出完整图片提示词。
- 不要输出完整视频提示词。
- 不要输出 negative prompt。
- 不要输出 prompts.gpt_image_prompt。
- 不要输出 prompts.seedance_prompt。
- 不要输出 prompts.negative_prompt。
- 不要输出 seedance_segments。
- Image prompts, sequence board prompts, and video prompts will be generated by later dedicated nodes.
- Seedance video segments will be generated later from sequences and beats.
- 每个 Sequence 可不输出 shots；如果保留 shots，只允许轻量 story planning 字段，不要输出 prompts 子字段。
- characters 至少 2 个
- scenes 至少 1 个
- props 至少 2 个

顶层结构硬性规则：
- 顶层 JSON 必须是 StoryboardBoard 对象。
- 顶层必须包含且只能包含这些主要字段：project_info, drama_core, dialogue_cues, characters, scenes, props, sequences, notes。
- 严禁只输出 project_info。
- 严禁把 project_info 的字段直接放在根对象。
- 根对象第一层必须有 "project_info" 字段。
- 根对象第一层必须有 "drama_core" 字段。

正确顶层示例：
{{
  "project_info": {{
    "project_title": "...",
    "total_duration": 90,
    "aspect_ratio": "16:9",
    "genre": "...",
    "visual_style": "...",
    "color_tone": "...",
    "rhythm_design": "...",
    "target_feeling": "...",
    "sequence_count": 6,
    "shot_count": 6,
    "character_count": 2,
    "scene_count": 1,
    "constraints": ["无文字", "无水印", "角色一致", "风格统一"]
  }},
  "drama_core": {{
    "logline": "...",
    "genre": "...",
    "core_conflict": "...",
    "character_relationship": "...",
    "protagonist_goal": "...",
    "antagonist_goal": "...",
    "hidden_truth": "...",
    "emotional_arc": "...",
    "opening_hook": "...",
    "midpoint_turn": "...",
    "climax_choice": "...",
    "ending_memory_point": "...",
    "key_lines": ["...", "...", "..."]
  }},
  "dialogue_cues": [
    {{
      "cue_id": "C1",
      "sequence_id": "S01",
      "beat_id": "B1",
      "time_range": "0s-3s",
      "cue_type": "dialogue",
      "speaker": "角色名",
      "text": "短台词",
      "intent": "opening hook",
      "emotion": "挑衅",
      "delivery_hint": "低声冷笑，字幕短促出现"
    }}
  ],
  "characters": [],
  "scenes": [],
  "props": [],
  "sequences": [],
  "notes": {{
    "lighting_design": "",
    "emotion_curve": "",
    "art_style": "",
    "audio_design": "",
    "cinematography_design": "",
    "continuity_rules": []
  }}
}}

错误示例：
{{
  "project_title": "...",
  "total_duration": 90,
  "aspect_ratio": "16:9"
}}
原因：这是 project_info 本体，不是 StoryboardBoard 顶层对象。

JSON 结构必须匹配 StoryboardBoard：
{{
  "project_info": {{
    "project_title": "string",
    "total_duration": {total_duration},
    "aspect_ratio": "{aspect_ratio}",
    "genre": "string",
    "visual_style": "string",
    "color_tone": "string",
    "rhythm_design": "string",
    "target_feeling": "string",
    "sequence_count": 6,
    "shot_count": 6,
    "character_count": 2,
    "scene_count": 1,
    "constraints": ["无文字", "无水印", "角色一致", "风格统一"]
  }},
  "drama_core": {{
    "logline": "string",
    "genre": "string",
    "core_conflict": "string",
    "character_relationship": "string",
    "protagonist_goal": "string",
    "antagonist_goal": "string",
    "hidden_truth": "string",
    "emotional_arc": "string",
    "opening_hook": "string",
    "midpoint_turn": "string",
    "climax_choice": "string",
    "ending_memory_point": "string",
    "key_lines": ["string", "string", "string"]
  }},
  "dialogue_cues": [
    {{
      "cue_id": "string",
      "sequence_id": "string",
      "beat_id": "string",
      "time_range": "string",
      "cue_type": "dialogue | narration | subtitle | inner_voice",
      "speaker": "string",
      "text": "string",
      "intent": "string",
      "emotion": "string",
      "delivery_hint": "string"
    }}
  ],
  "characters": [],
  "scenes": [],
  "props": [],
  "sequences": [],
  "notes": {{
    "lighting_design": "string",
    "emotion_curve": "string",
    "art_style": "string",
    "audio_design": "string",
    "cinematography_design": "string",
    "continuity_rules": []
  }}
}}

字段要求按 backend/app/schemas/long_video.py 中的 StoryboardBoard 及子模型执行。

Production Asset 设定要求（非常重要）：
- characters / scenes / props 必须是 production-ready assets，可直接用于后续角色参考图、场景参考图、道具参考图、90s 视觉总图、Sequence Board 和视频一致性控制。
- 不要只写抽象形容词；必须输出可视化、可复用、可锁定的细节。
- 资产字段内容必须由你根据用户主题和 drama_core 生成，不要留大量空字段；不要使用模板占位内容。

角色 assets 要求：
- 每个角色必须尽量具体填写：appearance, face_features, body_shape, costume, costume_detail, hairstyle, weapon, signature_elements, color_palette, action_style, expression_style, consistency_rules, multi_view_prompts。
- 不要只写“英气逼人”“清丽脱俗”“身形巨大”等抽象词；必须写清楚脸型/五官、发型、服饰层次、材质/颜色、武器形状、标志物。
- costume 不能简单重复 appearance；costume_detail 用于写服装层次、护具、腰封、纹样、配饰、磨损或材质。
- weapon 如果角色主要持有道具，应填对应道具名称或具体描述；如果角色确实无武器，请明确写“无武器/不持武器”并在 consistency_rules 中说明。
- signature_elements 建议 2-5 个；color_palette 写 2-5 个主要颜色或材质色。
- consistency_rules 至少 2 条，明确哪些不能变：脸型、发型、服装轮廓、武器形状、标志纹样、主要配色。
- multi_view_prompts 必须包含 front / side / back / close_up / natural_pose / action_pose，尽量具体但不要过长。
- 示例方向仅供理解，不要机械照抄：face_features 可写“少年感脸型、眉眼锐利、眼神坚毅”；hairstyle 可写“黑色半束高马尾，额前碎发”；costume_detail 可写“青白短袍、深色护腕、腰封、旧剑鞘”；weapon 可写“修长银蓝长剑”；signature_elements 可写“破损衣摆、银蓝剑光、旧剑鞘”；color_palette 可写“青白、深蓝、银灰、冷蓝剑光”。

场景 assets 要求：
- 每个场景必须尽量具体填写：scene_type, spatial_structure, time_of_day, weather_and_atmosphere, key_visual_elements, lighting, color_palette, character_positioning, camera_movement_space, reusable_scene_prompt。
- 不要只写“废墟”“祭坛”“仙山”这类泛词；必须写清楚空间结构，例如入口、中心区域、台阶、石柱、断桥、远景背景。
- key_visual_elements 至少 3-6 个。
- character_positioning 应说明角色通常站在哪里、从哪里进入、敌我空间关系。
- camera_movement_space 应说明适合推近、横移、环绕、俯拍、仰拍的空间。
- reusable_scene_prompt 应是可以直接喂给图像模型的紧凑场景描述。

道具 assets 要求：
- 每个道具必须尽量具体填写：owner_character_id, appearance, material, glow_or_effect_state, story_function, scale, silhouette, consistency_prompt。
- 不要只写“佩剑”“法杖”“圣物”这类泛词。
- appearance 要写清楚外形、轮廓、长度比例、装饰、核心视觉点。
- material 要写材质，例如银色金属、青铜、玉石、木质、灵石等。
- glow_or_effect_state 要写普通状态和激活状态。
- story_function 要说明它在剧情中的作用。
- owner_character_id 应尽量绑定角色。
- consistency_prompt 必须包含外形、材质、光效、比例、不可改变点。

Drama Core 剧本核心层要求：
- 必须先生成 drama_core，再生成 S01-S06。
- drama_core 必须让故事具有短剧感，而不是单纯动作展示。
- 必须明确人物关系、核心冲突、隐藏真相、情绪曲线和结尾记忆点。
- opening_hook 必须适合 90s 短剧前 3 秒抓人。
- midpoint_turn 必须在 S03 或 S04 左右发生。
- climax_choice 必须服务 S05-S06。
- ending_memory_point 必须能转化为最后一句台词或最后一个画面。
- key_lines 至少 3 条，且能分配到不同 Sequence。
- key_lines 中的重要台词必须进入 dialogue_cues，不能只停留在 drama_core。
- S01-S06 的 summary、opening_frame_description、ending_frame_description、continuity、beats、dialogue_or_subtitle 必须服从 drama_core。
- 不要生成空泛剧情，例如“主角成长”“大战开始”“情绪升华”，必须具体到人物、关系和事件。

台词 / 旁白 / 字幕（dialogue_cues）要求：
- 必须根据 drama_core 设计台词、旁白和字幕，服务人物关系、冲突、反转和情绪，不要随机喊口号。
- dialogue_cues 挂在 StoryboardBoard 根级；用 sequence_id / beat_id 关联 Sequence 与 Beat。
- dialogue_cues 至少包含以下意图（intent 字段可用英文短语）：
  - opening hook：建议 S01、0s-3s
  - midpoint reveal：建议 S03 或 S04
  - climax choice：建议 S05 或 S06
  - ending memory：必须服务 drama_core.ending_memory_point
- 整部 90s 建议 4-8 条 cue；每个 15s Sequence 建议 0-2 条；动作段可以无台词，不要每个 beat 都说话。
- 每条 cue 的 text 最好不超过 20 个中文字（旁白 narration 可略长）；不要空泛口号，不要模板台词。
- cue_type 只能使用 dialogue、narration、subtitle、inner_voice 之一。
- speaker 必须来自角色名；旁白可用 narrator 或留空。
- Sequence.beats[].dialogue_or_subtitle 与相关 Beat 应优先引用或承接 dialogue_cues 中对应 cue 的 text；无台词则留空字符串。
- 台词要服务情绪曲线，不要解释画面。
- 每个 Sequence 的 beats 不只是动作拆分，还要体现当前段落的情绪推进和剧情信息。
- 不允许输出模板化占位内容。

特别规则：
- 顶部角色/场景/道具完整定义一次。
- Shot 中只引用 referenced_character_ids / referenced_scene_id / referenced_prop_ids。
- 不要在每个 Shot 重复完整角色设定。
- 角色 ID 使用 C01、C02。
- 场景 ID 使用 SCE01、SCE02。
- 道具 ID 使用 P01、P02。
- Sequence ID 使用 S01、S02...
- Shot ID 使用 S01-01、S01-02...
- 不要生成 Segment ID / V01 / V02 / V03。
- 如果输出轻量 Shot，写清楚镜别、运镜、动作、音效、灯光、转场，但不要输出 prompts。
- 对于打斗短剧，必须有明确动作，不要只写站位。
- 每个 Sequence 的 beats 必须是连续动作链，不允许只写“继续战斗”“镜头推进”这类空泛内容。
- S02.opening_frame_description 必须承接 S01.ending_frame_description，S03 承接 S02，依此类推。
- S06.ending_frame_description 必须是整部 90s 短剧的结尾画面。

必须包含：
- project_info
- drama_core
- dialogue_cues
- characters
- scenes
- props
- sequences
- notes

shots 是兼容字段，不强制输出。若输出轻量 shots，只包含 story planning 字段：
shot_id, sequence_id, time_range, start_sec, end_sec, duration_sec, shot_type,
storyboard_image_description, referenced_character_ids, referenced_scene_id,
referenced_prop_ids, camera_shot_size, camera_movement, screen_content,
character_action, emotion, dialogue_or_subtitle, sound_effects, lighting, transition。
不要输出 prompts 子字段。

请确保每个 Sequence 包含：
sequence_id, title, time_range, start_sec, end_sec, duration_sec, story_purpose,
summary, opening_frame_description, ending_frame_description,
continuity_from_previous, continuity_to_next, beats, shots。

请确保每个 Sequence.beats 包含 6-8 个 beat，每个 beat 包含：
beat_id, time_range, shot_size, camera_movement, visual_action,
character_action, emotion, dialogue_or_subtitle, sfx, transition, video_prompt。

beats 时间要求：
- 每个 15s Sequence 的 beats 必须从 0s 开始，到 15s 结束。
- time_range 必须连续、无空洞、无重叠，例如 0-2s、2-4.5s、4.5-7s。
- beat 数量按剧情节奏决定，默认 6-8 个，不要所有 Sequence 机械相同。
- beat.video_prompt 只允许短句概括动作语义，不要输出完整视频提示词。

请生成 6 个 Sequence，每个 Sequence 包含 6-8 个 beats；shots 可省略或每个 Sequence 保留 1 个轻量段落级 Shot 用于兼容。
不要生成 seedance_segments；后续会基于 board.sequences 生成 6 个 15s video_segment。
""".strip()


class LongVideoStoryboardGenerator:
    def __init__(self) -> None:
        self.last_generation_metadata: dict = {}

    def generate_board(
        self,
        user_prompt: str,
        total_duration: int = 90,
        aspect_ratio: str = "16:9",
        user_requirements: Optional[str] = None,
    ) -> Optional[StoryboardBoard]:
        debug_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.last_generation_metadata = {
            "debug_id": debug_id,
            "prepare_output_mode": "compact_storyboard_planning_v1",
            "prepare_excludes": ["shot_prompts", "seedance_segments"],
            "sequence_video_source": "board.sequences",
            "used_mock_fallback": False,
            "quality_repaired": False,
            "quality_errors_before_repair": [],
            "quality_errors_after_repair": [],
            "recoverable_errors": [],
            "fatal_errors": [],
            "sequence_count_before_repair": 0,
            "sequence_count_after_repair": 0,
        }
        prompt = build_storyboard_prompt(
            user_prompt=user_prompt,
            total_duration=total_duration,
            aspect_ratio=aspect_ratio,
            user_requirements=user_requirements,
        )
        from app.llm.factory import create_llm

        configured_max_tokens = resolve_storyboard_max_tokens()
        logger.info("Long video storyboard max tokens: %s", configured_max_tokens)
        self.last_generation_metadata["storyboard_max_tokens_configured"] = configured_max_tokens

        text = ""
        response = None
        used_max_tokens = configured_max_tokens
        llm_errors: List[str] = []

        try:
            logger.info("Starting LLM call for long video storyboard: debug_id=%s", debug_id)
            for attempt_tokens in _storyboard_max_tokens_retry_candidates(configured_max_tokens):
                try:
                    llm = create_llm(max_tokens=attempt_tokens, thinking_enabled=False)
                    response = llm.invoke(prompt)
                    used_max_tokens = attempt_tokens
                    if attempt_tokens != configured_max_tokens:
                        logger.warning(
                            "Long video storyboard downgraded max_tokens to %s (configured=%s)",
                            attempt_tokens,
                            configured_max_tokens,
                        )
                    break
                except Exception as exc:
                    llm_errors.append(f"max_tokens={attempt_tokens}: {exc}")
                    if _is_max_tokens_limit_error(exc):
                        logger.warning(
                            "Long video storyboard LLM rejected max_tokens=%s: %s",
                            attempt_tokens,
                            exc,
                        )
                        continue
                    raise
            else:
                raise RuntimeError(
                    "Long video storyboard LLM failed for all max_tokens attempts: "
                    + " | ".join(llm_errors[-3:])
                )

            self.last_generation_metadata["storyboard_max_tokens_used"] = used_max_tokens
            logger.info(
                "Long video storyboard max tokens used: %s",
                used_max_tokens,
            )
            logger.info("LLM storyboard raw response type: %s", type(response))
            response_debug_path = _write_response_debug(debug_id, response)
            if response_debug_path:
                logger.info("LLM storyboard response debug file: %s", response_debug_path)
            text = self._extract_response_text(response)
            logger.info("LLM storyboard extracted text length: %s", len(text or ""))
        except Exception:
            error_path = _write_debug_text(
                f"storyboard_llm_error_{debug_id}.txt",
                "\n\n".join(llm_errors) or traceback.format_exc(),
            )
            logger.exception("Failed to call LLM for long video storyboard")
            logger.error("LLM error debug file: %s", error_path)
            return None

        if not text or not text.strip():
            empty_path = _write_debug_text(
                f"storyboard_empty_response_{debug_id}.txt",
                "LLM response text is empty. See response_repr debug file.",
            )
            logger.error("LLM storyboard response text is empty")
            logger.error("Empty response debug file: %s", empty_path)
            return None

        logger.info("LLM storyboard text length: %s", len(text))
        raw_path = _write_debug_text(f"storyboard_raw_{debug_id}.txt", text)
        logger.info("LLM storyboard raw file: %s", raw_path)

        try:
            data = extract_json_from_text(text)
            if data is None:
                error_path = _write_debug_text(
                    f"storyboard_validation_error_{debug_id}.txt",
                    "Failed to extract JSON object from LLM storyboard response",
                )
                logger.error("Failed to extract JSON object from LLM storyboard response")
                logger.error("Validation error debug file: %s", error_path)
                return None
            extracted_path = _write_debug_json(f"storyboard_extracted_{debug_id}.json", data)
            logger.info("LLM storyboard extracted JSON file: %s", extracted_path)
        except Exception:
            error_path = _write_debug_text(
                f"storyboard_validation_error_{debug_id}.txt",
                traceback.format_exc(),
            )
            logger.exception("Failed to parse LLM storyboard JSON")
            logger.error("Validation error debug file: %s", error_path)
            return None

        try:
            normalized_data = normalize_storyboard_data(data)
            normalized_path = _write_debug_json(
                f"storyboard_normalized_{debug_id}.json",
                normalized_data,
            )
            logger.info("LLM storyboard normalized JSON file: %s", normalized_path)
        except Exception:
            error_path = _write_debug_text(
                f"storyboard_validation_error_{debug_id}.txt",
                traceback.format_exc(),
            )
            logger.exception("Failed to normalize LLM storyboard data")
            logger.error("Validation error debug file: %s", error_path)
            return None

        try:
            board = StoryboardBoard.model_validate(normalized_data)
            logger.info("LLM storyboard board validated successfully")
            self.last_generation_metadata["sequence_count_before_repair"] = len(board.sequences)
            if not has_minimum_storyboard_content(board):
                content_error_path = _write_debug_text(
                    f"storyboard_content_error_{debug_id}.txt",
                    (
                        "StoryboardBoard passed schema validation but lacks minimum content: "
                        "characters/scenes/sequences"
                    ),
                )
                logger.warning("LLM storyboard JSON passed schema but lacks minimum content")
                logger.error("Content error debug file: %s", content_error_path)
                self.last_generation_metadata.update({
                    "fatal_errors": ["StoryboardBoard lacks minimum content: characters/scenes/sequences"],
                    "fallback_reason": "minimum_content_missing",
                })
                _write_debug_json(
                    f"storyboard_quality_report_{debug_id}.json",
                    self.last_generation_metadata,
                )
                return None

            quality_errors = validate_storyboard_quality(board)
            classified_before = classify_quality_errors(quality_errors)
            repaired_board = repair_storyboard_board(board)
            repaired_errors = validate_storyboard_quality(repaired_board)
            classified_after = classify_quality_errors(repaired_errors)
            self.last_generation_metadata.update({
                "quality_errors_before_repair": quality_errors,
                "quality_errors_after_repair": repaired_errors,
                "recoverable_errors": classified_before["recoverable_errors"],
                "fatal_errors": classified_after["fatal_errors"],
                "quality_repaired": False,
                "asset_repair_requires_llm": bool(classified_before["recoverable_errors"]),
                "sequence_count_after_repair": len(repaired_board.sequences),
            })
            report_path = _write_debug_json(
                f"storyboard_quality_report_{debug_id}.json",
                self.last_generation_metadata,
            )
            logger.info("LLM storyboard quality report file: %s", report_path)
            if classified_after["fatal_errors"]:
                quality_error_path = _write_debug_text(
                    f"storyboard_quality_error_{debug_id}.txt",
                    "\n".join(repaired_errors),
                )
                logger.warning("LLM storyboard board failed fatal quality check")
                logger.warning("Quality error debug file: %s", quality_error_path)
                for quality_error in classified_after["fatal_errors"][:10]:
                    logger.warning("Fatal quality error: %s", quality_error)
                self.last_generation_metadata["fallback_reason"] = "fatal_quality_errors"
                _write_debug_json(
                    f"storyboard_quality_report_{debug_id}.json",
                    self.last_generation_metadata,
                )
                return None
            if classified_before["recoverable_errors"]:
                logger.info(
                    "LLM storyboard board has recoverable quality issues that require LLM asset repair: %s",
                    len(classified_before["recoverable_errors"]),
                )
            return repaired_board
        except Exception:
            error_path = _write_debug_text(
                f"storyboard_validation_error_{debug_id}.txt",
                traceback.format_exc(),
            )
            logger.exception("Failed to validate LLM storyboard board")
            logger.error("Validation error debug file: %s", error_path)
            return None

    def _extract_response_text(self, response: Any) -> str:
        if isinstance(response, str):
            return response

        if isinstance(response, dict):
            return self._extract_text_from_dict(response)

        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return self._extract_text_from_list(content)

        text = getattr(response, "text", None)
        if isinstance(text, str):
            return text

        message = getattr(response, "message", None)
        message_content = getattr(message, "content", None)
        if isinstance(message_content, str):
            return message_content

        generations = getattr(response, "generations", None)
        generations_text = self._extract_text_from_generations(generations)
        if generations_text:
            return generations_text

        output = getattr(response, "output", None)
        if isinstance(output, str):
            return output
        if isinstance(output, dict):
            output_text = self._extract_text_from_dict(output)
            if output_text:
                return output_text

        fallback = str(response)
        return fallback if fallback else ""

    def _extract_text_from_dict(self, data: dict) -> str:
        for key in ("content", "text", "output", "result"):
            value = data.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, list):
                text = self._extract_text_from_list(value)
                if text:
                    return text
            if isinstance(value, dict):
                text = self._extract_text_from_dict(value)
                if text:
                    return text

        message = data.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content
                text = first_choice.get("text")
                if isinstance(text, str):
                    return text

        return ""

    def _extract_text_from_list(self, items: list) -> str:
        parts = []
        for item in items:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = self._extract_text_from_dict(item)
                if text:
                    parts.append(text)
            else:
                content = getattr(item, "content", None)
                if isinstance(content, str):
                    parts.append(content)
                else:
                    text = getattr(item, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
                    else:
                        parts.append(str(item))
        return "\n".join(part for part in parts if part)

    def _extract_text_from_generations(self, generations: Any) -> str:
        if not generations:
            return ""
        try:
            first = generations[0]
            if isinstance(first, list):
                first = first[0] if first else None
            if first is None:
                return ""

            text = getattr(first, "text", None)
            if isinstance(text, str):
                return text

            message = getattr(first, "message", None)
            content = getattr(message, "content", None)
            if isinstance(content, str):
                return content

            if isinstance(first, dict):
                return self._extract_text_from_dict(first)
        except Exception:
            logger.warning("Failed to extract text from LLM generations", exc_info=True)
        return ""


long_video_storyboard_generator = LongVideoStoryboardGenerator()
