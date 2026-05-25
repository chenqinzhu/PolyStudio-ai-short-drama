"""
Render LongVideoProject StoryboardBoard as a readable director storyboard Markdown document.
"""
from typing import Any, List, Optional, Union

from app.schemas.long_video import (
    BoardNotes,
    CharacterBible,
    CharacterViewPrompt,
    LongVideoProject,
    PropBible,
    SceneBible,
    Shot,
    StoryboardBoard,
)

_GENERATION_MODE_LABELS = {
    "text_to_image": "文生图",
    "image_to_image": "图生图",
    "text_to_video": "文生视频",
    "image_to_video": "图生视频",
    "start_end_frame_video": "首尾帧视频",
}


def render_storyboard_markdown(project: LongVideoProject, mode: str = "full") -> str:
    if project.board is None:
        raise ValueError("Storyboard board is empty")

    normalized_mode = _normalize_mode(mode)
    if normalized_mode == "summary":
        return _render_summary_board(project.board)
    return _render_full_board(project.board)


def _normalize_mode(mode: str) -> str:
    if (mode or "").strip().lower() == "summary":
        return "summary"
    return "full"


def _render_full_board(board: StoryboardBoard) -> str:
    lines: List[str] = []
    lines.append("# 90s AI 短剧导演分镜总板")
    lines.append("")
    _render_project_section_full(lines, board)
    lines.append("")
    _render_characters_section_full(lines, board)
    lines.append("")
    _render_scenes_section_full(lines, board)
    lines.append("")
    _render_props_section_full(lines, board)
    lines.append("")
    _render_sequences_section_full(lines, board)
    lines.append("")
    _render_seedance_segments_section_full(lines, board)
    lines.append("")
    _render_notes_section_full(lines, board.notes)
    return "\n".join(lines).rstrip() + "\n"


def _render_summary_board(board: StoryboardBoard) -> str:
    info = board.project_info
    lines: List[str] = []
    title = info.project_title.strip() or "未命名项目"
    lines.append(f"**🎬 90s AI 短剧《{title}》导演分镜总板**")
    lines.append("")
    _render_project_section_summary(lines, board)
    _render_characters_section_summary(lines, board)
    _render_scenes_section_summary(lines, board)
    _render_sequences_section_summary(lines, board)
    _render_next_steps_section(lines)
    return "\n".join(lines).rstrip() + "\n"


def _render_project_section_full(lines: List[str], board: StoryboardBoard) -> None:
    info = board.project_info
    lines.append("## 1. 项目栏")
    lines.append("")
    _append_kv_line(lines, "项目名称", info.project_title)
    _append_kv_line(lines, "类型", info.genre)
    _append_kv_line(lines, "总时长", f"{info.total_duration}秒")
    _append_kv_line(lines, "画幅", info.aspect_ratio)
    _append_kv_line(lines, "Sequence 数", str(info.sequence_count))
    _append_kv_line(lines, "Shot 数", str(info.shot_count))
    _append_kv_line(lines, "角色数", str(info.character_count))
    _append_kv_line(lines, "场景数", str(info.scene_count))
    _append_kv_line(lines, "整体基调", info.target_feeling)
    constraints = _join_items(info.constraints)
    _append_kv_line(lines, "限制条件", constraints)


def _append_summary_heading(lines: List[str], title: str) -> None:
    lines.append("")
    lines.append(f"**{title}**")


def _render_project_section_summary(lines: List[str], board: StoryboardBoard) -> None:
    info = board.project_info
    _append_summary_heading(lines, "项目信息")
    _append_kv_line(lines, "项目名称", info.project_title)
    _append_kv_line(lines, "类型", info.genre)
    _append_kv_line(lines, "时长 / 画幅", f"{info.total_duration}秒 · {info.aspect_ratio}")
    _append_kv_line(lines, "整体基调", _truncate(info.target_feeling, 60))


def _render_characters_section_full(lines: List[str], board: StoryboardBoard) -> None:
    lines.append("## 2. 角色参考区")
    lines.append("")
    if not board.characters:
        lines.append("_（无角色定义）_")
        return

    for character in board.characters:
        lines.append(f"### Character {character.character_id}：{character.name}")
        lines.append("")
        _append_bullet(lines, "身份", character.identity)
        _append_bullet(lines, "外观", character.appearance)
        _append_bullet(lines, "服装", character.costume)
        _append_bullet(lines, "发型", character.hairstyle)
        _append_bullet(lines, "武器", character.weapon)
        _append_bullet(lines, "标志物", _join_items(character.signature_elements))
        _append_bullet(lines, "色彩", character.color_palette)
        _append_bullet(lines, "性格", character.personality)
        _append_bullet(lines, "动作风格", character.action_style)
        _append_bullet(lines, "表情基调", character.expression_style)
        _append_bullet(lines, "一致性规则", _join_items(character.consistency_rules))
        _render_multi_view_prompts(lines, character.multi_view_prompts)
        lines.append("")


def _render_characters_section_summary(lines: List[str], board: StoryboardBoard) -> None:
    _append_summary_heading(lines, "角色设定")
    if not board.characters:
        lines.append("_（无角色定义）_")
        return

    display_characters = board.characters[:3]
    for character in display_characters:
        lines.append(_format_character_summary_heading(character))
        description = _build_character_summary_description(character)
        if description:
            lines.append(description)
        if _is_nonempty(character.action_style):
            lines.append(f"动作风格：{_truncate(character.action_style, 40)}")

    remaining = len(board.characters) - len(display_characters)
    if remaining > 0:
        lines.append(f"另有 {remaining} 个角色，完整分镜中可查看。")


def _format_character_summary_heading(character: CharacterBible) -> str:
    identity = character.identity.strip() if _is_nonempty(character.identity) else ""
    name = character.name.strip()
    if identity and identity != name:
        return f"**{character.character_id} {name}｜{identity}**"
    return f"**{character.character_id} {name}**"


def _build_character_summary_description(character: CharacterBible) -> str:
    visual_parts = [character.appearance]
    if _is_nonempty(character.costume) and character.costume.strip() != character.appearance.strip():
        visual_parts.append(character.costume)
    if _is_nonempty(character.hairstyle):
        visual_parts.append(character.hairstyle)
    if _is_nonempty(character.weapon):
        visual_parts.append(character.weapon)
    return _truncate(_join_nonempty_parts(visual_parts, "，"), 100)


def _render_scenes_section_full(lines: List[str], board: StoryboardBoard) -> None:
    lines.append("## 3. 场景设计区")
    lines.append("")
    if not board.scenes:
        lines.append("_（无场景定义）_")
        return

    for scene in board.scenes:
        lines.append(f"### Scene {scene.scene_id}：{scene.name}")
        lines.append("")
        _append_bullet(lines, "场景类型", scene.scene_type)
        _append_bullet(lines, "空间结构", scene.spatial_structure)
        _append_bullet(lines, "时间", scene.time_of_day)
        _append_bullet(lines, "天气 / 氛围", scene.weather_and_atmosphere)
        _append_bullet(lines, "关键视觉元素", _join_items(scene.key_visual_elements))
        _append_bullet(lines, "光线", scene.lighting)
        _append_bullet(lines, "色彩", scene.color_palette)
        _append_bullet(lines, "角色位置关系", scene.character_positioning)
        _append_bullet(lines, "镜头运动空间", scene.camera_movement_space)
        _append_bullet(lines, "可复用场景提示词", scene.reusable_scene_prompt)
        lines.append("")


def _render_scenes_section_summary(lines: List[str], board: StoryboardBoard) -> None:
    _append_summary_heading(lines, "场景设计")
    if not board.scenes:
        lines.append("_（无场景定义）_")
        return

    display_scenes = board.scenes[:2]
    for scene in display_scenes:
        lines.append(f"**{scene.scene_id} {scene.name}**")
        structure = scene.spatial_structure or scene.reusable_scene_prompt
        if _is_nonempty(structure):
            lines.append(f"{_truncate(structure, 90)}。")
        atmosphere_parts = [
            scene.time_of_day,
            scene.weather_and_atmosphere,
            scene.lighting,
        ]
        atmosphere_text = _join_nonempty_parts(atmosphere_parts, "，")
        if atmosphere_text:
            lines.append(f"氛围：{_truncate(atmosphere_text, 50)}")

    remaining = len(board.scenes) - len(display_scenes)
    if remaining > 0:
        lines.append(f"另有 {remaining} 个场景，完整分镜中可查看。")


def _render_props_section_full(lines: List[str], board: StoryboardBoard) -> None:
    lines.append("## 4. 道具设计区")
    lines.append("")
    if not board.props:
        lines.append("_（无道具定义）_")
        return

    for prop in board.props:
        lines.append(f"### Prop {prop.prop_id}：{prop.name}")
        lines.append("")
        _append_bullet(lines, "使用者", prop.owner_character_id)
        _append_bullet(lines, "外观", prop.appearance)
        _append_bullet(lines, "材质", prop.material)
        _append_bullet(lines, "发光 / 特效", prop.glow_or_effect_state)
        _append_bullet(lines, "剧情作用", prop.story_function)
        _append_bullet(lines, "一致性提示词", prop.consistency_prompt)
        lines.append("")


def _render_sequences_section_full(lines: List[str], board: StoryboardBoard) -> None:
    lines.append("## 5. 分镜区")
    lines.append("")
    if not board.sequences:
        lines.append("_（无 Sequence）_")
        return

    for sequence in board.sequences:
        time_label = _format_time_label(sequence.time_range, sequence.start_sec, sequence.end_sec)
        lines.append(f"## Sequence {sequence.sequence_id}｜{time_label}｜{sequence.title}")
        lines.append("")
        _append_bullet(lines, "剧情目的", sequence.story_purpose)
        lines.append("")

        if not sequence.shots:
            lines.append("_（本 Sequence 无 Shot）_")
            lines.append("")
            continue

        for shot in sequence.shots:
            _render_shot_full(lines, shot)
            lines.append("")


def _render_sequences_section_summary(lines: List[str], board: StoryboardBoard) -> None:
    _append_summary_heading(lines, "分镜概要")
    sequence_count = len(board.sequences)
    shot_count = _count_total_shots(board)
    lines.append(f"共 {sequence_count} 段 · {shot_count} 镜")

    if not board.sequences:
        lines.append("_（无 Sequence）_")
        return

    display_sequences = board.sequences[:6]
    for sequence in display_sequences:
        time_label = _format_time_label(sequence.time_range, sequence.start_sec, sequence.end_sec)
        shot_num = len(sequence.shots)
        purpose = _truncate(sequence.story_purpose, 50) if _is_nonempty(sequence.story_purpose) else "—"
        lines.append(
            f"- **{sequence.sequence_id}｜{time_label}｜{sequence.title}**  "
            f"{purpose}。Shot：{shot_num}"
        )


def _render_next_steps_section(lines: List[str]) -> None:
    _append_summary_heading(lines, "下一步")
    lines.append("完整分镜已生成（含镜头描述、运镜与生成提示词）。")
    lines.append("你可以回复：")
    lines.append("- **确认**：进入分镜图生成阶段")
    lines.append("- **修改 S02**：调整某个段落")
    lines.append("- **调整角色设定**：修改人物描述")
    lines.append("- **更换主题**：重新生成分镜")


def _render_shot_full(lines: List[str], shot: Shot) -> None:
    shot_time = _format_time_label(shot.time_range, shot.start_sec, shot.end_sec)
    lines.append(f"### Shot {shot.shot_id}｜{shot_time}")
    lines.append("")

    if _is_nonempty(shot.storyboard_image_description):
        lines.append("**分镜图画面描述：**")
        lines.append(shot.storyboard_image_description)
        lines.append("")

    lines.append("**引用资产：**")
    char_ids = _join_items(shot.referenced_character_ids) or "无"
    scene_id = shot.referenced_scene_id.strip() if _is_nonempty(shot.referenced_scene_id) else "无"
    prop_ids = _join_items(shot.referenced_prop_ids) or "无"
    lines.append(f"- 角色：{char_ids}")
    lines.append(f"- 场景：{scene_id}")
    lines.append(f"- 道具：{prop_ids}")
    lines.append("")

    _append_labeled_block(lines, "镜别", shot.camera_shot_size)
    _append_labeled_block(lines, "运镜", shot.camera_movement)
    _append_labeled_block(lines, "画面内容", shot.screen_content)
    _append_labeled_block(lines, "角色动作", shot.character_action)
    _append_labeled_block(lines, "情绪", shot.emotion)
    _append_labeled_block(lines, "对白 / 字幕", shot.dialogue_or_subtitle)

    if shot.sound_effects:
        lines.append("**音效：**")
        lines.append(_join_items(shot.sound_effects))
        lines.append("")

    _append_labeled_block(lines, "灯光", shot.lighting)
    _append_labeled_block(lines, "转场", shot.transition)
    _append_labeled_block(lines, "GPT-Image 分镜图提示词", shot.prompts.gpt_image_prompt)
    _append_labeled_block(lines, "Seedance 2.0 视频提示词", shot.prompts.seedance_prompt)

    duration = shot.duration_sec
    if duration is not None:
        duration_text = str(int(duration)) if float(duration).is_integer() else str(duration)
        lines.append("**预计时长：**")
        lines.append(f"{duration_text} 秒")


def _render_seedance_segments_section_full(lines: List[str], board: StoryboardBoard) -> None:
    lines.append("## 6. Seedance 2.0 视频片段规划")
    lines.append("")
    if not board.seedance_segments:
        lines.append("_（无视频片段规划）_")
        return

    for segment in board.seedance_segments:
        time_label = _format_time_label(segment.time_range, segment.start_sec, segment.end_sec)
        lines.append(f"### Segment {segment.segment_id}｜{time_label}")
        lines.append("")
        _append_bullet(lines, "包含 Shot", _join_items(segment.included_shot_ids))
        _append_bullet(lines, "输入分镜图", _join_items(segment.input_storyboard_image_urls))
        _append_bullet(lines, "首帧 Shot", segment.first_frame_shot_id)
        _append_bullet(lines, "尾帧 Shot", segment.last_frame_shot_id)
        if segment.duration_sec is not None:
            duration_text = (
                str(int(segment.duration_sec))
                if float(segment.duration_sec).is_integer()
                else str(segment.duration_sec)
            )
            _append_bullet(lines, "时长", f"{duration_text} 秒")
        mode_label = _GENERATION_MODE_LABELS.get(segment.generation_mode, segment.generation_mode)
        _append_bullet(lines, "生成模式", mode_label)
        _append_bullet(lines, "Seedance 2.0 提示词", segment.seedance_prompt)
        _append_bullet(lines, "转场到下一段", segment.transition_to_next)
        _append_bullet(lines, "风险提示", _join_items(segment.risk_notes))
        lines.append("")


def _render_notes_section_full(lines: List[str], notes: BoardNotes) -> None:
    lines.append("## 7. 底部说明区")
    lines.append("")
    _append_note_block(lines, "灯光设计", notes.lighting_design)
    _append_note_block(lines, "情绪基调", notes.emotion_curve)
    _append_note_block(lines, "美术风格", notes.art_style)
    _append_note_block(lines, "音频设计", notes.audio_design)
    _append_note_block(lines, "摄影设计", notes.cinematography_design)

    if notes.continuity_rules:
        lines.append("### 连续性规则")
        lines.append("")
        for rule in notes.continuity_rules:
            text = str(rule).strip()
            if text:
                lines.append(f"- {text}")
        lines.append("")


def _render_multi_view_prompts(lines: List[str], prompts: CharacterViewPrompt) -> None:
    view_fields = [
        ("正面", prompts.front),
        ("侧面", prompts.side),
        ("背面", prompts.back),
        ("特写", prompts.close_up),
        ("自然姿态", prompts.natural_pose),
        ("动作姿态", prompts.action_pose),
    ]
    if not any(_is_nonempty(value) for _, value in view_fields):
        return

    lines.append("- 多视角提示词：")
    for label, value in view_fields:
        if _is_nonempty(value):
            lines.append(f"  - {label}：{value}")


def _count_total_shots(board: StoryboardBoard) -> int:
    return sum(len(sequence.shots) for sequence in board.sequences)


def _append_kv_line(lines: List[str], label: str, value: Any) -> None:
    text = _stringify_value(value)
    if text:
        lines.append(f"{label}：{text}")


def _append_bullet(lines: List[str], label: str, value: Any) -> None:
    text = _stringify_value(value)
    if text:
        lines.append(f"- {label}：{text}")


def _append_labeled_block(lines: List[str], label: str, value: Any) -> None:
    text = _stringify_value(value)
    if not text:
        return
    lines.append(f"**{label}：**")
    lines.append(text)
    lines.append("")


def _append_note_block(lines: List[str], title: str, value: Any) -> None:
    text = _stringify_value(value)
    if not text:
        return
    lines.append(f"### {title}")
    lines.append("")
    lines.append(text)
    lines.append("")


def _join_nonempty_parts(parts: List[str], separator: str) -> str:
    items = [str(part).strip() for part in parts if _is_nonempty(part)]
    return separator.join(items)


def _format_time_label(time_range: str, start_sec: float, end_sec: float) -> str:
    if start_sec is not None and end_sec is not None:
        return f"{_format_seconds(start_sec)}-{_format_seconds(end_sec)}"
    stripped = (time_range or "").strip()
    return stripped


def _format_seconds(value: float) -> str:
    total = max(0, int(value))
    minutes = total // 60
    seconds = total % 60
    return f"{minutes}:{seconds:02d}"


def _join_items(items: Optional[List[Any]]) -> str:
    if not items:
        return ""
    parts = [str(item).strip() for item in items if str(item).strip()]
    return "、".join(parts)


def _stringify_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return _join_items(value)
    text = str(value).strip()
    return text


def _is_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, list):
        return bool(_join_items(value))
    return bool(str(value).strip())


def _truncate(text: str, max_len: int) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[: max_len - 1] + "…"
