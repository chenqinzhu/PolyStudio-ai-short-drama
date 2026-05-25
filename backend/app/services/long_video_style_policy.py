"""
Long-video style injection policy — keep create/prepare prompts faithful to user intent.

Genre (仙侠/武侠/玄幻) is not a visual style. Do not auto-inject ink wash, cinematic presets, etc.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

StyleSource = str  # "explicit_user" | "history_requested" | "none"

# User may explicitly request these (substring match on reference text).
EXPLICIT_STYLE_MARKERS: Tuple[str, ...] = (
    "水墨风",
    "水墨写意",
    "水墨写实",
    "水墨与写实结合",
    "国风水墨",
    "中国水墨",
    "水墨",
    "ink wash",
    "写实电影感",
    "电影感",
    "35mm",
    "丁达尔光效",
    "丁达尔",
    "暗黑东方",
    "暗黑东方美学",
    "赛博朋克",
    "霓虹",
    "动漫风",
    "动漫",
    "卡通",
    "国风",
)

HISTORY_STYLE_MARKERS: Tuple[str, ...] = (
    "沿用上次",
    "沿用上一",
    "按之前",
    "按上次",
    "参考上一版",
    "参考上次",
    "继续上次风格",
    "还是上次那个",
    "之前那个水墨",
    "上一版视觉风格",
)

# Strip from prompt when not present in user reference (and not history_requested).
FORBIDDEN_STYLE_PHRASES: Tuple[str, ...] = (
    "水墨与写实结合",
    "水墨写意",
    "水墨写实",
    "国风水墨",
    "中国水墨",
    "中国仙侠美学",
    "水墨风",
    "水墨",
    "ink wash",
    "ink-wash",
    "写实电影感",
    "35mm film",
    "35mm",
    "丁达尔光效",
    "丁达尔",
    "暗黑东方美学",
    "暗黑东方",
    "赛博朋克",
    "霓虹风格",
    "霓虹",
    "动漫风",
    "卡通风格",
    "卡通",
    "cinematic realism",
    "photorealistic cinematic",
)

STYLE_REQUIREMENT_LINE = re.compile(
    r"^[ \t]*(?:风格要求|视觉风格|美术风格|画面风格|整体风格)[：:][^\n]*$",
    re.MULTILINE | re.IGNORECASE,
)


def _normalize_match_text(text: str) -> str:
    return (text or "").strip().lower()


def user_requests_history_style(text: str) -> bool:
    normalized = _normalize_match_text(text)
    return any(marker in normalized for marker in HISTORY_STYLE_MARKERS)


def extract_explicit_styles(text: str) -> str:
    normalized = _normalize_match_text(text)
    found: List[str] = []
    for marker in EXPLICIT_STYLE_MARKERS:
        key = marker.lower()
        if key in normalized and marker not in found:
            found.append(marker)
    return "、".join(found)


def classify_style_source(
    reference_text: str,
    *,
    history_style_allowed: bool = False,
) -> StyleSource:
    reference = (reference_text or "").strip()
    if not reference:
        return "none"
    if history_style_allowed or user_requests_history_style(reference):
        if extract_explicit_styles(reference) or user_requests_history_style(reference):
            return "history_requested"
    if extract_explicit_styles(reference):
        return "explicit_user"
    return "none"


def _reference_allows_phrase(phrase: str, reference: str) -> bool:
    if not phrase:
        return False
    return phrase.lower() in _normalize_match_text(reference)


def _strip_unauthorized_styles(text: str, reference: str) -> str:
    cleaned = text or ""
    reference_norm = _normalize_match_text(reference)

    for line in list(STYLE_REQUIREMENT_LINE.finditer(cleaned)):
        line_text = line.group(0)
        if not any(marker.lower() in line_text.lower() for marker in EXPLICIT_STYLE_MARKERS):
            if any(phrase.lower() in line_text.lower() for phrase in FORBIDDEN_STYLE_PHRASES):
                cleaned = cleaned.replace(line_text, "")

    for phrase in FORBIDDEN_STYLE_PHRASES:
        if phrase.lower() in reference_norm:
            continue
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        cleaned = pattern.sub("", cleaned)

    cleaned = re.sub(r"[，,]{2,}", "，", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def apply_create_project_style_policy(
    prompt: str,
    *,
    user_message: Optional[str] = None,
    history_style_text: Optional[str] = None,
) -> Tuple[str, Dict[str, str]]:
    """
    Sanitize agent-supplied create_long_video_project prompt.

    reference = user_message if provided, else prompt (verbatim user intent proxy).
    """
    raw_prompt = (prompt or "").strip()
    reference = (user_message or raw_prompt or "").strip()
    style_source = classify_style_source(
        reference,
        history_style_allowed=bool((history_style_text or "").strip()),
    )

    if style_source == "history_requested":
        cleaned = raw_prompt
        extracted = extract_explicit_styles(reference) or (history_style_text or "").strip()
    elif style_source == "explicit_user":
        cleaned = _strip_unauthorized_styles(raw_prompt, reference)
        extracted = extract_explicit_styles(reference)
    else:
        cleaned = _strip_unauthorized_styles(raw_prompt, "")
        extracted = ""

    return cleaned, {
        "style_source": style_source,
        "extracted_style": extracted,
    }


def build_long_video_style_agent_rules() -> str:
    return """
<long-video 风格注入规则>
创建长视频项目（create_long_video_project）时：
- prompt 必须使用用户当前消息的原文需求，不要扩写用户未明确要求的视觉风格。
- 不要把历史项目、chat_history、workspace、上一张画布的 visual_style 自动拼进 prompt。
- 历史项目风格仅作参考；除非用户明确说「沿用上次风格 / 按之前水墨风 / 参考上一版视觉风格」，否则不得迁移到新项目。
- 题材（仙侠、古风仙侠、武侠、玄幻、东方玄幻、AI短剧、漫剧）不是视觉风格；不得因题材自动添加水墨、水墨写意、水墨写实、国风水墨、写实电影感、35mm、丁达尔、赛博朋克、霓虹、动漫、卡通等词。
- 用户明确写出水墨、写实电影感、赛博朋克、电影感、35mm、丁达尔、动漫风、国风等时，才可保留在 prompt 中。
- 可选填写 extracted_style（仅用户明确风格）；style_source 为 explicit_user / history_requested / none。不要用 Python 默认值替代用户未指定的风格。
- prepare_long_video_project 的 user_requirements 同样不得自动补具体美术风格。
</long-video 风格注入规则>
""".strip()


def build_storyboard_visual_style_rules() -> str:
    return """
视觉风格规则（project_info.visual_style）：
- 用户未明确指定具体视觉风格时，visual_style 留空字符串，或写「未指定，按题材自然生成」。
- 不要默认填「水墨」「电影感」「写实电影感」「东方美学」「国风水墨」等。
- 用户未明确指定时，不要推断为水墨、写实、赛博、动漫等具体风格；genre（仙侠/武侠/玄幻）不等于 visual_style。
- Do not infer a specific visual style such as ink wash unless the user explicitly requested it.
- 仅当用户主题或 user_requirements 明确包含风格词时，才在 visual_style 中体现该风格。
""".strip()
