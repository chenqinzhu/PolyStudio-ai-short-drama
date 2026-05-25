import json
import unittest

from app.services.agent_service import LONG_VIDEO_AGENT_RULES
from app.services.long_video_storyboard_generator import build_storyboard_prompt
from app.services.long_video_style_policy import (
    apply_create_project_style_policy,
    classify_style_source,
    user_requests_history_style,
)
from app.tools.long_video_tools import create_long_video_project_tool


class LongVideoStylePolicyTest(unittest.TestCase):
    def test_genre_only_user_message_strips_ink_wash_from_prompt(self):
        user = "仙侠短剧，少年剑客大战魔族，90秒"
        polluted = (
            f"{user}。风格要求：中国仙侠美学，水墨与写实结合，丁达尔光效，35mm 电影感。"
        )
        cleaned, meta = apply_create_project_style_policy(
            polluted,
            user_message=user,
        )
        self.assertEqual(meta["style_source"], "none")
        self.assertNotIn("水墨", cleaned)
        self.assertNotIn("丁达尔", cleaned)
        self.assertNotIn("35mm", cleaned)
        self.assertIn("仙侠短剧", cleaned)
        self.assertIn("少年剑客", cleaned)

    def test_genre_wuxia_without_ink_wash(self):
        user = "古风仙侠大战，90秒"
        polluted = f"{user}，水墨写意，国风水墨风格"
        cleaned, meta = apply_create_project_style_policy(polluted, user_message=user)
        self.assertEqual(meta["style_source"], "none")
        self.assertNotIn("水墨", cleaned)
        self.assertNotIn("国风水墨", cleaned)

    def test_explicit_ink_wash_preserved(self):
        user = "水墨仙侠短剧，少年剑客大战魔族"
        cleaned, meta = apply_create_project_style_policy(user, user_message=user)
        self.assertEqual(meta["style_source"], "explicit_user")
        self.assertIn("水墨", cleaned)
        self.assertIn("水墨", meta["extracted_style"])

    def test_history_style_request(self):
        user = "沿用上次水墨风格，再做一集仙侠短剧"
        self.assertTrue(user_requests_history_style(user))
        self.assertEqual(
            classify_style_source(user, history_style_allowed=True),
            "history_requested",
        )
        polluted = "仙侠短剧。风格要求：水墨写意"
        cleaned, meta = apply_create_project_style_policy(
            polluted,
            user_message=user,
            history_style_text="水墨写意",
        )
        self.assertEqual(meta["style_source"], "history_requested")
        self.assertIn("水墨", cleaned)

    def test_chat_history_pollution_stripped_when_reference_is_clean(self):
        user = "做一个玄幻 AI 短剧，主角复仇"
        history_polluted_prompt = (
            "做一个玄幻 AI 短剧，主角复仇。"
            "风格要求：中国仙侠美学，水墨与写实结合，赛博朋克霓虹"
        )
        cleaned, _ = apply_create_project_style_policy(
            history_polluted_prompt,
            user_message=user,
        )
        self.assertNotIn("水墨", cleaned)
        self.assertNotIn("赛博朋克", cleaned)

    def test_storyboard_prompt_forbids_inferring_ink_wash(self):
        prompt = build_storyboard_prompt("仙侠大战")
        self.assertIn("不要推断为水墨", prompt)
        self.assertIn("ink wash", prompt.lower())

    def test_agent_rules_forbid_auto_style_migration(self):
        self.assertIn("不要把历史项目", LONG_VIDEO_AGENT_RULES)
        self.assertIn("题材", LONG_VIDEO_AGENT_RULES)
        self.assertIn("水墨", LONG_VIDEO_AGENT_RULES)

    def test_create_tool_sanitizes_stored_prompt(self):
        user = "仙侠短剧，少年剑客大战魔族，90秒"
        polluted = f"{user}。风格要求：水墨写意，写实电影感"
        raw = create_long_video_project_tool.invoke({
            "prompt": polluted,
            "user_message": user,
            "total_duration": 90,
            "aspect_ratio": "16:9",
        })
        payload = json.loads(raw)
        self.assertNotIn("error", payload)
        self.assertNotIn("水墨", payload.get("prompt_stored", ""))
        self.assertEqual(payload.get("style_source"), "none")

    def test_no_default_style_template_in_policy_module(self):
        from pathlib import Path

        from app.services import long_video_style_policy as policy

        source = Path(policy.__file__).read_text(encoding="utf-8")
        self.assertNotIn("我要守护天下", source)
        self.assertNotIn("你终于来了", source)
        self.assertNotIn("一切都结束了", source)


if __name__ == "__main__":
    unittest.main()
