import unittest

from app.schemas.long_video import StoryboardBoard
from app.services.long_video_storyboard_generator import normalize_storyboard_data


def _sequence(index: int) -> dict:
    sequence_id = f"S{index:02d}"
    return {
        "sequence_id": sequence_id,
        "title": f"Sequence {index}",
        "time_range": f"{(index - 1) * 15}-{index * 15}s",
        "start_sec": (index - 1) * 15,
        "end_sec": index * 15,
        "duration_sec": 15,
        "story_purpose": "existing purpose",
        "summary": "existing summary",
        "opening_frame_description": "existing opening",
        "ending_frame_description": "existing ending",
        "beats": [
            {
                "beat_id": f"B{beat}",
                "time_range": f"{beat - 1}s-{beat}s",
                "visual_action": "existing action",
            }
            for beat in range(1, 7)
        ],
    }


def _payload() -> dict:
    return {
        "project_info": {
            "project_title": "Prepare Type Compat",
            "genre": "fantasy",
            "visual_style": "cinematic",
            "color_tone": "rich",
            "rhythm_design": "rising",
            "target_feeling": "adventure",
            "shot_count": 6,
            "character_count": 1,
            "scene_count": 1,
        },
        "characters": [
            {
                "character_id": "C01",
                "name": "existing name",
                "appearance": "existing appearance",
                "costume": "existing costume",
                "color_palette": ["藏青", "棕褐", "木色", "大红"],
                "multi_view_prompts": (
                    "front：正脸站着手握木剑笑；"
                    "side：侧脸跑跳动作；"
                    "back：背后看腰侧火药包；"
                    "close_up：握剑的手；"
                    "natural_pose：靠在客栈柱子上；"
                    "action_pose：挥剑挡暗器动作"
                ),
            }
        ],
        "scenes": [
            {
                "scene_id": "SCE01",
                "name": "existing scene",
                "spatial_structure": "existing structure",
                "color_palette": ["木色", "青灰", "白色", "绿色"],
            }
        ],
        "props": [
            {
                "prop_id": "P01",
                "name": "existing prop",
                "color_palette": ["银白", "冷蓝"],
            }
        ],
        "sequences": [_sequence(index) for index in range(1, 7)],
    }


class LongVideoPrepareTypeCompatTest(unittest.TestCase):
    def test_color_palette_list_normalizes_to_string(self):
        normalized = normalize_storyboard_data(_payload())

        self.assertEqual(normalized["characters"][0]["color_palette"], "藏青、棕褐、木色、大红")
        self.assertEqual(normalized["scenes"][0]["color_palette"], "木色、青灰、白色、绿色")
        self.assertEqual(normalized["props"][0]["color_palette"], "银白、冷蓝")

    def test_multi_view_prompt_string_normalizes_to_view_prompt_dict(self):
        normalized = normalize_storyboard_data(_payload())
        prompts = normalized["characters"][0]["multi_view_prompts"]

        self.assertEqual(prompts["front"], "正脸站着手握木剑笑")
        self.assertEqual(prompts["side"], "侧脸跑跳动作")
        self.assertEqual(prompts["back"], "背后看腰侧火药包")
        self.assertEqual(prompts["close_up"], "握剑的手")
        self.assertEqual(prompts["natural_pose"], "靠在客栈柱子上")
        self.assertEqual(prompts["action_pose"], "挥剑挡暗器动作")

    def test_unparseable_multi_view_prompt_string_uses_natural_pose(self):
        payload = _payload()
        payload["characters"][0]["multi_view_prompts"] = "一段没有视角标签的现有角色参考描述"
        normalized = normalize_storyboard_data(payload)
        prompts = normalized["characters"][0]["multi_view_prompts"]

        self.assertEqual(prompts["natural_pose"], "一段没有视角标签的现有角色参考描述")
        self.assertEqual(prompts["front"], "")
        self.assertEqual(prompts["action_pose"], "")

    def test_normalized_payload_validates_without_creative_defaults(self):
        normalized = normalize_storyboard_data(_payload())
        board = StoryboardBoard.model_validate(normalized)

        self.assertEqual(board.characters[0].color_palette, "藏青、棕褐、木色、大红")
        self.assertEqual(board.characters[0].multi_view_prompts.action_pose, "挥剑挡暗器动作")
        self.assertEqual(board.scenes[0].color_palette, "木色、青灰、白色、绿色")
        self.assertEqual(board.seedance_segments, [])
        self.assertEqual(len(board.sequences), 6)
        self.assertNotIn("默认", str(normalized))


if __name__ == "__main__":
    unittest.main()
