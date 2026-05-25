import unittest

from app.schemas.long_video import LongVideoProject
from app.services.long_video_service import LongVideoService


def _project_with_beats(beats):
    return LongVideoProject.model_validate({
        "project_id": "lv-prompt-test",
        "status": "storyboard_board_image_confirmed",
        "user_prompt": "test",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "assets": [
            {
                "asset_id": "global-board",
                "asset_type": "storyboard_board_image",
                "status": "ready",
                "url": "https://example.test/global-board.png",
                "created_at": "2026-01-01T00:00:00",
                "updated_at": "2026-01-01T00:00:00",
            }
        ],
        "board": {
            "project_info": {
                "project_title": "Prompt Test",
                "genre": "drama",
                "visual_style": "cinematic",
                "color_tone": "cool",
                "rhythm_design": "rising",
                "target_feeling": "tense",
                "shot_count": 6,
                "character_count": 1,
                "scene_count": 1,
            },
            "drama_core": {
                "logline": "A tense confrontation escalates.",
            },
            "characters": [],
            "scenes": [],
            "props": [],
            "sequences": [
                {
                    "sequence_id": "S01",
                    "title": "Confrontation",
                    "time_range": "0-15s",
                    "start_sec": 0,
                    "end_sec": 15,
                    "duration_sec": 15,
                    "story_purpose": "The rivals clash.",
                    "summary": "A visual escalation.",
                    "opening_frame_description": "Hero stands at the gate in a wide shot.",
                    "ending_frame_description": "Smoke clears around the broken sword.",
                    "continuity_from_previous": "Previous segment ends on the gate opening.",
                    "continuity_to_next": "Next segment begins with smoke filling the courtyard.",
                    "beats": beats,
                    "shots": [],
                }
            ],
        },
    })


class SequenceBoardPromptStyleTest(unittest.TestCase):
    def test_prompt_contains_video_model_friendly_constraints_and_beats(self):
        beats = [
            {
                "beat_id": "B1",
                "time_range": "0s-2s",
                "shot_size": "远景",
                "camera_movement": "缓慢推进",
                "visual_action": "Hero and rival face each other across the gate.",
                "character_action": "Hero tightens grip.",
                "dialogue_or_subtitle": "This full dialogue must not be copied into panel notes.",
                "sfx": "Long thunder sound effect text must not be copied.",
                "video_prompt": "Long video prompt text must not be copied.",
            },
            {
                "beat_id": "B2",
                "time_range": "2s-4s",
                "shot_size": "中景",
                "camera_movement": "横移跟拍",
                "visual_action": "Rival draws the sword and steps left.",
                "character_action": "Rival advances.",
            },
            {
                "beat_id": "B3",
                "time_range": "4s-6s",
                "shot_size": "近景",
                "camera_movement": "快速推近",
                "visual_action": "Blades collide at the center line.",
            },
            {
                "beat_id": "B4",
                "time_range": "6s-8s",
                "shot_size": "低角度",
                "camera_movement": "上摇",
                "visual_action": "Hero blocks and slides backward.",
            },
            {
                "beat_id": "B5",
                "time_range": "8s-11s",
                "shot_size": "跟拍",
                "camera_movement": "追随",
                "visual_action": "Both characters rush through smoke.",
            },
            {
                "beat_id": "B6",
                "time_range": "11s-15s",
                "shot_size": "特写",
                "camera_movement": "轻微推进",
                "visual_action": "Broken sword falls into dust.",
            },
        ]
        project = _project_with_beats(beats)
        sequence = project.board.sequences[0]
        prompt = LongVideoService().build_sequence_board_image_prompt(project, sequence)
        lower = prompt.lower()

        self.assertIn("video-model-friendly", lower)
        self.assertIn("cinematic storyboard board", lower)
        self.assertTrue("6-8 large cinematic panels" in lower or "one panel per beat" in lower)
        self.assertIn("minimal text", lower)
        self.assertIn("no ui widgets", lower)
        self.assertIn("table layout", lower)
        self.assertIn("poster design", lower)
        self.assertIn("speech bubbles", lower)
        self.assertIn("left-to-right, top-to-bottom", lower)
        self.assertIn("Hero stands at the gate in a wide shot.", prompt)
        self.assertIn("Smoke clears around the broken sword.", prompt)
        self.assertIn("panel_count_source: sequence.beats", prompt)
        self.assertIn("B1 | 0s-2s", prompt)
        self.assertIn("动作=Hero and rival face each other across the gate.", prompt)
        self.assertNotIn("This full dialogue must not be copied into panel notes.", prompt)
        self.assertNotIn("Long thunder sound effect text must not be copied.", prompt)
        self.assertNotIn("Long video prompt text must not be copied.", prompt)
        self.assertNotIn("角色动作", prompt)
        self.assertNotIn("画面内容", prompt)
        self.assertNotIn("B1-B6 template", prompt)

    def test_prompt_without_beats_does_not_create_default_beats(self):
        project = _project_with_beats([])
        sequence = project.board.sequences[0]
        prompt = LongVideoService().build_sequence_board_image_prompt(project, sequence)

        self.assertIn("panel_count_source: none", prompt)
        self.assertIn("No beat or shot panels are available", prompt)
        self.assertNotIn("B1 |", prompt)
        self.assertNotIn("B2 |", prompt)
        self.assertNotIn("角色动作", prompt)
        self.assertNotIn("画面内容", prompt)


if __name__ == "__main__":
    unittest.main()
