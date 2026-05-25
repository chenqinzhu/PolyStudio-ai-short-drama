import unittest

from app.schemas.long_video import LongVideoProject
from app.services.long_video_service import LongVideoService


def _project(sequence_payload):
    return LongVideoProject.model_validate({
        "project_id": "lv-seedance-prompt-test",
        "status": "sequence_board_images_confirmed",
        "user_prompt": "test",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "assets": [
            {
                "asset_id": "s01-board",
                "asset_type": "sequence_board_image",
                "status": "ready",
                "url": "https://example.test/s01-board.png",
                "related_sequence_id": "S01",
                "created_at": "2026-01-01T00:01:00",
                "updated_at": "2026-01-01T00:01:00",
            },
            {
                "asset_id": "c01-ref",
                "asset_type": "character_reference_image",
                "status": "ready",
                "url": "https://example.test/c01.png",
                "related_character_id": "C01",
                "created_at": "2026-01-01T00:02:00",
                "updated_at": "2026-01-01T00:02:00",
            },
        ],
        "board": {
            "project_info": {
                "project_title": "Seedance Prompt Test",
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
                "core_conflict": "The hero must cross the gate while the rival blocks the way.",
                "emotional_arc": "Fear turns into resolve.",
                "key_lines": ["别挡路"],
            },
            "characters": [],
            "scenes": [],
            "props": [],
            "sequences": [sequence_payload],
        },
    })


def _sequence(beats=None, shots=None):
    return {
        "sequence_id": "S01",
        "title": "Gate Clash",
        "time_range": "0-15s",
        "start_sec": 0,
        "end_sec": 15,
        "duration_sec": 15,
        "story_purpose": "The first clash erupts.",
        "summary": "The hero and rival collide at the gate.",
        "opening_frame_description": "Hero stands at the open gate in a wide shot.",
        "ending_frame_description": "Broken sparks fade as both fighters separate.",
        "continuity_from_previous": "Previous sequence ended with the gate opening.",
        "continuity_to_next": "Next sequence begins with smoke covering the courtyard.",
        "beats": beats or [],
        "shots": shots or [],
    }


class SeedanceVideoPromptPolicyTest(unittest.TestCase):
    def test_prompt_forbids_storyboard_layout_and_uses_beats(self):
        beats = [
            {
                "beat_id": "B1",
                "time_range": "0s-2s",
                "shot_size": "远景",
                "camera_movement": "缓慢推进",
                "visual_action": "Hero faces the rival across the gate.",
                "character_action": "Hero tightens grip.",
                "emotion": "tense",
                "dialogue_or_subtitle": "别挡路",
                "sfx": "wind",
                "transition": "push into next beat",
                "video_prompt": "This long helper prompt should not dominate the timeline.",
            },
            {
                "beat_id": "B2",
                "time_range": "2s-4s",
                "shot_size": "中景",
                "camera_movement": "横移跟拍",
                "visual_action": "Rival draws the sword and steps left.",
                "character_action": "Rival advances.",
                "emotion": "threatening",
            },
        ]
        project = _project(_sequence(beats=beats))
        sequence = project.board.sequences[0]
        service = LongVideoService()
        prompt = service.build_sequence_seedance_video_prompt(project, sequence)
        metadata = service.build_sequence_seedance_video_prompt_metadata(project, sequence)
        lower = prompt.lower()

        self.assertIn("storyboard board reference image is only a director reference", lower)
        self.assertIn("final output must be a full-screen cinematic video", lower)
        self.assertIn("not an animation of the storyboard board itself", lower)
        self.assertIn("do not make the video look like a moving storyboard sheet", lower)
        self.assertIn("panel borders", lower)
        self.assertIn("panel numbers", lower)
        self.assertIn("labels, captions, text", lower)
        self.assertIn("tables, ui elements", lower)
        self.assertIn("poster layout", lower)
        self.assertIn("presentation slide layout", lower)
        self.assertIn("follow the beats in chronological order", lower)
        self.assertIn("timeline_source=sequence.beats", prompt)
        self.assertIn("0s-2s | B1 | 远景 | 缓慢推进 | Hero faces the rival across the gate.", prompt)
        self.assertIn("Hero stands at the open gate in a wide shot.", prompt)
        self.assertIn("Broken sparks fade as both fighters separate.", prompt)
        self.assertIn("Previous sequence ended with the gate opening.", prompt)
        self.assertIn("Next sequence begins with smoke covering the courtyard.", prompt)

        self.assertEqual(metadata["prompt_policy"], "seedance_sequence_video_v1")
        self.assertEqual(metadata["timeline_source"], "sequence.beats")
        self.assertEqual(metadata["beat_count"], 2)
        self.assertTrue(metadata["storyboard_board_as_director_reference_only"])
        self.assertTrue(metadata["forbid_storyboard_layout_in_video"])
        self.assertFalse(metadata["used_global_board_as_video_reference"])
        self.assertEqual(metadata["reference_policy"], "sequence_video_v1")

    def test_prompt_without_beats_or_shots_does_not_create_default_timeline(self):
        project = _project(_sequence(beats=[], shots=[]))
        sequence = project.board.sequences[0]
        service = LongVideoService()
        prompt = service.build_sequence_seedance_video_prompt(project, sequence)
        metadata = service.build_sequence_seedance_video_prompt_metadata(project, sequence)

        self.assertIn("timeline_source=none", prompt)
        self.assertIn("No beats or shots are available; do not generate a default timeline or default actions.", prompt)
        self.assertEqual(metadata["timeline_source"], "none")
        self.assertEqual(metadata["beat_count"], 0)
        self.assertNotIn("0s-3s", prompt)
        self.assertNotIn("3s-6s", prompt)
        self.assertNotIn("建立镜头", prompt)
        self.assertNotIn("高潮", prompt)
        self.assertNotIn("default 0-3s", prompt)


if __name__ == "__main__":
    unittest.main()
