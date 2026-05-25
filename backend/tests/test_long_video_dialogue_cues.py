import unittest

from app.schemas.long_video import DialogueCue, LongVideoProject, StoryboardBoard
from app.services.long_video_service import LongVideoService
from app.services.long_video_storyboard_generator import (
    build_storyboard_prompt,
    normalize_storyboard_data,
    validate_storyboard_quality,
)


def _minimal_board_payload(dialogue_cues=None, include_drama=True):
    drama_core = {
        "logline": "Two rivals clash at the gate.",
        "genre": "fantasy",
        "core_conflict": "Brother must stop mentor.",
        "character_relationship": "Former disciples.",
        "protagonist_goal": "Cross the gate.",
        "antagonist_goal": "Block the path.",
        "hidden_truth": "The mentor planned the betrayal.",
        "emotional_arc": "Tension to resolve.",
        "opening_hook": "A blade appears in the rain.",
        "midpoint_turn": "The seal breaks.",
        "climax_choice": "Save the city or the brother.",
        "ending_memory_point": "He walks away without the sword.",
        "key_lines": ["别挡路", "原来是你", "我仍选天下"],
    }
    cues = dialogue_cues if dialogue_cues is not None else [
        {
            "cue_id": "C1",
            "sequence_id": "S01",
            "beat_id": "B1",
            "time_range": "0s-3s",
            "cue_type": "dialogue",
            "speaker": "夜无极",
            "text": "师弟，你终于敢来杀我了。",
            "intent": "opening hook",
            "emotion": "挑衅",
            "delivery_hint": "低声冷笑",
        },
        {
            "cue_id": "C2",
            "sequence_id": "S03",
            "time_range": "6s-9s",
            "cue_type": "subtitle",
            "speaker": "",
            "text": "封印已破。",
            "intent": "midpoint reveal",
            "emotion": "震惊",
            "delivery_hint": "字幕短促",
        },
        {
            "cue_id": "C3",
            "sequence_id": "S05",
            "time_range": "10s-13s",
            "cue_type": "dialogue",
            "speaker": "凌尘",
            "text": "天下和师兄，只能留一个。",
            "intent": "climax choice",
            "emotion": "撕裂",
            "delivery_hint": "",
        },
        {
            "cue_id": "C4",
            "sequence_id": "S06",
            "time_range": "12s-15s",
            "cue_type": "dialogue",
            "speaker": "凌尘",
            "text": "我仍选天下。",
            "intent": "ending memory",
            "emotion": "决绝",
            "delivery_hint": "尾音落下",
        },
    ]
    return {
        "project_info": {
            "project_title": "Dialogue Test",
            "genre": "drama",
            "visual_style": "cinematic",
            "color_tone": "cool",
            "rhythm_design": "rising",
            "target_feeling": "tense",
            "shot_count": 6,
            "character_count": 2,
            "scene_count": 1,
        },
        "drama_core": drama_core if include_drama else None,
        "dialogue_cues": cues,
        "characters": [
            {
                "character_id": "C01",
                "name": "凌尘",
                "identity": "hero",
                "appearance": "young swordsman",
                "costume": "black robe",
            },
            {
                "character_id": "C02",
                "name": "夜无极",
                "identity": "rival",
                "appearance": "tall mentor",
                "costume": "silver armor",
            },
        ],
        "scenes": [
            {
                "scene_id": "SCE01",
                "name": "Gate",
                "spatial_structure": "Stone gate courtyard",
                "reusable_scene_prompt": "rainy gate",
            }
        ],
        "props": [
            {"prop_id": "P01", "name": "Sword", "appearance": "black blade"},
            {"prop_id": "P02", "name": "Seal", "appearance": "glowing ring"},
        ],
        "sequences": [],
        "seedance_segments": [],
    }


class LongVideoDialogueCueSchemaTest(unittest.TestCase):
    def test_schema_parses_dialogue_cues(self):
        board = StoryboardBoard.model_validate(_minimal_board_payload())
        self.assertEqual(len(board.dialogue_cues), 4)
        self.assertIsInstance(board.dialogue_cues[0], DialogueCue)
        self.assertEqual(board.dialogue_cues[0].cue_type, "dialogue")

    def test_old_board_without_dialogue_cues_reads_empty_list(self):
        payload = _minimal_board_payload(dialogue_cues=[])
        del payload["dialogue_cues"]
        board = StoryboardBoard.model_validate(payload)
        self.assertEqual(board.dialogue_cues, [])


class LongVideoDialogueCueNormalizeTest(unittest.TestCase):
    def test_alias_normalize_to_dialogue_cues(self):
        raw = {
            "dialoguePlan": [
                {
                    "id": "C9",
                    "sequence": "S02",
                    "type": "narration",
                    "line": "雨落城门。",
                    "purpose": "opening hook",
                    "mood": "压抑",
                }
            ]
        }
        normalized = normalize_storyboard_data(raw)
        self.assertEqual(len(normalized["dialogue_cues"]), 1)
        cue = normalized["dialogue_cues"][0]
        self.assertEqual(cue["cue_id"], "C9")
        self.assertEqual(cue["sequence_id"], "S02")
        self.assertEqual(cue["cue_type"], "narration")
        self.assertEqual(cue["text"], "雨落城门。")
        self.assertEqual(cue["intent"], "opening hook")

    def test_normalize_does_not_invent_default_lines(self):
        normalized = normalize_storyboard_data({})
        self.assertEqual(normalized.get("dialogue_cues"), [])
        self.assertNotIn("我要守护天下", str(normalized))
        self.assertNotIn("你终于来了", str(normalized))


class LongVideoDialogueCueQualityTest(unittest.TestCase):
    def test_quality_detects_missing_dialogue_cues(self):
        payload = _minimal_board_payload(dialogue_cues=[])
        board = StoryboardBoard.model_validate(payload)
        errors = validate_storyboard_quality(board)
        self.assertTrue(any("dialogue_cues" in error for error in errors))

    def test_quality_detects_insufficient_intent_coverage(self):
        payload = _minimal_board_payload(
            dialogue_cues=[
                {
                    "cue_id": "C1",
                    "sequence_id": "S01",
                    "cue_type": "dialogue",
                    "text": "一句台词",
                    "intent": "opening hook",
                }
            ]
        )
        board = StoryboardBoard.model_validate(payload)
        errors = validate_storyboard_quality(board)
        self.assertTrue(any("midpoint reveal" in error for error in errors))
        self.assertTrue(any("climax choice" in error for error in errors))


class LongVideoDialogueCuePromptTest(unittest.TestCase):
    def test_storyboard_prompt_requires_dramatic_cue_intents(self):
        prompt = build_storyboard_prompt("test theme")
        self.assertIn("opening hook", prompt)
        self.assertIn("midpoint reveal", prompt)
        self.assertIn("climax choice", prompt)
        self.assertIn("ending memory", prompt)
        self.assertIn("dialogue_cues", prompt)

    def test_seedance_prompt_only_includes_current_sequence_cues(self):
        beats = [
            {
                "beat_id": "B1",
                "time_range": "0s-2s",
                "shot_size": "远景",
                "camera_movement": "推进",
                "visual_action": "Hero faces rival.",
                "character_action": "Hero steps forward.",
                "emotion": "tense",
            }
        ]
        project = LongVideoProject.model_validate({
            "project_id": "lv-dialogue-video",
            "status": "sequence_board_images_confirmed",
            "user_prompt": "test",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "assets": [
                {
                    "asset_id": "s01-board",
                    "asset_type": "sequence_board_image",
                    "status": "ready",
                    "url": "https://example.test/s01.png",
                    "related_sequence_id": "S01",
                    "created_at": "2026-01-01T00:01:00",
                    "updated_at": "2026-01-01T00:01:00",
                }
            ],
            "board": {
                **_minimal_board_payload(),
                "sequences": [
                    {
                        "sequence_id": "S01",
                        "title": "Gate",
                        "time_range": "0-15s",
                        "start_sec": 0,
                        "end_sec": 15,
                        "duration_sec": 15,
                        "story_purpose": "Opening clash",
                        "beats": beats,
                        "shots": [],
                    }
                ],
            },
        })
        sequence = project.board.sequences[0]
        service = LongVideoService()
        prompt = service.build_sequence_seedance_video_prompt(project, sequence)
        metadata = service.build_sequence_seedance_video_prompt_metadata(project, sequence)

        self.assertIn("Dialogue / Subtitle Cues for this sequence:", prompt)
        self.assertIn("0s-3s | dialogue | 夜无极: 师弟，你终于敢来杀我了。", prompt)
        self.assertNotIn("我仍选天下。", prompt)
        self.assertNotIn("封印已破。", prompt)
        self.assertEqual(metadata["sequence_dialogue_cue_count"], 1)
        self.assertEqual(metadata["dialogue_cue_source"], "storyboard.dialogue_cues")
        self.assertTrue(metadata["has_opening_hook_cue"])
        self.assertNotIn("Use dialogue lines if narration is not needed", prompt)

    def test_sequence_board_prompt_avoids_full_dialogue_cues_text(self):
        beats = [
            {
                "beat_id": "B1",
                "time_range": "0s-2s",
                "shot_size": "远景",
                "camera_movement": "推进",
                "visual_action": "Hero faces rival.",
                "character_action": "Hero steps forward.",
                "dialogue_or_subtitle": "师弟，你终于敢来杀我了。",
            }
        ]
        project = LongVideoProject.model_validate({
            "project_id": "lv-dialogue-board",
            "status": "storyboard_board_image_confirmed",
            "user_prompt": "test",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "assets": [],
            "board": {
                **_minimal_board_payload(),
                "sequences": [
                    {
                        "sequence_id": "S01",
                        "title": "Gate",
                        "time_range": "0-15s",
                        "start_sec": 0,
                        "end_sec": 15,
                        "duration_sec": 15,
                        "story_purpose": "Opening clash",
                        "beats": beats,
                        "shots": [],
                    }
                ],
            },
        })
        prompt = LongVideoService().build_sequence_board_image_prompt(
            project,
            project.board.sequences[0],
        )
        self.assertNotIn("师弟，你终于敢来杀我了。", prompt)
        self.assertNotIn("Dialogue / Subtitle Cues", prompt)

    def test_audio_plan_without_cues_stays_empty(self):
        project = LongVideoProject.model_validate({
            "project_id": "lv-empty-dialogue",
            "status": "draft",
            "user_prompt": "test",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "board": {
                **_minimal_board_payload(dialogue_cues=[]),
                "sequences": [
                    {
                        "sequence_id": "S01",
                        "title": "Gate",
                        "time_range": "0-15s",
                        "start_sec": 0,
                        "end_sec": 15,
                        "duration_sec": 15,
                        "story_purpose": "Silent action",
                        "beats": [],
                        "shots": [],
                    }
                ],
            },
        })
        sequence = project.board.sequences[0]
        service = LongVideoService()
        plan = service.build_sequence_audio_dialogue_plan(sequence, project.board, [])
        self.assertEqual(plan["dialogue_lines"], [])
        self.assertEqual(plan["narration_lines"], [])
        self.assertEqual(plan["subtitle_lines"], [])
        self.assertEqual(plan["dialogue_source"], "none")


if __name__ == "__main__":
    unittest.main()
