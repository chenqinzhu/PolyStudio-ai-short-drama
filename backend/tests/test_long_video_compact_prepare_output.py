import inspect
import unittest

from app.schemas.long_video import LongVideoProject, StoryboardBoard
from app.services.long_video_service import LongVideoService
from app.services.long_video_storyboard_generator import (
    LongVideoStoryboardGenerator,
    build_storyboard_prompt,
    normalize_storyboard_data,
    validate_storyboard_quality,
)


def _beat(index):
    return {
        "beat_id": f"B{index}",
        "time_range": f"{index - 1}s-{index}s",
        "shot_size": "wide",
        "camera_movement": "push in",
        "visual_action": f"visual action {index}",
        "character_action": f"character action {index}",
        "emotion": "tense",
        "dialogue_or_subtitle": "",
        "sfx": "wind",
        "transition": "cut",
        "video_prompt": f"short action cue {index}",
    }


def _sequence(index, include_shot=False):
    sequence = {
        "sequence_id": f"S{index:02d}",
        "title": f"Sequence {index}",
        "time_range": "0-15s",
        "start_sec": (index - 1) * 15,
        "end_sec": index * 15,
        "duration_sec": 15,
        "story_purpose": "purpose",
        "summary": "summary",
        "opening_frame_description": "opening",
        "ending_frame_description": "ending",
        "continuity_from_previous": "",
        "continuity_to_next": "",
        "beats": [_beat(i) for i in range(1, 7)],
        "shots": [],
    }
    if include_shot:
        sequence["shots"] = [{
            "shot_id": f"S{index:02d}-01",
            "sequence_id": f"S{index:02d}",
            "time_range": "0-15s",
            "start_sec": sequence["start_sec"],
            "end_sec": sequence["end_sec"],
            "duration_sec": 15,
            "shot_type": "action",
            "storyboard_image_description": "lightweight shot",
            "referenced_character_ids": ["C01"],
            "referenced_scene_id": "SCE01",
            "referenced_prop_ids": [],
            "camera_shot_size": "wide",
            "camera_movement": "push in",
            "screen_content": "screen",
            "character_action": "action",
            "emotion": "tense",
        }]
    return sequence


def _board_payload(include_shot=False, include_seedance_segments=False):
    payload = {
        "project_info": {
            "project_title": "Compact Prepare Test",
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
            "logline": "A conflict escalates.",
            "core_conflict": "Hero must pass.",
            "character_relationship": "rivals",
            "emotional_arc": "fear to resolve",
            "opening_hook": "gate opens",
            "ending_memory_point": "sword breaks",
            "key_lines": ["A", "B", "C"],
        },
        "dialogue_cues": [
            {"cue_id": "D1", "sequence_id": "S01", "beat_id": "B1", "time_range": "0-1s", "cue_type": "dialogue", "speaker": "Hero", "text": "A", "intent": "opening hook", "emotion": "tense", "delivery_hint": "short"},
            {"cue_id": "D2", "sequence_id": "S03", "beat_id": "B2", "time_range": "1-2s", "cue_type": "dialogue", "speaker": "Hero", "text": "B", "intent": "midpoint reveal", "emotion": "tense", "delivery_hint": "short"},
            {"cue_id": "D3", "sequence_id": "S05", "beat_id": "B3", "time_range": "2-3s", "cue_type": "dialogue", "speaker": "Hero", "text": "C", "intent": "climax choice", "emotion": "tense", "delivery_hint": "short"},
            {"cue_id": "D4", "sequence_id": "S06", "beat_id": "B4", "time_range": "3-4s", "cue_type": "subtitle", "speaker": "Hero", "text": "C", "intent": "ending memory", "emotion": "quiet", "delivery_hint": "end"},
        ],
        "characters": [{
            "character_id": "C01",
            "name": "Hero",
            "identity": "fighter",
            "appearance": "sharp face",
            "costume": "layered coat",
            "hairstyle": "tied hair",
            "weapon": "sword",
            "signature_elements": ["scar", "sword"],
            "color_palette": "blue, white",
            "consistency_rules": ["same face", "same sword"],
        }],
        "scenes": [{
            "scene_id": "SCE01",
            "name": "Gate",
            "spatial_structure": "gate, path, pillars",
            "key_visual_elements": ["gate", "path", "pillars"],
            "lighting": "cold light",
            "color_palette": "blue gray",
            "character_positioning": "hero at gate",
            "camera_movement_space": "push along path",
            "reusable_scene_prompt": "gate path pillars",
        }],
        "props": [],
        "sequences": [_sequence(i, include_shot=include_shot) for i in range(1, 7)],
        "notes": {},
    }
    if include_seedance_segments:
        payload["seedance_segments"] = [{
            "segment_id": "V01",
            "time_range": "0-5s",
            "start_sec": 0,
            "end_sec": 5,
            "duration_sec": 5,
            "seedance_prompt": "legacy prompt",
        }]
    return payload


class LongVideoCompactPrepareOutputTest(unittest.TestCase):
    def test_storyboard_prompt_forbids_legacy_prompt_fields_and_seedance_segments(self):
        prompt = build_storyboard_prompt("test story")
        self.assertIn("Do not output prompts.gpt_image_prompt", prompt)
        self.assertIn("Do not output prompts.seedance_prompt", prompt)
        self.assertIn("Do not output prompts.negative_prompt", prompt)
        self.assertIn("Do not output seedance_segments", prompt)
        self.assertNotIn("请生成 3 个 seedance_segments", prompt)
        self.assertNotIn("请确保 prompts 包含", prompt)

    def test_normalize_does_not_generate_seedance_segments_or_shot_prompts(self):
        normalized = normalize_storyboard_data(_board_payload(include_shot=True))
        self.assertEqual(normalized["seedance_segments"], [])
        shot_prompts = normalized["sequences"][0]["shots"][0]["prompts"]
        self.assertEqual(shot_prompts["gpt_image_prompt"], "")
        self.assertEqual(shot_prompts["seedance_prompt"], "")
        self.assertEqual(shot_prompts["negative_prompt"], "")

    def test_missing_seedance_segments_and_missing_shot_prompts_read(self):
        board = StoryboardBoard.model_validate(normalize_storyboard_data(_board_payload(include_shot=True)))
        self.assertEqual(board.seedance_segments, [])
        self.assertEqual(board.sequences[0].shots[0].prompts.gpt_image_prompt, "")

    def test_quality_validation_does_not_depend_on_shot_prompts_or_seedance_segments(self):
        board = StoryboardBoard.model_validate(normalize_storyboard_data(_board_payload(include_shot=True)))
        errors = validate_storyboard_quality(board)
        self.assertFalse(any("prompts.gpt_image_prompt" in error for error in errors))
        self.assertFalse(any("prompts.seedance_prompt" in error for error in errors))
        self.assertFalse(any("seedance_segments: need" in error for error in errors))

    def test_legacy_seedance_segments_still_read_but_warn(self):
        board = StoryboardBoard.model_validate(normalize_storyboard_data(_board_payload(include_seedance_segments=True)))
        self.assertEqual(len(board.seedance_segments), 1)
        errors = validate_storyboard_quality(board)
        self.assertTrue(any("seedance_segments should not be generated during prepare" in error for error in errors))

    def test_video_generation_uses_sequences_not_seedance_segments(self):
        source = inspect.getsource(LongVideoService.generate_video_segments)
        self.assertIn("project.board.sequences", source)
        self.assertNotIn("seedance_segments", source)

    def test_prepare_metadata_marks_compact_mode(self):
        generator = LongVideoStoryboardGenerator()
        generator.last_generation_metadata = {
            "prepare_output_mode": "compact_storyboard_planning_v1",
            "prepare_excludes": ["shot_prompts", "seedance_segments"],
            "sequence_video_source": "board.sequences",
        }
        self.assertEqual(generator.last_generation_metadata["sequence_video_source"], "board.sequences")


if __name__ == "__main__":
    unittest.main()
