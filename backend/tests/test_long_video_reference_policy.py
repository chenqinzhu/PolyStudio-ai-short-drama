import unittest

from app.schemas.long_video import LongVideoProject
from app.services.long_video_reference_policy import (
    get_sequence_board_generation_references,
    get_sequence_video_generation_references,
    get_sequence_video_reference_metadata,
)


def _project(asset_overrides=None):
    assets = [
        {
            "asset_id": "global-board",
            "asset_type": "storyboard_board_image",
            "status": "ready",
            "url": "https://example.test/global-board.png",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        },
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
            "asset_id": "s02-board",
            "asset_type": "sequence_board_image",
            "status": "ready",
            "url": "https://example.test/s02-board.png",
            "related_sequence_id": "S02",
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
        {
            "asset_id": "c02-ref",
            "asset_type": "character_reference_image",
            "status": "ready",
            "url": "https://example.test/c02.png",
            "related_character_id": "C02",
            "created_at": "2026-01-01T00:02:00",
            "updated_at": "2026-01-01T00:02:00",
        },
        {
            "asset_id": "sc01-ref",
            "asset_type": "scene_reference_image",
            "status": "ready",
            "url": "https://example.test/sc01.png",
            "related_scene_id": "SC01",
            "created_at": "2026-01-01T00:03:00",
            "updated_at": "2026-01-01T00:03:00",
        },
        {
            "asset_id": "p01-ref",
            "asset_type": "prop_reference_image",
            "status": "ready",
            "url": "https://example.test/p01.png",
            "related_prop_id": "P01",
            "created_at": "2026-01-01T00:04:00",
            "updated_at": "2026-01-01T00:04:00",
        },
    ]
    if asset_overrides:
        assets = asset_overrides

    return LongVideoProject.model_validate({
        "project_id": "lv-test",
        "status": "sequence_board_images_confirmed",
        "user_prompt": "test",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "assets": assets,
        "board": {
            "project_info": {
                "project_title": "Test",
                "genre": "drama",
                "visual_style": "cinematic",
                "color_tone": "neutral",
                "rhythm_design": "fast",
                "target_feeling": "tense",
                "shot_count": 2,
                "character_count": 2,
                "scene_count": 1,
            },
            "characters": [],
            "scenes": [],
            "props": [],
            "sequences": [
                _sequence("S01", "C01", "SC01", "P01"),
                _sequence("S02", "C02", "SC01", None),
            ],
        },
    })


def _sequence(sequence_id, character_id, scene_id, prop_id):
    shot = {
        "shot_id": f"{sequence_id}-SH01",
        "sequence_id": sequence_id,
        "time_range": "0-15s",
        "start_sec": 0,
        "end_sec": 15,
        "duration_sec": 15,
        "shot_type": "action",
        "storyboard_image_description": "shot",
        "referenced_character_ids": [character_id],
        "referenced_scene_id": scene_id,
        "referenced_prop_ids": [prop_id] if prop_id else [],
        "camera_shot_size": "wide",
        "camera_movement": "push in",
        "screen_content": "screen",
        "character_action": "action",
        "emotion": "tense",
        "prompts": {
            "gpt_image_prompt": "image",
            "seedance_prompt": "video",
        },
    }
    return {
        "sequence_id": sequence_id,
        "title": sequence_id,
        "time_range": "0-15s",
        "start_sec": 0,
        "end_sec": 15,
        "duration_sec": 15,
        "story_purpose": "purpose",
        "shots": [shot],
    }


class LongVideoReferencePolicyTest(unittest.TestCase):
    def test_video_references_exclude_global_and_other_sequence_boards(self):
        refs = get_sequence_video_generation_references(_project(), "S01")
        urls = [item["url"] for item in refs]

        self.assertNotIn("https://example.test/global-board.png", urls)
        self.assertNotIn("https://example.test/s02-board.png", urls)

    def test_video_references_include_current_sequence_board_when_present(self):
        refs = get_sequence_video_generation_references(_project(), "S01")
        urls = [item["url"] for item in refs]

        self.assertIn("https://example.test/s01-board.png", urls)
        self.assertEqual(refs[0]["kind"], "current_sequence_storyboard_board")

    def test_sequence_board_references_may_include_global_board(self):
        refs = get_sequence_board_generation_references(_project(), "S01")
        urls = [item["url"] for item in refs]

        self.assertIn("https://example.test/global-board.png", urls)

    def test_old_assets_without_metadata_do_not_fail(self):
        refs = get_sequence_video_generation_references(_project(), "S01")
        metadata = get_sequence_video_reference_metadata(refs)

        self.assertEqual(metadata["reference_policy"], "sequence_video_v1")
        self.assertFalse(metadata["used_global_board_as_video_reference"])

    def test_missing_current_sequence_board_does_not_fallback_to_global(self):
        assets = [
            asset for asset in _project().assets
            if not (asset.asset_type == "sequence_board_image" and asset.related_sequence_id == "S01")
        ]
        refs = get_sequence_video_generation_references(_project([asset.model_dump(mode="json") for asset in assets]), "S01")
        urls = [item["url"] for item in refs]

        self.assertNotIn("https://example.test/s01-board.png", urls)
        self.assertNotIn("https://example.test/global-board.png", urls)


if __name__ == "__main__":
    unittest.main()
