import inspect
import sys
import types
import unittest


def _install_long_video_service_stubs():
    image_module = types.ModuleType("app.services.image_generation_service")
    image_module.edit_image = lambda *args, **kwargs: {}
    image_module.generate_image = lambda *args, **kwargs: {}
    image_module.get_image_generation_provider = lambda: "stub"
    sys.modules.setdefault("app.services.image_generation_service", image_module)

    concat_module = types.ModuleType("app.tools.video_concatenation")
    concat_module.concatenate_videos = lambda *args, **kwargs: {}
    sys.modules.setdefault("app.tools.video_concatenation", concat_module)

    seedance_module = types.ModuleType("app.tools.tokenhub_seedance_generation")
    seedance_module.FAILED_STATUSES = {"failed"}
    seedance_module.RUNNING_STATUSES = {"running"}
    seedance_module.SUCCESS_STATUSES = {"succeeded"}
    seedance_module.classify_tokenhub_error = lambda *args, **kwargs: "unknown"
    seedance_module.extract_tokenhub_last_frame_url = lambda *args, **kwargs: None
    seedance_module.extract_tokenhub_video_url = lambda *args, **kwargs: None
    seedance_module.generate_tokenhub_seedance_video = lambda *args, **kwargs: {}
    seedance_module.get_tokenhub_seedance_config = lambda *args, **kwargs: None
    seedance_module.get_tokenhub_seedance_video_task = lambda *args, **kwargs: {}
    seedance_module.normalize_tokenhub_input_mode = lambda value=None: value or "reference_only"
    seedance_module.normalize_tokenhub_status = lambda value=None: value or ""
    sys.modules.setdefault("app.tools.tokenhub_seedance_generation", seedance_module)


_install_long_video_service_stubs()

from app.schemas.long_video import LongVideoProject  # noqa: E402
from app.services.long_video_service import LongVideoService  # noqa: E402


def _beat(index: int) -> dict:
    return {
        "beat_id": f"B{index}",
        "time_range": f"{index - 1}s-{index + 1}s",
        "shot_size": f"shot-size-{index}",
        "camera_movement": f"camera-move-{index}",
        "visual_action": f"visual-action-{index}",
        "character_action": f"character-action-{index}",
        "emotion": f"emotion-{index}",
    }


def _sequence(index: int) -> dict:
    sequence_id = f"S{index:02d}"
    return {
        "sequence_id": sequence_id,
        "title": f"Sequence {index}",
        "time_range": f"{(index - 1) * 15}-{index * 15}s",
        "start_sec": (index - 1) * 15,
        "end_sec": index * 15,
        "duration_sec": 15,
        "story_purpose": f"purpose-{sequence_id}",
        "summary": f"summary-{sequence_id}",
        "opening_frame_description": f"opening-{sequence_id}",
        "ending_frame_description": f"ending-{sequence_id}",
        "continuity_from_previous": f"from-previous-{sequence_id}",
        "continuity_to_next": f"to-next-{sequence_id}",
        "beats": [_beat(i) for i in range(1, 6)],
    }


def _project(enhanced_assets: bool = True) -> LongVideoProject:
    character = {
        "character_id": "C01",
        "name": "Hero",
        "identity": "lead",
        "appearance": "appearance-anchor",
        "costume": "costume-anchor",
    }
    scene = {
        "scene_id": "SC01",
        "name": "Gate",
        "spatial_structure": "spatial-structure-anchor",
    }
    prop = {
        "prop_id": "P01",
        "name": "Sword",
        "appearance": "prop-appearance-anchor",
    }
    if enhanced_assets:
        character.update({
            "face_features": "face-features-anchor",
            "body_shape": "body-shape-anchor",
            "costume_detail": "costume-detail-anchor",
            "hairstyle": "hairstyle-anchor",
            "weapon": "weapon-anchor",
            "signature_elements": ["signature-anchor-a", "signature-anchor-b"],
            "color_palette": "palette-anchor",
            "action_style": "action-style-anchor",
            "expression_style": "expression-style-anchor",
            "consistency_rules": ["consistency-anchor-a", "consistency-anchor-b"],
            "multi_view_prompts": {
                "front": "front-anchor",
                "side": "side-anchor",
                "back": "back-anchor",
                "close_up": "close-up-anchor",
                "natural_pose": "natural-pose-anchor",
                "action_pose": "action-pose-anchor",
            },
        })
        scene.update({
            "scene_type": "scene-type-anchor",
            "time_of_day": "time-anchor",
            "weather_and_atmosphere": "weather-anchor",
            "key_visual_elements": ["scene-element-a", "scene-element-b", "scene-element-c"],
            "lighting": "lighting-anchor",
            "color_palette": "scene-palette-anchor",
            "character_positioning": "positioning-anchor",
            "camera_movement_space": "camera-space-anchor",
            "reusable_scene_prompt": "reusable-scene-prompt-anchor",
        })
        prop.update({
            "owner_character_id": "C01",
            "material": "material-anchor",
            "glow_or_effect_state": "glow-anchor",
            "story_function": "story-function-anchor",
            "scale": "scale-anchor",
            "silhouette": "silhouette-anchor",
            "consistency_prompt": "prop-consistency-anchor",
        })

    return LongVideoProject.model_validate({
        "project_id": "lv-master-v2",
        "status": "visual_assets_confirmed",
        "user_prompt": "test",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "board": {
            "project_info": {
                "project_title": "Visual Master V2 Test",
                "genre": "fantasy",
                "visual_style": "user specified style",
                "color_tone": "warm to cool",
                "rhythm_design": "rising",
                "target_feeling": "wonder",
                "shot_count": 0,
                "character_count": 1,
                "scene_count": 1,
            },
            "drama_core": {"logline": "Existing logline."},
            "characters": [character],
            "scenes": [scene],
            "props": [prop],
            "sequences": [_sequence(i) for i in range(1, 7)],
            "notes": {
                "lighting_design": "lighting-note",
                "emotion_curve": "emotion-note",
                "cinematography_design": "camera-note",
                "audio_design": "audio-note",
                "continuity_rules": ["continuity-note"],
            },
        },
    })


class VisualMasterBoardPromptV2Test(unittest.TestCase):
    def test_master_board_prompt_is_sequence_first_director_board(self):
        prompt = LongVideoService().build_storyboard_board_image_api_prompt(_project())
        lower = prompt.lower()

        self.assertIn("sequence-first director storyboard master board", lower)
        self.assertIn("the board must focus on s01-s06 story sequence visuals", lower)
        self.assertIn("hidden visual anchors", lower)
        self.assertIn("4k/8k-level visual detail", lower)

    def test_master_board_prompt_prioritizes_sequences_and_removes_visible_asset_panels(self):
        prompt = LongVideoService().build_storyboard_board_image_api_prompt(_project())
        lower = prompt.lower()

        self.assertIn("80%-90% s01-s06 sequence overview", lower)
        self.assertIn("no visible asset panels", lower)
        self.assertIn("character anchor strip", lower)
        self.assertIn("scene anchor strip", lower)
        self.assertIn("prop anchor strip", lower)
        self.assertIn("visual asset anchor strip", lower)
        self.assertIn("do not display as separate asset panels", lower)
        self.assertIn("integrate them naturally into s01-s06 story keyframes", lower)
        self.assertIn("header summary strip", lower)
        self.assertIn("color palette", lower)
        self.assertIn("emotional arc", lower)
        self.assertIn("s01-s06 sequence overview", lower)
        self.assertIn("1 large cinematic keyframe occupying 75%-85%", lower)
        self.assertIn("director notes strip", lower)
        self.assertIn("visual & light", lower)
        self.assertIn("motion story", lower)
        self.assertIn("camera language", lower)
        self.assertIn("sound design", lower)
        self.assertIn("prop continuity", lower)

    def test_master_board_prompt_uses_enhanced_asset_fields(self):
        prompt = LongVideoService().build_storyboard_board_image_api_prompt(_project())

        for value in (
            "face-features-anchor",
            "costume-detail-anchor",
            "hairstyle-anchor",
            "signature-anchor-a",
            "consistency-anchor-a",
            "spatial-structure-anchor",
            "scene-element-a",
            "lighting-anchor",
            "reusable-scene-prompt-anchor",
            "material-anchor",
            "glow-anchor",
            "prop-consistency-anchor",
        ):
            self.assertIn(value, prompt)

    def test_master_board_prompt_uses_six_sequence_overview_and_limits_beats(self):
        prompt = LongVideoService().build_storyboard_board_image_api_prompt(_project())

        for sequence_id in ("S01", "S02", "S03", "S04", "S05", "S06"):
            self.assertIn(f"{sequence_id} visual keyframe", prompt)
        self.assertIn("visual-action-1", prompt)
        self.assertIn("visual-action-3", prompt)
        self.assertIn("visual-action-5", prompt)
        self.assertNotIn("visual-action-2", prompt)
        self.assertNotIn("visual-action-4", prompt)

    def test_negative_policy_is_compact_and_legacy_project_does_not_fail(self):
        prompt = LongVideoService().build_storyboard_board_image_api_prompt(_project(enhanced_assets=False))
        lower = prompt.lower()

        self.assertIn("avoid: visible character reference panels", lower)
        self.assertIn("visible scene reference panels", lower)
        self.assertIn("visible prop reference panels", lower)
        self.assertIn("asset anchor strip", lower)
        self.assertIn("character model sheet", lower)
        self.assertIn("scene design sheet", lower)
        self.assertIn("prop sheet", lower)
        self.assertIn("clean visual board layout", lower)
        self.assertIn("thin dividers", lower)
        self.assertIn("structured visual board", lower)
        self.assertLessEqual(lower.count("powerpoint slide"), 2)
        self.assertLessEqual(lower.count("spreadsheet"), 3)
        self.assertIn("S06 visual keyframe", prompt)

    def test_metadata_policy_is_written_for_master_board_assets(self):
        source = inspect.getsource(LongVideoService.generate_storyboard_board_image)

        self.assertIn('"prompt_policy": "visual_master_board_v2_3"', source)
        self.assertIn('"board_prompt_style": "sequence_first_no_visible_asset_panels"', source)
        self.assertIn('"sequence_area_priority": "80_90_percent"', source)
        self.assertIn('"visible_asset_panels": False', source)
        self.assertIn('"uses_references_as_hidden_anchors": True', source)
        self.assertIn('"includes_sequence_overview": True', source)
        self.assertIn('"includes_director_notes_strip": True', source)


if __name__ == "__main__":
    unittest.main()
