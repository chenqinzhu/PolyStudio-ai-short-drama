import unittest

from app.schemas.long_video import LongVideoProject, StoryboardBoard
from app.services.long_video_service import LongVideoService
from app.services.long_video_storyboard_generator import (
    build_storyboard_asset_repair_prompt,
    build_storyboard_prompt,
    classify_quality_errors,
    normalize_storyboard_data,
    validate_storyboard_quality,
)


def _minimal_board_payload(asset_overrides=None):
    payload = {
        "project_info": {
            "project_title": "Asset Quality Test",
            "genre": "drama",
            "visual_style": "cinematic",
            "color_tone": "cool",
            "rhythm_design": "rising",
            "target_feeling": "tense",
            "shot_count": 6,
            "character_count": 2,
            "scene_count": 1,
        },
        "drama_core": {
            "logline": "A conflict escalates.",
            "core_conflict": "Hero must pass the rival.",
            "character_relationship": "Rivals",
            "emotional_arc": "Fear to resolve",
            "opening_hook": "The gate opens.",
            "ending_memory_point": "The sword breaks.",
            "key_lines": ["别挡路", "你终于来了", "剑断，人不退"],
        },
        "dialogue_cues": [
            {
                "cue_id": "D1",
                "sequence_id": "S01",
                "beat_id": "B1",
                "time_range": "0s-2s",
                "cue_type": "dialogue",
                "speaker": "Hero",
                "text": "别挡路",
                "intent": "opening hook",
                "emotion": "tense",
                "delivery_hint": "short",
            },
            {
                "cue_id": "D2",
                "sequence_id": "S03",
                "beat_id": "B3",
                "time_range": "6s-8s",
                "cue_type": "dialogue",
                "speaker": "Rival",
                "text": "你终于来了",
                "intent": "midpoint reveal",
                "emotion": "cold",
                "delivery_hint": "low",
            },
            {
                "cue_id": "D3",
                "sequence_id": "S05",
                "beat_id": "B6",
                "time_range": "10s-12s",
                "cue_type": "dialogue",
                "speaker": "Hero",
                "text": "剑断，人不退",
                "intent": "climax choice",
                "emotion": "resolved",
                "delivery_hint": "firm",
            },
            {
                "cue_id": "D4",
                "sequence_id": "S06",
                "beat_id": "B8",
                "time_range": "13s-15s",
                "cue_type": "subtitle",
                "speaker": "Hero",
                "text": "剑断，人不退",
                "intent": "ending memory",
                "emotion": "quiet",
                "delivery_hint": "end",
            },
        ],
        "characters": [
            {
                "character_id": "C01",
                "name": "Hero",
                "identity": "runner",
                "appearance": "sharp young fighter",
                "face_features": "angular face, focused eyes",
                "body_shape": "lean athletic build",
                "costume": "short layered coat",
                "costume_detail": "dark bracers and worn belt",
                "hairstyle": "half-tied black hair",
                "weapon": "blue silver sword",
                "signature_elements": ["worn scabbard", "blue sword line"],
                "color_palette": "white, dark blue, silver",
                "action_style": "fast direct movement",
                "expression_style": "restrained",
                "consistency_rules": ["keep same face", "keep sword silhouette"],
                "multi_view_prompts": {
                    "front": "front view",
                    "side": "side view",
                    "back": "back view",
                    "close_up": "face close-up",
                    "natural_pose": "standing pose",
                    "action_pose": "sword pose",
                },
            },
            {
                "character_id": "C02",
                "name": "Rival",
                "identity": "guard",
                "appearance": "stern fighter",
                "costume": "dark armor",
                "hairstyle": "short tied hair",
                "weapon": "black spear",
                "signature_elements": ["black spear", "red sash"],
                "color_palette": "black, red, iron",
                "consistency_rules": ["keep armor shape", "keep spear"],
            },
        ],
        "scenes": [
            {
                "scene_id": "SCE01",
                "name": "Gate",
                "scene_type": "courtyard gate",
                "spatial_structure": "gate entrance, central stone path, side pillars",
                "time_of_day": "night",
                "weather_and_atmosphere": "wind and dust",
                "key_visual_elements": ["gate", "stone path", "pillars"],
                "lighting": "cold side light",
                "color_palette": "blue gray, black, dust white",
                "character_positioning": "hero at entrance, rival in center",
                "camera_movement_space": "push-in along stone path, lateral tracking across pillars",
                "reusable_scene_prompt": "night courtyard gate with stone path and pillars",
            }
        ],
        "props": [
            {
                "prop_id": "P01",
                "name": "Hero Sword",
                "owner_character_id": "C01",
                "appearance": "long narrow sword with worn scabbard",
                "material": "silver metal and dark leather",
                "glow_or_effect_state": "normal dull silver, active blue edge glow",
                "story_function": "marks the hero choice",
                "scale": "one-handed long sword",
                "silhouette": "straight narrow blade",
                "consistency_prompt": "keep straight blade, worn scabbard, blue edge glow",
            },
            {
                "prop_id": "P02",
                "name": "Rival Spear",
                "appearance": "black spear with red cloth",
                "material": "iron and cloth",
                "glow_or_effect_state": "no glow, red cloth motion",
                "story_function": "blocks the path",
                "scale": "tall polearm",
                "silhouette": "long vertical spear",
                "consistency_prompt": "keep long spear and red cloth",
            },
        ],
        "sequences": [],
        "seedance_segments": [],
        "notes": {},
    }
    if asset_overrides:
        payload.update(asset_overrides)
    return payload


class LongVideoAssetDescriptionQualityTest(unittest.TestCase):
    def test_schema_parses_enhanced_asset_fields_and_old_missing_fields(self):
        board = StoryboardBoard.model_validate(_minimal_board_payload())
        self.assertEqual(board.characters[0].face_features, "angular face, focused eyes")
        self.assertEqual(board.characters[0].body_shape, "lean athletic build")
        self.assertEqual(board.characters[0].costume_detail, "dark bracers and worn belt")
        self.assertEqual(board.props[0].scale, "one-handed long sword")
        self.assertEqual(board.props[0].silhouette, "straight narrow blade")

        old_board = StoryboardBoard.model_validate(_minimal_board_payload({
            "characters": [{"character_id": "C01"}],
            "scenes": [{"scene_id": "SCE01"}],
            "props": [{"prop_id": "P01"}],
        }))
        self.assertEqual(old_board.characters[0].face_features, "")
        self.assertEqual(old_board.props[0].scale, "")

    def test_storyboard_prompt_requires_richer_asset_fields(self):
        prompt = build_storyboard_prompt("test story")
        self.assertIn("hairstyle", prompt)
        self.assertIn("weapon", prompt)
        self.assertIn("signature_elements", prompt)
        self.assertIn("color_palette", prompt)
        self.assertIn("consistency_rules", prompt)
        self.assertIn("key_visual_elements", prompt)
        self.assertIn("character_positioning", prompt)
        self.assertIn("camera_movement_space", prompt)
        self.assertIn("material", prompt)
        self.assertIn("glow_or_effect_state", prompt)
        self.assertIn("story_function", prompt)

    def test_normalize_aliases_without_default_creative_content(self):
        normalized = normalize_storyboard_data({
            "project_info": _minimal_board_payload()["project_info"],
            "characters": [{
                "character_id": "C01",
                "face": "narrow face",
                "body": "lean",
                "costume_details": "layered belt",
                "hair": "short hair",
                "palette": "black, white",
                "marks": ["scar", "ring"],
                "consistency": ["same scar", "same ring"],
            }],
            "scenes": [{
                "scene_id": "SCE01",
                "environment_type": "gate",
                "visual_elements": ["gate", "path", "pillar"],
                "camera_space": "push-in path",
                "reusable_prompt": "gate prompt",
            }],
            "props": [{
                "prop_id": "P01",
                "owner": "C01",
                "material_state": "silver",
                "effect_state": "blue glow",
                "function": "opens gate",
                "shape": "thin blade",
            }],
        })
        character = normalized["characters"][0]
        self.assertEqual(character["face_features"], "narrow face")
        self.assertEqual(character["body_shape"], "lean")
        self.assertEqual(character["costume_detail"], "layered belt")
        self.assertEqual(character["signature_elements"], ["scar", "ring"])
        self.assertNotEqual(character.get("name"), "角色")
        scene = normalized["scenes"][0]
        self.assertEqual(scene["scene_type"], "gate")
        self.assertEqual(scene["key_visual_elements"], ["gate", "path", "pillar"])
        self.assertNotEqual(scene.get("name"), "场景")
        prop = normalized["props"][0]
        self.assertEqual(prop["owner_character_id"], "C01")
        self.assertEqual(prop["material"], "silver")
        self.assertEqual(prop["silhouette"], "thin blade")
        self.assertNotEqual(prop.get("name"), "道具")

    def test_normalize_color_palette_list_and_multi_view_prompt_string(self):
        normalized = normalize_storyboard_data(_minimal_board_payload({
            "characters": [{
                "character_id": "C01",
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
            }],
            "scenes": [{
                "scene_id": "SCE01",
                "spatial_structure": "existing space",
                "color_palette": ["木色", "青灰", "白色", "绿色"],
            }],
            "props": [{
                "prop_id": "P01",
                "color_palette": ["银白", "冷蓝"],
            }],
        }))

        character = normalized["characters"][0]
        self.assertEqual(character["color_palette"], "藏青、棕褐、木色、大红")
        self.assertEqual(character["multi_view_prompts"]["front"], "正脸站着手握木剑笑")
        self.assertEqual(character["multi_view_prompts"]["side"], "侧脸跑跳动作")
        self.assertEqual(character["multi_view_prompts"]["back"], "背后看腰侧火药包")
        self.assertEqual(character["multi_view_prompts"]["close_up"], "握剑的手")
        self.assertEqual(character["multi_view_prompts"]["natural_pose"], "靠在客栈柱子上")
        self.assertEqual(character["multi_view_prompts"]["action_pose"], "挥剑挡暗器动作")
        self.assertEqual(normalized["scenes"][0]["color_palette"], "木色、青灰、白色、绿色")
        self.assertEqual(normalized["props"][0]["color_palette"], "银白、冷蓝")

        board = StoryboardBoard.model_validate(normalized)
        self.assertEqual(board.characters[0].color_palette, "藏青、棕褐、木色、大红")
        self.assertEqual(board.characters[0].multi_view_prompts.action_pose, "挥剑挡暗器动作")
        self.assertEqual(board.scenes[0].color_palette, "木色、青灰、白色、绿色")

    def test_unparseable_multi_view_prompt_string_goes_to_natural_pose(self):
        normalized = normalize_storyboard_data(_minimal_board_payload({
            "characters": [{
                "character_id": "C01",
                "appearance": "existing appearance",
                "costume": "existing costume",
                "multi_view_prompts": "一段没有视角标签的现有角色参考描述",
            }],
        }))

        prompts = normalized["characters"][0]["multi_view_prompts"]
        self.assertEqual(prompts["natural_pose"], "一段没有视角标签的现有角色参考描述")
        self.assertEqual(prompts["front"], "")
        self.assertEqual(prompts["side"], "")
        board = StoryboardBoard.model_validate(normalized)
        self.assertEqual(board.characters[0].multi_view_prompts.natural_pose, "一段没有视角标签的现有角色参考描述")

    def test_quality_validation_marks_empty_asset_fields_recoverable(self):
        board = StoryboardBoard.model_validate(_minimal_board_payload({
            "characters": [{"character_id": "C01"}, {"character_id": "C02"}],
            "scenes": [{"scene_id": "SCE01"}],
            "props": [{"prop_id": "P01"}, {"prop_id": "P02"}],
        }))
        errors = validate_storyboard_quality(board)
        classified = classify_quality_errors(errors)
        self.assertTrue(any("characters[C01].appearance: empty" in error for error in errors))
        self.assertTrue(any("scenes[SCE01].key_visual_elements" in error for error in errors))
        self.assertTrue(any("props[P01].material: empty" in error for error in errors))
        self.assertTrue(classified["recoverable_errors"])

    def test_asset_repair_prompt_restricts_llm_to_asset_enrichment(self):
        board = StoryboardBoard.model_validate(_minimal_board_payload())
        prompt = build_storyboard_asset_repair_prompt(board, ["characters[C01].hairstyle: empty"])
        self.assertIn("Fill missing production asset details for characters, scenes, and props.", prompt)
        self.assertIn("Do not change IDs.", prompt)
        self.assertIn("Do not change story structure.", prompt)
        self.assertIn("Only enrich empty or weak asset fields.", prompt)

    def test_reference_prompts_use_enhanced_fields_and_skip_empty_labels(self):
        board = StoryboardBoard.model_validate(_minimal_board_payload())
        project = LongVideoProject.model_validate({
            "project_id": "lv-asset-test",
            "status": "storyboard_confirmed",
            "user_prompt": "test",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "board": board.model_dump(mode="json"),
        })
        service = LongVideoService()
        character_prompt = service.build_character_reference_image_prompt(project, board.characters[0])
        scene_prompt = service.build_scene_reference_image_prompt(project, board.scenes[0])
        prop_prompt = service.build_prop_reference_image_prompt(project, board.props[0])

        self.assertIn("Face features: angular face, focused eyes", character_prompt)
        self.assertIn("Body shape: lean athletic build", character_prompt)
        self.assertIn("Costume detail: dark bracers and worn belt", character_prompt)
        self.assertIn("Front view prompt: front view", character_prompt)
        self.assertIn("Reusable scene prompt: night courtyard gate", scene_prompt)
        self.assertIn("Color palette: blue gray", scene_prompt)
        self.assertIn("Scale: one-handed long sword", prop_prompt)
        self.assertIn("Silhouette: straight narrow blade", prop_prompt)
        self.assertNotIn("Owner character ID: none", prop_prompt)


if __name__ == "__main__":
    unittest.main()
