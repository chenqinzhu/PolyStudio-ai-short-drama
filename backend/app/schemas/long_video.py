from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


ProjectStatus = Literal[
    "draft",
    "storyboard_ready",
    "storyboard_confirmed",
    "storyboard_board_image_generating",
    "storyboard_board_image_ready",
    "storyboard_board_image_confirmed",
    "visual_assets_generating",
    "visual_assets_ready",
    "visual_assets_confirmed",
    "sequence_board_images_generating",
    "sequence_board_images_ready",
    "sequence_board_images_confirmed",
    "assets_generating",
    "assets_ready",
    "segments_generating",
    "segments_ready",
    "composing",
    "completed",
    "failed",
]

AssetType = Literal[
    "character",
    "scene",
    "prop",
    "storyboard_image",
    "storyboard_board_image",
    "sequence_board_image",
    "character_reference_image",
    "scene_reference_image",
    "prop_reference_image",
    "video_segment",
    "final_video",
]

SegmentStatus = Literal[
    "pending",
    "generating",
    "ready",
    "failed",
    "skipped",
]

AssetStatus = Literal[
    "pending",
    "generating",
    "ready",
    "failed",
    "skipped",
]

GenerationMode = Literal[
    "text_to_image",
    "image_to_image",
    "text_to_video",
    "image_to_video",
    "start_end_frame_video",
    "video_concat",
]

ShotType = Literal[
    "action",
    "dialogue",
    "establishing",
    "reaction",
    "transition",
    "insert",
    "closeup",
    "environment",
]


class ProjectInfo(BaseModel):
    project_title: str
    total_duration: int = 90
    aspect_ratio: str = "16:9"
    genre: str
    visual_style: str
    color_tone: str
    rhythm_design: str
    target_feeling: str
    sequence_count: int = 6
    shot_count: int
    character_count: int
    scene_count: int
    constraints: List[str] = Field(default_factory=list)


class GeneratedAsset(BaseModel):
    asset_id: str
    asset_type: AssetType
    status: AssetStatus = "pending"
    url: Optional[str] = None
    local_path: Optional[str] = None
    source_prompt: str = ""
    generation_mode: Optional[GenerationMode] = None
    related_character_id: Optional[str] = None
    related_scene_id: Optional[str] = None
    related_prop_id: Optional[str] = None
    related_sequence_id: Optional[str] = None
    related_shot_id: Optional[str] = None
    related_segment_id: Optional[str] = None
    provider: str = ""
    model: Optional[str] = None
    task_id: Optional[str] = None
    metadata_json: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


class CharacterViewPrompt(BaseModel):
    front: str = ""
    side: str = ""
    back: str = ""
    close_up: str = ""
    natural_pose: str = ""
    action_pose: str = ""


class CharacterBible(BaseModel):
    character_id: str
    name: str = ""
    identity: str = ""
    appearance: str = ""
    face_features: str = ""
    body_shape: str = ""
    costume: str = ""
    costume_detail: str = ""
    hairstyle: str = ""
    weapon: str = ""
    signature_elements: List[str] = Field(default_factory=list)
    color_palette: str = ""
    personality: str = ""
    action_style: str = ""
    expression_style: str = ""
    consistency_rules: List[str] = Field(default_factory=list)
    multi_view_prompts: CharacterViewPrompt = Field(default_factory=CharacterViewPrompt)
    reference_image_urls: List[str] = Field(default_factory=list)


class SceneBible(BaseModel):
    scene_id: str
    name: str = ""
    scene_type: str = ""
    spatial_structure: str = ""
    time_of_day: str = ""
    weather_and_atmosphere: str = ""
    key_visual_elements: List[str] = Field(default_factory=list)
    lighting: str = ""
    color_palette: str = ""
    character_positioning: str = ""
    camera_movement_space: str = ""
    reusable_scene_prompt: str = ""
    reference_image_urls: List[str] = Field(default_factory=list)


class PropBible(BaseModel):
    prop_id: str
    name: str = ""
    owner_character_id: Optional[str] = None
    appearance: str = ""
    material: str = ""
    glow_or_effect_state: str = ""
    story_function: str = ""
    scale: str = ""
    silhouette: str = ""
    consistency_prompt: str = ""
    reference_image_urls: List[str] = Field(default_factory=list)


class ShotPrompt(BaseModel):
    gpt_image_prompt: str = ""
    seedance_prompt: str = ""
    negative_prompt: str = ""


class Shot(BaseModel):
    shot_id: str
    sequence_id: str
    time_range: str
    start_sec: float
    end_sec: float
    duration_sec: float
    shot_type: ShotType
    storyboard_image_description: str
    referenced_character_ids: List[str] = Field(default_factory=list)
    referenced_scene_id: Optional[str] = None
    referenced_prop_ids: List[str] = Field(default_factory=list)
    camera_shot_size: str
    camera_movement: str
    screen_content: str
    character_action: str
    emotion: str
    dialogue_or_subtitle: str = ""
    sound_effects: List[str] = Field(default_factory=list)
    lighting: str = ""
    transition: str = ""
    prompts: ShotPrompt = Field(default_factory=ShotPrompt)
    storyboard_image_url: Optional[str] = None
    notes: str = ""

    @model_validator(mode="after")
    def validate_time_values(self):
        if self.end_sec <= self.start_sec:
            raise ValueError("Shot end_sec must be greater than start_sec")

        expected_duration = self.end_sec - self.start_sec
        if abs(self.duration_sec - expected_duration) > 0.01:
            raise ValueError("Shot duration_sec must equal end_sec - start_sec within 0.01 seconds")

        return self


class SequenceBeat(BaseModel):
    beat_id: str = Field(..., description="Beat ID, e.g. B1")
    time_range: str = Field(..., description="Time range inside the 15s sequence, e.g. 0-2s")
    shot_size: str = Field(default="", description="Shot size")
    camera_movement: str = Field(default="", description="Camera movement")
    visual_action: str = Field(default="", description="Visual action in this beat")
    character_action: str = Field(default="", description="Character action in this beat")
    emotion: str = Field(default="", description="Emotion target")
    dialogue_or_subtitle: str = Field(default="", description="Dialogue or subtitle, empty if none")
    sfx: str = Field(default="", description="Sound effects")
    transition: str = Field(default="", description="Transition to next beat")
    video_prompt: str = Field(default="", description="Video generation prompt for this beat")


class Sequence(BaseModel):
    sequence_id: str
    title: str
    time_range: str
    start_sec: float
    end_sec: float
    duration_sec: float = 15
    story_purpose: str
    summary: str = ""
    opening_frame_description: str = ""
    ending_frame_description: str = ""
    continuity_from_previous: str = ""
    continuity_to_next: str = ""
    shots: List[Shot] = Field(default_factory=list)
    beats: List[SequenceBeat] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_time_range(self):
        if self.end_sec <= self.start_sec:
            raise ValueError("Sequence end_sec must be greater than start_sec")

        return self


class SeedanceSegmentPlan(BaseModel):
    segment_id: str
    time_range: str
    start_sec: float
    end_sec: float
    duration_sec: float
    included_shot_ids: List[str] = Field(default_factory=list)
    input_storyboard_image_urls: List[str] = Field(default_factory=list)
    first_frame_shot_id: Optional[str] = None
    last_frame_shot_id: Optional[str] = None
    generation_mode: GenerationMode = "image_to_video"
    seedance_prompt: str = ""
    transition_to_next: str = ""
    risk_notes: List[str] = Field(default_factory=list)
    output_video_url: Optional[str] = None
    status: SegmentStatus = "pending"

    def has_recommended_duration(self) -> bool:
        return 4 <= self.duration_sec <= 6


class BoardNotes(BaseModel):
    lighting_design: str = ""
    emotion_curve: str = ""
    art_style: str = ""
    audio_design: str = ""
    cinematography_design: str = ""
    continuity_rules: List[str] = Field(default_factory=list)


class DialogueCue(BaseModel):
    cue_id: str = Field(default="", description="Cue ID, e.g. C1")
    sequence_id: str = Field(default="", description="Related sequence ID, e.g. S01")
    beat_id: str = Field(default="", description="Related beat ID, e.g. B1, optional")
    time_range: str = Field(default="", description="Approximate time range, e.g. 0s-3s")
    cue_type: str = Field(
        default="",
        description="dialogue | narration | subtitle | inner_voice",
    )
    speaker: str = Field(default="", description="Speaker name, empty for narration/subtitle")
    text: str = Field(default="", description="Cue text")
    intent: str = Field(
        default="",
        description="Dramatic purpose, e.g. opening hook, reveal, climax choice",
    )
    emotion: str = Field(default="", description="Emotion of the cue")
    delivery_hint: str = Field(
        default="",
        description="Performance or subtitle style hint",
    )


class DramaCore(BaseModel):
    logline: str = Field(default="", description="一句话故事")
    genre: str = Field(default="", description="短剧类型/风格")
    core_conflict: str = Field(default="", description="核心冲突")
    character_relationship: str = Field(default="", description="主要人物关系")
    protagonist_goal: str = Field(default="", description="主角目标")
    antagonist_goal: str = Field(default="", description="对手/反派目标")
    hidden_truth: str = Field(default="", description="隐藏真相或剧情反转")
    emotional_arc: str = Field(default="", description="90秒情绪曲线")
    opening_hook: str = Field(default="", description="前3秒钩子")
    midpoint_turn: str = Field(default="", description="中段转折")
    climax_choice: str = Field(default="", description="高潮选择")
    ending_memory_point: str = Field(default="", description="结尾记忆点")
    key_lines: List[str] = Field(default_factory=list, description="关键台词")


class StoryboardBoard(BaseModel):
    project_info: ProjectInfo
    drama_core: Optional[DramaCore] = None
    dialogue_cues: List[DialogueCue] = Field(default_factory=list)
    characters: List[CharacterBible] = Field(default_factory=list)
    scenes: List[SceneBible] = Field(default_factory=list)
    props: List[PropBible] = Field(default_factory=list)
    sequences: List[Sequence] = Field(default_factory=list)
    seedance_segments: List[SeedanceSegmentPlan] = Field(default_factory=list)
    notes: BoardNotes = Field(default_factory=BoardNotes)


class StoryboardVersion(BaseModel):
    version: int
    board: StoryboardBoard
    change_summary: str = ""
    created_at: str = ""


class LongVideoProject(BaseModel):
    project_id: str
    status: ProjectStatus = "draft"
    user_prompt: str
    requested_total_duration: int = 90
    requested_aspect_ratio: str = "16:9"
    board: Optional[StoryboardBoard] = None
    versions: List[StoryboardVersion] = Field(default_factory=list)
    assets: List[GeneratedAsset] = Field(default_factory=list)
    created_at: str
    updated_at: str
    storyboard_confirmed_at: Optional[str] = None
    current_version: int = 0
    error_message: Optional[str] = None
    final_video_url: Optional[str] = None


class CreateLongVideoProjectRequest(BaseModel):
    prompt: str
    total_duration: int = 90
    aspect_ratio: str = "16:9"


class PrepareLongVideoProjectRequest(BaseModel):
    regenerate: bool = False
    user_requirements: Optional[str] = None


class LongVideoActionResponse(BaseModel):
    success: bool
    project_id: str
    status: ProjectStatus
    message: str
    data: Optional[Dict[str, Any]] = None
