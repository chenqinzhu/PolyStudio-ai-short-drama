"""
Agent服务 - 处理LangGraph Agent的流式输出
"""
import json
import os
import logging
from typing import List, Dict, Any, AsyncGenerator, Optional
from langgraph.prebuilt import create_react_agent
from app.services.stream_processor import StreamProcessor
from app.services.prompt import get_full_prompt
from app.services import skill_service
from app.tools.image_generation_tool import generate_image_tool, edit_image_tool
from app.services.image_generation_service import get_image_generation_provider
from app.tools.model_3d_generation import generate_3d_model_tool
from app.tools.volcano_video_generation import generate_volcano_video_tool
from app.tools.video_concatenation import concatenate_videos_tool
from app.tools.virtual_anchor_generation import detect_face_tool, generate_virtual_anchor_tool
from app.tools.qwen_tts import qwen_voice_design_tool, qwen_voice_cloning_tool
from app.tools.audio_mixing import concatenate_audio_tool, select_bgm_tool, mix_audio_with_bgm_tool
from app.tools.qwen_omni_understanding import qwen_omni_understand_tool
from app.tools.skill_tools import read_skill_file_tool, list_skill_dir_tool, init_skill_tool, write_skill_file_tool, delete_skill_file_tool
from app.tools.workspace_tools import write_memory
from app.tools.long_video_tools import (
    confirm_latest_long_video_visual_assets_tool,
    confirm_latest_storyboard_board_image_tool,
    confirm_latest_long_video_storyboard_tool,
    confirm_latest_long_video_sequence_board_images_tool,
    confirm_long_video_storyboard_tool,
    compose_long_video_final_video_tool,
    create_long_video_project_tool,
    generate_long_video_sequence_board_images_tool,
    generate_long_video_video_segments_tool,
    generate_long_video_visual_assets_tool,
    generate_long_video_storyboard_board_image_tool,
    generate_long_video_sequence_board_prompts_tool,
    generate_long_video_storyboard_board_prompt_tool,
    get_long_video_storyboard_markdown_tool,
    prepare_long_video_project_tool,
    recover_long_video_video_segment_tool,
    recover_long_video_video_segments_tool,
)
from app.llm.factory import create_llm
from app.services import workspace_service
from app.services.long_video_style_policy import build_long_video_style_agent_rules

# 使用统一的日志配置
logger = logging.getLogger(__name__)

LONG_VIDEO_AGENT_RULES = (
    """
<long-video 短剧工具>
long-video project_id 必须使用以 lv- 开头的 ID（如 lv-1779173669652）。
不要把 canvas_id、普通 project_id、proj_ 开头 ID 当作 long-video project_id。

当用户明确提出 90s 短剧、长视频、AI 漫剧、分镜故事版、Seedance 短剧、生成剧情视频 等需求时：
1. 调用 create_long_video_project 创建项目
2. 调用 prepare_long_video_project 生成分镜总板（可传入 user_requirements）
3. 调用 get_long_video_storyboard_markdown 获取 Markdown，将分镜总板展示给用户
4. 询问用户是否确认进入分镜图生成阶段；用户确认前不要调用图片生成、视频生成、拼接等工具

当用户在看到分镜总板后回复「确认 / 确认生成 / 开始 / 进入分镜图生成阶段」时：
- 优先调用 confirm_latest_long_video_storyboard（无需 project_id）
- 确认成功后，调用 generate_long_video_visual_assets 生成角色、场景、道具基础视觉资产
- 基础视觉资产生成完成后，必须停下来让用户确认角色、场景、道具参考图
- 不允许在基础视觉资产确认前直接生成 90s 总导演视觉母板图，除非用户明确要求跳过基础资产或项目是旧状态
- 回复类似：「基础视觉资产已生成，请确认角色、场景、道具参考图。确认后我会生成 90s 总导演视觉母板图。」
- 不要重新 create_long_video_project
- 不要重新 prepare_long_video_project
- 不要说「从第一个镜头开始生成」或逐 Shot 生成分镜图

分镜图生成规划：
1. 文本 StoryboardBoard 确认后：confirm_latest_long_video_storyboard
2. 生成基础视觉资产：generate_long_video_visual_assets
3. 用户确认基础视觉资产后：confirm_latest_long_video_visual_assets
4. 生成 1 张 90s 总导演视觉母板图：generate_long_video_storyboard_board_image
5. 90s 视觉母板图生成成功后项目进入 storyboard_board_image_ready，必须等待用户确认总图
6. 用户确认 90s 总图后，调用 confirm_latest_storyboard_board_image
7. 确认成功后，调用 generate_long_video_sequence_board_images 生成 6 张 15s Sequence 分镜板图
8. 6 张 Sequence 分镜板图生成完成后，必须停下来等待用户确认
9. 只有状态为 sequence_board_images_confirmed 后，才允许进入 Seedance 视频生成阶段
10. Seedance 后续输入的是 sequence_board_image（15s Sequence 分镜板图），不是单 Shot 分镜图
11. 不要新增或调用逐 Shot 分镜图生成工具

long-video 图片生成边界：
- long-video 基础视觉资产只能通过 generate_long_video_visual_assets 工具生成
- long-video 总导演分镜故事板图只能通过 generate_long_video_storyboard_board_image 工具生成
- long-video 15s Sequence 分镜板图只能通过 generate_long_video_sequence_board_images 工具生成
- 如果 generate_long_video_visual_assets、generate_long_video_storyboard_board_image 或 generate_long_video_sequence_board_images 返回错误，不要直接调用 generate_image / edit_image 重试
- 不要手写或改写一个简化 prompt 去调用 generate_image / edit_image
- 应直接告知用户当前 long-video 专用图像生成失败，并建议检查 prompt 长度、图片供应商限制或稍后重试
- 普通图片生成才使用 generate_image；long-video 工作流图片生成必须走 long-video 工具

当用户在基础视觉资产 ready 后回复「确认 / 这些可以 / 继续生成总图」时：
- 优先调用 confirm_latest_long_video_visual_assets（无需 project_id）
- 确认成功后，才调用 generate_long_video_storyboard_board_image 生成 90s 总导演视觉母板图
- 90s 总图此后定位为 visual master board / 视觉母板，不再强行承载完整执行级导演分镜
- 90s 总导演视觉母板图用于统一角色、场景、道具、色彩、光线、空间方向和 6 个 Sequence 的视觉连续性
- 详细 B1-B5、景别、运镜、动作、音效、字幕、视频 cue 留到 15s Sequence 分镜板图阶段
- 禁止绕过 generate_long_video_visual_assets 直接生成 90s 总图，除非项目是旧状态或用户明确要求跳过基础资产

当用户在 90s 总导演分镜故事板图 ready 后回复「确认 / 这张可以 / 继续生成 Sequence」时：
- 优先调用 confirm_latest_storyboard_board_image（无需 project_id）
- 确认成功后，立即调用 generate_long_video_sequence_board_images 生成 6 张 15s Sequence 分镜板图
- 默认生成 Sequence 图时不要传 force
- 用户明确要求「重新生成 / 重做 / 不满意 / 重生某个 Sequence」时，才传 force=True
- 如果用户指定 S04，只传 sequence_ids=["S04"]；如果指定多个 Sequence，按用户指定列表传入
- 如果工具返回 markdown，必须原样展示 markdown 中的 6 张真实图片
- 必须展示工具返回的 sequence_board_image URL，不要替换成纯文字概览或表格
- 如果工具返回 error 或 sequence_board_images 数量不足 6，必须说明失败或未完成，不要声称已生成
- 6 张 Sequence 分镜板图生成完成后必须停下来，让用户确认 Sequence 图
- 禁止未确认总板图就生成 Sequence 分镜板图
- 禁止直接跳到 Seedance 或视频拼接
- 禁止失败后绕过 long-video 工具直接调用 edit_image 或 generate_image
- The assistant must display the actual sequence_board_image URLs returned by the tool.
- Do not replace image results with a text-only overview.
- Do not proceed to Seedance until the user confirms the actual images.

当用户在 6 张 15s Sequence 分镜板图 ready 后回复「确认 / 这些可以 / 进入视频生成」时：
- 优先调用 confirm_latest_long_video_sequence_board_images（无需 project_id）
- 确认成功后，项目进入 sequence_board_images_confirmed，之后调用 generate_long_video_video_segments 生成 6 个 15s 视频片段
- 用户确认 Sequence 图前，禁止调用 Seedance，禁止拼接视频
- 视频片段生成必须使用 generate_long_video_video_segments，不要直接调用底层 tokenhub/volcano Seedance 工具
- 生成完成后必须展示工具返回的真实 video_urls，不要只返回纯文字概览
- 如果不足 6 段，不得进入拼接阶段，不要调用 concatenate_videos
- 如果用户说任务已经 completed、日志里有 task_id、已经扣费/已经生成、不想重跑，必须优先调用 recover_long_video_video_segment 或 recover_long_video_video_segments
- 恢复工具只查询已有 task_id 并写回 video_segment asset，禁止为恢复场景重新调用 generate_long_video_video_segments

当用户说「合并视频 / 拼接视频 / 生成最终视频 / 收口 90s 长视频 / 把 S01-S06 合成一个视频」时：
- 必须调用 compose_long_video_final_video，不要直接调用通用 concatenate_videos_tool
- long-video 项目必须走 compose_long_video_final_video，这样才能写回 final_video asset 和 project.status
- 如果 ready video_segment 不足 6 个，提示缺少哪些 Sequence
- 如果 6 个齐全，执行 compose_long_video_final_video
- 如果已有 final_video，force=False 返回已有结果
- 用户说重新合成/重新拼接时，使用 force=True
- 只有用户明确提供了一组任意视频 URL、且不是 long-video 项目收口时，才可以直接调用通用 concatenate_videos_tool

若已知正确的 lv- 开头 project_id，也可调用 confirm_long_video_storyboard。
若 video-creator 等 Skill 已加载，以其工作流为准，本规则仅补充上述工具调用顺序。

"""
    + build_long_video_style_agent_rules()
    + """
</long-video 短剧工具>
"""
)

def _build_image_generation_rules() -> str:
    provider = get_image_generation_provider()
    return (
        "<图片生成>\n"
        f"当前默认图片生成供应商：{provider}\n"
        "1. 文生图必须调用 generate_image。\n"
        "2. 图生图 / 图片编辑必须调用 edit_image。\n"
        "3. Agent 不允许指定 provider，generate_image / edit_image 工具没有 provider 参数。\n"
        "4. 图片供应商只由 IMAGE_GENERATION_PROVIDER 配置决定，不要直接调用 provider 专属图片工具。\n"
        "5. 如果 generate_image / edit_image 返回错误，不要尝试切换 provider。\n"
        "6. 不要在失败后改用 volcano / linya / modelhub 或其他 provider 重试。\n"
        "7. 失败时直接告知用户当前配置的图片生成服务失败，并给出错误摘要。\n"
        "8. provider=linya 时：\n"
        "   - generate_image 与 edit_image 均使用 GPT-Image-2\n"
        "   - edit_image 通过 image 参数传入 1-16 张参考图\n"
        "   - 未指定 aspect_ratio 时默认 16:9；未指定 resolution 时默认 4K\n"
        "   - aspect_ratio 为 1:1 或 auto 时自动使用 1K（接口限制）\n"
        "9. provider=modelhub 时：\n"
        "   - generate_image 使用 /v1/images/generations，edit_image 使用 /v1/images/edits\n"
        "   - 模型为 gpt-image-2，默认 response_format=b64_json 并保存到 /storage/images/\n"
        "   - 16:9 的 4K 映射为 3840x2160，9:16 映射为 1152x2048，1:1 映射为 2048x2048\n"
        "10. 临时 URL 会立即下载保存到 /storage/images/，勿只保存临时链接。\n"
        "11. 错误回复示例：当前配置的图片生成服务 "
        f"{provider} 返回错误，图片生成失败。请稍后重试或检查供应商服务状态 / API 配置。\n"
        "12. 不要说：我切换到火山引擎重新生成。\n"
        "</图片生成>"
    )


def create_agent():
    """创建LangGraph Agent"""
    # 使用 LLM 工厂创建模型实例（默认使用火山引擎）
    model = create_llm()

    # 创建工具列表
    tools = [
        generate_image_tool,
        edit_image_tool,
        generate_3d_model_tool,
        generate_volcano_video_tool,
        concatenate_videos_tool,
        detect_face_tool,
        generate_virtual_anchor_tool,
        # Qwen-TTS工具
        qwen_voice_design_tool,
        qwen_voice_cloning_tool,
        # 音频混音工具
        concatenate_audio_tool,
        select_bgm_tool,
        mix_audio_with_bgm_tool,
        # Qwen3-Omni 多模态理解工具
        qwen_omni_understand_tool,
        # Skill 文件读取工具（Progressive Loading）
        read_skill_file_tool,
        list_skill_dir_tool,
        # Skill 创建工具（skill-creator 工作流支持）
        init_skill_tool,
        write_skill_file_tool,
        delete_skill_file_tool,
        # Workspace 记忆写入工具
        write_memory,
        # Long-video / 90s AI 短剧
        create_long_video_project_tool,
        prepare_long_video_project_tool,
        get_long_video_storyboard_markdown_tool,
        confirm_long_video_storyboard_tool,
        confirm_latest_long_video_storyboard_tool,
        generate_long_video_visual_assets_tool,
        confirm_latest_long_video_visual_assets_tool,
        confirm_latest_storyboard_board_image_tool,
        generate_long_video_storyboard_board_image_tool,
        generate_long_video_sequence_board_images_tool,
        confirm_latest_long_video_sequence_board_images_tool,
        generate_long_video_video_segments_tool,
        compose_long_video_final_video_tool,
        recover_long_video_video_segment_tool,
        recover_long_video_video_segments_tool,
        generate_long_video_storyboard_board_prompt_tool,
        generate_long_video_sequence_board_prompts_tool,
    ]
    logger.info(f"🛠️  注册工具: {[tool.name for tool in tools]}")

    # 动态生成工具列表描述
    tool_descriptions = []
    for tool in tools:
        tool_descriptions.append(f"- {tool.name}: {tool.description}")
    tools_list_text = (
        "\n".join(tool_descriptions)
        + "\n"
        + _build_image_generation_rules()
        + "\n"
        + LONG_VIDEO_AGENT_RULES.strip()
    )

    # 使用prompt模块生成完整提示词
    skills_context = skill_service.get_skills_context()
    workspace_context = workspace_service.get_workspace_context()
    full_prompt = get_full_prompt(
        tools_list_text=tools_list_text,
        skills_context=skills_context,
        workspace_context=workspace_context,
    )

    # 创建Agent
    agent = create_react_agent(
        name="polystudio_multimodal_agent",
        model=model,
        tools=tools,
        prompt=full_prompt
    )
    
    logger.info("✅ Agent创建成功")
    return agent


async def process_chat_stream(
    messages: List[Dict[str, Any]],
    session_id: Optional[str] = None
) -> AsyncGenerator[str, None]:
    """
    处理聊天流式响应
    
    Args:
        messages: 消息历史
        session_id: 会话ID
    
    Yields:
        SSE格式的事件流
    """
    try:
        logger.info(f"💬 收到聊天请求: session_id={session_id}, messages_count={len(messages)}")
        
        # 创建Agent（在 langgraph 1.0.0 中，create_react_agent 返回的对象已经是编译后的）
        agent = create_agent()

        # 创建流处理器
        processor = StreamProcessor(session_id)

        # 处理流式响应
        async for event in processor.process_stream(agent, messages):
            try:
                yield event
            except (GeneratorExit, StopAsyncIteration, ConnectionError, BrokenPipeError, OSError) as e:
                # 客户端断开连接
                logger.info(f"⚠️ 客户端断开连接: {type(e).__name__}: {str(e)}")
                raise  # 重新抛出，让上层处理
            except Exception as e:
                # 其他异常，记录并继续
                logger.warning(f"⚠️ 发送事件时出错: {type(e).__name__}: {str(e)}")
                raise

    except (GeneratorExit, StopAsyncIteration, ConnectionError, BrokenPipeError, OSError) as e:
        # 客户端断开连接，这是正常情况，不需要记录为错误
        logger.info(f"ℹ️ 客户端断开连接，停止流式响应: {type(e).__name__}")
        # 不发送错误事件，因为客户端已经断开
        return
    except Exception as e:
        import traceback
        logger.error(f"❌ 处理聊天流时出错: {str(e)}")
        logger.error(traceback.format_exc())
        try:
            # 尝试发送错误事件（如果客户端还在）
            error_event = {
                "type": "error",
                "error": str(e)
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except:
            # 如果发送失败（客户端已断开），忽略
            pass
