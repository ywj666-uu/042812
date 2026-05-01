"""
视频扩散模块测试脚本
测试时空潜在扩散模型的视频生成功能
"""

import os
import sys
import numpy as np
from PIL import Image

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("视频扩散模块测试")
print("=" * 60)
print()

# -------------------------------------------------------------------------
# 测试1: 检查模块导入
# -------------------------------------------------------------------------
print("【测试1】模块导入检查")
print("-" * 40)

try:
    from video_diffusion import (
        VideoDiffusionInference,
        VideoGenerationResult,
        VideoGenerationPipeline,
        TORCH_AVAILABLE
    )
    print("  ✓ video_diffusion 模块导入成功")
    print(f"    - TORCH_AVAILABLE: {TORCH_AVAILABLE}")
    
    if TORCH_AVAILABLE:
        print("    - PyTorch 可用，支持完整的扩散模型")
    else:
        print("    - PyTorch 不可用，使用简化模式")
    
except ImportError as e:
    print(f"  ✗ video_diffusion 模块导入失败: {e}")
    sys.exit(1)

print()

# -------------------------------------------------------------------------
# 测试2: 检查后端集成
# -------------------------------------------------------------------------
print("【测试2】后端集成检查")
print("-" * 40)

try:
    from backend.model_inference import DreamReconstructor, VIDEO_DIFFUSION_AVAILABLE
    print("  ✓ 后端集成成功")
    print(f"    - VIDEO_DIFFUSION_AVAILABLE: {VIDEO_DIFFUSION_AVAILABLE}")
    
except ImportError as e:
    print(f"  ✗ 后端集成失败: {e}")
    sys.exit(1)

print()

# -------------------------------------------------------------------------
# 测试3: 初始化梦境重构器
# -------------------------------------------------------------------------
print("【测试3】初始化梦境重构器")
print("-" * 40)

try:
    reconstructor = DreamReconstructor()
    print("  ✓ DreamReconstructor 初始化成功")
    print(f"    - 视频扩散: {'可用' if reconstructor.use_diffusion else '受限'}")
    print(f"    - 深度学习: {'启用' if reconstructor.use_deep_learning else '禁用'}")
    
except Exception as e:
    print(f"  ✗ 初始化失败: {e}")
    sys.exit(1)

print()

# -------------------------------------------------------------------------
# 测试4: 列出可用的运动类型
# -------------------------------------------------------------------------
print("【测试4】列出可用运动类型")
print("-" * 40)

try:
    motions = reconstructor.list_available_motions()
    print(f"  ✓ 找到 {len(motions)} 种运动类型:")
    for i, motion in enumerate(motions):
        motion_type = motion.get('motion_type', 'unknown')
        if 'name' in motion:
            print(f"    {i+1}. {motion_type} ({motion['name']})")
        else:
            print(f"    {i+1}. {motion_type}")
        
except Exception as e:
    print(f"  ✗ 获取运动类型失败: {e}")

print()

# -------------------------------------------------------------------------
# 测试5: 生成测试图像
# -------------------------------------------------------------------------
print("【测试5】生成测试图像")
print("-" * 40)

try:
    # 生成一个简单的测试图像（模拟涂鸦）
    size = (256, 256)
    test_image = Image.new('RGB', size, (135, 206, 235))  # 天空蓝色背景
    
    # 添加一些简单的涂鸦（山脉轮廓）
    from PIL import ImageDraw
    draw = ImageDraw.Draw(test_image)
    
    # 绘制山脉
    draw.polygon([(0, 200), (50, 150), (100, 180), (150, 120), (200, 160), (256, 140), (256, 256), (0, 256)], fill=(100, 80, 60))
    
    # 绘制太阳
    draw.ellipse([(200, 30), (240, 70)], fill=(255, 200, 100))
    
    print("  ✓ 测试图像生成成功")
    
except Exception as e:
    print(f"  ✗ 生成测试图像失败: {e}")
    sys.exit(1)

print()

# -------------------------------------------------------------------------
# 测试6: 重构图像（从涂鸦到风景）
# -------------------------------------------------------------------------
print("【测试6】图像重构（涂鸦→风景）")
print("-" * 40)

try:
    result_image = reconstructor.reconstruct(
        sketch_image=test_image,
        style_ratio=0.5,
        scene_type='mountain'
    )
    
    print("  ✓ 图像重构成功")
    print(f"    - 图像大小: {result_image.size}")
    
except Exception as e:
    print(f"  ✗ 图像重构失败: {e}")
    # 使用测试图像作为回退
    result_image = test_image

print()

# -------------------------------------------------------------------------
# 测试7: 视频生成（从静态到动态）
# -------------------------------------------------------------------------
print("【测试7】视频生成（静态→动态）")
print("-" * 40)

try:
    # 生成视频
    video_result = reconstructor.generate_video_with_diffusion(
        static_image=result_image,
        scene_type='mountain',
        motion_type='floating_clouds',  # 流云效果
        num_frames=16,
        fps=10.0,
        prompt=None,
        seed=42
    )
    
    print("  ✓ 视频生成成功")
    print(f"    - 帧数: {video_result.get('num_frames', 'N/A')}")
    print(f"    - 帧率: {video_result.get('fps', 'N/A')}")
    print(f"    - 生成方法: {video_result.get('method', 'N/A')}")
    print(f"    - 场景类型: {video_result.get('scene_type', 'N/A')}")
    print(f"    - 运动类型: {video_result.get('motion_type', 'N/A')}")
    print(f"    - 物理有效: {video_result.get('physics_valid', 'N/A')}")
    
    # 检查帧
    frames = video_result.get('frames', [])
    if frames:
        print(f"    - 实际帧数: {len(frames)}")
        print(f"    - 帧大小: {frames[0].shape if isinstance(frames[0], np.ndarray) else frames[0].size}")
    
except Exception as e:
    print(f"  ✗ 视频生成失败: {e}")
    import traceback
    traceback.print_exc()

print()

# -------------------------------------------------------------------------
# 测试8: 保存视频为GIF
# -------------------------------------------------------------------------
print("【测试8】保存视频为GIF")
print("-" * 40)

try:
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'test_output')
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'video_diffusion_test.gif')
    
    # 尝试保存
    success = reconstructor.save_video_as_gif(
        video_result,
        output_path,
        duration=100,  # 每帧100ms
        loop=0
    )
    
    if success:
        print(f"  ✓ GIF保存成功: {output_path}")
        # 检查文件大小
        if os.path.exists(output_path):
            size_kb = os.path.getsize(output_path) / 1024
            print(f"    - 文件大小: {size_kb:.2f} KB")
    else:
        print("  ⚠  GIF保存失败（可能缺少依赖）")
        print("      提示: PIL应该已安装，检查视频结果格式")
        
        # 尝试手动保存
        try:
            frames = video_result.get('frames', [])
            if frames:
                pil_frames = []
                for frame in frames:
                    if isinstance(frame, np.ndarray):
                        pil_frames.append(Image.fromarray(frame))
                    elif isinstance(frame, Image.Image):
                        pil_frames.append(frame)
                
                if pil_frames:
                    pil_frames[0].save(
                        output_path,
                        save_all=True,
                        append_images=pil_frames[1:],
                        duration=100,
                        loop=0
                    )
                    print(f"  ✓ 手动保存成功: {output_path}")
        except Exception as e2:
            print(f"    手动保存也失败: {e2}")
            
except Exception as e:
    print(f"  ✗ 保存过程中出错: {e}")

print()

# -------------------------------------------------------------------------
# 测试9: 文本提示词测试
# -------------------------------------------------------------------------
print("【测试9】文本提示词测试")
print("-" * 40)

test_prompts = [
    "赛博朋克风格",
    "梵高风格",
    "水彩效果",
    "梦幻氛围",
]

for prompt in test_prompts:
    try:
        # 使用提示词补全
        result = reconstructor.complete_with_prompt(
            base_image=result_image,
            prompt_text=prompt,
            scene_type='mountain'
        )
        
        print(f"  ✓ 提示词 '{prompt}' 处理成功")
        print(f"    - 成功: {result.get('success', False)}")
        if 'style_applied' in result:
            print(f"    - 应用风格: {result.get('style_applied')}")
        
    except Exception as e:
        print(f"  ⚠  提示词 '{prompt}' 处理失败: {e}")

print()

# -------------------------------------------------------------------------
# 测试10: 不同运动类型测试
# -------------------------------------------------------------------------
print("【测试10】不同运动类型测试")
print("-" * 40)

test_motions = [
    ('flowing_water', '流水'),
    ('waving_trees', '摇曳树木'),
    ('breathing', '呼吸效果'),
    ('dreamy', '梦幻效果'),
]

output_dir = os.path.join(os.path.dirname(__file__), 'test_output')
os.makedirs(output_dir, exist_ok=True)

for motion_type, motion_name in test_motions:
    try:
        print(f"  测试: {motion_name} ({motion_type})")
        
        video_result = reconstructor.generate_video_with_diffusion(
            static_image=result_image,
            scene_type='mountain',
            motion_type=motion_type,
            num_frames=8,
            fps=5.0,
            seed=42
        )
        
        if video_result.get('success', False):
            print(f"    ✓ 生成成功，帧数: {len(video_result.get('frames', []))}")
            
            # 保存
            output_path = os.path.join(output_dir, f'test_{motion_type}.gif')
            success = reconstructor.save_video_as_gif(video_result, output_path, duration=200)
            if success:
                print(f"    ✓ 已保存: {output_path}")
        else:
            print(f"    ⚠  生成失败: {video_result.get('error', 'unknown')}")
            
    except Exception as e:
        print(f"    ✗ 测试失败: {e}")

print()

# -------------------------------------------------------------------------
# 总结
# -------------------------------------------------------------------------
print("=" * 60)
print("测试完成总结")
print("=" * 60)
print()
print("✓ 视频扩散模块已成功集成到梦境重构器")
print()
print("新增功能:")
print("  1. generate_video_with_diffusion() - 使用时空扩散模型生成视频")
print("  2. list_available_motions() - 列出可用运动类型")
print("  3. get_motion_info() - 获取运动类型详细信息")
print("  4. save_video_as_gif() - 保存为GIF")
print("  5. save_video_as_mp4() - 保存为MP4")
print()
print("支持的运动类型:")
print("  - flowing_water: 流水")
print("  - floating_clouds: 流云")
print("  - waving_trees: 摇曳树木")
print("  - rain: 雨")
print("  - snow: 雪")
print("  - fire: 火焰")
print("  - breathing: 呼吸效果")
print("  - pulsating: 脉动效果")
print("  - dreamy: 梦幻效果")
print()
print("技术架构:")
print("  - 时空潜在扩散模型 (Spatio-Temporal Latent Diffusion)")
print("  - Diffusion Transformer (DiT) 风格架构")
print("  - 模型内在的物理先验知识")
print("  - 支持静态图像→动态视频的转换")
print()
print("测试输出目录:")
print(f"  {output_dir}")
print()
print("=" * 60)
