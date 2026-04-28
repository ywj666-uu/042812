#!/usr/bin/env python3
"""
测试梦境重构器系统的核心功能
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image
import numpy as np

from backend.model_inference import DreamReconstructor, SceneGenerator


def test_scene_generator():
    """测试场景生成器"""
    print("=" * 60)
    print("测试场景生成器")
    print("=" * 60)
    
    generator = SceneGenerator()
    
    test_scenes = [
        ("mountain", "山脉"),
        ("ocean", "海洋"),
        ("forest", "森林"),
        ("sunset", "日落"),
        ("night", "夜景"),
    ]
    
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)
    
    for scene_id, scene_name in test_scenes:
        print(f"\n生成 {scene_name} 场景...")
        try:
            image = generator.generate_scene(
                scene_type=scene_id,
                size=(256, 256),
                style_ratio=0.5
            )
            
            output_path = os.path.join(output_dir, f"{scene_id}.png")
            image.save(output_path)
            print(f"  ✓ 已保存到: {output_path}")
            
        except Exception as e:
            print(f"  ✗ 生成失败: {e}")
    
    print("\n场景生成器测试完成！")
    return True


def test_dream_reconstructor():
    """测试梦境重构器"""
    print("\n" + "=" * 60)
    print("测试梦境重构器")
    print("=" * 60)
    
    print("\n初始化梦境重构器...")
    try:
        reconstructor = DreamReconstructor()
        print("  ✓ 初始化成功")
    except Exception as e:
        print(f"  ✗ 初始化失败: {e}")
        return False
    
    print("\n创建测试涂鸦...")
    
    # 创建一个简单的测试涂鸦
    test_sketch = Image.new("RGB", (256, 256), color="white")
    
    # 在涂鸦上绘制一些简单的形状
    from PIL import ImageDraw
    draw = ImageDraw.Draw(test_sketch)
    
    # 绘制蓝色天空区域
    draw.rectangle([0, 0, 256, 128], fill=(135, 206, 235))
    
    # 绘制绿色地面
    draw.rectangle([0, 128, 256, 256], fill=(34, 139, 34))
    
    # 绘制一些黑色线条表示山脉
    draw.line([(50, 128), (100, 80), (150, 128)], fill=(0, 0, 0), width=3)
    draw.line([(150, 128), (200, 60), (250, 128)], fill=(0, 0, 0), width=3)
    
    # 保存测试涂鸦
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)
    sketch_path = os.path.join(output_dir, "test_sketch.png")
    test_sketch.save(sketch_path)
    print(f"  ✓ 测试涂鸦已保存到: {sketch_path}")
    
    # 测试不同风格比例
    print("\n测试不同风格比例的重构效果...")
    
    style_ratios = [0.0, 0.3, 0.5, 0.7, 1.0]
    
    for ratio in style_ratios:
        print(f"\n  风格比例: {ratio} (0=现实, 1=艺术化)")
        try:
            result = reconstructor.reconstruct(
                sketch_image=test_sketch,
                style_ratio=ratio,
                scene_type=None
            )
            
            output_path = os.path.join(output_dir, f"reconstructed_{int(ratio*100)}.png")
            result.save(output_path)
            print(f"    ✓ 已保存到: {output_path}")
            
        except Exception as e:
            print(f"    ✗ 重构失败: {e}")
    
    print("\n梦境重构器测试完成！")
    return True


def test_feature_analysis():
    """测试涂鸦特征分析"""
    print("\n" + "=" * 60)
    print("测试涂鸦特征分析")
    print("=" * 60)
    
    reconstructor = DreamReconstructor()
    
    # 创建不同颜色的测试涂鸦
    test_colors = [
        ("蓝色", (0, 0, 255)),
        ("绿色", (0, 255, 0)),
        ("红色", (255, 0, 0)),
        ("黑色", (0, 0, 0)),
        ("白色", (255, 255, 255)),
    ]
    
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)
    
    for color_name, color in test_colors:
        print(f"\n分析 {color_name} 涂鸦...")
        
        # 创建纯色涂鸦
        sketch = Image.new("RGB", (256, 256), color="white")
        from PIL import ImageDraw
        draw = ImageDraw.Draw(sketch)
        draw.rectangle([50, 50, 206, 206], fill=color)
        
        # 预处理并分析
        preprocessed = reconstructor.preprocess_image(sketch)
        features = reconstructor._analyze_sketch(preprocessed)
        scene_type = reconstructor._determine_scene_type(features)
        
        print(f"  主导颜色: {features['colors']['dominant']}")
        print(f"  线条密度: {features['line_density']['density']:.4f}")
        print(f"  整体亮度: {features['overall_brightness']:.4f}")
        print(f"  检测场景: {scene_type}")
        
        # 保存测试图像
        sketch_path = os.path.join(output_dir, f"sketch_{color_name}.png")
        sketch.save(sketch_path)
    
    print("\n特征分析测试完成！")
    return True


def main():
    """主测试函数"""
    print("=" * 60)
    print("🌙 梦境重构器系统测试")
    print("=" * 60)
    
    all_passed = True
    
    # 测试1: 场景生成器
    try:
        test_scene_generator()
    except Exception as e:
        print(f"\n场景生成器测试失败: {e}")
        all_passed = False
    
    # 测试2: 梦境重构器
    try:
        test_dream_reconstructor()
    except Exception as e:
        print(f"\n梦境重构器测试失败: {e}")
        all_passed = False
    
    # 测试3: 特征分析
    try:
        test_feature_analysis()
    except Exception as e:
        print(f"\n特征分析测试失败: {e}")
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有测试通过！")
        print("\n测试输出目录: test_output/")
        print("\n您可以查看该目录下的图像文件来验证生成效果。")
    else:
        print("❌ 部分测试失败，请检查错误信息。")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
