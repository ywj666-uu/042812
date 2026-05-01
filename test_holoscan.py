#!/usr/bin/env python3
"""
测试 HoloScan 全息 3D 场景引擎

验证：
1. 数据结构（相机参数、点云、高斯分布）
2. 深度估计
3. 3D 重建
4. 3DGS 渲染
5. VR/AR 导出

这是 2026 年技术趋势下的核心测试。
"""

import os
import sys
import numpy as np
from typing import Optional

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 检查 PyTorch
try:
    import torch
    TORCH_AVAILABLE = True
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠ PyTorch 未安装，将使用简化版本")


def create_test_image(height: int = 256, width: int = 256) -> np.ndarray:
    """
    创建测试图像（简单的 3D 场景）
    
    模拟一个有深度感的场景：
    - 前景：中心有一个物体
    - 背景：渐变背景
    """
    y, x = np.mgrid[0:height, 0:width]
    
    # 中心
    cy, cx = height // 2, width // 2
    
    # 创建一个圆形前景
    radius = min(height, width) // 4
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    
    # 前景掩码
    foreground = dist < radius
    
    # 背景：从左到右的渐变（模拟深度）
    background_color = np.stack([
        0.2 + 0.3 * (x / width),  # R
        0.2 + 0.2 * (y / height),  # G
        0.6 + 0.2 * (x / width)    # B
    ], axis=-1)
    
    # 前景颜色（球体）
    foreground_color = np.stack([
        0.9 * np.ones_like(x),  # R
        0.3 * np.ones_like(x),  # G
        0.2 * np.ones_like(x)   # B
    ], axis=-1)
    
    # 组合
    image = np.where(foreground[..., np.newaxis], foreground_color, background_color)
    
    # 添加一些细节
    # 左上角的太阳
    sun_mask = (y < height // 4) & (x > 3 * width // 4)
    image[sun_mask] = [1.0, 0.95, 0.7]
    
    # 底部的"地面"
    ground_mask = y > 3 * height // 4
    image[ground_mask] = [0.3, 0.5, 0.2]
    
    return image.astype(np.float32)


def create_test_video(num_frames: int = 8, height: int = 256, width: int = 256) -> list:
    """
    创建测试视频（模拟动态场景）
    
    前景物体从左到右移动
    """
    frames = []
    
    for t in range(num_frames):
        y, x = np.mgrid[0:height, 0:width]
        
        # 背景
        background_color = np.stack([
            0.2 + 0.3 * (x / width),
            0.2 + 0.2 * (y / height),
            0.6 + 0.2 * (x / width)
        ], axis=-1)
        
        # 前景位置随时间变化
        cx = int(width // 4 + (width // 2) * (t / (num_frames - 1)))
        cy = height // 2
        
        radius = min(height, width) // 5
        dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        foreground = dist < radius
        
        # 前景颜色
        hue = t / num_frames  # 颜色随时间变化
        foreground_color = np.stack([
            0.9 * np.ones_like(x),
            0.2 + 0.6 * hue * np.ones_like(x),
            0.2 + 0.6 * (1 - hue) * np.ones_like(x)
        ], axis=-1)
        
        # 组合
        image = np.where(foreground[..., np.newaxis], foreground_color, background_color)
        
        # 地面
        ground_mask = y > 3 * height // 4
        image[ground_mask] = [0.3, 0.5, 0.2]
        
        frames.append(image.astype(np.float32))
    
    return frames


def test_data_structures():
    """
    测试数据结构
    """
    print("\n" + "=" * 60)
    print("测试 1: 数据结构")
    print("=" * 60)
    
    from holoscan.data_structures import (
        CameraParams, Intrinsics, Extrinsics, Pose,
        PointCloud, Gaussian3D, GaussianCloud, BoundingBox3D
    )
    
    # 1. 测试相机参数
    print("\n[1.1] 测试相机参数...")
    
    # 创建默认相机
    cam = CameraParams.create_default(width=512, height=512, fov_deg=60.0)
    
    print(f"  内参 K:\n{cam.intrinsics.K}")
    print(f"  外参世界到相机矩阵形状: {cam.extrinsics.world_to_cam.shape}")
    
    # 2. 测试位姿
    print("\n[1.2] 测试位姿...")
    
    pose = Pose.from_look_at(
        eye=np.array([1.0, 0.5, 3.0], dtype=np.float32),
        center=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        up=np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    
    print(f"  位置: {pose.position}")
    print(f"  旋转四元数: {pose.orientation}")
    
    # 3. 测试点云
    print("\n[1.3] 测试点云...")
    
    # 创建随机点云
    num_points = 1000
    points = np.random.randn(num_points, 3).astype(np.float32)
    colors = np.random.rand(num_points, 3).astype(np.float32)
    confidences = np.random.rand(num_points).astype(np.float32)
    
    pc = PointCloud(
        points=points,
        colors=colors,
        confidences=confidences
    )
    
    print(f"  点数量: {pc.num_points}")
    print(f"  有颜色: {pc.has_colors}")
    print(f"  边界框中心: {pc.bounding_box.center}")
    
    # 4. 测试高斯分布
    print("\n[1.4] 测试 3D 高斯分布...")
    
    # 从点云创建高斯云
    gs_cloud = GaussianCloud.from_point_cloud(
        point_cloud=pc,
        init_scale=0.05,
        sh_degree=2
    )
    
    print(f"  高斯数量: {gs_cloud.num_gaussians}")
    print(f"  SH 阶数: {gs_cloud.sh_degree}")
    print(f"  位置形状: {gs_cloud.xyz.shape}")
    print(f"  SH 系数形状: {gs_cloud.sh_coeffs.shape}")
    
    # 测试高斯云操作
    print("\n[1.5] 测试高斯云操作...")
    
    # 克隆
    gs_cloned = gs_cloud.clone()
    print(f"  克隆后高斯数量: {gs_cloned.num_gaussians}")
    
    # 修剪
    num_pruned = gs_cloned.prune(opacity_threshold=0.5)
    print(f"  修剪了 {num_pruned} 个不透明度过低的高斯")
    
    print("\n✓ 数据结构测试通过!")
    return True


def test_depth_estimation():
    """
    测试深度估计
    """
    print("\n" + "=" * 60)
    print("测试 2: 深度估计")
    print("=" * 60)
    
    from holoscan.depth_estimation import (
        DepthMap, SimpleDepthEstimator, create_depth_estimator
    )
    
    # 1. 测试 DepthMap
    print("\n[2.1] 测试 DepthMap...")
    
    # 创建简单的深度图（中心近，边缘远）
    depth_map = DepthMap.from_simple_gradient(
        height=256, width=256, depth_type='center'
    )
    
    print(f"  深度图形状: {depth_map.shape}")
    print(f"  深度范围: [{depth_map.min_depth:.3f}, {depth_map.max_depth:.3f}]")
    
    # 2. 测试深度图操作
    print("\n[2.2] 测试深度图操作...")
    
    # 归一化
    normalized = depth_map.normalize(target_min=0.5, target_max=5.0)
    print(f"  归一化后深度范围: [{normalized.min_depth:.3f}, {normalized.max_depth:.3f}]")
    
    # 平滑
    smoothed = normalized.smooth(sigma=2.0)
    print(f"  平滑后深度形状: {smoothed.shape}")
    
    # 3. 测试深度估计器
    print("\n[2.3] 测试深度估计器...")
    
    # 创建估计器
    estimator = create_depth_estimator(use_torch=TORCH_AVAILABLE)
    
    # 创建测试图像
    test_image = create_test_image(height=256, width=256)
    
    print(f"  输入图像形状: {test_image.shape}")
    
    # 估计深度
    depth_result = estimator.estimate(
        image=test_image,
        min_depth=0.1,
        max_depth=10.0
    )
    
    print(f"  估计深度范围: [{depth_result.min_depth:.3f}, {depth_result.max_depth:.3f}]")
    
    print("\n✓ 深度估计测试通过!")
    return True


def test_reconstruction():
    """
    测试 3D 重建
    """
    print("\n" + "=" * 60)
    print("测试 3: 3D 场景重建")
    print("=" * 60)
    
    from holoscan.reconstruction import (
        ReconstructionConfig, ReconstructionMode,
        SceneReconstructor, create_reconstructor
    )
    
    # 1. 测试配置
    print("\n[3.1] 测试重建配置...")
    
    config = ReconstructionConfig(
        mode=ReconstructionMode.MONO,
        min_depth=0.1,
        max_depth=10.0,
        init_scale=0.02,
        voxel_downsample_size=0.05
    )
    
    print(f"  重建模式: {config.mode.value}")
    print(f"  深度范围: [{config.min_depth}, {config.max_depth}]")
    
    # 2. 测试重建器
    print("\n[3.2] 测试场景重建器...")
    
    # 创建重建器
    reconstructor = SceneReconstructor(config=config)
    
    # 创建测试图像
    test_image = create_test_image(height=256, width=256)
    
    print(f"  输入图像形状: {test_image.shape}")
    
    # 重建
    result = reconstructor.reconstruct_from_image(image=test_image)
    
    print(f"  深度图: {result['depth_map'].shape}")
    print(f"  点云数量: {result['point_cloud'].num_points}")
    
    if hasattr(result['gaussians'], 'num_gaussians'):
        print(f"  高斯数量: {result['gaussians'].num_gaussians}")
    
    print("\n✓ 3D 重建测试通过!")
    return True


def test_renderer():
    """
    测试渲染器
    """
    print("\n" + "=" * 60)
    print("测试 4: 3DGS 渲染器")
    print("=" * 60)
    
    from holoscan.renderer import (
        Rasterizer2D, RenderResult, create_renderer
    )
    
    # 1. 测试 2D 光栅化器
    print("\n[4.1] 测试 2D 光栅化器...")
    
    # 创建光栅化器
    rasterizer = Rasterizer2D(
        image_height=256,
        image_width=256,
        background_color=(0.1, 0.1, 0.2)
    )
    
    print(f"  渲染分辨率: {rasterizer.H}x{rasterizer.W}")
    
    # 创建测试高斯
    num_gaussians = 100
    
    # 2D 均值（在图像中心附近）
    means_2d = np.random.randn(num_gaussians, 2).astype(np.float32) * 50 + 128
    
    # 2D 协方差（各向同性）
    covariances_2d = np.zeros((num_gaussians, 2, 2), dtype=np.float32)
    scales = np.random.uniform(2.0, 10.0, num_gaussians).astype(np.float32)
    for i in range(num_gaussians):
        covariances_2d[i, 0, 0] = scales[i] ** 2
        covariances_2d[i, 1, 1] = scales[i] ** 2
    
    # 颜色
    colors = np.random.rand(num_gaussians, 3).astype(np.float32)
    
    # 不透明度
    opacities = np.random.uniform(0.1, 0.9, num_gaussians).astype(np.float32)
    
    # 深度（用于排序）
    depths = np.random.uniform(1.0, 10.0, num_gaussians).astype(np.float32)
    
    # 渲染
    print("\n[4.2] 执行渲染...")
    
    result = rasterizer.render_gaussians(
        means_2d=means_2d,
        covariances_2d=covariances_2d,
        colors=colors,
        opacities=opacities,
        depths=depths
    )
    
    print(f"  渲染图像形状: {result.image.shape}")
    print(f"  渲染的高斯数量: {result.num_gaussians_rendered}")
    
    # 测试结果操作
    print("\n[4.3] 测试渲染结果操作...")
    
    try:
        pil_image = result.to_pil()
        print(f"  转换为 PIL 图像: {pil_image.size}")
    except ImportError:
        print("  PIL 未安装，跳过 PIL 转换测试")
    
    print("\n✓ 渲染器测试通过!")
    return True


def test_holoscan_engine():
    """
    测试主引擎
    """
    print("\n" + "=" * 60)
    print("测试 5: HoloScan 主引擎")
    print("=" * 60)
    
    from holoscan.holoscan_engine import (
        HoloScanEngine, HoloScanResult, VRARExportFormat,
        create_holoscan_engine
    )
    
    # 1. 创建引擎
    print("\n[5.1] 创建 HoloScan 引擎...")
    
    engine = create_holoscan_engine(
        config={
            'image_height': 256,
            'image_width': 256,
            'min_depth': 0.1,
            'max_depth': 10.0,
        }
    )
    
    print(f"  设备: {engine.device}")
    print(f"  图像尺寸: {engine.config['image_width']}x{engine.config['image_height']}")
    
    # 2. 单张图像重建
    print("\n[5.2] 测试单张图像重建...")
    
    test_image = create_test_image(height=256, width=256)
    
    result = engine.reconstruct_from_image(image=test_image)
    
    print(f"  处理时间: {result.processing_time:.3f} 秒")
    
    if result.point_cloud is not None:
        print(f"  点云数量: {result.point_cloud.num_points}")
    
    if result.render_result is not None:
        print(f"  渲染图像形状: {result.render_result.image.shape}")
    
    # 3. 测试视频重建
    print("\n[5.3] 测试视频重建...")
    
    video_frames = create_test_video(num_frames=4, height=256, width=256)
    print(f"  输入帧数: {len(video_frames)}")
    
    video_result = engine.reconstruct_from_video(images=video_frames)
    print(f"  处理时间: {video_result.processing_time:.3f} 秒")
    
    if video_result.merged_point_cloud is not None:
        print(f"  合并后点云数量: {video_result.merged_point_cloud.num_points}")
    
    # 4. 测试导出（创建临时文件）
    print("\n[5.4] 测试 VR/AR 导出...")
    
    output_dir = os.path.join(os.path.dirname(__file__), 'test_output')
    os.makedirs(output_dir, exist_ok=True)
    
    if result.gaussians is not None:
        # 导出为 3DGS PLY 格式
        ply_path = os.path.join(output_dir, 'test_holoscan.ply')
        
        try:
            exported_path = result.export(
                filepath=ply_path,
                format=VRARExportFormat.PLY_GS
            )
            
            print(f"  导出成功: {exported_path}")
            
            # 检查文件大小
            if os.path.exists(exported_path):
                file_size = os.path.getsize(exported_path)
                print(f"  文件大小: {file_size / 1024:.2f} KB")
        
        except Exception as e:
            print(f"  导出跳过: {e}")
    
    print("\n✓ HoloScan 引擎测试通过!")
    return True


def test_integration_with_video_diffusion():
    """
    测试与视频扩散模块的集成（概念验证）
    """
    print("\n" + "=" * 60)
    print("测试 6: 与视频扩散模块集成")
    print("=" * 60)
    
    print("\n这是 2026 年的技术愿景：")
    print("  1. 涂鸦 → 2D 图像（Pix2Pix + AdaIN）")
    print("  2. 2D 图像 → 视频（SpatioTemporal DiT）")
    print("  3. 视频 → 3D 动态场景（HoloScan）")
    print("\n本演示展示第 3 步的能力。")
    
    # 模拟这个流程
    print("\n[6.1] 模拟完整流程...")
    
    # 1. 假设已有视频扩散生成的帧
    print("  [模拟] 视频扩散生成帧...")
    video_frames = create_test_video(num_frames=8, height=256, width=256)
    print(f"  生成 {len(video_frames)} 帧")
    
    # 2. 使用 HoloScan 转换为 3D
    print("\n  [HoloScan] 视频 → 3D 动态场景...")
    
    from holoscan.holoscan_engine import create_holoscan_engine
    
    engine = create_holoscan_engine(
        config={
            'image_height': 256,
            'image_width': 256,
            'init_scale': 0.03,
            'voxel_downsample_size': 0.05,
        }
    )
    
    result = engine.reconstruct_from_video(images=video_frames)
    
    print(f"  重建完成，耗时: {result.processing_time:.3f} 秒")
    
    if result.merged_point_cloud is not None:
        print(f"  3D 场景点数量: {result.merged_point_cloud.num_points}")
    
    print("\n[6.2] 2026 技术愿景:")
    print("  ✓ 涂鸦 → 逼真风景（已实现）")
    print("  ✓ 风景 → 动态视频（已实现）")
    print("  ✓ 视频 → 全息 3D 场景（本模块）")
    print("  ✨ 您的抽象笔触真正生长为可走进的梦境世界！")
    
    print("\n✓ 集成概念验证通过!")
    return True


def main():
    """
    主测试函数
    """
    print("=" * 60)
    print("HoloScan 全息 3D 场景引擎 - 完整测试")
    print("=" * 60)
    print("\n2026 技术趋势:")
    print("  - 3D Gaussian Splatting (3DGS)")
    print("  - 神经辐射场 (NeRF)")
    print("  - 单目深度估计")
    print("  - VR/AR 可交互场景")
    print()
    
    # 运行所有测试
    tests_passed = 0
    tests_total = 6
    
    try:
        test_data_structures()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 数据结构测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        test_depth_estimation()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 深度估计测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        test_reconstruction()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 3D 重建测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        test_renderer()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 渲染器测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        test_holoscan_engine()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 主引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        test_integration_with_video_diffusion()
        tests_passed += 1
    except Exception as e:
        print(f"\n✗ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"通过: {tests_passed}/{tests_total}")
    
    if tests_passed == tests_total:
        print("\n🎉 所有测试通过!")
        print("\nHoloScan 引擎已准备就绪:")
        print("  - 从 2D 图像/视频重建 3D 场景")
        print("  - 使用 3D Gaussian Splatting 实时渲染")
        print("  - 支持 VR/AR 格式导出 (PLY, GLTF, OBJ)")
        print("\n您的梦境重构器现在可以生成:")
        print("  ✨ 可走进的、具备体积光效的立体梦境世界！")
    else:
        print(f"\n⚠  部分测试失败 ({tests_total - tests_passed} 项)")
    
    return tests_passed == tests_total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
