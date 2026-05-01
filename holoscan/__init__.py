"""
全息 3D 场景生成模块 - HoloScan

2026 年技术趋势：神经辐射场（NeRF）与 3D 高斯泼溅（3D Gaussian Splatting）的集成

该模块将现有的 2D 视频生成升级为全息 3D 场景生成：
- 从涂鸦/图像推断深度信息
- 使用 3D Gaussian Splatting 实现实时渲染
- 输出可在 VR/AR 设备中交互的 3D 动态场景

核心组件：
1. data_structures.py - 3D 数据结构（高斯分布、相机参数、点云）
2. depth_estimation.py - 单目深度估计
3. gaussian_model.py - 3D 高斯模型
4. renderer.py - 可微光栅化渲染器
5. reconstruction.py - 从 2D 到 3D 的场景重建
6. holoscan_engine.py - 主引擎
"""

# 首先导入不依赖 PyTorch 的组件
from holoscan.data_structures import (
    CameraParams,
    PointCloud,
    Gaussian3D,
    GaussianCloud,
    Intrinsics,
    Extrinsics,
    Pose,
    BoundingBox3D,
)

# 尝试导入依赖 PyTorch 的组件
try:
    import torch
    TORCH_AVAILABLE = True
    
    from holoscan.depth_estimation import (
        DepthEstimator,
        MonocularDepthNet,
        DepthMap,
    )
    
    from holoscan.gaussian_model import (
        GaussianModel,
        DynamicGaussianModel,
        GaussianOptimizer,
    )
    
    from holoscan.renderer import (
        GaussianRenderer,
        Rasterizer2D,
        VolumeRenderer,
        RenderResult,
    )
    
    from holoscan.reconstruction import (
        SceneReconstructor,
        MultiViewReconstructor,
        ReconstructionConfig,
    )
    
    from holoscan.holoscan_engine import (
        HoloScanEngine,
        HoloScanResult,
        VRARExportFormat,
        create_holoscan_engine,
    )
    
    print("[OK] HoloScan 模块加载完成（PyTorch 可用）")
    
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"[WARN] PyTorch 相关组件不可用: {e}")
    print("  提示: 可以运行 'pip install torch torchvision' 安装 PyTorch")
    
    # 设置占位符
    DepthEstimator = None
    MonocularDepthNet = None
    DepthMap = None
    GaussianModel = None
    DynamicGaussianModel = None
    GaussianOptimizer = None
    GaussianRenderer = None
    Rasterizer2D = None
    VolumeRenderer = None
    RenderResult = None
    SceneReconstructor = None
    MultiViewReconstructor = None
    ReconstructionConfig = None
    HoloScanEngine = None
    HoloScanResult = None
    VRARExportFormat = None
    create_holoscan_engine = None


# 导出的公共 API
__all__ = [
    # 数据结构
    'CameraParams',
    'PointCloud',
    'Gaussian3D',
    'GaussianCloud',
    'Intrinsics',
    'Extrinsics',
    'Pose',
    'BoundingBox3D',
    # 深度估计
    'DepthEstimator',
    'MonocularDepthNet',
    'DepthMap',
    # 高斯模型
    'GaussianModel',
    'DynamicGaussianModel',
    'GaussianOptimizer',
    # 渲染
    'GaussianRenderer',
    'Rasterizer2D',
    'VolumeRenderer',
    'RenderResult',
    # 重建
    'SceneReconstructor',
    'MultiViewReconstructor',
    'ReconstructionConfig',
    # 主引擎
    'HoloScanEngine',
    'HoloScanResult',
    'VRARExportFormat',
    'create_holoscan_engine',
    # 状态
    'TORCH_AVAILABLE',
]
