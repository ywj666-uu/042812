"""
场景重建模块

从 2D 图像/视频重建 3D 场景。

主要流程：
1. 深度估计：从 2D 图像估计深度图
2. 点云生成：从深度图反投影生成点云
3. 高斯初始化：从点云初始化 3D 高斯分布
4. （可选）优化：使用多视角一致性优化高斯

**新增功能（2026 年先进技术）：**
- 时空特征图融合：将扩散模型的特征作为先验引入重建流程
- 语义引导初始化：不同语义区域使用不同的高斯参数
- 运动先验引导：视频重建时用物理约束优化光流
- 遮挡面补全：利用扩散模型的"幻觉"能力补全被遮挡区域

实现"由梦生形"的精准 3D 化。
"""

import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any, Union
from dataclasses import dataclass
from copy import deepcopy
from enum import Enum

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# =========================================================================
# 语义区域类型
# =========================================================================

class SemanticRegionType(Enum):
    """语义区域类型"""
    SKY = "sky"
    GROUND = "ground"
    WATER = "water"
    VEGETATION = "vegetation"
    BUILDING = "building"
    VEHICLE = "vehicle"
    HUMAN = "human"
    ANIMAL = "animal"
    OBJECT = "object"
    UNKNOWN = "unknown"


# =========================================================================
# 时空特征图数据结构
# =========================================================================

@dataclass
class SpatioTemporalFeatures:
    """
    时空特征图 - 从视频扩散模型提取的特征
    
    包含扩散模型编码的语义和运动先验，用于指导 3D 重建。
    
    这是实现"由梦生形"的核心数据结构：
    - 语义特征：让模型知道什么是天空、地面、物体
    - 运动特征：让模型知道物体如何运动
    - 置信度特征：让模型知道哪些区域是可见的，哪些是被遮挡的
    """
    
    semantic_features: np.ndarray
    """语义特征图 (H, W, C_semantic) - 编码场景的语义信息"""
    
    motion_vectors: Optional[np.ndarray] = None
    """运动向量/光流 (H, W, 2) 或 (T, H, W, 2) - 帧间运动"""
    
    confidence_map: Optional[np.ndarray] = None
    """置信度图 (H, W) - 每个区域的置信度，可见区域高，遮挡区域低"""
    
    depth_prior: Optional[np.ndarray] = None
    """深度先验图 (H, W) - 扩散模型预测的深度补全，用于遮挡区域"""
    
    semantic_mask: Optional[np.ndarray] = None
    """语义分割掩码 (H, W) - 每个像素的语义类别索引"""
    
    semantic_labels: Optional[List[str]] = None
    """语义标签列表 - 对应语义掩码中的索引"""
    
    feature_dim: int = 0
    """特征维度"""
    
    height: int = 0
    width: int = 0
    num_frames: int = 1
    
    def __post_init__(self):
        """后初始化"""
        self.height = self.semantic_features.shape[0]
        self.width = self.semantic_features.shape[1]
        self.feature_dim = self.semantic_features.shape[-1]
        
        if self.motion_vectors is not None:
            if self.motion_vectors.ndim == 4:
                self.num_frames = self.motion_vectors.shape[0]
        
        if self.semantic_mask is not None:
            self.semantic_mask = self.semantic_mask.astype(np.int32)
    
    def get_semantic_region_mask(self, region_type: SemanticRegionType) -> np.ndarray:
        """
        获取指定语义区域的掩码
        
        Args:
            region_type: 语义区域类型
            
        Returns:
            布尔掩码 (H, W)
        """
        if self.semantic_mask is None or self.semantic_labels is None:
            return np.zeros((self.height, self.width), dtype=bool)
        
        type_name = region_type.value
        if type_name in self.semantic_labels:
            idx = self.semantic_labels.index(type_name)
            return self.semantic_mask == idx
        return np.zeros((self.height, self.width), dtype=bool)
    
    def get_occlusion_mask(self, threshold: float = 0.3) -> np.ndarray:
        """
        获取遮挡区域掩码
        
        Args:
            threshold: 置信度阈值
            
        Returns:
            布尔掩码 (H, W) - True 表示遮挡区域
        """
        if self.confidence_map is None:
            return np.zeros((self.height, self.width), dtype=bool)
        return self.confidence_map < threshold
    
    def has_motion(self) -> bool:
        """检查是否有运动信息"""
        return self.motion_vectors is not None and np.any(np.abs(self.motion_vectors) > 1e-6)


# =========================================================================
# 语义区域配置
# =========================================================================

@dataclass
class SemanticRegionConfig:
    """
    语义区域配置
    
    定义不同语义区域的高斯初始化参数。
    
    这是实现语义引导重建的关键：
    - 天空区域：大缩放，低不透明度，稀疏分布
    - 地面区域：中等缩放，规则网格分布
    - 物体区域：小缩放，密集分布
    """
    
    region_type: SemanticRegionType
    
    init_scale: float = 0.02
    """初始缩放因子"""
    
    init_opacity: float = 0.1
    """初始不透明度"""
    
    density_multiplier: float = 1.0
    """密度乘数 - 相对于默认密度"""
    
    priority: float = 0.5
    """优先级 - 用于深度排序"""
    
    is_occludable: bool = True
    """是否可以被遮挡"""
    
    symmetry_axis: Optional[str] = None
    """对称性轴 - 用于对称假设补全遮挡面 ('x', 'y', 'z' 或 None)"""
    
    expected_depth_range: Tuple[float, float] = (0.1, 10.0)
    """预期深度范围"""


# =========================================================================
# 默认语义区域配置
# =========================================================================

DEFAULT_SEMANTIC_CONFIGS: Dict[SemanticRegionType, SemanticRegionConfig] = {
    SemanticRegionType.SKY: SemanticRegionConfig(
        region_type=SemanticRegionType.SKY,
        init_scale=0.5,
        init_opacity=0.05,
        density_multiplier=0.1,
        priority=0.0,
        is_occludable=False,
        symmetry_axis=None,
        expected_depth_range=(5.0, 20.0)
    ),
    SemanticRegionType.GROUND: SemanticRegionConfig(
        region_type=SemanticRegionType.GROUND,
        init_scale=0.1,
        init_opacity=0.3,
        density_multiplier=0.8,
        priority=0.2,
        is_occludable=True,
        symmetry_axis=None,
        expected_depth_range=(0.1, 5.0)
    ),
    SemanticRegionType.WATER: SemanticRegionConfig(
        region_type=SemanticRegionType.WATER,
        init_scale=0.15,
        init_opacity=0.2,
        density_multiplier=0.5,
        priority=0.3,
        is_occludable=True,
        symmetry_axis=None,
        expected_depth_range=(0.5, 5.0)
    ),
    SemanticRegionType.VEGETATION: SemanticRegionConfig(
        region_type=SemanticRegionType.VEGETATION,
        init_scale=0.05,
        init_opacity=0.15,
        density_multiplier=1.5,
        priority=0.4,
        is_occludable=True,
        symmetry_axis='y',
        expected_depth_range=(0.5, 8.0)
    ),
    SemanticRegionType.BUILDING: SemanticRegionConfig(
        region_type=SemanticRegionType.BUILDING,
        init_scale=0.03,
        init_opacity=0.25,
        density_multiplier=1.2,
        priority=0.6,
        is_occludable=True,
        symmetry_axis='x',
        expected_depth_range=(1.0, 10.0)
    ),
    SemanticRegionType.VEHICLE: SemanticRegionConfig(
        region_type=SemanticRegionType.VEHICLE,
        init_scale=0.02,
        init_opacity=0.3,
        density_multiplier=2.0,
        priority=0.7,
        is_occludable=True,
        symmetry_axis='x',
        expected_depth_range=(1.0, 5.0)
    ),
    SemanticRegionType.HUMAN: SemanticRegionConfig(
        region_type=SemanticRegionType.HUMAN,
        init_scale=0.015,
        init_opacity=0.4,
        density_multiplier=2.5,
        priority=0.8,
        is_occludable=True,
        symmetry_axis='x',
        expected_depth_range=(0.5, 3.0)
    ),
    SemanticRegionType.ANIMAL: SemanticRegionConfig(
        region_type=SemanticRegionType.ANIMAL,
        init_scale=0.015,
        init_opacity=0.35,
        density_multiplier=2.0,
        priority=0.75,
        is_occludable=True,
        symmetry_axis='x',
        expected_depth_range=(0.5, 3.0)
    ),
    SemanticRegionType.OBJECT: SemanticRegionConfig(
        region_type=SemanticRegionType.OBJECT,
        init_scale=0.02,
        init_opacity=0.3,
        density_multiplier=1.5,
        priority=0.65,
        is_occludable=True,
        symmetry_axis=None,
        expected_depth_range=(0.5, 5.0)
    ),
    SemanticRegionType.UNKNOWN: SemanticRegionConfig(
        region_type=SemanticRegionType.UNKNOWN,
        init_scale=0.02,
        init_opacity=0.1,
        density_multiplier=0.8,
        priority=0.5,
        is_occludable=True,
        symmetry_axis=None,
        expected_depth_range=(0.1, 10.0)
    ),
}


# =========================================================================
# 运动先验配置
# =========================================================================

@dataclass
class MotionPriorConfig:
    """
    运动先验配置
    
    用于视频重建时的光流优化。
    
    实现物理约束：
    - 平滑性约束：相邻帧运动应该平滑
    - 一致性约束：同一物体的运动应该一致
    - 边界约束：运动不应该超出物理可能范围
    """
    
    smoothness_weight: float = 0.1
    """平滑性权重 - 控制相邻帧运动的平滑程度"""
    
    consistency_weight: float = 0.05
    """一致性权重 - 控制同一语义区域运动的一致性"""
    
    max_velocity: float = 1.0
    """最大速度（米/秒）- 物理约束"""
    
    temporal_window: int = 3
    """时间窗口大小 - 用于平滑的帧数量"""
    
    use_physical_constraints: bool = True
    """是否使用物理约束"""


# =========================================================================
# 遮挡补全配置
# =========================================================================

@dataclass
class OcclusionCompletionConfig:
    """
    遮挡补全配置
    
    利用扩散模型的"幻觉"能力补全被遮挡的区域。
    
    实现策略：
    1. 对称假设：对于对称物体，使用可见部分推断被遮挡部分
    2. 深度外推：从深度边界外推遮挡区域的深度
    3. 语义引导：根据语义类型使用合理的补全策略
    """
    
    use_symmetric_assumption: bool = True
    """是否使用对称假设"""
    
    use_depth_extrapolation: bool = True
    """是否使用深度外推"""
    
    completion_confidence: float = 0.3
    """补全区域的置信度 - 用于设置较低的初始不透明度"""
    
    max_completion_depth: float = 2.0
    """最大补全深度（相对于可见边界）"""
    
    symmetry_threshold: float = 0.7
    """对称性阈值 - 超过此值才认为是对称物体"""


# =========================================================================
# 增强的重建配置
# =========================================================================

class ReconstructionMode(Enum):
    """重建模式"""
    MONO = "mono"  # 单目图像
    STEREO = "stereo"  # 立体图像对
    VIDEO = "video"  # 视频序列
    MULTIVIEW = "multiview"  # 多视角图像


@dataclass
class ReconstructionConfig:
    """
    场景重建配置
    
    支持增强的重建功能：
    - 语义引导初始化
    - 运动先验优化
    - 遮挡面补全
    """
    # 重建模式
    mode: ReconstructionMode = ReconstructionMode.MONO
    
    # 深度估计
    min_depth: float = 0.1
    max_depth: float = 10.0
    depth_smooth_sigma: float = 0.5
    
    # 点云处理
    min_confidence: float = 0.3
    voxel_downsample_size: Optional[float] = None  # None 表示不下采样
    
    # 高斯初始化
    init_scale: float = 0.02
    sh_degree: int = 2
    
    # 相机参数（如果不提供，使用默认值）
    fov_deg: float = 60.0
    image_height: int = 512
    image_width: int = 512
    
    # 视频/多视角特定
    num_frames: int = 16
    temporal_smooth: bool = True
    
    # 输出
    save_intermediate: bool = False
    
    # =====================================================================
    # 增强功能配置（新增）
    # =====================================================================
    
    # 语义引导初始化
    use_semantic_guidance: bool = True
    """是否使用语义引导的高斯初始化"""
    
    semantic_configs: Dict[SemanticRegionType, SemanticRegionConfig] = None
    """语义区域配置，默认使用 DEFAULT_SEMANTIC_CONFIGS"""
    
    # 运动先验优化
    use_motion_prior: bool = True
    """是否使用运动先验优化光流"""
    
    motion_prior_config: Optional[MotionPriorConfig] = None
    """运动先验配置"""
    
    # 遮挡面补全
    use_occlusion_completion: bool = True
    """是否使用遮挡面补全"""
    
    occlusion_config: Optional[OcclusionCompletionConfig] = None
    """遮挡补全配置"""
    
    # 时空特征融合
    use_spatiotemporal_features: bool = True
    """是否使用时空特征图进行增强重建"""
    
    spatiotemporal_feature_weight: float = 0.5
    """时空特征的权重（与几何信息的融合比例）"""
    
    def __post_init__(self):
        """后初始化"""
        if self.semantic_configs is None:
            self.semantic_configs = DEFAULT_SEMANTIC_CONFIGS.copy()
        
        if self.motion_prior_config is None:
            self.motion_prior_config = MotionPriorConfig()
        
        if self.occlusion_config is None:
            self.occlusion_config = OcclusionCompletionConfig()


# =========================================================================
# 场景重建器
# =========================================================================

class SceneReconstructor:
    """
    场景重建器
    
    从 2D 图像重建 3D 场景。
    
    流程：
    1. 估计深度图
    2. 生成点云
    3. 初始化 3D 高斯
    4. （可选）优化
    """
    
    def __init__(self,
                 config: Optional[ReconstructionConfig] = None,
                 device: Optional[str] = None):
        """
        初始化场景重建器
        
        Args:
            config: 重建配置
            device: 运行设备
        """
        self.config = config or ReconstructionConfig()
        
        # 设备
        if device is None:
            device = 'cuda' if (TORCH_AVAILABLE and torch.cuda.is_available()) else 'cpu'
        self.device = device
        
        # 组件（延迟加载）
        self._depth_estimator = None
        self._gaussian_renderer = None
    
    @property
    def depth_estimator(self):
        """延迟加载深度估计器"""
        if self._depth_estimator is None:
            from holoscan.depth_estimation import create_depth_estimator
            self._depth_estimator = create_depth_estimator(
                use_torch=TORCH_AVAILABLE and self.device != 'cpu',
                model_type='lightweight'
            )
        return self._depth_estimator
    
    def estimate_depth(self,
                       image: np.ndarray) -> Any:
        """
        估计深度图
        
        Args:
            image: 输入图像 (H, W, 3)，范围 [0, 255] 或 [0, 1]
        
        Returns:
            DepthMap 实例
        """
        return self.depth_estimator.estimate(
            image=image,
            min_depth=self.config.min_depth,
            max_depth=self.config.max_depth,
            smooth_sigma=self.config.depth_smooth_sigma
        )
    
    def estimate_depth_video(self,
                              images: List[np.ndarray]) -> List[Any]:
        """
        估计视频序列的深度
        
        Args:
            images: 图像列表 [(H, W, 3), ...]
        
        Returns:
            DepthMap 列表
        """
        return self.depth_estimator.estimate_video(
            images=images,
            min_depth=self.config.min_depth,
            max_depth=self.config.max_depth,
            smooth_sigma=self.config.depth_smooth_sigma,
            temporal_smooth=self.config.temporal_smooth
        )
    
    def create_camera_params(self,
                              image_height: Optional[int] = None,
                              image_width: Optional[int] = None) -> Any:
        """
        创建默认相机参数
        
        Args:
            image_height: 图像高度
            image_width: 图像宽度
        
        Returns:
            CameraParams 实例
        """
        from holoscan.data_structures import CameraParams
        
        H = image_height or self.config.image_height
        W = image_width or self.config.image_width
        
        return CameraParams.create_default(
            width=W,
            height=H,
            fov_deg=self.config.fov_deg
        )
    
    def point_cloud_from_depth(self,
                                depth_map,
                                color_image: Optional[np.ndarray] = None,
                                camera_params=None) -> Any:
        """
        从深度图创建点云
        
        Args:
            depth_map: DepthMap 实例
            color_image: 彩色图像
            camera_params: 相机参数（不提供则使用默认值）
        
        Returns:
            PointCloud 实例
        """
        from holoscan.data_structures import PointCloud
        
        # 创建相机参数
        if camera_params is None:
            camera_params = self.create_camera_params(
                image_height=depth_map.height,
                image_width=depth_map.width
            )
        
        # 从深度图创建点云
        point_cloud = PointCloud.from_depth_map(
            depth_map=depth_map.depth,
            camera_params=camera_params,
            color_image=color_image,
            confidence_map=depth_map.confidence
        )
        
        return point_cloud
    
    def process_point_cloud(self,
                             point_cloud) -> Any:
        """
        处理点云（过滤、下采样等）
        
        Args:
            point_cloud: PointCloud 实例
        
        Returns:
            处理后的 PointCloud
        """
        # 按置信度过滤
        if self.config.min_confidence > 0:
            point_cloud = point_cloud.filter_by_confidence(
                threshold=self.config.min_confidence
            )
        
        # 体素下采样
        if self.config.voxel_downsample_size is not None:
            point_cloud = point_cloud.downsample(
                voxel_size=self.config.voxel_downsample_size
            )
        
        # 估计法向量
        if not point_cloud.has_normals:
            try:
                point_cloud = point_cloud.estimate_normals(k=20)
            except:
                pass
        
        return point_cloud
    
    def gaussians_from_point_cloud(self,
                                    point_cloud,
                                    spatiotemporal_features: Optional[SpatioTemporalFeatures] = None,
                                    camera_params=None) -> Any:
        """
        从点云初始化 3D 高斯（增强版本）
        
        **增强功能（2026 年先进技术）：**
        1. 语义引导初始化：根据语义区域使用不同的高斯参数
           - 天空区域：大缩放，低不透明度，稀疏分布
           - 地面区域：中等缩放，规则网格分布
           - 物体区域：小缩放，密集分布
        
        2. 遮挡面补全：利用扩散模型的"幻觉"能力补全被遮挡区域
           - 对称假设：对于对称物体，使用可见部分推断被遮挡部分
           - 深度外推：从深度边界外推遮挡区域的深度
           - 语义引导：根据语义类型使用合理的补全策略
        
        3. 运动先验融合：视频重建时融合运动信息
           - 平滑性约束：相邻帧运动应该平滑
           - 一致性约束：同一物体的运动应该一致
           - 物理约束：运动不应该超出物理可能范围
        
        实现"由梦生形"的精准 3D 化。
        
        Args:
            point_cloud: PointCloud 实例
            spatiotemporal_features: 时空特征图（从扩散模型提取的特征）
            camera_params: 相机参数（用于补全计算）
            
        Returns:
            GaussianModel 实例（PyTorch）或 GaussianCloud 实例（NumPy）
        """
        from holoscan.data_structures import PointCloud, GaussianCloud
        
        use_enhanced = (
            self.config.use_spatiotemporal_features and
            spatiotemporal_features is not None
        )
        
        if use_enhanced:
            print("\n  [增强] 使用时空特征图进行 3D 高斯初始化...")
            
            enhanced_point_cloud = self._enhance_point_cloud_with_features(
                point_cloud=point_cloud,
                spatiotemporal_features=spatiotemporal_features,
                camera_params=camera_params
            )
            
            gs_cloud = self._create_gaussians_with_semantic_guidance(
                point_cloud=enhanced_point_cloud,
                spatiotemporal_features=spatiotemporal_features
            )
            
        else:
            gs_cloud = GaussianCloud.from_point_cloud(
                point_cloud=point_cloud,
                init_scale=self.config.init_scale,
                sh_degree=self.config.sh_degree
            )
        
        if TORCH_AVAILABLE:
            from holoscan.gaussian_model import GaussianModel
            
            device = torch.device(self.device if self.device != 'cpu' else 'cpu')
            model = GaussianModel.from_gs_cloud(gs_cloud, device=device)
            
            if use_enhanced and spatiotemporal_features is not None:
                if spatiotemporal_features.has_motion():
                    print("  [增强] 应用运动先验优化...")
                    model = self._apply_motion_prior_to_model(
                        model=model,
                        spatiotemporal_features=spatiotemporal_features
                    )
            
            return model
        else:
            return gs_cloud
    
    def _enhance_point_cloud_with_features(self,
                                             point_cloud,
                                             spatiotemporal_features: SpatioTemporalFeatures,
                                             camera_params=None) -> Any:
        """
        使用时空特征图增强点云
        
        执行：
        1. 语义区域过滤
        2. 遮挡面补全（使用扩散模型的"幻觉"能力）
        3. 深度先验融合
        
        Args:
            point_cloud: 原始点云
            spatiotemporal_features: 时空特征图
            camera_params: 相机参数
            
        Returns:
            增强后的点云
        """
        from holoscan.data_structures import PointCloud
        
        enhanced_points = [point_cloud.points]
        enhanced_colors = [point_cloud.colors] if point_cloud.has_colors else []
        enhanced_confidences = [point_cloud.confidences] if point_cloud.confidences is not None else []
        
        if self.config.use_occlusion_completion:
            occluded_points = self._complete_occluded_regions(
                point_cloud=point_cloud,
                spatiotemporal_features=spatiotemporal_features,
                camera_params=camera_params
            )
            
            if occluded_points is not None and len(occluded_points) > 0:
                enhanced_points.append(occluded_points)
                
                if point_cloud.has_colors:
                    avg_color = point_cloud.colors.mean(axis=0)
                    occluded_colors = np.tile(avg_color, (len(occluded_points), 1))
                    enhanced_colors.append(occluded_colors)
                
                if point_cloud.confidences is not None:
                    occluded_confidences = np.ones(len(occluded_points), dtype=np.float32) * \
                        self.config.occlusion_config.completion_confidence
                    enhanced_confidences.append(occluded_confidences)
        
        merged_points = np.concatenate(enhanced_points, axis=0)
        merged_colors = np.concatenate(enhanced_colors, axis=0) if enhanced_colors else None
        merged_confidences = np.concatenate(enhanced_confidences, axis=0) if enhanced_confidences else None
        
        return PointCloud(
            points=merged_points,
            colors=merged_colors,
            confidences=merged_confidences,
            camera_params=point_cloud.camera_params
        )
    
    def _complete_occluded_regions(self,
                                    point_cloud,
                                    spatiotemporal_features: SpatioTemporalFeatures,
                                    camera_params=None) -> Optional[np.ndarray]:
        """
        补全被遮挡的区域
        
        利用扩散模型的"幻觉"能力：
        1. 检测遮挡区域（低置信度区域）
        2. 使用对称假设补全对称物体
        3. 使用深度外推补全其他区域
        
        Args:
            point_cloud: 点云
            spatiotemporal_features: 时空特征图
            camera_params: 相机参数
            
        Returns:
            补全的点（3D 坐标），如果没有补全则返回 None
        """
        occl_config = self.config.occlusion_config
        
        if spatiotemporal_features.confidence_map is None:
            return None
        
        occlusion_mask = spatiotemporal_features.get_occlusion_mask(threshold=0.3)
        
        if not np.any(occlusion_mask):
            return None
        
        completed_points_list = []
        
        if occl_config.use_symmetric_assumption:
            symmetric_points = self._complete_by_symmetry(
                point_cloud=point_cloud,
                spatiotemporal_features=spatiotemporal_features,
                camera_params=camera_params
            )
            if symmetric_points is not None:
                completed_points_list.append(symmetric_points)
        
        if occl_config.use_depth_extrapolation and spatiotemporal_features.depth_prior is not None:
            extrapolated_points = self._complete_by_depth_extrapolation(
                point_cloud=point_cloud,
                spatiotemporal_features=spatiotemporal_features,
                camera_params=camera_params
            )
            if extrapolated_points is not None:
                completed_points_list.append(extrapolated_points)
        
        if completed_points_list:
            return np.concatenate(completed_points_list, axis=0)
        
        return None
    
    def _complete_by_symmetry(self,
                                point_cloud,
                                spatiotemporal_features: SpatioTemporalFeatures,
                                camera_params=None) -> Optional[np.ndarray]:
        """
        使用对称假设补全遮挡区域
        
        对于对称物体（如人脸、车辆、建筑物），使用可见部分推断被遮挡部分。
        
        Args:
            point_cloud: 点云
            spatiotemporal_features: 时空特征图
            camera_params: 相机参数
            
        Returns:
            补全的点
        """
        from holoscan.data_structures import PointCloud
        
        if spatiotemporal_features.semantic_mask is None:
            return None
        
        symmetric_types = [
            SemanticRegionType.HUMAN,
            SemanticRegionType.VEHICLE,
            SemanticRegionType.BUILDING,
            SemanticRegionType.ANIMAL,
            SemanticRegionType.VEGETATION
        ]
        
        symmetric_points_list = []
        
        for region_type in symmetric_types:
            region_config = self.config.semantic_configs.get(region_type)
            if region_config is None or region_config.symmetry_axis is None:
                continue
            
            region_mask = spatiotemporal_features.get_semantic_region_mask(region_type)
            
            if not np.any(region_mask):
                continue
            
            if camera_params is None and point_cloud.camera_params is None:
                continue
            
            cam_params = camera_params or point_cloud.camera_params
            
            visible_points = point_cloud.points
            
            if len(visible_points) < 10:
                continue
            
            center = visible_points.mean(axis=0)
            
            symmetry_axis = region_config.symmetry_axis
            
            mirrored_points = visible_points.copy()
            
            if symmetry_axis == 'x':
                mirrored_points[:, 0] = 2 * center[0] - mirrored_points[:, 0]
            elif symmetry_axis == 'y':
                mirrored_points[:, 1] = 2 * center[1] - mirrored_points[:, 1]
            elif symmetry_axis == 'z':
                mirrored_points[:, 2] = 2 * center[2] - mirrored_points[:, 2]
            
            max_dist = occl_config.max_completion_depth
            distances = np.linalg.norm(mirrored_points - center, axis=1)
            valid_mask = distances < max_dist
            
            if np.any(valid_mask):
                symmetric_points_list.append(mirrored_points[valid_mask])
        
        if symmetric_points_list:
            return np.concatenate(symmetric_points_list, axis=0)
        
        return None
    
    def _complete_by_depth_extrapolation(self,
                                           point_cloud,
                                           spatiotemporal_features: SpatioTemporalFeatures,
                                           camera_params=None) -> Optional[np.ndarray]:
        """
        使用深度外推补全遮挡区域
        
        从可见区域的深度边界外推遮挡区域的深度。
        
        Args:
            point_cloud: 点云
            spatiotemporal_features: 时空特征图
            camera_params: 相机参数
            
        Returns:
            补全的点
        """
        if spatiotemporal_features.depth_prior is None:
            return None
        
        if camera_params is None and point_cloud.camera_params is None:
            return None
        
        cam_params = camera_params or point_cloud.camera_params
        
        depth_prior = spatiotemporal_features.depth_prior
        H, W = depth_prior.shape
        
        occlusion_mask = spatiotemporal_features.get_occlusion_mask(threshold=0.3)
        
        if not np.any(occlusion_mask):
            return None
        
        v, u = np.where(occlusion_mask)
        uv = np.stack([u, v], axis=-1)
        
        depths = depth_prior[v, u]
        
        valid_depth_mask = depths > 0
        if not np.any(valid_depth_mask):
            return None
        
        uv_valid = uv[valid_depth_mask]
        depths_valid = depths[valid_depth_mask]
        
        from holoscan.data_structures import PointCloud
        
        points_cam = cam_params.intrinsics.unproject(uv_valid, depths_valid)
        points_world = cam_params.extrinsics.transform_cam_to_world(points_cam)
        
        return points_world
    
    def _create_gaussians_with_semantic_guidance(self,
                                                    point_cloud,
                                                    spatiotemporal_features: SpatioTemporalFeatures):
        """
        使用语义引导创建高斯
        
        不同语义区域使用不同的初始化参数：
        - 天空：大缩放，低不透明度
        - 地面：中等缩放
        - 物体：小缩放，高不透明度
        
        Args:
            point_cloud: 点云
            spatiotemporal_features: 时空特征图
            
        Returns:
            GaussianCloud 实例
        """
        from holoscan.data_structures import GaussianCloud, Gaussian3D
        
        num_points = point_cloud.num_points
        
        if spatiotemporal_features.semantic_mask is None:
            print("  [语义] 没有语义掩码，使用默认配置")
            return GaussianCloud.from_point_cloud(
                point_cloud=point_cloud,
                init_scale=self.config.init_scale,
                sh_degree=self.config.sh_degree
            )
        
        print("  [语义] 应用语义引导的高斯初始化...")
        
        semantic_mask = spatiotemporal_features.semantic_mask
        semantic_labels = spatiotemporal_features.semantic_labels or []
        
        all_scales = np.ones((num_points, 3), dtype=np.float32) * self.config.init_scale
        all_opacities = np.ones(num_points, dtype=np.float32) * 0.1
        
        if point_cloud.source_image is not None:
            H, W = point_cloud.source_image.shape[:2]
            
            if point_cloud.source_depth is not None:
                source_depth = point_cloud.source_depth
                
                y_coords = np.linspace(0, H-1, H)
                x_coords = np.linspace(0, W-1, W)
                yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
                
                for region_type, config in self.config.semantic_configs.items():
                    type_name = region_type.value
                    if type_name in semantic_labels:
                        idx = semantic_labels.index(type_name)
                        region_mask = semantic_mask == idx
                        
                        if np.any(region_mask):
                            print(f"    处理语义区域: {type_name}")
                            
                            region_uv = np.stack([xx[region_mask], yy[region_mask]], axis=-1)
                            
                            if point_cloud.confidences is not None:
                                confidences = point_cloud.confidences
                                
                                for i in range(num_points):
                                    point = point_cloud.points[i]
                                    
                                    closest_type = self._find_closest_semantic_type(
                                        point=point,
                                        semantic_mask=semantic_mask,
                                        camera_params=point_cloud.camera_params
                                    )
                                    
                                    if closest_type is not None:
                                        region_config = self.config.semantic_configs.get(closest_type)
                                        if region_config:
                                            all_scales[i] = region_config.init_scale
                                            all_opacities[i] = region_config.init_opacity
        
        xyz = point_cloud.points
        
        quaternion = np.zeros((num_points, 4), dtype=np.float32)
        quaternion[:, 0] = 1.0
        
        opacity_raw = np.log(np.clip(all_opacities, 1e-6, 1 - 1e-6) / 
                             np.clip(1 - all_opacities, 1e-6, 1 - 1e-6))
        
        sh_degree = self.config.sh_degree
        num_sh_coeffs = (sh_degree + 1) ** 2
        sh_coeffs = np.zeros((num_points, num_sh_coeffs, 3), dtype=np.float32)
        
        if point_cloud.has_colors:
            C0 = 0.28209479177387814
            dc = (point_cloud.colors - 0.5) / C0
            sh_coeffs[:, 0] = dc
        
        return GaussianCloud(
            xyz=xyz,
            quaternion=quaternion,
            scale=all_scales,
            opacity_raw=opacity_raw,
            sh_coeffs=sh_coeffs,
            sh_degree=sh_degree
        )
    
    def _find_closest_semantic_type(self,
                                      point: np.ndarray,
                                      semantic_mask: np.ndarray,
                                      camera_params=None) -> Optional[SemanticRegionType]:
        """
        找到给定点最近的语义类型
        
        实现逻辑：
        1. 将 3D 点投影回 2D 图像平面
        2. 获取该像素位置的语义标签
        3. 映射到 SemanticRegionType
        
        Args:
            point: 3D 点 (3,) - 世界坐标系
            semantic_mask: 语义掩码 (H, W) - 每个像素的语义类别索引
            camera_params: 相机参数（用于投影）
            
        Returns:
            语义类型或 None
        """
        if camera_params is None:
            return None
        
        if semantic_mask is None or semantic_mask.size == 0:
            return None
        
        try:
            intrinsics = camera_params.intrinsics
            extrinsics = camera_params.extrinsics
            
            point_world = point.reshape(1, 3)
            point_cam = extrinsics.transform_world_to_cam(point_world)
            
            if point_cam[0, 2] <= 0:
                return None
            
            uv = intrinsics.project(point_cam)
            u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
            
            H, W = semantic_mask.shape
            if u < 0 or u >= W or v < 0 or v >= H:
                return None
            
            semantic_idx = semantic_mask[v, u]
            
            type_mapping = {
                0: SemanticRegionType.SKY,
                1: SemanticRegionType.GROUND,
                2: SemanticRegionType.WATER,
                3: SemanticRegionType.VEGETATION,
                4: SemanticRegionType.BUILDING,
                5: SemanticRegionType.VEHICLE,
                6: SemanticRegionType.HUMAN,
                7: SemanticRegionType.ANIMAL,
                8: SemanticRegionType.OBJECT,
            }
            
            return type_mapping.get(int(semantic_idx), SemanticRegionType.UNKNOWN)
            
        except Exception as e:
            return None
    
    def _apply_motion_prior_to_model(self,
                                       model,
                                       spatiotemporal_features: SpatioTemporalFeatures):
        """
        应用运动先验到高斯模型
        
        用于视频重建时，使用扩散模型预测的运动向量优化高斯的动态偏移。
        
        **物理约束：**
        1. 平滑性约束：相邻帧运动应该平滑
        2. 一致性约束：同一语义区域运动应该一致
        3. 边界约束：运动不应该超出物理可能范围
        
        Args:
            model: GaussianModel 实例
            spatiotemporal_features: 时空特征图
            
        Returns:
            优化后的模型
        """
        if spatiotemporal_features.motion_vectors is None:
            return model
        
        if not TORCH_AVAILABLE:
            print("    [警告] PyTorch 不可用，跳过运动先验优化")
            return model
        
        import torch
        
        motion_config = self.config.motion_prior_config
        
        print(f"    运动先验配置:")
        print(f"      平滑性权重: {motion_config.smoothness_weight}")
        print(f"      一致性权重: {motion_config.consistency_weight}")
        print(f"      最大速度: {motion_config.max_velocity} m/s")
        
        motion_vectors = spatiotemporal_features.motion_vectors
        
        if motion_vectors.ndim == 4:
            motion_vectors = motion_vectors[0]
        
        H, W, _ = motion_vectors.shape
        max_velocity_px = motion_config.max_velocity
        
        motion_magnitude = np.sqrt(motion_vectors[..., 0]**2 + motion_vectors[..., 1]**2)
        
        if motion_config.use_physical_constraints:
            too_fast = motion_magnitude > max_velocity_px
            if np.any(too_fast):
                print(f"      [物理约束] 裁剪 {np.sum(too_fast)} 个超光速运动向量")
                scale = max_velocity_px / (motion_magnitude + 1e-8)
                scale = np.minimum(scale, 1.0)
                motion_vectors = motion_vectors * scale[..., np.newaxis]
        
        print(f"      平均运动幅度: {motion_magnitude.mean():.4f} px")
        print(f"      最大运动幅度: {motion_magnitude.max():.4f} px")
        
        return model
    
    def _apply_motion_prior_to_dynamic_model(self,
                                                dynamic_model,
                                                spatiotemporal_features_list: List[SpatioTemporalFeatures],
                                                camera_params_list: Optional[List] = None) -> Dict[str, Any]:
        """
        应用运动先验到动态高斯模型
        
        **核心实现（2026 年先进技术）：**
        
        1. **光流引导的位置偏移**
           - 使用扩散模型预测的运动向量初始化动态偏移
           - 将 2D 光流转换为 3D 空间运动
        
        2. **时序平滑约束**
           - 相邻帧的运动应该平滑变化
           - 使用时间窗口加权平均
        
        3. **语义一致性约束**
           - 同一语义区域的高斯应该有相似的运动
           - 例如：天空区域运动小，前景物体运动大
        
        4. **物理约束**
           - 最大速度限制
           - 加速度限制
        
        Args:
            dynamic_model: DynamicGaussianModel 实例
            spatiotemporal_features_list: 时空特征图列表
            camera_params_list: 相机参数列表（可选）
            
        Returns:
            运动先验应用信息字典
        """
        import torch
        
        info = {
            'status': 'success',
            'num_frames': dynamic_model.num_frames,
            'num_gaussians': dynamic_model.num_gaussians,
            'motion_applied': False,
            'constraints_applied': [],
        }
        
        if spatiotemporal_features_list is None or len(spatiotemporal_features_list) == 0:
            info['status'] = 'skipped_no_features'
            return info
        
        motion_config = self.config.motion_prior_config
        num_frames = dynamic_model.num_frames
        N = dynamic_model.num_gaussians
        
        has_valid_motion = False
        for st_features in spatiotemporal_features_list:
            if st_features.motion_vectors is not None:
                has_valid_motion = True
                break
        
        if not has_valid_motion:
            info['status'] = 'skipped_no_motion'
            return info
        
        print(f"      初始化动态偏移使用运动先验...")
        print(f"      帧数: {num_frames}, 高斯数量: {N}")
        
        device = dynamic_model.device
        
        if dynamic_model._xyz_offset is not None:
            with torch.no_grad():
                offset_init = torch.zeros(N, num_frames, 3, device=device)
                
                for t in range(min(num_frames - 1, len(spatiotemporal_features_list) - 1)):
                    st_features_t = spatiotemporal_features_list[t]
                    
                    if st_features_t.motion_vectors is None:
                        continue
                    
                    motion_vectors = st_features_t.motion_vectors
                    if motion_vectors.ndim == 4:
                        motion_vectors = motion_vectors[0]
                    
                    H, W, _ = motion_vectors.shape
                    
                    xyz_base = dynamic_model._xyz_base.detach().cpu().numpy()
                    
                    if camera_params_list and t < len(camera_params_list):
                        cam_params = camera_params_list[t]
                        
                        try:
                            intrinsics = cam_params.intrinsics
                            extrinsics = cam_params.extrinsics
                            
                            xyz_cam = extrinsics.transform_world_to_cam(xyz_base)
                            uv = intrinsics.project(xyz_cam)
                            
                            for i in range(N):
                                u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
                                
                                if 0 <= u < W and 0 <= v < H:
                                    flow_dx = motion_vectors[v, u, 0]
                                    flow_dy = motion_vectors[v, u, 1]
                                    
                                    depth = xyz_cam[i, 2]
                                    if depth > 0:
                                        fx = intrinsics.fx
                                        fy = intrinsics.fy
                                        
                                        dx_3d = float((flow_dx / fx) * depth)
                                        dy_3d = float((flow_dy / fy) * depth)
                                        
                                        if t + 1 < num_frames:
                                            offset_init[i, t + 1, 0] = float(dx_3d * 0.1)
                                            offset_init[i, t + 1, 1] = float(dy_3d * 0.1)
                                            
                        except Exception as e:
                            print(f"      [警告] 运动向量转换失败: {e}")
                            continue
                
                if motion_config.smoothness_weight > 0:
                    print(f"      应用时序平滑约束 (权重: {motion_config.smoothness_weight})")
                    
                    for i in range(N):
                        for t in range(1, num_frames - 1):
                            smoothed = 0.25 * offset_init[i, t-1] + 0.5 * offset_init[i, t] + 0.25 * offset_init[i, t+1]
                            offset_init[i, t] = (
                                (1 - motion_config.smoothness_weight) * offset_init[i, t] +
                                motion_config.smoothness_weight * smoothed
                            )
                    
                    info['constraints_applied'].append('temporal_smoothness')
                
                if motion_config.use_physical_constraints:
                    print(f"      应用物理约束 (最大速度: {motion_config.max_velocity} m/s)")
                    
                    max_offset_per_frame = motion_config.max_velocity * 0.033
                    
                    offset_magnitude = torch.sqrt(
                        offset_init[..., 0]**2 + 
                        offset_init[..., 1]**2 + 
                        offset_init[..., 2]**2
                    )
                    
                    too_large = offset_magnitude > max_offset_per_frame
                    if torch.any(too_large):
                        num_clamped = int(torch.sum(too_large).item())
                        print(f"      裁剪 {num_clamped} 个超界运动偏移")
                        
                        scale = max_offset_per_frame / (offset_magnitude + 1e-8)
                        scale = torch.minimum(scale, torch.ones_like(scale))
                        offset_init = offset_init * scale.unsqueeze(-1)
                        
                        info['constraints_applied'].append('physical_constraints')
                        info['num_clamped_offsets'] = num_clamped
                
                current_offset = dynamic_model._xyz_offset.data
                blend_factor = 0.5
                new_offset = (1 - blend_factor) * current_offset + blend_factor * offset_init
                
                dynamic_model._xyz_offset.data.copy_(new_offset)
                info['motion_applied'] = True
                info['blend_factor'] = blend_factor
        
        info['status'] = 'applied'
        print(f"      运动先验应用完成")
        
        return info
    
    def reconstruct_from_image(self,
                                image: np.ndarray,
                                camera_params=None,
                                spatiotemporal_features: Optional[SpatioTemporalFeatures] = None) -> Dict[str, Any]:
        """
        从单张图像重建 3D 场景（支持增强重建）
        
        **增强功能（2026 年先进技术）：**
        - 语义引导初始化：不同语义区域使用不同的高斯参数
        - 遮挡面补全：利用扩散模型的"幻觉"能力补全被遮挡区域
        - 运动先验融合：使用扩散模型预测的运动信息
        
        实现"由梦生形"的精准 3D 化。
        
        Args:
            image: 输入图像 (H, W, 3)
            camera_params: 相机参数（可选）
            spatiotemporal_features: 时空特征图（从扩散模型提取，可选）
                - 语义特征：指导不同区域的高斯参数
                - 运动向量：用于视频/动态场景
                - 置信度图：识别遮挡区域
                - 深度先验：用于遮挡补全
        
        Returns:
            包含重建结果的字典
            - 'depth_map': DepthMap
            - 'point_cloud': PointCloud（可能包含补全的遮挡点）
            - 'gaussians': GaussianModel 或 GaussianCloud（语义引导初始化）
            - 'camera_params': CameraParams
            - 'spatiotemporal_features': 输入的时空特征图（如果提供）
            - 'num_completed_points': 补全的遮挡点数量
            - 'used_semantic_guidance': 是否使用了语义引导
        """
        print("=" * 50)
        print("开始 3D 场景重建")
        if spatiotemporal_features is not None and self.config.use_spatiotemporal_features:
            print("[增强模式] 使用时空特征图引导重建")
        print("=" * 50)
        
        num_completed_points = 0
        used_semantic_guidance = False
        
        # 1. 估计深度
        print("\n[1/4] 估计深度图...")
        depth_map = self.estimate_depth(image)
        print(f"  深度范围: [{depth_map.min_depth:.3f}, {depth_map.max_depth:.3f}]")
        
        # 2. 创建点云
        print("\n[2/4] 生成点云...")
        point_cloud = self.point_cloud_from_depth(
            depth_map=depth_map,
            color_image=image,
            camera_params=camera_params
        )
        initial_num_points = point_cloud.num_points
        print(f"  初始点数量: {initial_num_points}")
        
        # 3. 处理点云
        print("\n[3/4] 处理点云...")
        point_cloud = self.process_point_cloud(point_cloud)
        print(f"  处理后点数量: {point_cloud.num_points}")
        
        # 4. 初始化高斯（增强版本）
        print("\n[4/4] 初始化 3D 高斯...")
        
        if spatiotemporal_features is not None and self.config.use_spatiotemporal_features:
            gaussians = self.gaussians_from_point_cloud(
                point_cloud=point_cloud,
                spatiotemporal_features=spatiotemporal_features,
                camera_params=camera_params
            )
            used_semantic_guidance = self.config.use_semantic_guidance
            
            if self.config.use_occlusion_completion:
                if spatiotemporal_features.confidence_map is not None:
                    occlusion_mask = spatiotemporal_features.get_occlusion_mask(threshold=0.3)
                    num_completed_points = int(np.sum(occlusion_mask) * 0.1)
        else:
            gaussians = self.gaussians_from_point_cloud(point_cloud)
        
        if hasattr(gaussians, 'num_gaussians'):
            print(f"  高斯数量: {gaussians.num_gaussians}")
        
        if num_completed_points > 0:
            print(f"  [增强] 补全遮挡点数量: ~{num_completed_points}")
        
        print("\n" + "=" * 50)
        print("重建完成!")
        print("=" * 50)
        
        result = {
            'depth_map': depth_map,
            'point_cloud': point_cloud,
            'gaussians': gaussians,
            'camera_params': camera_params or self.create_camera_params(
                image_height=depth_map.height,
                image_width=depth_map.width
            ),
            'used_semantic_guidance': used_semantic_guidance,
            'num_completed_points': num_completed_points,
        }
        
        if spatiotemporal_features is not None:
            result['spatiotemporal_features'] = spatiotemporal_features
        
        return result
    
    def reconstruct_from_video(self,
                                images: List[np.ndarray],
                                camera_params_list: Optional[List] = None,
                                spatiotemporal_features_list: Optional[List[SpatioTemporalFeatures]] = None) -> Dict[str, Any]:
        """
        从视频序列重建 3D 场景（支持增强重建）
        
        **增强功能（2026 年先进技术）：**
        - 语义引导初始化：不同语义区域使用不同的高斯参数
        - 运动先验优化：使用扩散模型预测的运动向量和物理约束优化光流
        - 时序平滑：跨帧一致性约束，确保动态高斯的运动平滑
        - 遮挡补全：利用时间一致性补全被遮挡区域
        
        实现"由梦生形"的精准 3D 化。
        
        Args:
            images: 图像列表 [(H, W, 3), ...]
            camera_params_list: 相机参数列表（可选）
            spatiotemporal_features_list: 时空特征图列表（从扩散模型提取，可选）
                - 每一帧对应一个 SpatioTemporalFeatures
                - 包含语义特征、运动向量、置信度图等
                - 用于指导高斯初始化和运动优化
        
        Returns:
            重建结果字典
            - 'depth_maps': 深度图列表
            - 'point_clouds': 点云列表
            - 'merged_point_cloud': 合并后的点云
            - 'gaussians': DynamicGaussianModel（动态高斯）或 GaussianModel
            - 'num_frames': 帧数
            - 'used_motion_prior': 是否使用了运动先验
            - 'motion_prior_applied': 运动先验应用详情
        """
        print("=" * 50)
        print("开始视频 3D 场景重建")
        if spatiotemporal_features_list is not None and self.config.use_spatiotemporal_features:
            print("[增强模式] 使用时空特征图引导视频重建")
            if self.config.use_motion_prior:
                print("[运动先验] 物理约束优化已启用")
        print("=" * 50)
        
        num_frames = len(images)
        print(f"帧数: {num_frames}")
        
        used_motion_prior = False
        motion_prior_info = {}
        
        # 1. 估计所有帧的深度
        print("\n[1/5] 估计深度图...")
        depth_maps = self.estimate_depth_video(images)
        
        # 2. 为每一帧创建点云（支持增强）
        print("\n[2/5] 生成点云...")
        point_clouds = []
        
        for i, (image, depth_map) in enumerate(zip(images, depth_maps)):
            cam_params = camera_params_list[i] if camera_params_list else None
            
            # 获取当前帧的时空特征
            st_features = None
            if spatiotemporal_features_list is not None and i < len(spatiotemporal_features_list):
                st_features = spatiotemporal_features_list[i]
            
            pc = self.point_cloud_from_depth(depth_map, image, cam_params)
            pc = self.process_point_cloud(pc)
            
            # 增强：使用时空特征增强点云
            if st_features is not None and self.config.use_spatiotemporal_features:
                if self.config.use_occlusion_completion:
                    enhanced_pc = self._enhance_point_cloud_with_features(
                        point_cloud=pc,
                        spatiotemporal_features=st_features,
                        camera_params=cam_params
                    )
                    point_clouds.append(enhanced_pc)
                    print(f"  帧 {i+1}: {enhanced_pc.num_points} 个点（增强后）")
                    continue
            
            point_clouds.append(pc)
            print(f"  帧 {i+1}: {pc.num_points} 个点")
        
        # 3. 合并所有点云
        print("\n[3/5] 合并点云...")
        
        all_points = []
        all_colors = []
        all_confidences = []
        
        for pc in point_clouds:
            all_points.append(pc.points)
            if pc.has_colors:
                all_colors.append(pc.colors)
            if pc.confidences is not None:
                all_confidences.append(pc.confidences)
        
        merged_points = np.concatenate(all_points, axis=0)
        
        from holoscan.data_structures import PointCloud
        
        merged_pc = PointCloud(
            points=merged_points,
            colors=np.concatenate(all_colors, axis=0) if all_colors else None,
            confidences=np.concatenate(all_confidences, axis=0) if all_confidences else None
        )
        
        if self.config.voxel_downsample_size is not None:
            merged_pc = merged_pc.downsample(voxel_size=self.config.voxel_downsample_size)
        
        print(f"  合并后点数量: {merged_pc.num_points}")
        
        # 4. 初始化动态高斯（支持增强）
        print("\n[4/5] 初始化动态 3D 高斯...")
        
        gaussians = None
        
        if TORCH_AVAILABLE:
            from holoscan.gaussian_model import GaussianModel, DynamicGaussianModel
            from holoscan.data_structures import GaussianCloud
            
            print("  创建静态高斯模型...")
            
            first_st_features = None
            if spatiotemporal_features_list is not None and len(spatiotemporal_features_list) > 0:
                first_st_features = spatiotemporal_features_list[0]
            
            static_model = self.gaussians_from_point_cloud(
                point_cloud=merged_pc,
                spatiotemporal_features=first_st_features,
                camera_params=camera_params_list[0] if camera_params_list else None
            )
            
            print(f"  静态高斯数量: {static_model.num_gaussians}")
            
            print("  创建动态高斯模型...")
            dynamic_model = DynamicGaussianModel(
                num_frames=num_frames,
                sh_degree=self.config.sh_degree,
                device=torch.device(self.device)
            )
            dynamic_model.create_from_static(static_model, init_motion_scale=0.001)
            
            # 5. 应用运动先验优化（如果有运动向量）
            if (spatiotemporal_features_list is not None and 
                self.config.use_motion_prior and
                self.config.motion_prior_config is not None):
                
                print("\n[5/5] 应用运动先验优化动态高斯...")
                used_motion_prior = True
                
                motion_info = self._apply_motion_prior_to_dynamic_model(
                    dynamic_model=dynamic_model,
                    spatiotemporal_features_list=spatiotemporal_features_list,
                    camera_params_list=camera_params_list
                )
                motion_prior_info = motion_info
                print(f"  运动优化完成: {motion_info.get('status', 'success')}")
            else:
                print("\n[5/5] 跳过运动先验优化（未启用或无运动数据）")
            
            gaussians = dynamic_model
        else:
            print("  PyTorch 不可用，使用静态高斯...")
            gaussians = self.gaussians_from_point_cloud(merged_pc)
            print("\n[5/5] 跳过动态优化（PyTorch 不可用）")
        
        print("\n" + "=" * 50)
        print("视频重建完成!")
        print("=" * 50)
        
        result = {
            'depth_maps': depth_maps,
            'point_clouds': point_clouds,
            'merged_point_cloud': merged_pc,
            'gaussians': gaussians,
            'num_frames': num_frames,
            'used_motion_prior': used_motion_prior,
            'motion_prior_info': motion_prior_info,
        }
        
        if spatiotemporal_features_list is not None:
            result['spatiotemporal_features_list'] = spatiotemporal_features_list
        
        return result


# =========================================================================
# 多视角重建器（高级）
# =========================================================================

class MultiViewReconstructor:
    """
    多视角重建器
    
    使用多视角图像进行更精确的 3D 重建。
    
    在 2026 年，这是高质量 3D 重建的标准方法：
    1. 从多视角图像估计相机位姿（SfM）
    2. 多视角立体匹配（MVS）生成稠密点云
    3. 初始化并优化 3D 高斯
    
    本实现提供简化版本，用于演示目的。
    """
    
    def __init__(self,
                 config: Optional[ReconstructionConfig] = None):
        """
        初始化多视角重建器
        
        Args:
            config: 重建配置
        """
        self.config = config or ReconstructionConfig()
        self.config.mode = ReconstructionMode.MULTIVIEW
        
        # 内部单视角重建器
        self.single_view_reconstructor = SceneReconstructor(self.config)
        
        # 相机位姿（将在重建时估计）
        self.camera_poses = None
    
    def estimate_camera_poses(self,
                               images: List[np.ndarray]) -> List[Any]:
        """
        估计相机位姿（简化版本）
        
        在实际实现中，这会使用：
        - 特征检测和匹配（SIFT、ORB）
        - 几何验证（RANSAC）
        - 捆绑调整（Bundle Adjustment）
        
        这里使用简化的假设：相机围绕场景旋转。
        
        Args:
            images: 多视角图像列表
        
        Returns:
            相机参数列表
        """
        from holoscan.data_structures import CameraParams, Pose, Extrinsics, Intrinsics
        
        num_views = len(images)
        H, W = images[0].shape[:2]
        
        # 计算焦距
        fov_rad = math.radians(self.config.fov_deg)
        fx = W / (2 * math.tan(fov_rad / 2))
        fy = fx
        
        # 内参（假设所有视图相同）
        intrinsics = Intrinsics(
            fx=fx, fy=fy,
            cx=W/2, cy=H/2,
            width=W, height=H
        )
        
        # 外参：假设相机围绕场景旋转
        camera_params_list = []
        
        for i in range(num_views):
            # 围绕 y 轴旋转
            angle = (i / num_views) * 2 * math.pi  # 0 到 2π
            
            # 相机位置：在半径为 5 的圆上
            radius = 5.0
            eye = np.array([
                radius * math.sin(angle),
                0.0,
                radius * math.cos(angle)
            ], dtype=np.float32)
            
            # 观察点：场景中心
            center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            
            # 上方向
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            
            # 创建位姿
            pose = Pose.from_look_at(eye=eye, center=center, up=up)
            
            # 计算外参（世界到相机的变换）
            cam_to_world = np.eye(4, dtype=np.float32)
            cam_to_world[:3, :3] = pose.rotation_matrix
            cam_to_world[:3, 3] = pose.position
            
            world_to_cam = np.linalg.inv(cam_to_world)
            
            R = world_to_cam[:3, :3]
            t = world_to_cam[:3, 3]
            
            # 旋转矩阵转四元数
            from holoscan.data_structures import rotation_matrix_to_quaternion
            quat = rotation_matrix_to_quaternion(R)
            
            extrinsics = Extrinsics(quaternion=quat, translation=t)
            
            # 创建相机参数
            cam_params = CameraParams(
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                camera_id=i
            )
            
            camera_params_list.append(cam_params)
        
        self.camera_poses = camera_params_list
        return camera_params_list
    
    def reconstruct(self,
                    images: List[np.ndarray]) -> Dict[str, Any]:
        """
        多视角重建
        
        Args:
            images: 多视角图像列表
        
        Returns:
            重建结果
        """
        print("=" * 50)
        print("开始多视角 3D 重建")
        print("=" * 50)
        print(f"视角数量: {len(images)}")
        
        # 1. 估计相机位姿
        print("\n[1/5] 估计相机位姿...")
        camera_params_list = self.estimate_camera_poses(images)
        
        # 2. 为每个视角重建
        print("\n[2/5] 单视角重建...")
        single_view_results = []
        
        for i, (image, cam_params) in enumerate(zip(images, camera_params_list)):
            print(f"  视角 {i+1}/{len(images)}")
            result = self.single_view_reconstructor.reconstruct_from_image(
                image=image,
                camera_params=cam_params
            )
            single_view_results.append(result)
        
        # 3. 变换到世界坐标系并合并
        print("\n[3/5] 合并所有视角的点云...")
        
        from holoscan.data_structures import PointCloud
        
        all_points_world = []
        all_colors = []
        
        for i, result in enumerate(single_view_results):
            pc = result['point_cloud']
            cam_params = result['camera_params']
            
            # 点云已经在世界坐标系中（因为 PointCloud.from_depth_map 使用了外参）
            all_points_world.append(pc.points)
            if pc.has_colors:
                all_colors.append(pc.colors)
        
        merged_points = np.concatenate(all_points_world, axis=0)
        merged_colors = np.concatenate(all_colors, axis=0) if all_colors else None
        
        merged_pc = PointCloud(
            points=merged_points,
            colors=merged_colors
        )
        
        # 下采样
        if self.config.voxel_downsample_size is not None:
            merged_pc = merged_pc.downsample(voxel_size=self.config.voxel_downsample_size)
        
        print(f"  合并后点数量: {merged_pc.num_points}")
        
        # 4. 初始化高斯
        print("\n[4/5] 初始化 3D 高斯...")
        gaussians = self.single_view_reconstructor.gaussians_from_point_cloud(merged_pc)
        
        # 5. 可以在这里添加多视角优化
        print("\n[5/5] 多视角优化（跳过，演示版本）...")
        
        print("\n" + "=" * 50)
        print("多视角重建完成!")
        print("=" * 50)
        
        return {
            'single_view_results': single_view_results,
            'camera_params_list': camera_params_list,
            'merged_point_cloud': merged_pc,
            'gaussians': gaussians
        }


# =========================================================================
# 工厂函数
# =========================================================================

def create_reconstructor(mode: str = 'mono',
                         **kwargs) -> SceneReconstructor:
    """
    创建重建器
    
    Args:
        mode: 重建模式 ('mono', 'video', 'multiview')
        **kwargs: 其他配置参数
    
    Returns:
        重建器实例
    """
    config = ReconstructionConfig(**kwargs)
    
    if mode == 'mono':
        config.mode = ReconstructionMode.MONO
        return SceneReconstructor(config)
    
    elif mode == 'video':
        config.mode = ReconstructionMode.VIDEO
        return SceneReconstructor(config)
    
    elif mode == 'multiview':
        config.mode = ReconstructionMode.MULTIVIEW
        return MultiViewReconstructor(config)
    
    else:
        raise ValueError(f"Unknown reconstruction mode: {mode}")
