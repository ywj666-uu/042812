"""
场景重建模块

从 2D 图像/视频重建 3D 场景。

主要流程：
1. 深度估计：从 2D 图像估计深度图
2. 点云生成：从深度图反投影生成点云
3. 高斯初始化：从点云初始化 3D 高斯分布
4. （可选）优化：使用多视角一致性优化高斯

在 2026 年，这是从单目图像/视频生成 3D 场景的标准流程。
"""

import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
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
# 重建配置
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
                                    point_cloud) -> Any:
        """
        从点云初始化 3D 高斯
        
        Args:
            point_cloud: PointCloud 实例
        
        Returns:
            GaussianModel 实例（PyTorch）或 GaussianCloud 实例（NumPy）
        """
        if TORCH_AVAILABLE:
            # 使用 PyTorch 版本
            from holoscan.gaussian_model import GaussianModel
            from holoscan.data_structures import GaussianCloud
            
            # 先创建 NumPy 版本的 GaussianCloud
            gs_cloud = GaussianCloud.from_point_cloud(
                point_cloud=point_cloud,
                init_scale=self.config.init_scale,
                sh_degree=self.config.sh_degree
            )
            
            # 转换为 PyTorch 版本
            device = torch.device(self.device if self.device != 'cpu' else 'cpu')
            model = GaussianModel.from_gs_cloud(gs_cloud, device=device)
            
            return model
        else:
            # 只使用 NumPy 版本
            from holoscan.data_structures import GaussianCloud
            
            return GaussianCloud.from_point_cloud(
                point_cloud=point_cloud,
                init_scale=self.config.init_scale,
                sh_degree=self.config.sh_degree
            )
    
    def reconstruct_from_image(self,
                                image: np.ndarray,
                                camera_params=None) -> Dict[str, Any]:
        """
        从单张图像重建 3D 场景
        
        Args:
            image: 输入图像 (H, W, 3)
            camera_params: 相机参数（可选）
        
        Returns:
            包含重建结果的字典
            - 'depth_map': DepthMap
            - 'point_cloud': PointCloud
            - 'gaussians': GaussianModel 或 GaussianCloud
            - 'camera_params': CameraParams
        """
        print("=" * 50)
        print("开始 3D 场景重建")
        print("=" * 50)
        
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
        print(f"  初始点数量: {point_cloud.num_points}")
        
        # 3. 处理点云
        print("\n[3/4] 处理点云...")
        point_cloud = self.process_point_cloud(point_cloud)
        print(f"  处理后点数量: {point_cloud.num_points}")
        
        # 4. 初始化高斯
        print("\n[4/4] 初始化 3D 高斯...")
        gaussians = self.gaussians_from_point_cloud(point_cloud)
        
        if hasattr(gaussians, 'num_gaussians'):
            print(f"  高斯数量: {gaussians.num_gaussians}")
        
        print("\n" + "=" * 50)
        print("重建完成!")
        print("=" * 50)
        
        return {
            'depth_map': depth_map,
            'point_cloud': point_cloud,
            'gaussians': gaussians,
            'camera_params': camera_params or self.create_camera_params(
                image_height=depth_map.height,
                image_width=depth_map.width
            )
        }
    
    def reconstruct_from_video(self,
                                images: List[np.ndarray],
                                camera_params_list: Optional[List] = None) -> Dict[str, Any]:
        """
        从视频序列重建 3D 场景
        
        Args:
            images: 图像列表
            camera_params_list: 相机参数列表（可选）
        
        Returns:
            重建结果字典
        """
        print("=" * 50)
        print("开始视频 3D 场景重建")
        print("=" * 50)
        
        num_frames = len(images)
        print(f"帧数: {num_frames}")
        
        # 1. 估计所有帧的深度
        print("\n[1/4] 估计深度图...")
        depth_maps = self.estimate_depth_video(images)
        
        # 2. 为每一帧创建点云
        print("\n[2/4] 生成点云...")
        point_clouds = []
        
        for i, (image, depth_map) in enumerate(zip(images, depth_maps)):
            cam_params = camera_params_list[i] if camera_params_list else None
            pc = self.point_cloud_from_depth(depth_map, image, cam_params)
            pc = self.process_point_cloud(pc)
            point_clouds.append(pc)
            print(f"  帧 {i+1}: {pc.num_points} 个点")
        
        # 3. 合并所有点云
        print("\n[3/4] 合并点云...")
        
        # 简单合并（更高级的方法需要配准）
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
        
        # 下采样合并后的点云
        if self.config.voxel_downsample_size is not None:
            merged_pc = merged_pc.downsample(voxel_size=self.config.voxel_downsample_size)
        
        print(f"  合并后点数量: {merged_pc.num_points}")
        
        # 4. 初始化动态高斯
        print("\n[4/4] 初始化动态 3D 高斯...")
        
        if TORCH_AVAILABLE:
            from holoscan.gaussian_model import GaussianModel, DynamicGaussianModel
            from holoscan.data_structures import GaussianCloud
            
            # 先创建静态高斯
            static_model = self.gaussians_from_point_cloud(merged_pc)
            
            # 创建动态高斯
            dynamic_model = DynamicGaussianModel(
                num_frames=num_frames,
                sh_degree=self.config.sh_degree,
                device=torch.device(self.device)
            )
            dynamic_model.create_from_static(static_model, init_motion_scale=0.001)
            
            gaussians = dynamic_model
        else:
            # 只使用静态高斯
            gaussians = self.gaussians_from_point_cloud(merged_pc)
        
        print("\n" + "=" * 50)
        print("视频重建完成!")
        print("=" * 50)
        
        return {
            'depth_maps': depth_maps,
            'point_clouds': point_clouds,
            'merged_point_cloud': merged_pc,
            'gaussians': gaussians,
            'num_frames': num_frames
        }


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
