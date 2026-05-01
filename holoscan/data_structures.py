"""
3D 数据结构模块

定义 3D Gaussian Splatting 和 3D 场景重建所需的核心数据结构：

1. 相机参数（CameraParams）
   - Intrinsics: 相机内参（焦距、主点）
   - Extrinsics: 相机外参（位置、旋转）
   - Pose: 6-DOF 位姿表示

2. 点云（PointCloud）
   - 从深度图反投影得到的 3D 点
   - 包含颜色、法线、置信度

3. 3D 高斯分布（Gaussian3D）
   - 3DGS 的基本渲染单元
   - 包含：位置、旋转、缩放、不透明度、球谐系数（颜色）

4. 高斯云（GaussianCloud）
   - 整个场景的高斯集合
   - 支持添加、删除、优化

参考：
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering
  https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
"""

import math
import numpy as np
from typing import List, Optional, Tuple, Union, Dict, Any
from dataclasses import dataclass, field
from copy import deepcopy

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# =========================================================================
# 辅助函数：四元数和旋转矩阵
# =========================================================================

def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """
    四元数转旋转矩阵
    
    Args:
        quat: 四元数 (w, x, y, z) 或 (x, y, z, w)
    
    Returns:
        3x3 旋转矩阵
    """
    if quat.shape[-1] == 4:
        w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    else:
        x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    
    # 归一化
    norm = np.sqrt(w**2 + x**2 + y**2 + z**2)
    w, x, y, z = w/norm, x/norm, y/norm, z/norm
    
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ], dtype=np.float32)
    
    return R


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    旋转矩阵转四元数
    
    Args:
        R: 3x3 旋转矩阵
    
    Returns:
        四元数 (w, x, y, z)
    """
    trace = np.trace(R)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    
    return np.array([w, x, y, z], dtype=np.float32)


# =========================================================================
# 相机参数
# =========================================================================

@dataclass
class Intrinsics:
    """
    相机内参
    
    包含焦距、主点、图像尺寸等
    """
    fx: float  # x 方向焦距
    fy: float  # y 方向焦距
    cx: float  # x 方向主点
    cy: float  # y 方向主点
    width: int  # 图像宽度
    height: int  # 图像高度
    
    # 畸变参数（可选）
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    
    @property
    def K(self) -> np.ndarray:
        """
        内参矩阵 3x3
        
        Returns:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        """
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
    
    @property
    def K_inv(self) -> np.ndarray:
        """
        逆内参矩阵
        """
        return np.array([
            [1.0/self.fx, 0.0, -self.cx/self.fx],
            [0.0, 1.0/self.fy, -self.cy/self.fy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
    
    def project(self, points_3d: np.ndarray) -> np.ndarray:
        """
        将 3D 点投影到图像平面
        
        Args:
            points_3d: 3D 点 (N, 3) - 在相机坐标系下
        
        Returns:
            2D 像素坐标 (N, 2)
        """
        # 透视投影
        x = points_3d[..., 0] / (points_3d[..., 2] + 1e-8)
        y = points_3d[..., 1] / (points_3d[..., 2] + 1e-8)
        
        # 应用内参
        u = x * self.fx + self.cx
        v = y * self.fy + self.cy
        
        return np.stack([u, v], axis=-1)
    
    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        将 2D 像素坐标反投影到相机坐标系
        
        Args:
            uv: 像素坐标 (N, 2)
            depth: 深度值 (N,)
        
        Returns:
            3D 点 (N, 3) - 在相机坐标系下
        """
        u, v = uv[..., 0], uv[..., 1]
        
        # 逆内参
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        
        # 反投影
        x_3d = x * depth
        y_3d = y * depth
        z_3d = depth
        
        return np.stack([x_3d, y_3d, z_3d], axis=-1)


@dataclass
class Extrinsics:
    """
    相机外参
    
    描述从世界坐标系到相机坐标系的变换
    """
    # 旋转表示（四元数）: (w, x, y, z)
    quaternion: np.ndarray
    
    # 平移向量: (tx, ty, tz)
    translation: np.ndarray
    
    def __post_init__(self):
        # 确保四元数是 numpy 数组
        self.quaternion = np.asarray(self.quaternion, dtype=np.float32)
        self.translation = np.asarray(self.translation, dtype=np.float32)
        
        # 归一化四元数
        self.quaternion = self.quaternion / (np.linalg.norm(self.quaternion) + 1e-8)
    
    @property
    def R(self) -> np.ndarray:
        """
        旋转矩阵 3x3
        """
        return quaternion_to_rotation_matrix(self.quaternion)
    
    @property
    def Rt(self) -> np.ndarray:
        """
        变换矩阵 3x4: [R | t]
        """
        return np.concatenate([self.R, self.translation.reshape(3, 1)], axis=1)
    
    @property
    def world_to_cam(self) -> np.ndarray:
        """
        世界到相机的变换矩阵 4x4
        """
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = self.R
        T[:3, 3] = self.translation
        return T
    
    @property
    def cam_to_world(self) -> np.ndarray:
        """
        相机到世界的变换矩阵 4x4
        """
        return np.linalg.inv(self.world_to_cam)
    
    def transform_world_to_cam(self, points_world: np.ndarray) -> np.ndarray:
        """
        将世界坐标系下的点变换到相机坐标系
        
        Args:
            points_world: 世界坐标系下的点 (N, 3)
        
        Returns:
            相机坐标系下的点 (N, 3)
        """
        return (self.R @ points_world.T).T + self.translation
    
    def transform_cam_to_world(self, points_cam: np.ndarray) -> np.ndarray:
        """
        将相机坐标系下的点变换到世界坐标系
        
        Args:
            points_cam: 相机坐标系下的点 (N, 3)
        
        Returns:
            世界坐标系下的点 (N, 3)
        """
        return (self.R.T @ (points_cam - self.translation).T).T


@dataclass
class Pose:
    """
    6-DOF 位姿
    
    更简洁的位姿表示
    """
    # 位置 (x, y, z)
    position: np.ndarray
    
    # 旋转（四元数）(w, x, y, z)
    orientation: np.ndarray
    
    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float32)
        self.orientation = np.asarray(self.orientation, dtype=np.float32)
        self.orientation = self.orientation / (np.linalg.norm(self.orientation) + 1e-8)
    
    @property
    def rotation_matrix(self) -> np.ndarray:
        return quaternion_to_rotation_matrix(self.orientation)
    
    @classmethod
    def from_look_at(cls,
                     eye: np.ndarray,
                     center: np.ndarray,
                     up: Optional[np.ndarray] = None) -> 'Pose':
        """
        从 look_at 参数创建位姿
        
        Args:
            eye: 相机位置
            center: 观察点
            up: 上方向量
        
        Returns:
            Pose 对象
        """
        if up is None:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        
        eye = np.asarray(eye, dtype=np.float32)
        center = np.asarray(center, dtype=np.float32)
        up = np.asarray(up, dtype=np.float32)
        
        # 计算朝向向量
        forward = center - eye
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        
        right = np.cross(up, forward)
        right = right / (np.linalg.norm(right) + 1e-8)
        
        up = np.cross(forward, right)
        
        # 构建旋转矩阵
        R = np.stack([right, up, forward], axis=1)
        
        # 转四元数
        quat = rotation_matrix_to_quaternion(R)
        
        return cls(position=eye, orientation=quat)


@dataclass
class CameraParams:
    """
    完整的相机参数
    
    包含内参、外参和位姿信息
    """
    intrinsics: Intrinsics
    extrinsics: Extrinsics
    
    # 可选：相机名称或 ID
    camera_id: int = 0
    camera_name: str = ""
    
    @property
    def projection_matrix(self) -> np.ndarray:
        """
        投影矩阵 P = K * [R | t]
        """
        return self.intrinsics.K @ self.extrinsics.Rt
    
    @classmethod
    def from_params(cls,
                    fx: float, fy: float, cx: float, cy: float,
                    width: int, height: int,
                    quaternion: np.ndarray, translation: np.ndarray) -> 'CameraParams':
        """
        从参数创建相机参数
        """
        intrinsics = Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
        extrinsics = Extrinsics(quaternion=quaternion, translation=translation)
        return cls(intrinsics=intrinsics, extrinsics=extrinsics)
    
    @classmethod
    def create_default(cls,
                       width: int = 512,
                       height: int = 512,
                       fov_deg: float = 60.0) -> 'CameraParams':
        """
        创建默认相机参数
        
        Args:
            width: 图像宽度
            height: 图像高度
            fov_deg: 视场角（度）
        
        Returns:
            默认相机参数
        """
        # 计算焦距
        fov_rad = math.radians(fov_deg)
        fx = width / (2 * math.tan(fov_rad / 2))
        fy = fx
        
        # 主点在中心
        cx = width / 2
        cy = height / 2
        
        # 默认外参：看向原点
        intrinsics = Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
        
        # 默认位置：(0, 0, 4) 看向 (0, 0, 0)
        eye = np.array([0.0, 0.0, 4.0], dtype=np.float32)
        center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        pose = Pose.from_look_at(eye=eye, center=center)
        
        # 计算外参：世界到相机的变换
        # 相机到世界 = pose 的变换
        # 世界到相机 = 逆
        cam_to_world = np.eye(4, dtype=np.float32)
        cam_to_world[:3, :3] = pose.rotation_matrix
        cam_to_world[:3, 3] = pose.position
        
        world_to_cam = np.linalg.inv(cam_to_world)
        
        R = world_to_cam[:3, :3]
        t = world_to_cam[:3, 3]
        
        quat = rotation_matrix_to_quaternion(R)
        extrinsics = Extrinsics(quaternion=quat, translation=t)
        
        return cls(intrinsics=intrinsics, extrinsics=extrinsics)


# =========================================================================
# 3D 边界框
# =========================================================================

@dataclass
class BoundingBox3D:
    """
    3D 边界框
    
    用于点云、高斯云的边界表示
    """
    min_point: np.ndarray  # (x_min, y_min, z_min)
    max_point: np.ndarray  # (x_max, y_max, z_max)
    
    def __post_init__(self):
        self.min_point = np.asarray(self.min_point, dtype=np.float32)
        self.max_point = np.asarray(self.max_point, dtype=np.float32)
    
    @property
    def center(self) -> np.ndarray:
        return (self.min_point + self.max_point) / 2
    
    @property
    def size(self) -> np.ndarray:
        return self.max_point - self.min_point
    
    @property
    def volume(self) -> float:
        return np.prod(self.size)
    
    def contains(self, point: np.ndarray) -> bool:
        """
        检查点是否在边界框内
        """
        return np.all(point >= self.min_point) and np.all(point <= self.max_point)
    
    def intersects(self, other: 'BoundingBox3D') -> bool:
        """
        检查与另一个边界框是否相交
        """
        return np.all(self.min_point <= other.max_point) and np.all(self.max_point >= other.min_point)
    
    def union(self, other: 'BoundingBox3D') -> 'BoundingBox3D':
        """
        与另一个边界框求并
        """
        return BoundingBox3D(
            min_point=np.minimum(self.min_point, other.min_point),
            max_point=np.maximum(self.max_point, other.max_point)
        )
    
    @classmethod
    def from_points(cls, points: np.ndarray) -> 'BoundingBox3D':
        """
        从点集创建边界框
        
        Args:
            points: 点集 (N, 3)
        
        Returns:
            边界框
        """
        points = np.asarray(points)
        min_point = points.min(axis=0)
        max_point = points.max(axis=0)
        return cls(min_point=min_point, max_point=max_point)


# =========================================================================
# 点云
# =========================================================================

@dataclass
class PointCloud:
    """
    点云数据结构
    
    包含 3D 点、颜色、法线、置信度等信息
    
    用于：
    1. 从深度图反投影
    2. 初始化 3D 高斯分布
    """
    # 核心数据
    points: np.ndarray  # (N, 3) - 3D 点坐标（世界坐标系）
    
    # 可选属性
    colors: Optional[np.ndarray] = None  # (N, 3) - RGB 颜色 [0, 1]
    normals: Optional[np.ndarray] = None  # (N, 3) - 法向量
    confidences: Optional[np.ndarray] = None  # (N,) - 置信度 [0, 1]
    depths: Optional[np.ndarray] = None  # (N,) - 原始深度值
    
    # 元数据
    camera_params: Optional[CameraParams] = None  # 生成该点云的相机参数
    source_image: Optional[np.ndarray] = None  # 源图像 (H, W, 3)
    source_depth: Optional[np.ndarray] = None  # 源深度图 (H, W)
    
    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=np.float32)
        
        if self.colors is not None:
            self.colors = np.asarray(self.colors, dtype=np.float32)
            if self.colors.max() > 1.0:
                self.colors = self.colors / 255.0
        
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float32)
        
        if self.confidences is not None:
            self.confidences = np.asarray(self.confidences, dtype=np.float32)
        
        if self.depths is not None:
            self.depths = np.asarray(self.depths, dtype=np.float32)
    
    @property
    def num_points(self) -> int:
        return len(self.points)
    
    @property
    def has_colors(self) -> bool:
        return self.colors is not None
    
    @property
    def has_normals(self) -> bool:
        return self.normals is not None
    
    @property
    def bounding_box(self) -> BoundingBox3D:
        return BoundingBox3D.from_points(self.points)
    
    def filter_by_confidence(self, threshold: float = 0.5) -> 'PointCloud':
        """
        按置信度过滤点云
        
        Args:
            threshold: 置信度阈值
        
        Returns:
            过滤后的点云
        """
        if self.confidences is None:
            return self
        
        mask = self.confidences >= threshold
        
        return PointCloud(
            points=self.points[mask],
            colors=self.colors[mask] if self.colors is not None else None,
            normals=self.normals[mask] if self.normals is not None else None,
            confidences=self.confidences[mask],
            depths=self.depths[mask] if self.depths is not None else None,
            camera_params=self.camera_params
        )
    
    def filter_by_depth_range(self, min_depth: float, max_depth: float) -> 'PointCloud':
        """
        按深度范围过滤
        
        Args:
            min_depth: 最小深度
            max_depth: 最大深度
        
        Returns:
            过滤后的点云
        """
        if self.depths is None:
            # 使用 Z 坐标作为深度
            depths = self.points[:, 2]
        else:
            depths = self.depths
        
        mask = (depths >= min_depth) & (depths <= max_depth)
        
        return PointCloud(
            points=self.points[mask],
            colors=self.colors[mask] if self.colors is not None else None,
            normals=self.normals[mask] if self.normals is not None else None,
            confidences=self.confidences[mask] if self.confidences is not None else None,
            depths=self.depths[mask] if self.depths is not None else None,
            camera_params=self.camera_params
        )
    
    def downsample(self, voxel_size: float) -> 'PointCloud':
        """
        体素下采样
        
        Args:
            voxel_size: 体素大小
        
        Returns:
            下采样后的点云
        """
        # 简单的体素网格下采样
        # 计算体素索引
        voxel_indices = np.floor(self.points / voxel_size).astype(np.int32)
        
        # 每个体素取第一个点
        _, unique_indices = np.unique(voxel_indices, axis=0, return_index=True)
        unique_indices = np.sort(unique_indices)
        
        return PointCloud(
            points=self.points[unique_indices],
            colors=self.colors[unique_indices] if self.colors is not None else None,
            normals=self.normals[unique_indices] if self.normals is not None else None,
            confidences=self.confidences[unique_indices] if self.confidences is not None else None,
            depths=self.depths[unique_indices] if self.depths is not None else None,
            camera_params=self.camera_params
        )
    
    def estimate_normals(self, k: int = 20) -> 'PointCloud':
        """
        估计法向量（使用 PCA）
        
        Args:
            k: 邻域点数量
        
        Returns:
            带法向量的点云
        """
        try:
            from sklearn.neighbors import NearestNeighbors
        except ImportError:
            # 简单的近似：假设朝向相机
            normals = np.zeros_like(self.points)
            normals[:, 2] = -1.0  # 假设朝向负 Z 方向（朝向相机）
            self.normals = normals
            return self
        
        # 构建 KD-Tree 查找邻域
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(self.points)
        distances, indices = nbrs.kneighbors(self.points)
        
        normals = np.zeros_like(self.points)
        
        for i in range(len(self.points)):
            # 获取邻域点
            neighbors = self.points[indices[i]]
            
            # 去中心化
            centered = neighbors - neighbors.mean(axis=0)
            
            # PCA
            cov = centered.T @ centered / (k - 1)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            
            # 最小特征值对应的特征向量是法向量
            normal = eigenvectors[:, 0]
            
            # 确保法向量朝向相机（假设相机在原点附近）
            if np.dot(normal, -self.points[i]) < 0:
                normal = -normal
            
            normals[i] = normal
        
        # 归一化
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
        
        return PointCloud(
            points=self.points,
            colors=self.colors,
            normals=normals,
            confidences=self.confidences,
            depths=self.depths,
            camera_params=self.camera_params
        )
    
    def transform(self, transform_matrix: np.ndarray) -> 'PointCloud':
        """
        应用变换矩阵
        
        Args:
            transform_matrix: 4x4 变换矩阵
        
        Returns:
            变换后的点云
        """
        # 齐次坐标
        points_h = np.concatenate([
            self.points,
            np.ones((self.num_points, 1), dtype=np.float32)
        ], axis=1)
        
        # 变换
        points_transformed = (transform_matrix @ points_h.T).T[:, :3]
        
        # 变换法向量
        normals_transformed = None
        if self.normals is not None:
            R = transform_matrix[:3, :3]
            normals_transformed = (R @ self.normals.T).T
        
        return PointCloud(
            points=points_transformed,
            colors=self.colors,
            normals=normals_transformed,
            confidences=self.confidences,
            depths=self.depths,
            camera_params=self.camera_params
        )
    
    @classmethod
    def from_depth_map(cls,
                       depth_map: np.ndarray,
                       camera_params: CameraParams,
                       color_image: Optional[np.ndarray] = None,
                       confidence_map: Optional[np.ndarray] = None) -> 'PointCloud':
        """
        从深度图创建点云
        
        Args:
            depth_map: 深度图 (H, W)
            camera_params: 相机参数
            color_image: 彩色图像 (H, W, 3)
            confidence_map: 置信度图 (H, W)
        
        Returns:
            点云
        """
        intrinsics = camera_params.intrinsics
        extrinsics = camera_params.extrinsics
        
        H, W = depth_map.shape
        
        # 创建像素坐标网格
        v, u = np.mgrid[0:H, 0:W]
        uv = np.stack([u, v], axis=-1).reshape(-1, 2)
        
        # 展平深度
        depths_flat = depth_map.reshape(-1)
        
        # 过滤无效深度
        valid_mask = depths_flat > 0
        uv_valid = uv[valid_mask]
        depths_valid = depths_flat[valid_mask]
        
        # 反投影到相机坐标系
        points_cam = intrinsics.unproject(uv_valid, depths_valid)
        
        # 变换到世界坐标系
        points_world = extrinsics.transform_cam_to_world(points_cam)
        
        # 提取颜色
        colors = None
        if color_image is not None:
            colors = color_image.reshape(-1, 3)[valid_mask]
        
        # 提取置信度
        confidences = None
        if confidence_map is not None:
            confidences = confidence_map.reshape(-1)[valid_mask]
        
        return cls(
            points=points_world,
            colors=colors,
            confidences=confidences,
            depths=depths_valid,
            camera_params=camera_params,
            source_image=color_image,
            source_depth=depth_map
        )


# =========================================================================
# 3D 高斯分布
# =========================================================================

@dataclass
class Gaussian3D:
    """
    单个 3D 高斯分布
    
    3D Gaussian Splatting 的基本渲染单元
    
    包含：
    - 位置 (xyz): 3D 空间中的位置
    - 旋转 (quaternion): 四元数表示的旋转
    - 缩放 (scale): 三个轴的缩放因子
    - 不透明度 (opacity): [0, 1] 的不透明度
    - 球谐系数 (sh_coeffs): 用于方向相关的颜色表示
    
    参考：
    https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
    """
    # 位置 (N, 3) 或 (3,)
    xyz: np.ndarray
    
    # 旋转四元数 (N, 4) 或 (4,) - (w, x, y, z)
    quaternion: np.ndarray
    
    # 缩放 (N, 3) 或 (3,)
    scale: np.ndarray
    
    # 不透明度 (N,) 或 scalar
    opacity: Union[float, np.ndarray]
    
    # 球谐系数 (N, (degree+1)^2, 3) 或 ((degree+1)^2, 3)
    # 0 阶：1 个系数
    # 1 阶：4 个系数
    # 2 阶：9 个系数（常用）
    # 3 阶：16 个系数
    sh_coeffs: Optional[np.ndarray] = None
    
    # SH 阶数
    sh_degree: int = 2
    
    # 是否是批量的
    is_batched: bool = False
    
    def __post_init__(self):
        # 转换为 numpy 数组
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.quaternion = np.asarray(self.quaternion, dtype=np.float32)
        self.scale = np.asarray(self.scale, dtype=np.float32)
        
        # 确定是否是批量的
        self.is_batched = self.xyz.ndim == 2
        
        # 归一化四元数
        if self.is_batched:
            norm = np.linalg.norm(self.quaternion, axis=1, keepdims=True) + 1e-8
            self.quaternion = self.quaternion / norm
        else:
            norm = np.linalg.norm(self.quaternion) + 1e-8
            self.quaternion = self.quaternion / norm
        
        # 处理不透明度
        if not np.isscalar(self.opacity):
            self.opacity = np.asarray(self.opacity, dtype=np.float32)
        
        # 处理球谐系数
        if self.sh_coeffs is not None:
            self.sh_coeffs = np.asarray(self.sh_coeffs, dtype=np.float32)
    
    @property
    def num_gaussians(self) -> int:
        """
        高斯数量
        """
        if self.is_batched:
            return len(self.xyz)
        return 1
    
    @property
    def rotation_matrix(self) -> np.ndarray:
        """
        旋转矩阵
        """
        if self.is_batched:
            R = np.zeros((self.num_gaussians, 3, 3), dtype=np.float32)
            for i in range(self.num_gaussians):
                R[i] = quaternion_to_rotation_matrix(self.quaternion[i])
            return R
        return quaternion_to_rotation_matrix(self.quaternion)
    
    @property
    def covariance_matrix(self) -> np.ndarray:
        """
        协方差矩阵
        
        计算：Sigma = R @ diag(s^2) @ R^T
        """
        if self.is_batched:
            Sigma = np.zeros((self.num_gaussians, 3, 3), dtype=np.float32)
            for i in range(self.num_gaussians):
                R = quaternion_to_rotation_matrix(self.quaternion[i])
                S = np.diag(self.scale[i] ** 2)
                Sigma[i] = R @ S @ R.T
            return Sigma
        else:
            R = self.rotation_matrix
            S = np.diag(self.scale ** 2)
            return R @ S @ R.T
    
    def get_color(self, view_dir: Optional[np.ndarray] = None) -> np.ndarray:
        """
        获取颜色（考虑视角方向）
        
        Args:
            view_dir: 视角方向（单位向量），如果为 None，使用 SH 的 0 阶系数
        
        Returns:
            RGB 颜色 [0, 1]
        """
        if self.sh_coeffs is None:
            # 没有 SH 系数，返回默认颜色
            if self.is_batched:
                return np.ones((self.num_gaussians, 3), dtype=np.float32) * 0.5
            return np.array([0.5, 0.5, 0.5], dtype=np.float32)
        
        # 简化：只使用 0 阶系数
        # 0 阶 SH 系数对应漫反射颜色
        if self.sh_coeffs.ndim == 3:
            # 批量的
            color = 0.5 + self.sh_coeffs[:, 0] * 0.28209479177387814
        else:
            # 单个的
            color = 0.5 + self.sh_coeffs[0] * 0.28209479177387814
        
        # 限制在 [0, 1]
        color = np.clip(color, 0.0, 1.0)
        
        return color
    
    @classmethod
    def from_point_cloud(cls,
                         point_cloud: PointCloud,
                         init_scale: float = 0.01,
                         use_colors: bool = True) -> 'Gaussian3D':
        """
        从点云初始化高斯分布
        
        Args:
            point_cloud: 点云
            init_scale: 初始缩放因子
            use_colors: 是否使用点云颜色
        
        Returns:
            高斯分布（批量形式）
        """
        num_points = point_cloud.num_points
        
        # 位置来自点云
        xyz = point_cloud.points
        
        # 初始旋转：单位四元数 (no rotation)
        quaternion = np.zeros((num_points, 4), dtype=np.float32)
        quaternion[:, 0] = 1.0  # (w, x, y, z) = (1, 0, 0, 0)
        
        # 初始缩放：使用置信度或统一值
        scale = np.ones((num_points, 3), dtype=np.float32) * init_scale
        
        # 初始不透明度
        if point_cloud.confidences is not None:
            opacity = point_cloud.confidences * 0.1 + 0.01  # [0.01, 0.11]
        else:
            opacity = np.ones(num_points, dtype=np.float32) * 0.05
        
        # 球谐系数
        sh_coeffs = None
        if use_colors and point_cloud.has_colors:
            # 使用 2 阶 SH（9 个系数）
            sh_degree = 2
            num_sh_coeffs = (sh_degree + 1) ** 2
            
            sh_coeffs = np.zeros((num_points, num_sh_coeffs, 3), dtype=np.float32)
            
            # 0 阶系数：颜色的 DC 分量
            # SH 0 阶基函数 = 0.28209479177387814
            # color = 0.5 + dc * 0.282...
            # dc = (color - 0.5) / 0.282...
            colors = point_cloud.colors
            dc = (colors - 0.5) / 0.28209479177387814
            sh_coeffs[:, 0] = dc
        
        return cls(
            xyz=xyz,
            quaternion=quaternion,
            scale=scale,
            opacity=opacity,
            sh_coeffs=sh_coeffs,
            sh_degree=2 if sh_coeffs is not None else 0
        )
    
    def to_batched(self) -> 'Gaussian3D':
        """
        转换为批量形式
        """
        if self.is_batched:
            return self
        
        return Gaussian3D(
            xyz=self.xyz[np.newaxis, :],
            quaternion=self.quaternion[np.newaxis, :],
            scale=self.scale[np.newaxis, :],
            opacity=np.array([self.opacity], dtype=np.float32),
            sh_coeffs=self.sh_coeffs[np.newaxis, ...] if self.sh_coeffs is not None else None,
            sh_degree=self.sh_degree
        )


@dataclass
class GaussianCloud:
    """
    高斯云 - 3DGS 的场景表示
    
    包含多个 3D 高斯分布，支持：
    - 添加/删除高斯
    - 优化
    - 场景管理
    """
    # 核心数据
    xyz: np.ndarray  # (N, 3)
    
    # 旋转 (N, 4) - (w, x, y, z)
    quaternion: np.ndarray
    
    # 缩放 (N, 3)
    scale: np.ndarray
    
    # 不透明度 (N,) - 使用 sigmoid 之前的原始值
    opacity_raw: np.ndarray
    
    # 球谐系数 (N, (degree+1)^2, 3)
    sh_coeffs: np.ndarray
    
    # SH 阶数
    sh_degree: int = 2
    
    # 激活状态（用于修剪）
    active_mask: Optional[np.ndarray] = None
    
    def __post_init__(self):
        # 转换为 numpy 数组
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.quaternion = np.asarray(self.quaternion, dtype=np.float32)
        self.scale = np.asarray(self.scale, dtype=np.float32)
        self.opacity_raw = np.asarray(self.opacity_raw, dtype=np.float32)
        self.sh_coeffs = np.asarray(self.sh_coeffs, dtype=np.float32)
        
        # 归一化四元数
        norm = np.linalg.norm(self.quaternion, axis=1, keepdims=True) + 1e-8
        self.quaternion = self.quaternion / norm
        
        # 激活掩码
        if self.active_mask is None:
            self.active_mask = np.ones(self.num_gaussians, dtype=bool)
        else:
            self.active_mask = np.asarray(self.active_mask, dtype=bool)
    
    @property
    def num_gaussians(self) -> int:
        return len(self.xyz)
    
    @property
    def num_active(self) -> int:
        return int(self.active_mask.sum())
    
    @property
    def opacity(self) -> np.ndarray:
        """
        sigmoid 后的不透明度
        """
        return 1.0 / (1.0 + np.exp(-self.opacity_raw))
    
    @property
    def bounding_box(self) -> BoundingBox3D:
        active_xyz = self.xyz[self.active_mask]
        return BoundingBox3D.from_points(active_xyz)
    
    def get_gaussian(self, index: int) -> Gaussian3D:
        """
        获取单个高斯
        
        Args:
            index: 高斯索引
        
        Returns:
            单个 3D 高斯分布
        """
        return Gaussian3D(
            xyz=self.xyz[index],
            quaternion=self.quaternion[index],
            scale=self.scale[index],
            opacity=float(self.opacity_raw[index]),
            sh_coeffs=self.sh_coeffs[index] if self.sh_coeffs is not None else None,
            sh_degree=self.sh_degree
        )
    
    def get_active_gaussians(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        获取激活的高斯
        
        Returns:
            (xyz, quaternion, scale, opacity_raw, sh_coeffs)
        """
        mask = self.active_mask
        return (
            self.xyz[mask],
            self.quaternion[mask],
            self.scale[mask],
            self.opacity_raw[mask],
            self.sh_coeffs[mask]
        )
    
    def add_gaussians(self,
                      xyz: np.ndarray,
                      quaternion: Optional[np.ndarray] = None,
                      scale: Optional[np.ndarray] = None,
                      opacity_raw: Optional[np.ndarray] = None,
                      sh_coeffs: Optional[np.ndarray] = None) -> int:
        """
        添加新的高斯
        
        Args:
            xyz: 新高斯的位置 (M, 3)
            quaternion: 旋转 (M, 4)
            scale: 缩放 (M, 3)
            opacity_raw: 原始不透明度 (M,)
            sh_coeffs: 球谐系数 (M, K, 3)
        
        Returns:
            新添加的高斯数量
        """
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.ndim == 1:
            xyz = xyz[np.newaxis, :]
        
        M = len(xyz)
        
        # 初始化缺失的参数
        if quaternion is None:
            quaternion = np.zeros((M, 4), dtype=np.float32)
            quaternion[:, 0] = 1.0
        
        if scale is None:
            scale = np.ones((M, 3), dtype=np.float32) * 0.01
        
        if opacity_raw is None:
            opacity_raw = np.ones(M, dtype=np.float32) * 0.05  # sigmoid(0.05) ≈ 0.51
        
        if sh_coeffs is None:
            num_sh_coeffs = (self.sh_degree + 1) ** 2
            sh_coeffs = np.zeros((M, num_sh_coeffs, 3), dtype=np.float32)
        
        # 追加
        self.xyz = np.concatenate([self.xyz, xyz], axis=0)
        self.quaternion = np.concatenate([self.quaternion, quaternion], axis=0)
        self.scale = np.concatenate([self.scale, scale], axis=0)
        self.opacity_raw = np.concatenate([self.opacity_raw, opacity_raw], axis=0)
        self.sh_coeffs = np.concatenate([self.sh_coeffs, sh_coeffs], axis=0)
        
        # 更新激活掩码
        new_active = np.ones(M, dtype=bool)
        self.active_mask = np.concatenate([self.active_mask, new_active], axis=0)
        
        return M
    
    def prune(self, opacity_threshold: float = 0.005) -> int:
        """
        修剪不透明度过低的高斯
        
        Args:
            opacity_threshold: 不透明度阈值
        
        Returns:
            被修剪的高斯数量
        """
        # 找出要保留的高斯
        keep_mask = self.opacity > opacity_threshold
        
        # 统计被修剪的数量
        num_pruned = int((~keep_mask).sum())
        
        # 应用修剪
        self.xyz = self.xyz[keep_mask]
        self.quaternion = self.quaternion[keep_mask]
        self.scale = self.scale[keep_mask]
        self.opacity_raw = self.opacity_raw[keep_mask]
        self.sh_coeffs = self.sh_coeffs[keep_mask]
        self.active_mask = self.active_mask[keep_mask]
        
        return num_pruned
    
    def clone(self) -> 'GaussianCloud':
        """
        深拷贝
        """
        return GaussianCloud(
            xyz=self.xyz.copy(),
            quaternion=self.quaternion.copy(),
            scale=self.scale.copy(),
            opacity_raw=self.opacity_raw.copy(),
            sh_coeffs=self.sh_coeffs.copy() if self.sh_coeffs is not None else None,
            sh_degree=self.sh_degree,
            active_mask=self.active_mask.copy() if self.active_mask is not None else None
        )
    
    @classmethod
    def from_point_cloud(cls,
                         point_cloud: PointCloud,
                         init_scale: float = 0.01,
                         sh_degree: int = 2) -> 'GaussianCloud':
        """
        从点云创建高斯云
        
        Args:
            point_cloud: 点云
            init_scale: 初始缩放
            sh_degree: SH 阶数
        
        Returns:
            高斯云
        """
        gaussian3d = Gaussian3D.from_point_cloud(
            point_cloud=point_cloud,
            init_scale=init_scale,
            use_colors=True
        )
        
        num_sh_coeffs = (sh_degree + 1) ** 2
        num_points = point_cloud.num_points
        
        # 确保 SH 系数格式正确
        if gaussian3d.sh_coeffs is None:
            sh_coeffs = np.zeros((num_points, num_sh_coeffs, 3), dtype=np.float32)
        else:
            sh_coeffs = gaussian3d.sh_coeffs
            # 如果 SH 阶数不匹配，填充或截断
            current_coeffs = sh_coeffs.shape[1]
            target_coeffs = num_sh_coeffs
            if current_coeffs < target_coeffs:
                padding = np.zeros((num_points, target_coeffs - current_coeffs, 3), dtype=np.float32)
                sh_coeffs = np.concatenate([sh_coeffs, padding], axis=1)
            elif current_coeffs > target_coeffs:
                sh_coeffs = sh_coeffs[:, :target_coeffs]
        
        # 不透明度：使用原始值（sigmoid 前）
        # 如果 opacity 是 [0, 1]，转换为 logit
        opacity = gaussian3d.opacity
        if np.isscalar(opacity):
            opacity_raw = np.ones(num_points, dtype=np.float32) * np.log(opacity / (1 - opacity + 1e-8))
        else:
            # 逆 sigmoid
            opacity = np.clip(opacity, 1e-6, 1 - 1e-6)
            opacity_raw = np.log(opacity / (1 - opacity))
        
        return cls(
            xyz=gaussian3d.xyz,
            quaternion=gaussian3d.quaternion,
            scale=gaussian3d.scale,
            opacity_raw=opacity_raw,
            sh_coeffs=sh_coeffs,
            sh_degree=sh_degree
        )
    
    @classmethod
    def create_empty(cls, sh_degree: int = 2) -> 'GaussianCloud':
        """
        创建空的高斯云
        
        Args:
            sh_degree: SH 阶数
        
        Returns:
            空高斯云
        """
        num_sh_coeffs = (sh_degree + 1) ** 2
        
        return cls(
            xyz=np.zeros((0, 3), dtype=np.float32),
            quaternion=np.zeros((0, 4), dtype=np.float32),
            scale=np.zeros((0, 3), dtype=np.float32),
            opacity_raw=np.zeros(0, dtype=np.float32),
            sh_coeffs=np.zeros((0, num_sh_coeffs, 3), dtype=np.float32),
            sh_degree=sh_degree,
            active_mask=np.zeros(0, dtype=bool)
        )


# =========================================================================
# PyTorch 版本的辅助类（如果可用）
# =========================================================================

if TORCH_AVAILABLE:
    def to_torch_tensor(arr: Optional[np.ndarray], 
                        device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        """
        转换 numpy 数组为 PyTorch 张量
        
        Args:
            arr: numpy 数组
            device: 目标设备
        
        Returns:
            PyTorch 张量
        """
        if arr is None:
            return None
        return torch.tensor(arr, dtype=torch.float32, device=device)
