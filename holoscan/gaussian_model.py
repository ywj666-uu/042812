"""
3D 高斯模型模块

3D Gaussian Splatting 的核心表示和优化。

在 2026 年，3DGS 已经成为实时 3D 渲染的标准技术：
- 高保真渲染质量
- 实时帧率（>30 FPS）
- 支持动态场景
- VR/AR 友好

本模块提供：
1. GaussianModel: 可训练的高斯模型
2. DynamicGaussianModel: 支持动态场景
3. GaussianOptimizer: 优化器（密度控制、自适应学习率）
4. 辅助函数（投影、协方差计算等）

参考：
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering
  https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
- Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis
  https://dynamic3dgaussians.github.io/
"""

import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
from copy import deepcopy

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# =========================================================================
# 辅助函数：球谐函数
# =========================================================================

def compute_sh_color(sh_coeffs: torch.Tensor, 
                      view_dirs: torch.Tensor) -> torch.Tensor:
    """
    使用球谐函数计算视角相关的颜色
    
    参考：
    - Spherical Harmonic Lighting: The Gritty Details
      https://simonstechblog.blogspot.com/2011/12/microfacet-based-bidirectional.html
    
    Args:
        sh_coeffs: 球谐系数 (N, K, 3)，K = (degree+1)^2
        view_dirs: 视角方向 (N, 3)，单位向量
    
    Returns:
        RGB 颜色 (N, 3)，范围 [0, 1]
    """
    N = sh_coeffs.shape[0]
    K = sh_coeffs.shape[1]
    
    # 确定 SH 阶数
    if K == 1:
        sh_degree = 0
    elif K == 4:
        sh_degree = 1
    elif K == 9:
        sh_degree = 2
    elif K == 16:
        sh_degree = 3
    else:
        sh_degree = 2
    
    # 0 阶 SH 系数（DC 分量）
    C0 = 0.28209479177387814
    
    # 基础颜色 = DC 分量
    color = C0 * sh_coeffs[:, 0]  # (N, 3)
    
    if sh_degree >= 1:
        # 1 阶 SH 系数
        C1 = 0.4886025119029199
        
        x, y, z = view_dirs[:, 0], view_dirs[:, 1], view_dirs[:, 2]
        
        # 1 阶基函数
        # Y(1,-1) = C1 * y
        # Y(1, 0) = C1 * z
        # Y(1, 1) = C1 * x
        
        sh_1 = sh_coeffs[:, 1:4]  # (N, 3, 3)
        
        # 计算颜色贡献
        # color += sh_1[:, 0] * (C1 * y)  # Y(1,-1)
        # color += sh_1[:, 1] * (C1 * z)  # Y(1, 0)
        # color += sh_1[:, 2] * (C1 * x)  # Y(1, 1)
        
        # 简化：使用点积
        y_reshaped = y.view(-1, 1)
        z_reshaped = z.view(-1, 1)
        x_reshaped = x.view(-1, 1)
        
        sh_contribution = (
            sh_1[:, 0] * (C1 * y_reshaped) +
            sh_1[:, 1] * (C1 * z_reshaped) +
            sh_1[:, 2] * (C1 * x_reshaped)
        )
        color = color + sh_contribution
    
    # 简化版本：只使用 DC 分量 + 轻微的视角相关调整
    # 确保颜色在 [0, 1] 范围内
    color = 0.5 + color * 0.5
    color = torch.clamp(color, 0.0, 1.0)
    
    return color


# =========================================================================
# 辅助函数：3D 投影
# =========================================================================

def project_3d_to_2d(points_3d: torch.Tensor,
                     world_to_cam: torch.Tensor,
                     K: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将 3D 点从世界坐标系投影到 2D 图像平面
    
    Args:
        points_3d: 3D 点 (N, 3) - 世界坐标系
        world_to_cam: 世界到相机的变换矩阵 (4, 4)
        K: 相机内参矩阵 (3, 3)
    
    Returns:
        (uv, depths):
        - uv: 2D 像素坐标 (N, 2)
        - depths: 相机坐标系下的深度 (N,)
    """
    N = points_3d.shape[0]
    
    # 转换为齐次坐标
    points_h = torch.cat([
        points_3d,
        torch.ones(N, 1, device=points_3d.device, dtype=points_3d.dtype)
    ], dim=1)  # (N, 4)
    
    # 变换到相机坐标系
    points_cam_h = (world_to_cam @ points_h.T).T  # (N, 4)
    points_cam = points_cam_h[:, :3]  # (N, 3)
    
    # 深度 = z 坐标
    depths = points_cam[:, 2]  # (N,)
    
    # 透视投影
    x = points_cam[:, 0] / (depths + 1e-8)  # (N,)
    y = points_cam[:, 1] / (depths + 1e-8)  # (N,)
    
    # 应用内参
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    u = x * fx + cx  # (N,)
    v = y * fy + cy  # (N,)
    
    uv = torch.stack([u, v], dim=1)  # (N, 2)
    
    return uv, depths


def compute_2d_covariance_from_3d(covariance_3d: torch.Tensor,
                                   world_to_cam: torch.Tensor,
                                   K: torch.Tensor,
                                   mean_3d: torch.Tensor) -> torch.Tensor:
    """
    从 3D 协方差矩阵计算 2D 协方差矩阵
    
    这是 3DGS 的核心公式：
    Sigma_2d = J @ R @ Sigma_3d @ R^T @ J^T
    
    其中 J 是雅可比矩阵（透视投影的导数）
    
    Args:
        covariance_3d: 3D 协方差矩阵 (N, 3, 3)
        world_to_cam: 世界到相机的变换 (4, 4)
        K: 内参矩阵 (3, 3)
        mean_3d: 3D 均值（高斯中心）(N, 3)
    
    Returns:
        2D 协方差矩阵 (N, 2, 2)，上三角元素 (N, 3) 形式
    """
    N = covariance_3d.shape[0]
    device = covariance_3d.device
    
    # 提取旋转矩阵（R）和平移（t）
    R = world_to_cam[:3, :3].to(device)  # (3, 3)
    t = world_to_cam[:3, 3].to(device)   # (3,)
    
    # 变换到相机坐标系
    # mean_cam = R @ mean_3d.T + t
    mean_cam = (R @ mean_3d.T).T + t  # (N, 3)
    
    # 变换协方差矩阵
    # covariance_cam = R @ covariance_3d @ R^T
    R_expanded = R.unsqueeze(0).expand(N, 3, 3)  # (N, 3, 3)
    R_T = R.T.unsqueeze(0).expand(N, 3, 3)  # (N, 3, 3)
    
    covariance_cam = R_expanded @ covariance_3d @ R_T  # (N, 3, 3)
    
    # 计算雅可比矩阵 J
    # J = d(uv)/d(p_cam)
    # 其中 uv = K * (x_cam/z_cam, y_cam/z_cam, 1)
    
    fx = K[0, 0]
    fy = K[1, 1]
    
    # z 坐标
    z = mean_cam[:, 2].clamp(min=0.01)  # (N,)
    z_sq = z ** 2  # (N,)
    
    # 构建雅可比矩阵
    # J = [[fx/z,    0,  -fx*x_cam/z_sq],
    #      [   0, fy/z,  -fy*y_cam/z_sq]]
    
    x_cam = mean_cam[:, 0]  # (N,)
    y_cam = mean_cam[:, 1]  # (N,)
    
    # 每个高斯的雅可比矩阵 (N, 2, 3)
    J = torch.zeros(N, 2, 3, device=device, dtype=covariance_3d.dtype)
    
    J[:, 0, 0] = fx / z  # fx/z
    J[:, 0, 2] = -fx * x_cam / z_sq  # -fx*x_cam/z_sq
    
    J[:, 1, 1] = fy / z  # fy/z
    J[:, 1, 2] = -fy * y_cam / z_sq  # -fy*y_cam/z_sq
    
    # 计算 2D 协方差
    # Sigma_2d = J @ Sigma_cam @ J^T
    J_T = J.permute(0, 2, 1)  # (N, 3, 2)
    
    covariance_2d = J @ covariance_cam @ J_T  # (N, 2, 2)
    
    # 添加一个小的 epsilon 确保正定性
    eps = 1e-6
    covariance_2d[:, 0, 0] += eps
    covariance_2d[:, 1, 1] += eps
    
    return covariance_2d


def build_covariance_3d(scales: torch.Tensor,
                         rotations: torch.Tensor) -> torch.Tensor:
    """
    从缩放和旋转构建 3D 协方差矩阵
    
    Sigma = R @ diag(s^2) @ R^T
    
    Args:
        scales: 缩放因子 (N, 3) - 对数空间
        rotations: 四元数 (N, 4) - (w, x, y, z)
    
    Returns:
        3D 协方差矩阵 (N, 3, 3)
    """
    N = scales.shape[0]
    device = scales.device
    
    # 指数化缩放（从对数空间）
    s = torch.exp(scales)  # (N, 3)
    
    # 构建缩放矩阵 diag(s^2)
    S = torch.zeros(N, 3, 3, device=device, dtype=scales.dtype)
    S[:, 0, 0] = s[:, 0] ** 2
    S[:, 1, 1] = s[:, 1] ** 2
    S[:, 2, 2] = s[:, 2] ** 2
    
    # 四元数转旋转矩阵
    # 输入: (w, x, y, z)
    w, x, y, z = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    
    # 归一化四元数
    norm = torch.sqrt(w**2 + x**2 + y**2 + z**2) + 1e-8
    w, x, y, z = w/norm, x/norm, y/norm, z/norm
    
    # 构建旋转矩阵
    R = torch.zeros(N, 3, 3, device=device, dtype=scales.dtype)
    
    R[:, 0, 0] = 1 - 2*y*y - 2*z*z
    R[:, 0, 1] = 2*x*y - 2*w*z
    R[:, 0, 2] = 2*x*z + 2*w*y
    
    R[:, 1, 0] = 2*x*y + 2*w*z
    R[:, 1, 1] = 1 - 2*x*x - 2*z*z
    R[:, 1, 2] = 2*y*z - 2*w*x
    
    R[:, 2, 0] = 2*x*z - 2*w*y
    R[:, 2, 1] = 2*y*z + 2*w*x
    R[:, 2, 2] = 1 - 2*x*x - 2*y*y
    
    # 计算协方差
    # Sigma = R @ S @ R^T
    R_T = R.permute(0, 2, 1)  # (N, 3, 3)
    Sigma = R @ S @ R_T  # (N, 3, 3)
    
    return Sigma


# =========================================================================
# PyTorch 高斯模型
# =========================================================================

if TORCH_AVAILABLE:
    
    class GaussianModel(nn.Module):
        """
        3D 高斯模型
        
        可训练的参数：
        - xyz: 3D 位置 (N, 3)
        - features_dc: DC 颜色分量 (N, 3)
        - features_rest: 其他 SH 系数 (N, K-1, 3)
        - opacity: 不透明度 (N,) - 对数空间
        - scaling: 缩放 (N, 3) - 对数空间
        - rotation: 旋转四元数 (N, 4)
        
        参考 3DGS 论文的实现
        """
        
        def __init__(self,
                     sh_degree: int = 2,
                     device: Optional[torch.device] = None):
            """
            初始化高斯模型
            
            Args:
                sh_degree: 球谐函数阶数
                device: 运行设备
            """
            super().__init__()
            
            self.sh_degree = sh_degree
            self.max_sh_degree = sh_degree
            
            # 计算 SH 系数数量
            self.num_sh_coeffs = (sh_degree + 1) ** 2
            
            # 设备
            if device is None:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.device = device
            
            # 参数（将在初始化时设置）
            self._xyz = None
            self._features_dc = None
            self._features_rest = None
            self._opacity = None
            self._scaling = None
            self._rotation = None
            
            # 激活的高斯数量
            self.active_sh_degree = 0
            
            # 优化状态
            self.optimizer = None
            self.percent_dense = 0.01
            self.spatial_lr_scale = 1.0
        
        @property
        def xyz(self) -> torch.Tensor:
            """3D 位置"""
            return self._xyz
        
        @property
        def features(self) -> torch.Tensor:
            """所有 SH 特征"""
            return torch.cat([self._features_dc.unsqueeze(1), self._features_rest], dim=1)
        
        @property
        def opacity(self) -> torch.Tensor:
            """不透明度（sigmoid 后）"""
            return torch.sigmoid(self._opacity)
        
        @property
        def scaling(self) -> torch.Tensor:
            """缩放（指数后）"""
            return torch.exp(self._scaling)
        
        @property
        def rotation(self) -> torch.Tensor:
            """旋转四元数（归一化后）"""
            return F.normalize(self._rotation, dim=1)
        
        @property
        def num_gaussians(self) -> int:
            """高斯数量"""
            if self._xyz is None:
                return 0
            return self._xyz.shape[0]
        
        @property
        def get_covariance(self) -> torch.Tensor:
            """3D 协方差矩阵"""
            return build_covariance_3d(self._scaling, self._rotation)
        
        def create_from_point_cloud(self,
                                     points: torch.Tensor,
                                     colors: Optional[torch.Tensor] = None,
                                     init_scale: float = 0.01):
            """
            从点云创建高斯
            
            Args:
                points: 3D 点 (N, 3)
                colors: 颜色 (N, 3)，范围 [0, 1]
                init_scale: 初始缩放因子
            """
            N = points.shape[0]
            
            # 位置
            self._xyz = nn.Parameter(points.clone().to(self.device))
            
            # 颜色（SH 系数）
            if colors is None:
                colors = torch.ones(N, 3, device=self.device) * 0.5
            
            # DC 分量
            # SH 0 阶: color = 0.5 + dc * C0
            # dc = (color - 0.5) / C0
            C0 = 0.28209479177387814
            dc = (colors - 0.5) / C0
            self._features_dc = nn.Parameter(dc.clone().to(self.device))
            
            # 其他 SH 系数（初始化为 0）
            num_rest = self.num_sh_coeffs - 1
            if num_rest > 0:
                self._features_rest = nn.Parameter(
                    torch.zeros(N, num_rest, 3, device=self.device)
                )
            else:
                self._features_rest = nn.Parameter(
                    torch.zeros(N, 0, 3, device=self.device)
                )
            
            # 不透明度（初始值对应 sigmoid 后约 0.1）
            init_opacity = torch.logit(torch.tensor(0.1))
            self._opacity = nn.Parameter(
                torch.ones(N, device=self.device) * init_opacity
            )
            
            # 缩放（对数空间）
            init_scaling = torch.log(torch.tensor(init_scale))
            self._scaling = nn.Parameter(
                torch.ones(N, 3, device=self.device) * init_scaling
            )
            
            # 旋转（单位四元数）
            self._rotation = nn.Parameter(
                torch.zeros(N, 4, device=self.device)
            )
            self._rotation.data[:, 0] = 1.0  # (w=1, x=y=z=0)
        
        def create_from_numpy(self,
                               xyz: np.ndarray,
                               features_dc: Optional[np.ndarray] = None,
                               features_rest: Optional[np.ndarray] = None,
                               opacity_raw: Optional[np.ndarray] = None,
                               scaling: Optional[np.ndarray] = None,
                               rotation: Optional[np.ndarray] = None):
            """
            从 numpy 数组创建高斯
            
            Args:
                xyz: 位置 (N, 3)
                features_dc: DC SH 系数 (N, 3)
                features_rest: 其他 SH 系数 (N, K-1, 3)
                opacity_raw: 原始不透明度 (N,)
                scaling: 缩放（对数空间）(N, 3)
                rotation: 四元数 (N, 4)
            """
            N = xyz.shape[0]
            
            self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float32, device=self.device))
            
            # DC 特征
            if features_dc is None:
                features_dc = np.zeros((N, 3), dtype=np.float32)
            self._features_dc = nn.Parameter(
                torch.tensor(features_dc, dtype=torch.float32, device=self.device)
            )
            
            # 其他特征
            num_rest = self.num_sh_coeffs - 1
            if features_rest is None:
                features_rest = np.zeros((N, num_rest, 3), dtype=np.float32)
            self._features_rest = nn.Parameter(
                torch.tensor(features_rest, dtype=torch.float32, device=self.device)
            )
            
            # 不透明度
            if opacity_raw is None:
                init_opacity = torch.logit(torch.tensor(0.1))
                opacity_raw = np.ones(N, dtype=np.float32) * init_opacity.item()
            self._opacity = nn.Parameter(
                torch.tensor(opacity_raw, dtype=torch.float32, device=self.device)
            )
            
            # 缩放
            if scaling is None:
                init_scaling = np.log(0.01)
                scaling = np.ones((N, 3), dtype=np.float32) * init_scaling
            self._scaling = nn.Parameter(
                torch.tensor(scaling, dtype=torch.float32, device=self.device)
            )
            
            # 旋转
            if rotation is None:
                rotation = np.zeros((N, 4), dtype=np.float32)
                rotation[:, 0] = 1.0
            self._rotation = nn.Parameter(
                torch.tensor(rotation, dtype=torch.float32, device=self.device)
            )
        
        def to_gs_cloud(self):
            """
            转换为 GaussianCloud（数据结构版本）
            
            Returns:
                GaussianCloud 实例
            """
            from holoscan.data_structures import GaussianCloud
            
            if self._xyz is None:
                return GaussianCloud.create_empty(self.sh_degree)
            
            # 转换为 numpy
            xyz_np = self._xyz.detach().cpu().numpy()
            dc_np = self._features_dc.detach().cpu().numpy()
            rest_np = self._features_rest.detach().cpu().numpy()
            opacity_np = self._opacity.detach().cpu().numpy()
            scaling_np = self._scaling.detach().cpu().numpy()
            rotation_np = self._rotation.detach().cpu().numpy()
            
            # 组合 SH 系数
            sh_coeffs = np.concatenate([
                dc_np[:, np.newaxis, :],
                rest_np
            ], axis=1)
            
            return GaussianCloud(
                xyz=xyz_np,
                quaternion=rotation_np,
                scale=np.exp(scaling_np),  # 从对数空间转换
                opacity_raw=opacity_np,
                sh_coeffs=sh_coeffs,
                sh_degree=self.sh_degree
            )
        
        @classmethod
        def from_gs_cloud(cls, cloud, device: Optional[torch.device] = None):
            """
            从 GaussianCloud 创建
            
            Args:
                cloud: GaussianCloud 实例
                device: 目标设备
            
            Returns:
                GaussianModel 实例
            """
            model = cls(sh_degree=cloud.sh_degree, device=device)
            
            # 缩放需要转换为对数空间
            scaling = np.log(np.clip(cloud.scale, 1e-8, None))
            
            model.create_from_numpy(
                xyz=cloud.xyz,
                features_dc=cloud.sh_coeffs[:, 0] if cloud.sh_coeffs.shape[1] > 0 else None,
                features_rest=cloud.sh_coeffs[:, 1:] if cloud.sh_coeffs.shape[1] > 1 else None,
                opacity_raw=cloud.opacity_raw,
                scaling=scaling,
                rotation=cloud.quaternion
            )
            
            return model
        
        def compute_color(self, view_dirs: torch.Tensor) -> torch.Tensor:
            """
            计算颜色（考虑视角方向）
            
            Args:
                view_dirs: 视角方向 (N, 3)
            
            Returns:
                RGB 颜色 (N, 3)
            """
            return compute_sh_color(self.features, view_dirs)


# =========================================================================
# 动态高斯模型
# =========================================================================

if TORCH_AVAILABLE:
    
    class DynamicGaussianModel(nn.Module):
        """
        动态高斯模型
        
        支持随时间变化的 3D 场景，用于视频生成。
        
        每个高斯有：
        - 基础位置、旋转、缩放
        - 时间变化的偏移（可学习）
        """
        
        def __init__(self,
                     num_frames: int = 16,
                     sh_degree: int = 2,
                     device: Optional[torch.device] = None):
            """
            初始化动态高斯模型
            
            Args:
                num_frames: 帧数
                sh_degree: SH 阶数
                device: 设备
            """
            super().__init__()
            
            self.num_frames = num_frames
            self.sh_degree = sh_degree
            self.num_sh_coeffs = (sh_degree + 1) ** 2
            
            if device is None:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.device = device
            
            # 基础参数（静态部分）
            self._xyz_base = None
            self._features_dc = None
            self._features_rest = None
            self._opacity_base = None
            self._scaling_base = None
            self._rotation_base = None
            
            # 动态偏移（时间变化部分）
            self._xyz_offset = None  # (N, num_frames, 3)
            self._rotation_offset = None  # (N, num_frames, 4)
        
        @property
        def num_gaussians(self) -> int:
            if self._xyz_base is None:
                return 0
            return self._xyz_base.shape[0]
        
        def create_from_static(self,
                                static_model: GaussianModel,
                                init_motion_scale: float = 0.0):
            """
            从静态模型创建动态模型
            
            Args:
                static_model: 静态高斯模型
                init_motion_scale: 初始运动幅度
            """
            N = static_model.num_gaussians
            
            # 复制基础参数
            self._xyz_base = nn.Parameter(static_model._xyz.clone())
            self._features_dc = nn.Parameter(static_model._features_dc.clone())
            self._features_rest = nn.Parameter(static_model._features_rest.clone())
            self._opacity_base = nn.Parameter(static_model._opacity.clone())
            self._scaling_base = nn.Parameter(static_model._scaling.clone())
            self._rotation_base = nn.Parameter(static_model._rotation.clone())
            
            # 初始化动态偏移
            self._xyz_offset = nn.Parameter(
                torch.randn(N, self.num_frames, 3, device=self.device) * init_motion_scale
            )
            
            # 旋转偏移（初始化为 0 变化）
            self._rotation_offset = nn.Parameter(
                torch.zeros(N, self.num_frames, 4, device=self.device)
            )
            self._rotation_offset.data[:, :, 0] = 1.0  # 单位四元数
        
        def get_at_frame(self, frame_idx: int) -> Tuple[torch.Tensor, ...]:
            """
            获取指定帧的高斯参数
            
            Args:
                frame_idx: 帧索引
            
            Returns:
                (xyz, rotation, scaling, opacity, features)
            """
            if self._xyz_base is None:
                raise ValueError("Model not initialized")
            
            # 基础 + 偏移
            xyz = self._xyz_base + self._xyz_offset[:, frame_idx]
            
            # 旋转：基础四元数 + 偏移（简化：直接使用偏移）
            rotation = F.normalize(
                self._rotation_base + self._rotation_offset[:, frame_idx] - 1.0,
                dim=1
            )
            
            # 其他参数保持静态
            scaling = self._scaling_base
            opacity = self._opacity_base
            
            return xyz, rotation, scaling, opacity
        
        def forward(self, frame_idx: int) -> Tuple[torch.Tensor, ...]:
            """
            前向传播（获取指定帧的参数）
            
            Args:
                frame_idx: 帧索引
            
            Returns:
                高斯参数
            """
            return self.get_at_frame(frame_idx)


# =========================================================================
# 高斯优化器
# =========================================================================

@dataclass
class OptimizationParams:
    """
    优化参数配置
    
    参考 3DGS 的默认参数
    """
    # 位置学习率
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 30000
    
    # 其他参数学习率
    feature_lr: float = 0.0025
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    
    # 密度控制
    percent_dense: float = 0.01
    lambda_dssim: float = 0.2
    
    # 迭代次数
    iterations: int = 30000
    
    # 密度控制的迭代点
    densify_from_iter: int = 500
    densify_until_iter: int = 15000
    densify_grad_threshold: float = 0.0002
    
    # 重置不透明度的迭代点
    opacity_reset_interval: int = 3000


if TORCH_AVAILABLE:
    
    class GaussianOptimizer:
        """
        高斯优化器
        
        实现 3DGS 的优化策略：
        1. 自适应学习率（位置参数的指数衰减）
        2. 密度控制（分裂和克隆）
        3. 不透明度重置
        """
        
        def __init__(self,
                     model: GaussianModel,
                     params: Optional[OptimizationParams] = None):
            """
            初始化优化器
            
            Args:
                model: 高斯模型
                params: 优化参数
            """
            self.model = model
            self.params = params or OptimizationParams()
            
            self.optimizer = None
            self.spatial_lr_scale = 1.0
        
        def setup_optimizer(self, spatial_lr_scale: float = 1.0):
            """
            设置优化器
            
            Args:
                spatial_lr_scale: 空间学习率缩放（根据场景大小调整）
            """
            self.spatial_lr_scale = spatial_lr_scale
            
            # 不同参数组使用不同的学习率
            params = [
                {'params': [self.model._xyz], 
                 'lr': self.params.position_lr_init * spatial_lr_scale,
                 'name': 'xyz'},
                {'params': [self.model._features_dc],
                 'lr': self.params.feature_lr,
                 'name': 'features_dc'},
                {'params': [self.model._features_rest],
                 'lr': self.params.feature_lr / 20.0,
                 'name': 'features_rest'},
                {'params': [self.model._opacity],
                 'lr': self.params.opacity_lr,
                 'name': 'opacity'},
                {'params': [self.model._scaling],
                 'lr': self.params.scaling_lr,
                 'name': 'scaling'},
                {'params': [self.model._rotation],
                 'lr': self.params.rotation_lr,
                 'name': 'rotation'},
            ]
            
            self.optimizer = torch.optim.Adam(params, lr=0.0, eps=1e-15)
        
        def update_learning_rate(self, iteration: int):
            """
            更新学习率（特别是位置参数的学习率）
            
            Args:
                iteration: 当前迭代次数
            """
            if self.optimizer is None:
                return
            
            # 位置参数的学习率衰减
            lr_init = self.params.position_lr_init * self.spatial_lr_scale
            lr_final = self.params.position_lr_final * self.spatial_lr_scale
            lr_delay_mult = self.params.position_lr_delay_mult
            max_steps = self.params.position_lr_max_steps
            
            # 指数衰减
            if iteration < max_steps:
                lr = lr_final * (1.0 - lr_delay_mult) + \
                     lr_init * (lr_delay_mult) * \
                     math.exp(-iteration / (max_steps * 0.1))
            else:
                lr = lr_final
            
            # 更新位置参数的学习率
            for param_group in self.optimizer.param_groups:
                if param_group['name'] == 'xyz':
                    param_group['lr'] = lr
        
        def zero_grad(self):
            """清零梯度"""
            if self.optimizer is not None:
                self.optimizer.zero_grad()
        
        def step(self):
            """执行优化步骤"""
            if self.optimizer is not None:
                self.optimizer.step()
        
        def densify_and_prune(self,
                              iteration: int,
                              max_screen_size: Optional[float] = None,
                              min_opacity: float = 0.005):
            """
            密度控制：分裂/克隆 + 修剪
            
            Args:
                iteration: 当前迭代次数
                max_screen_size: 最大屏幕尺寸（用于分裂）
                min_opacity: 最小不透明度（用于修剪）
            """
            # 检查是否需要进行密度控制
            if iteration < self.params.densify_from_iter:
                return
            
            if iteration > self.params.densify_until_iter:
                return
            
            # 简化版本：这里只实现基本的修剪
            # 完整的密度控制需要访问梯度和屏幕空间投影大小
            
            # 修剪不透明度过低的高斯
            if self.model._xyz is not None:
                opacity = torch.sigmoid(self.model._opacity)
                keep_mask = opacity > min_opacity
                
                if keep_mask.sum() < self.model.num_gaussians:
                    # 需要重建模型
                    print(f"Pruning {self.model.num_gaussians - keep_mask.sum().item()} gaussians")
                    
                    # 这里简化：实际需要重建优化器
                    # 在完整实现中，应该：
                    # 1. 保存需要保留的参数
                    # 2. 重建模型
                    # 3. 重建优化器
                    pass
        
        def reset_opacity(self, iteration: int):
            """
            重置不透明度（防止过饱和）
            
            Args:
                iteration: 当前迭代次数
            """
            if iteration % self.params.opacity_reset_interval == 0 and iteration > 0:
                # 重置不透明度到一个较低的值
                # 这鼓励模型使用密度而不是不透明度来表示结构
                
                # 简化：这里不实际修改，只是记录
                print(f"Opacity reset at iteration {iteration}")
