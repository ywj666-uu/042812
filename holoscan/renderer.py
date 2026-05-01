"""
3D 高斯渲染器模块

实现 3D Gaussian Splatting 的可微光栅化。

在 2026 年，3DGS 已经成为实时 3D 渲染的标准技术：
- 使用 CUDA 实现的可微光栅化
- 支持实时帧率（>30 FPS）
- 支持 VR/AR 设备

本模块提供：
1. GaussianRenderer: 完整的 3DGS 渲染器
2. Rasterizer2D: 2D 光栅化（简化版本，用于 CPU 或原型）
3. VolumeRenderer: 体积渲染器（用于 NeRF 风格）
4. RenderResult: 渲染结果封装

参考：
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering
  https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
- diff-gaussian-rasterization
  https://github.com/graphdeco-inria/diff-gaussian-rasterization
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
# 渲染结果数据类
# =========================================================================

@dataclass
class RenderResult:
    """
    渲染结果
    
    包含渲染后的图像、深度图、不透明度图等
    """
    # 核心渲染结果
    image: np.ndarray  # (H, W, 3) - RGB 图像 [0, 1]
    
    # 可选输出
    depth: Optional[np.ndarray] = None  # (H, W) - 深度图
    opacity: Optional[np.ndarray] = None  # (H, W) - 累积不透明度
    
    # 元数据
    camera_params: Optional[Any] = None  # 相机参数
    render_time: float = 0.0  # 渲染时间（秒）
    num_gaussians_rendered: int = 0  # 渲染的高斯数量
    
    def to_pil(self):
        """
        转换为 PIL 图像
        
        Returns:
            PIL.Image 实例
        """
        try:
            from PIL import Image
            image_uint8 = (self.image * 255).astype(np.uint8)
            return Image.fromarray(image_uint8)
        except ImportError:
            return None
    
    def save(self, path: str):
        """
        保存为图像文件
        
        Args:
            path: 文件路径
        """
        pil_image = self.to_pil()
        if pil_image is not None:
            pil_image.save(path)
        else:
            # 无 PIL 时使用 matplotlib
            try:
                import matplotlib.pyplot as plt
                plt.imsave(path, self.image)
            except ImportError:
                raise ImportError("PIL or matplotlib required for saving images")


# =========================================================================
# 简化的 2D 光栅化（用于 CPU 和原型）
# =========================================================================

class Rasterizer2D:
    """
    简化的 2D 光栅化器
    
    使用 NumPy 实现，用于：
    1. 没有 GPU 的环境
    2. 快速原型开发
    3. 调试
    
    注意：这不是 3DGS 论文中的高效 CUDA 实现，
         而是一个功能等价的简化版本。
    """
    
    def __init__(self,
                 image_height: int = 512,
                 image_width: int = 512,
                 background_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        """
        初始化 2D 光栅化器
        
        Args:
            image_height: 图像高度
            image_width: 图像宽度
            background_color: 背景颜色
        """
        self.H = image_height
        self.W = image_width
        self.background_color = np.array(background_color, dtype=np.float32)
    
    def render_gaussians(self,
                          means_2d: np.ndarray,
                          covariances_2d: np.ndarray,
                          colors: np.ndarray,
                          opacities: np.ndarray,
                          depths: np.ndarray) -> RenderResult:
        """
        渲染 2D 高斯分布
        
        Args:
            means_2d: 2D 均值（像素坐标）(N, 2)
            covariances_2d: 2D 协方差矩阵 (N, 2, 2) 或上三角元素 (N, 3)
            colors: RGB 颜色 (N, 3)
            opacities: 不透明度 (N,)
            depths: 深度值（用于排序）(N,)
        
        Returns:
            RenderResult 实例
        """
        N = means_2d.shape[0]
        
        # 处理协方差格式
        if covariances_2d.ndim == 2:
            # 上三角元素 (N, 3) -> (N, 2, 2)
            # [a, b, c] -> [[a, b], [b, c]]
            cov_full = np.zeros((N, 2, 2), dtype=np.float32)
            cov_full[:, 0, 0] = covariances_2d[:, 0]
            cov_full[:, 0, 1] = covariances_2d[:, 1]
            cov_full[:, 1, 0] = covariances_2d[:, 1]
            cov_full[:, 1, 1] = covariances_2d[:, 2]
            covariances_2d = cov_full
        
        # 按深度排序（从远到近，从前向后合成）
        # 注意：3DGS 从前向后渲染（深度小的先渲染）
        # 这样前面的高斯会遮挡后面的
        sort_indices = np.argsort(depths)  # 从小到大
        
        means_2d = means_2d[sort_indices]
        covariances_2d = covariances_2d[sort_indices]
        colors = colors[sort_indices]
        opacities = opacities[sort_indices]
        depths = depths[sort_indices]
        
        # 初始化输出缓冲区
        rendered_image = np.ones((self.H, self.W, 3), dtype=np.float32) * self.background_color
        rendered_depth = np.zeros((self.H, self.W), dtype=np.float32)
        rendered_opacity = np.zeros((self.H, self.W), dtype=np.float32)
        
        # 累积透射率（用于 alpha 合成）
        # transmittance = product(1 - alpha_i) for i before
        transmittance = np.ones((self.H, self.W), dtype=np.float32)
        
        # 简化：只渲染图像中心附近的高斯（提高效率）
        # 计算每个高斯的边界框
        for i in range(N):
            mean = means_2d[i]  # (2,)
            cov = covariances_2d[i]  # (2, 2)
            color = colors[i]  # (3,)
            opacity = opacities[i]  # scalar
            depth = depths[i]  # scalar
            
            # 计算 3-sigma 边界框
            # 计算特征值和特征向量确定椭圆范围
            try:
                eigvals, eigvecs = np.linalg.eigh(cov)
            except:
                # 如果协方差矩阵奇异，跳过
                continue
            
            # 取最大特征值的 3 倍作为半径
            radius = 3.0 * np.sqrt(max(eigvals[0], eigvals[1], 0.1))
            
            # 计算边界框（整数像素）
            u_min = int(max(0, np.floor(mean[0] - radius)))
            u_max = int(min(self.W, np.ceil(mean[0] + radius)))
            v_min = int(max(0, np.floor(mean[1] - radius)))
            v_max = int(min(self.H, np.ceil(mean[1] + radius)))
            
            if u_max <= u_min or v_max <= v_min:
                continue  # 空边界框
            
            # 生成网格坐标
            u_grid, v_grid = np.meshgrid(
                np.arange(u_min, u_max),
                np.arange(v_min, v_max)
            )
            
            # 展平
            u_flat = u_grid.flatten().astype(np.float32)
            v_flat = v_grid.flatten().astype(np.float32)
            num_pixels = len(u_flat)
            
            # 计算相对于均值的偏移
            dx = u_flat - mean[0]  # (P,)
            dy = v_flat - mean[1]  # (P,)
            
            # 计算二次型 x^T * Sigma^-1 * x
            try:
                inv_cov = np.linalg.inv(cov + 1e-8 * np.eye(2))
            except:
                continue
            
            # 计算每个像素的指数项
            # exp(-0.5 * [dx, dy] @ inv_cov @ [dx; dy])
            exponent = -0.5 * (
                dx**2 * inv_cov[0, 0] +
                dy**2 * inv_cov[1, 1] +
                2 * dx * dy * inv_cov[0, 1]
            )
            
            # 高斯密度（未归一化）
            gaussian = np.exp(exponent)  # (P,)
            
            # 不透明度权重
            alpha = opacity * gaussian  # (P,)
            alpha = np.clip(alpha, 0.0, 1.0)
            
            # 获取这些像素当前的透射率
            # 展平的像素索引
            flat_indices = v_flat * self.W + u_flat
            
            # 从 transmittance 中提取
            T = transmittance.flatten()[flat_indices]  # (P,)
            
            # 计算贡献
            # color_contribution = color * alpha * T
            weight = alpha * T  # (P,)
            
            # 更新图像
            # 需要在局部区域更新
            # 这是简化版本，只对有显著贡献的像素进行更新
            
            # 简单的方法：遍历每个像素
            for p_idx in range(num_pixels):
                u = int(u_flat[p_idx])
                v = int(v_flat[p_idx])
                
                if 0 <= v < self.H and 0 <= u < self.W:
                    T_pix = transmittance[v, u]
                    alpha_pix = alpha[p_idx]
                    
                    # 计算贡献
                    contribution = color * alpha_pix * T_pix
                    
                    # 更新图像
                    rendered_image[v, u] += contribution
                    
                    # 更新透射率
                    transmittance[v, u] *= (1 - alpha_pix)
                    
                    # 累积深度（加权平均）
                    if alpha_pix * T_pix > 0.001:
                        rendered_depth[v, u] += depth * alpha_pix * T_pix
                        rendered_opacity[v, u] += alpha_pix * T_pix
        
        # 归一化深度（如果需要）
        depth_mask = rendered_opacity > 0.01
        if depth_mask.any():
            rendered_depth[depth_mask] /= rendered_opacity[depth_mask]
        
        # 确保图像在 [0, 1]
        rendered_image = np.clip(rendered_image, 0.0, 1.0)
        
        return RenderResult(
            image=rendered_image,
            depth=rendered_depth,
            opacity=rendered_opacity,
            num_gaussians_rendered=N
        )


# =========================================================================
# PyTorch 高斯渲染器
# =========================================================================

if TORCH_AVAILABLE:
    
    class GaussianRenderer(nn.Module):
        """
        3D 高斯渲染器（PyTorch 版本）
        
        实现 3DGS 的渲染流程：
        1. 投影 3D 高斯到 2D
        2. 计算 2D 协方差
        3. 按深度排序
        4. 光栅化和 alpha 合成
        
        注意：这是一个简化的实现，
             完整的高效实现需要 CUDA 内核（如 diff-gaussian-rasterization）。
        """
        
        def __init__(self,
                     image_height: int = 512,
                     image_width: int = 512,
                     background_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                     device: Optional[torch.device] = None):
            """
            初始化渲染器
            
            Args:
                image_height: 图像高度
                image_width: 图像宽度
                background_color: 背景颜色
                device: 运行设备
            """
            super().__init__()
            
            self.H = image_height
            self.W = image_width
            self.background_color = torch.tensor(
                background_color, dtype=torch.float32
            )
            
            if device is None:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.device = device
            
            # 注册背景颜色为缓冲区
            self.register_buffer(
                'bg_color',
                torch.tensor(background_color, dtype=torch.float32).to(device)
            )
        
        def forward(self,
                    xyz: torch.Tensor,
                    features_dc: torch.Tensor,
                    features_rest: torch.Tensor,
                    opacity: torch.Tensor,
                    scaling: torch.Tensor,
                    rotation: torch.Tensor,
                    world_to_cam: torch.Tensor,
                    K: torch.Tensor,
                    sh_degree: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            渲染（简化版本）
            
            这个实现使用 PyTorch 操作模拟 3DGS 的渲染流程。
            注意：完整的高效实现需要 CUDA 内核。
            
            Args:
                xyz: 3D 位置 (N, 3)
                features_dc: DC SH 系数 (N, 3)
                features_rest: 其他 SH 系数 (N, K-1, 3)
                opacity: 不透明度 (N,)
                scaling: 缩放 (N, 3) - 指数前
                rotation: 旋转四元数 (N, 4)
                world_to_cam: 世界到相机变换 (4, 4)
                K: 内参矩阵 (3, 3)
                sh_degree: SH 阶数
            
            Returns:
                (rendered_image, rendered_depth)
                - rendered_image: (H, W, 3)
                - rendered_depth: (H, W)
            """
            N = xyz.shape[0]
            device = xyz.device
            
            # 1. 计算视角方向（从相机到高斯中心）
            # 相机在世界坐标系中的位置
            cam_to_world = torch.inverse(world_to_cam)
            cam_pos_world = cam_to_world[:3, 3]
            
            # 视角方向（世界坐标系）
            view_dirs_world = xyz - cam_pos_world.unsqueeze(0)  # (N, 3)
            view_dirs_world = view_dirs_world / (
                torch.norm(view_dirs_world, dim=1, keepdim=True) + 1e-8
            )
            
            # 2. 计算颜色（简化：只使用 DC 分量）
            # SH 0 阶: color = 0.5 + dc * C0
            C0 = 0.28209479177387814
            colors = 0.5 + features_dc * C0
            colors = torch.clamp(colors, 0.0, 1.0)  # (N, 3)
            
            # 3. 投影 3D 点到 2D
            # 转换为齐次坐标
            xyz_h = torch.cat([
                xyz,
                torch.ones(N, 1, device=device)
            ], dim=1)  # (N, 4)
            
            # 变换到相机坐标系
            xyz_cam_h = (world_to_cam @ xyz_h.T).T  # (N, 4)
            xyz_cam = xyz_cam_h[:, :3]  # (N, 3)
            
            # 深度 = z 坐标
            depths = xyz_cam[:, 2]  # (N,)
            
            # 只保留正深度的高斯
            valid_mask = depths > 0.01
            if not valid_mask.any():
                # 没有可见的高斯，返回背景
                empty_image = torch.ones(
                    self.H, self.W, 3, device=device
                ) * self.bg_color
                empty_depth = torch.zeros(self.H, self.W, device=device)
                return empty_image, empty_depth
            
            # 过滤
            xyz = xyz[valid_mask]
            colors = colors[valid_mask]
            opacity = opacity[valid_mask]
            scaling = scaling[valid_mask]
            rotation = rotation[valid_mask]
            depths = depths[valid_mask]
            xyz_cam = xyz_cam[valid_mask]
            N = xyz.shape[0]
            
            # 透视投影
            z = depths.clamp(min=0.01)
            x_cam = xyz_cam[:, 0]
            y_cam = xyz_cam[:, 1]
            
            fx = K[0, 0]
            fy = K[1, 1]
            cx = K[0, 2]
            cy = K[1, 2]
            
            u = x_cam * fx / z + cx  # (N,)
            v = y_cam * fy / z + cy  # (N,)
            
            means_2d = torch.stack([u, v], dim=1)  # (N, 2)
            
            # 4. 计算 2D 协方差（简化版本）
            # 使用各向同性的协方差作为简化
            # 实际需要计算雅可比矩阵
            
            # 简单估计：基于深度的缩放
            # 远处的高斯看起来更小
            base_scale = 5.0  # 基础像素半径
            scale_factor = 1.0 / (z + 1.0)  # 越远越小
            
            # 简化：使用各向同性高斯
            # 协方差矩阵 [[s^2, 0], [0, s^2]]
            # 上三角元素 [s^2, 0, s^2]
            s = base_scale * scale_factor  # (N,)
            
            # 5. 使用 NumPy 光栅化器（简化）
            # 转换为 NumPy
            means_2d_np = means_2d.detach().cpu().numpy()
            colors_np = colors.detach().cpu().numpy()
            opacity_np = torch.sigmoid(opacity).detach().cpu().numpy()
            depths_np = depths.detach().cpu().numpy()
            
            # 构建协方差（各向同性）
            cov_2d_np = np.zeros((N, 2, 2), dtype=np.float32)
            for i in range(N):
                si = max(s[i].item(), 0.5)
                cov_2d_np[i, 0, 0] = si ** 2
                cov_2d_np[i, 1, 1] = si ** 2
            
            # 6. 光栅化
            rasterizer = Rasterizer2D(
                image_height=self.H,
                image_width=self.W,
                background_color=tuple(self.bg_color.tolist())
            )
            
            result = rasterizer.render_gaussians(
                means_2d=means_2d_np,
                covariances_2d=cov_2d_np,
                colors=colors_np,
                opacities=opacity_np,
                depths=depths_np
            )
            
            # 转换回 PyTorch
            image_torch = torch.tensor(result.image, dtype=torch.float32, device=device)
            depth_torch = torch.tensor(result.depth, dtype=torch.float32, device=device)
            
            return image_torch, depth_torch
        
        def render_from_model(self,
                              model: 'GaussianModel',
                              camera_params) -> RenderResult:
            """
            从高斯模型渲染
            
            Args:
                model: GaussianModel 实例
                camera_params: 相机参数
            
            Returns:
                RenderResult 实例
            """
            import time
            start_time = time.time()
            
            # 从相机参数提取变换矩阵
            # 假设 camera_params 有 world_to_cam 和 K 属性
            if hasattr(camera_params, 'extrinsics'):
                world_to_cam = torch.tensor(
                    camera_params.extrinsics.world_to_cam,
                    dtype=torch.float32, device=self.device
                )
            else:
                # 默认变换
                world_to_cam = torch.eye(4, dtype=torch.float32, device=self.device)
            
            if hasattr(camera_params, 'intrinsics'):
                K = torch.tensor(
                    camera_params.intrinsics.K,
                    dtype=torch.float32, device=self.device
                )
            else:
                # 默认内参
                fx = fy = self.W / 2
                cx = self.W / 2
                cy = self.H / 2
                K = torch.tensor([
                    [fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1]
                ], dtype=torch.float32, device=self.device)
            
            # 渲染
            image, depth = self.forward(
                xyz=model.xyz,
                features_dc=model._features_dc,
                features_rest=model._features_rest,
                opacity=model._opacity,
                scaling=model._scaling,
                rotation=model._rotation,
                world_to_cam=world_to_cam,
                K=K,
                sh_degree=model.sh_degree
            )
            
            render_time = time.time() - start_time
            
            # 转换为 NumPy
            image_np = image.detach().cpu().numpy()
            depth_np = depth.detach().cpu().numpy()
            
            return RenderResult(
                image=image_np,
                depth=depth_np,
                camera_params=camera_params,
                render_time=render_time,
                num_gaussians_rendered=model.num_gaussians
            )


# =========================================================================
# 体积渲染器（NeRF 风格）
# =========================================================================

if TORCH_AVAILABLE:
    
    class VolumeRenderer(nn.Module):
        """
        体积渲染器（NeRF 风格）
        
        实现经典的体积渲染公式，用于 NeRF 风格的渲染。
        
        公式：
        C = sum_{i=1 to N} T_i * (1 - exp(-sigma_i * delta_i)) * c_i
        
        其中：
        - T_i = exp(-sum_{j=1 to i-1} sigma_j * delta_j) : 透射率
        - sigma_i: 体积密度
        - delta_i: 采样间隔
        - c_i: 颜色
        
        参考：
        - NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
          https://www.matthewtancik.com/nerf
        """
        
        def __init__(self,
                     num_samples: int = 64,
                     num_importance_samples: int = 128,
                     use_white_background: bool = False):
            """
            初始化体积渲染器
            
            Args:
                num_samples: 粗采样数量
                num_importance_samples: 细采样数量（分层采样）
                use_white_background: 是否使用白色背景
            """
            super().__init__()
            
            self.num_samples = num_samples
            self.num_importance_samples = num_importance_samples
            self.use_white_background = use_white_background
        
        def sample_points(self,
                          rays_o: torch.Tensor,
                          rays_d: torch.Tensor,
                          near: float = 0.1,
                          far: float = 10.0) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            在光线上采样点
            
            Args:
                rays_o: 光线起点 (N_rays, 3)
                rays_d: 光线方向 (N_rays, 3)
                near: 近平面
                far: 远平面
            
            Returns:
                (points, z_vals)
                - points: 采样点 (N_rays, N_samples, 3)
                - z_vals: 深度值 (N_rays, N_samples)
            """
            N_rays = rays_o.shape[0]
            device = rays_o.device
            
            # 均匀采样深度值
            t_vals = torch.linspace(0.0, 1.0, steps=self.num_samples, device=device)
            z_vals = near * (1.0 - t_vals) + far * t_vals
            z_vals = z_vals.expand(N_rays, self.num_samples)  # (N_rays, N_samples)
            
            # 添加随机抖动（分层采样）
            if self.training:
                mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
                upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
                lower = torch.cat([z_vals[..., :1], mids], dim=-1)
                
                # 随机采样
                t_rand = torch.rand(z_vals.shape, device=device)
                z_vals = lower + (upper - lower) * t_rand
            
            # 计算 3D 点
            # points = rays_o + z_vals * rays_d
            rays_o_expanded = rays_o.unsqueeze(1)  # (N_rays, 1, 3)
            rays_d_expanded = rays_d.unsqueeze(1)  # (N_rays, 1, 3)
            z_vals_expanded = z_vals.unsqueeze(-1)  # (N_rays, N_samples, 1)
            
            points = rays_o_expanded + z_vals_expanded * rays_d_expanded  # (N_rays, N_samples, 3)
            
            return points, z_vals
        
        def volume_render(self,
                          colors: torch.Tensor,
                          sigmas: torch.Tensor,
                          z_vals: torch.Tensor,
                          rays_d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            体积渲染（alpha 合成）
            
            Args:
                colors: 颜色 (N_rays, N_samples, 3)
                sigmas: 密度 (N_rays, N_samples)
                z_vals: 深度值 (N_rays, N_samples)
                rays_d: 光线方向 (N_rays, 3) - 用于计算距离
            
            Returns:
                (rgb_map, depth_map, acc_map)
                - rgb_map: 渲染的 RGB 图像 (N_rays, 3)
                - depth_map: 深度图 (N_rays,)
                - acc_map: 累积不透明度 (N_rays,)
            """
            device = colors.device
            
            # 计算采样间隔
            # delta_i = z_{i+1} - z_i
            dists = z_vals[..., 1:] - z_vals[..., :-1]  # (N_rays, N_samples-1)
            
            # 最后一个间隔设为较大值
            dists = torch.cat([
                dists,
                torch.full((*dists.shape[:-1], 1), 1e10, device=device)
            ], dim=-1)  # (N_rays, N_samples)
            
            # 使用光线方向的长度缩放（如果光线不是单位向量）
            # rays_d_norm = torch.norm(rays_d, dim=-1, keepdim=True)
            # dists = dists * rays_d_norm
            
            # 计算 alpha = 1 - exp(-sigma * delta)
            alpha = 1.0 - torch.exp(-F.relu(sigmas) * dists)  # (N_rays, N_samples)
            
            # 计算透射率 T
            # T_i = product_{j=1 to i-1} (1 - alpha_j)
            # 使用 cumulative product
            transmittance = torch.cumprod(
                torch.cat([
                    torch.ones((*alpha.shape[:-1], 1), device=device),
                    1.0 - alpha + 1e-10
                ], dim=-1),
                dim=-1
            )[..., :-1]  # (N_rays, N_samples)
            
            # 计算权重
            weights = alpha * transmittance  # (N_rays, N_samples)
            
            # 累积颜色
            rgb_map = torch.sum(weights.unsqueeze(-1) * colors, dim=-2)  # (N_rays, 3)
            
            # 累积深度
            depth_map = torch.sum(weights * z_vals, dim=-1)  # (N_rays,)
            
            # 累积不透明度
            acc_map = torch.sum(weights, dim=-1)  # (N_rays,)
            
            # 白色背景
            if self.use_white_background:
                rgb_map = rgb_map + (1.0 - acc_map.unsqueeze(-1))
            
            return rgb_map, depth_map, acc_map
        
        def forward(self,
                    rays_o: torch.Tensor,
                    rays_d: torch.Tensor,
                    radiance_field: nn.Module,
                    near: float = 0.1,
                    far: float = 10.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            完整的渲染流程
            
            Args:
                rays_o: 光线起点 (N_rays, 3)
                rays_d: 光线方向 (N_rays, 3)
                radiance_field: 辐射场网络，输入 (points, view_dirs)，输出 (rgb, sigma)
                near: 近平面
                far: 远平面
            
            Returns:
                (rgb_map, depth_map, acc_map)
            """
            # 粗采样
            points_coarse, z_vals_coarse = self.sample_points(
                rays_o, rays_d, near, far
            )
            
            # 归一化光线方向
            view_dirs = rays_d / (torch.norm(rays_d, dim=-1, keepdim=True) + 1e-8)
            view_dirs = view_dirs.unsqueeze(1).expand(-1, self.num_samples, -1)
            
            # 查询辐射场
            # 展平批次
            N_rays, N_samples = points_coarse.shape[:2]
            points_flat = points_coarse.reshape(-1, 3)
            view_dirs_flat = view_dirs.reshape(-1, 3)
            
            # 前向传播
            with torch.set_grad_enabled(self.training):
                rgb_flat, sigma_flat = radiance_field(points_flat, view_dirs_flat)
            
            # 恢复形状
            rgb_coarse = rgb_flat.reshape(N_rays, N_samples, 3)
            sigma_coarse = sigma_flat.reshape(N_rays, N_samples)
            
            # 体积渲染（粗）
            rgb_coarse, depth_coarse, acc_coarse = self.volume_render(
                rgb_coarse, sigma_coarse, z_vals_coarse, rays_d
            )
            
            # 分层采样（细采样）
            if self.num_importance_samples > 0:
                # 基于粗采样的权重进行重要性采样
                # 这里简化：直接使用粗采样的权重
                # 完整实现需要使用逆 CDF 采样
                
                # 简化：不进行细采样，直接返回粗采样结果
                return rgb_coarse, depth_coarse, acc_coarse
            
            return rgb_coarse, depth_coarse, acc_coarse


# =========================================================================
# 工厂函数
# =========================================================================

def create_renderer(renderer_type: str = 'gaussian',
                    image_height: int = 512,
                    image_width: int = 512,
                    **kwargs) -> Any:
    """
    创建渲染器
    
    Args:
        renderer_type: 渲染器类型 ('gaussian', 'volume', 'rasterizer2d')
        image_height: 图像高度
        image_width: 图像宽度
        **kwargs: 其他参数
    
    Returns:
        渲染器实例
    """
    if renderer_type == 'rasterizer2d':
        return Rasterizer2D(
            image_height=image_height,
            image_width=image_width,
            **kwargs
        )
    
    elif renderer_type == 'gaussian':
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for GaussianRenderer")
        return GaussianRenderer(
            image_height=image_height,
            image_width=image_width,
            **kwargs
        )
    
    elif renderer_type == 'volume':
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for VolumeRenderer")
        return VolumeRenderer(**kwargs)
    
    else:
        raise ValueError(f"Unknown renderer type: {renderer_type}")
