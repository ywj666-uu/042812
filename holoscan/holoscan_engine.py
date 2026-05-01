"""
全息 3D 场景引擎 - HoloScanEngine

2026 年技术趋势下的主引擎，整合：
1. 深度估计
2. 3D 重建
3. 3D Gaussian Splatting 渲染
4. 与现有视频扩散模块集成

核心功能：
- 从 2D 涂鸦/图像生成可交互的 3D 场景
- 支持动态场景（视频 → 3D 动态场景）
- 支持 VR/AR 导出格式
- 体积光效和物理碰撞（扩展功能）
"""

import os
import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from copy import deepcopy
import time

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# =========================================================================
# VR/AR 导出格式
# =========================================================================

class VRARExportFormat(Enum):
    """VR/AR 导出格式"""
    # 网格格式
    GLTF = "gltf"  # GL Transmission Format（最通用）
    GLB = "glb"    # GLTF Binary
    USDZ = "usdz"  # Universal Scene Description（Apple Vision Pro）
    
    # 点云格式
    PLY = "ply"     # Polygon File Format
    OBJ = "obj"     # Wavefront OBJ
    
    # 原生 3DGS 格式
    PLY_GS = "ply_gs"  # 3DGS 专用 PLY 格式
    SPLAT = "splat"    # 开源 3DGS 查看器格式


# =========================================================================
# 渲染结果
# =========================================================================

@dataclass
class HoloScanResult:
    """
    HoloScan 重建/渲染结果
    
    包含所有中间结果和最终输出
    """
    # 输入
    input_image: Optional[np.ndarray] = None
    input_images: Optional[List[np.ndarray]] = None
    
    # 深度估计
    depth_map: Optional[Any] = None  # DepthMap
    depth_maps: Optional[List[Any]] = None
    
    # 点云
    point_cloud: Optional[Any] = None  # PointCloud
    point_clouds: Optional[List[Any]] = None
    merged_point_cloud: Optional[Any] = None
    
    # 3D 高斯
    gaussians: Optional[Any] = None  # GaussianModel 或 GaussianCloud
    
    # 相机参数
    camera_params: Optional[Any] = None  # CameraParams
    camera_params_list: Optional[List[Any]] = None
    
    # 渲染结果
    render_result: Optional[Any] = None  # RenderResult
    render_results: Optional[List[Any]] = None
    
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0
    
    # 用于导出的中间数据
    _export_data: Optional[Dict] = None
    
    def render_view(self,
                    renderer,
                    camera_params=None,
                    return_pil: bool = False) -> Any:
        """
        从指定视角渲染
        
        Args:
            renderer: 渲染器实例
            camera_params: 相机参数（不提供则使用默认）
            return_pil: 是否返回 PIL 图像
        
        Returns:
            渲染结果或 PIL 图像
        """
        if self.gaussians is None:
            raise ValueError("No gaussians available for rendering")
        
        if camera_params is None:
            # 使用默认相机
            if self.camera_params is not None:
                camera_params = self.camera_params
            else:
                from holoscan.data_structures import CameraParams
                H = self.render_result.image.shape[0] if self.render_result else 512
                W = self.render_result.image.shape[1] if self.render_result else 512
                camera_params = CameraParams.create_default(width=W, height=H)
        
        # 渲染
        if hasattr(renderer, 'render_from_model'):
            # GaussianRenderer
            result = renderer.render_from_model(self.gaussians, camera_params)
        else:
            # Rasterizer2D（需要手动转换）
            result = self._render_with_rasterizer(renderer, camera_params)
        
        if return_pil:
            return result.to_pil()
        return result
    
    def _render_with_rasterizer(self, renderer, camera_params) -> Any:
        """
        使用 Rasterizer2D 渲染（简化版本）
        
        Args:
            renderer: Rasterizer2D 实例
            camera_params: 相机参数
        
        Returns:
            RenderResult
        """
        from holoscan.data_structures import Gaussian3D, GaussianCloud
        
        # 获取高斯数据
        if hasattr(self.gaussians, 'xyz'):
            # GaussianModel（PyTorch）
            xyz = self.gaussians.xyz.detach().cpu().numpy()
            opacity = torch.sigmoid(self.gaussians._opacity).detach().cpu().numpy()
            scale = torch.exp(self.gaussians._scaling).detach().cpu().numpy()
            
            # 颜色（简化：使用 DC 分量）
            C0 = 0.28209479177387814
            colors = 0.5 + self.gaussians._features_dc.detach().cpu().numpy() * C0
            colors = np.clip(colors, 0.0, 1.0)
            
        elif isinstance(self.gaussians, GaussianCloud):
            # GaussianCloud（NumPy）
            xyz = self.gaussians.xyz
            opacity = self.gaussians.opacity
            scale = self.gaussians.scale
            
            # 颜色
            C0 = 0.28209479177387814
            dc = self.gaussians.sh_coeffs[:, 0]  # (N, 3)
            colors = 0.5 + dc * C0
            colors = np.clip(colors, 0.0, 1.0)
        else:
            raise ValueError(f"Unsupported gaussian type: {type(self.gaussians)}")
        
        # 投影到 2D
        # 简化：正投影（用于演示）
        # 实际需要使用透视投影
        
        # 假设 xyz 已经在相机坐标系中
        # 简单的正投影用于演示
        scale_factor = 100.0  # 缩放因子
        means_2d = xyz[:, [0, 1]] * scale_factor + np.array([renderer.W/2, renderer.H/2])
        
        # 深度 = z 坐标
        depths = xyz[:, 2]
        
        # 2D 协方差（简化：各向同性）
        base_scale = 3.0
        cov_2d = np.zeros((len(xyz), 2, 2), dtype=np.float32)
        for i in range(len(xyz)):
            s = base_scale * (1.0 / (depths[i] + 0.5))  # 越远越小
            s = max(s, 0.5)
            cov_2d[i, 0, 0] = s ** 2
            cov_2d[i, 1, 1] = s ** 2
        
        # 渲染
        result = renderer.render_gaussians(
            means_2d=means_2d,
            covariances_2d=cov_2d,
            colors=colors,
            opacities=opacity,
            depths=depths
        )
        
        return result
    
    def export(self,
               filepath: str,
               format: VRARExportFormat = VRARExportFormat.PLY_GS) -> str:
        """
        导出为 VR/AR 格式
        
        Args:
            filepath: 输出文件路径
            format: 导出格式
        
        Returns:
            导出的文件路径
        """
        if self.gaussians is None:
            raise ValueError("No gaussians available for export")
        
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        
        # 获取高斯数据
        if hasattr(self.gaussians, 'xyz'):
            # GaussianModel（PyTorch）
            xyz = self.gaussians.xyz.detach().cpu().numpy()
            opacity_raw = self.gaussians._opacity.detach().cpu().numpy()
            scaling = self.gaussians._scaling.detach().cpu().numpy()
            rotation = self.gaussians._rotation.detach().cpu().numpy()
            features_dc = self.gaussians._features_dc.detach().cpu().numpy()
            features_rest = self.gaussians._features_rest.detach().cpu().numpy()
            
            # 不透明度（sigmoid）
            opacity = 1.0 / (1.0 + np.exp(-opacity_raw))
            
        elif hasattr(self.gaussians, 'to_gs_cloud'):
            # GaussianCloud（NumPy）
            gs_cloud = self.gaussians
            xyz = gs_cloud.xyz
            opacity = gs_cloud.opacity
            scaling = np.log(gs_cloud.scale)  # 转换为对数空间
            rotation = gs_cloud.quaternion
            
            # SH 系数
            if gs_cloud.sh_coeffs is not None and len(gs_cloud.sh_coeffs) > 0:
                features_dc = gs_cloud.sh_coeffs[:, 0]
                features_rest = gs_cloud.sh_coeffs[:, 1:] if gs_cloud.sh_coeffs.shape[1] > 1 else None
            else:
                features_dc = np.zeros((len(xyz), 3), dtype=np.float32)
                features_rest = None
        else:
            raise ValueError(f"Unsupported gaussian type: {type(self.gaussians)}")
        
        # 根据格式导出
        if format in [VRARExportFormat.PLY_GS, VRARExportFormat.PLY]:
            # 3DGS PLY 格式
            return self._export_ply_gs(
                filepath, xyz, opacity, scaling, rotation, features_dc, features_rest
            )
        
        elif format == VRARExportFormat.GLTF:
            return self._export_gltf(filepath, xyz, opacity, scaling, rotation, features_dc)
        
        elif format == VRARExportFormat.OBJ:
            return self._export_obj(filepath, xyz, features_dc)
        
        else:
            # 默认使用 PLY_GS
            return self._export_ply_gs(
                filepath, xyz, opacity, scaling, rotation, features_dc, features_rest
            )
    
    def _export_ply_gs(self,
                        filepath: str,
                        xyz: np.ndarray,
                        opacity: np.ndarray,
                        scaling: np.ndarray,
                        rotation: np.ndarray,
                        features_dc: np.ndarray,
                        features_rest: Optional[np.ndarray] = None) -> str:
        """
        导出为 3DGS PLY 格式
        
        这是 3D Gaussian Splatting 的标准格式，
        可以被大多数 3DGS 查看器加载。
        
        PLY 格式包含：
        - x, y, z: 位置
        - nx, ny, nz: 法向量（可选，3DGS 中用 0）
        - f_dc_0, f_dc_1, f_dc_2: DC SH 系数
        - f_rest_0, f_rest_1, ...: 其他 SH 系数
        - opacity: 不透明度
        - scale_0, scale_1, scale_2: 缩放（对数空间）
        - rot_0, rot_1, rot_2, rot_3: 旋转四元数（w, x, y, z）
        """
        N = len(xyz)
        
        # 确保 filepath 有 .ply 扩展名
        if not filepath.lower().endswith('.ply'):
            filepath = filepath + '.ply'
        
        # 准备 SH 系数
        # 3DGS 格式使用：
        # f_dc_0, f_dc_1, f_dc_2 (DC 分量，每个颜色通道)
        # f_rest_0, f_rest_1, ... (其他分量)
        
        # SH 系数数量
        num_sh = 1  # DC
        if features_rest is not None and len(features_rest) > 0:
            num_sh += features_rest.shape[1]
        
        # 写入 PLY 文件
        with open(filepath, 'w') as f:
            # PLY 头
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {N}\n")
            
            # 属性定义
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")
            
            # DC SH 系数
            f.write("property float f_dc_0\n")
            f.write("property float f_dc_1\n")
            f.write("property float f_dc_2\n")
            
            # 其他 SH 系数
            if features_rest is not None and features_rest.shape[1] > 0:
                for i in range(features_rest.shape[1] * 3):
                    f.write(f"property float f_rest_{i}\n")
            
            # 不透明度
            f.write("property float opacity\n")
            
            # 缩放
            f.write("property float scale_0\n")
            f.write("property float scale_1\n")
            f.write("property float scale_2\n")
            
            # 旋转
            f.write("property float rot_0\n")
            f.write("property float rot_1\n")
            f.write("property float rot_2\n")
            f.write("property float rot_3\n")
            
            f.write("end_header\n")
            
            # 写入数据
            for i in range(N):
                # 位置
                x, y, z = xyz[i]
                
                # 法向量（3DGS 用 0）
                nx, ny, nz = 0.0, 0.0, 0.0
                
                # DC SH 系数
                f_dc_0, f_dc_1, f_dc_2 = features_dc[i]
                
                # 不透明度（使用对数之前的值）
                # 3DGS 存储的是 sigmoid 前的原始值
                # 这里我们使用 sigmoid 后的值，需要转换
                # opacity_raw = log(opacity / (1 - opacity))
                opacity_i = opacity[i]
                opacity_i = np.clip(opacity_i, 1e-6, 1 - 1e-6)
                opacity_raw = np.log(opacity_i / (1 - opacity_i))
                
                # 缩放（已经是对数空间）
                scale_0, scale_1, scale_2 = scaling[i]
                
                # 旋转四元数（确保归一化）
                rot = rotation[i]
                rot = rot / (np.linalg.norm(rot) + 1e-8)
                rot_0, rot_1, rot_2, rot_3 = rot  # (w, x, y, z)
                
                # 写入行
                line = f"{x} {y} {z} {nx} {ny} {nz} {f_dc_0} {f_dc_1} {f_dc_2}"
                
                # 其他 SH 系数
                if features_rest is not None and features_rest.shape[1] > 0:
                    rest_flat = features_rest[i].flatten()
                    for val in rest_flat:
                        line += f" {val}"
                
                # 不透明度、缩放、旋转
                line += f" {opacity_raw} {scale_0} {scale_1} {scale_2} {rot_0} {rot_1} {rot_2} {rot_3}"
                
                f.write(line + "\n")
        
        print(f"Exported {N} gaussians to {filepath}")
        return filepath
    
    def _export_gltf(self,
                      filepath: str,
                      xyz: np.ndarray,
                      opacity: np.ndarray,
                      scaling: np.ndarray,
                      rotation: np.ndarray,
                      features_dc: np.ndarray) -> str:
        """
        导出为 GLTF 格式（简化的点云表示）
        
        注意：完整的 3DGS GLTF 需要自定义扩展。
        这里导出为点云作为简化版本。
        """
        if not filepath.lower().endswith('.gltf'):
            filepath = filepath + '.gltf'
        
        # 颜色从 SH DC 分量转换
        C0 = 0.28209479177387814
        colors = 0.5 + features_dc * C0
        colors = np.clip(colors, 0.0, 1.0)
        
        # 写入 GLTF JSON
        # 这是一个简化版本，只包含点云
        
        N = len(xyz)
        
        # 创建二进制数据
        # 位置 (float32)
        pos_data = xyz.astype(np.float32).tobytes()
        
        # 颜色 (uint8)
        color_data = (colors * 255).astype(np.uint8).tobytes()
        
        # 不透明度 (uint8)
        opacity_data = (opacity * 255).astype(np.uint8).tobytes()
        
        # 计算偏移
        pos_offset = 0
        color_offset = len(pos_data)
        opacity_offset = color_offset + len(color_data)
        total_length = opacity_offset + len(opacity_data)
        
        # GLTF JSON
        import json
        
        gltf = {
            "asset": {
                "version": "2.0",
                "generator": "HoloScanEngine"
            },
            "scene": 0,
            "scenes": [
                {"nodes": [0]}
            ],
            "nodes": [
                {
                    "mesh": 0,
                    "name": "HoloScan_PointCloud"
                }
            ],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {
                                "POSITION": 0,
                                "COLOR_0": 1
                            },
                            "mode": 0  # POINTS
                        }
                    ]
                }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,  # FLOAT
                    "count": N,
                    "type": "VEC3",
                    "min": xyz.min(axis=0).tolist(),
                    "max": xyz.max(axis=0).tolist()
                },
                {
                    "bufferView": 1,
                    "componentType": 5121,  # UNSIGNED_BYTE
                    "count": N,
                    "type": "VEC3",
                    "normalized": True
                }
            ],
            "bufferViews": [
                {
                    "buffer": 0,
                    "byteOffset": pos_offset,
                    "byteLength": len(pos_data),
                    "target": 34962  # ARRAY_BUFFER
                },
                {
                    "buffer": 0,
                    "byteOffset": color_offset,
                    "byteLength": len(color_data),
                    "target": 34962  # ARRAY_BUFFER
                }
            ],
            "buffers": [
                {
                    "uri": os.path.basename(filepath).replace('.gltf', '.bin'),
                    "byteLength": total_length
                }
            ]
        }
        
        # 写入 GLTF JSON
        with open(filepath, 'w') as f:
            json.dump(gltf, f, indent=2)
        
        # 写入二进制数据
        bin_path = filepath.replace('.gltf', '.bin')
        with open(bin_path, 'wb') as f:
            f.write(pos_data)
            f.write(color_data)
            f.write(opacity_data)
        
        print(f"Exported point cloud to {filepath}")
        return filepath
    
    def _export_obj(self,
                    filepath: str,
                    xyz: np.ndarray,
                    features_dc: np.ndarray) -> str:
        """
        导出为 OBJ 格式（点云）
        """
        if not filepath.lower().endswith('.obj'):
            filepath = filepath + '.obj'
        
        # 颜色从 SH DC 分量转换
        C0 = 0.28209479177387814
        colors = 0.5 + features_dc * C0
        colors = np.clip(colors, 0.0, 1.0)
        
        with open(filepath, 'w') as f:
            f.write("# OBJ file exported from HoloScanEngine\n")
            f.write(f"# {len(xyz)} points\n")
            
            for i in range(len(xyz)):
                x, y, z = xyz[i]
                r, g, b = colors[i]
                
                # 带颜色的顶点
                f.write(f"v {x} {y} {z} {r} {g} {b}\n")
        
        print(f"Exported point cloud to {filepath}")
        return filepath


# =========================================================================
# 主引擎
# =========================================================================

class HoloScanEngine:
    """
    全息 3D 场景引擎
    
    整合深度估计、3D 重建、3DGS 渲染的完整引擎。
    
    主要功能：
    1. reconstruct_from_image(): 从单张图像重建 3D 场景
    2. reconstruct_from_video(): 从视频重建动态 3D 场景
    3. render(): 从指定视角渲染
    4. export(): 导出为 VR/AR 格式
    
    与现有系统集成：
    - 可以与视频扩散模块结合，生成 3D 动态场景
    """
    
    def __init__(self,
                 config: Optional[Dict] = None,
                 device: Optional[str] = None):
        """
        初始化 HoloScan 引擎
        
        Args:
            config: 配置字典
            device: 运行设备
        """
        # 默认配置
        self.config = {
            'image_height': 512,
            'image_width': 512,
            'fov_deg': 60.0,
            'min_depth': 0.1,
            'max_depth': 10.0,
            'depth_smooth_sigma': 0.5,
            'init_scale': 0.02,
            'voxel_downsample_size': 0.05,
        }
        
        if config:
            self.config.update(config)
        
        # 设备
        if device is None:
            device = 'cuda' if (TORCH_AVAILABLE and torch.cuda.is_available()) else 'cpu'
        self.device = device
        
        # 组件（延迟加载）
        self._reconstructor = None
        self._renderer = None
        self._dynamic_renderer = None
        
        print("=" * 50)
        print("HoloScan Engine 初始化")
        print("=" * 50)
        print(f"设备: {self.device}")
        print(f"图像尺寸: {self.config['image_width']}x{self.config['image_height']}")
        print(f"深度范围: [{self.config['min_depth']}, {self.config['max_depth']}]")
    
    @property
    def reconstructor(self):
        """延迟加载重建器"""
        if self._reconstructor is None:
            from holoscan.reconstruction import ReconstructionConfig, SceneReconstructor
            
            recon_config = ReconstructionConfig(
                min_depth=self.config['min_depth'],
                max_depth=self.config['max_depth'],
                depth_smooth_sigma=self.config['depth_smooth_sigma'],
                init_scale=self.config['init_scale'],
                voxel_downsample_size=self.config.get('voxel_downsample_size'),
                image_height=self.config['image_height'],
                image_width=self.config['image_width'],
                fov_deg=self.config['fov_deg']
            )
            
            self._reconstructor = SceneReconstructor(
                config=recon_config,
                device=self.device
            )
        
        return self._reconstructor
    
    @property
    def renderer(self):
        """延迟加载渲染器"""
        if self._renderer is None:
            from holoscan.renderer import create_renderer
            
            if TORCH_AVAILABLE:
                self._renderer = create_renderer(
                    renderer_type='gaussian',
                    image_height=self.config['image_height'],
                    image_width=self.config['image_width'],
                    background_color=(0.0, 0.0, 0.0)
                )
            else:
                self._renderer = create_renderer(
                    renderer_type='rasterizer2d',
                    image_height=self.config['image_height'],
                    image_width=self.config['image_width'],
                    background_color=(0.0, 0.0, 0.0)
                )
        
        return self._renderer
    
    def reconstruct_from_image(self,
                                image: Union[np.ndarray, Any],
                                camera_params=None) -> HoloScanResult:
        """
        从单张图像重建 3D 场景
        
        Args:
            image: 输入图像（numpy 数组或 PIL 图像）
            camera_params: 相机参数（可选）
        
        Returns:
            HoloScanResult 实例
        """
        start_time = time.time()
        
        # 转换 PIL 图像为 numpy
        if not isinstance(image, np.ndarray):
            try:
                from PIL import Image
                if isinstance(image, Image.Image):
                    image = np.array(image.convert('RGB'))
            except ImportError:
                pass
        
        # 确保是 numpy 数组
        image = np.asarray(image, dtype=np.float32)
        
        # 归一化到 [0, 1]
        if image.max() > 1.0:
            image = image / 255.0
        
        # 重建
        recon_result = self.reconstructor.reconstruct_from_image(
            image=image,
            camera_params=camera_params
        )
        
        # 渲染默认视角
        print("\n渲染默认视角...")
        render_result = None
        
        try:
            gaussians = recon_result['gaussians']
            
            if TORCH_AVAILABLE and hasattr(self.renderer, 'render_from_model'):
                render_result = self.renderer.render_from_model(
                    gaussians,
                    recon_result.get('camera_params')
                )
            else:
                # 使用简化渲染
                from holoscan.renderer import Rasterizer2D
                
                rasterizer = Rasterizer2D(
                    image_height=self.config['image_height'],
                    image_width=self.config['image_width']
                )
                
                # 创建临时结果用于渲染
                temp_result = HoloScanResult(
                    gaussians=gaussians,
                    camera_params=recon_result.get('camera_params')
                )
                
                render_result = temp_result._render_with_rasterizer(
                    rasterizer,
                    recon_result.get('camera_params')
                )
            
            print(f"  渲染完成，耗时: {render_result.render_time:.3f}秒")
            
        except Exception as e:
            print(f"  渲染跳过: {e}")
        
        # 总耗时
        total_time = time.time() - start_time
        
        # 创建结果
        result = HoloScanResult(
            input_image=image,
            depth_map=recon_result.get('depth_map'),
            point_cloud=recon_result.get('point_cloud'),
            gaussians=recon_result.get('gaussians'),
            camera_params=recon_result.get('camera_params'),
            render_result=render_result,
            processing_time=total_time,
            metadata={
                'reconstruction_time': total_time,
                'num_points': recon_result.get('point_cloud').num_points if recon_result.get('point_cloud') else 0,
                'num_gaussians': (recon_result.get('gaussians').num_gaussians 
                                  if hasattr(recon_result.get('gaussians'), 'num_gaussians') else 0)
            }
        )
        
        print(f"\n总耗时: {total_time:.3f}秒")
        return result
    
    def reconstruct_from_video(self,
                                images: List[Union[np.ndarray, Any]],
                                camera_params_list: Optional[List] = None) -> HoloScanResult:
        """
        从视频序列重建动态 3D 场景
        
        Args:
            images: 图像列表
            camera_params_list: 相机参数列表（可选）
        
        Returns:
            HoloScanResult 实例
        """
        start_time = time.time()
        
        # 转换图像
        processed_images = []
        for img in images:
            if not isinstance(img, np.ndarray):
                try:
                    from PIL import Image
                    if isinstance(img, Image.Image):
                        img = np.array(img.convert('RGB'))
                except ImportError:
                    pass
            img = np.asarray(img, dtype=np.float32)
            if img.max() > 1.0:
                img = img / 255.0
            processed_images.append(img)
        
        # 重建
        recon_result = self.reconstructor.reconstruct_from_video(
            images=processed_images,
            camera_params_list=camera_params_list
        )
        
        total_time = time.time() - start_time
        
        # 创建结果
        result = HoloScanResult(
            input_images=processed_images,
            depth_maps=recon_result.get('depth_maps'),
            point_clouds=recon_result.get('point_clouds'),
            merged_point_cloud=recon_result.get('merged_point_cloud'),
            gaussians=recon_result.get('gaussians'),
            camera_params_list=camera_params_list,
            processing_time=total_time,
            metadata={
                'num_frames': recon_result.get('num_frames'),
                'total_time': total_time
            }
        )
        
        print(f"\n视频重建总耗时: {total_time:.3f}秒")
        return result
    
    def render_from_view(self,
                         result: HoloScanResult,
                         camera_params=None,
                         return_pil: bool = False) -> Any:
        """
        从指定视角渲染
        
        Args:
            result: 重建结果
            camera_params: 相机参数
            return_pil: 是否返回 PIL 图像
        
        Returns:
            渲染结果
        """
        return result.render_view(self.renderer, camera_params, return_pil)
    
    def integrate_with_video_diffusion(self,
                                        video_frames: List[np.ndarray],
                                        diffusion_model=None) -> HoloScanResult:
        """
        与视频扩散模块集成
        
        将视频扩散生成的视频帧转换为 3D 动态场景。
        
        Args:
            video_frames: 视频帧列表
            diffusion_model: 视频扩散模型（可选，用于获取更多信息）
        
        Returns:
            HoloScanResult 实例
        """
        print("=" * 50)
        print("视频扩散 → 3D 动态场景 集成")
        print("=" * 50)
        print(f"帧数: {len(video_frames)}")
        
        # 从视频重建
        result = self.reconstruct_from_video(video_frames)
        
        return result


# =========================================================================
# 工厂函数
# =========================================================================

def create_holoscan_engine(**kwargs) -> HoloScanEngine:
    """
    创建 HoloScan 引擎
    
    Args:
        **kwargs: 配置参数
    
    Returns:
        HoloScanEngine 实例
    """
    return HoloScanEngine(**kwargs)
