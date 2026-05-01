"""
单目深度估计模块

从单张 RGB 图像估计深度图，是 2D → 3D 重建的关键步骤。

在 2026 年的技术背景下，单目深度估计已经非常成熟：
- DPT（Dense Prediction Transformers）
- MiDaS（Multiple Depth Estimation and Selection）
- 轻量级的移动设备版本

本模块提供：
1. 简化的深度估计网络（可训练）
2. 深度图后处理（平滑、去噪、归一化）
3. 置信度估计
4. 与预训练模型的集成接口

参考：
- DPT: https://github.com/isl-org/DPT
- MiDaS: https://github.com/isl-org/MiDaS
- ZoeDepth: https://github.com/isl-org/ZoeDepth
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
# 深度图数据类
# =========================================================================

@dataclass
class DepthMap:
    """
    深度图数据类
    
    包含深度值、置信度、元数据等
    """
    # 核心数据
    depth: np.ndarray  # (H, W) - 深度值
    confidence: Optional[np.ndarray] = None  # (H, W) - 置信度 [0, 1]
    
    # 元数据
    min_depth: float = 0.0
    max_depth: float = 1.0
    is_relative: bool = True  # 是否是相对深度
    
    # 源图像
    source_image: Optional[np.ndarray] = None  # (H, W, 3)
    
    def __post_init__(self):
        self.depth = np.asarray(self.depth, dtype=np.float32)
        
        if self.confidence is not None:
            self.confidence = np.asarray(self.confidence, dtype=np.float32)
            self.confidence = np.clip(self.confidence, 0.0, 1.0)
        
        # 计算实际的深度范围
        valid_mask = self.depth > 0
        if valid_mask.any():
            self.min_depth = float(self.depth[valid_mask].min())
            self.max_depth = float(self.depth[valid_mask].max())
    
    @property
    def shape(self) -> Tuple[int, int]:
        return self.depth.shape
    
    @property
    def height(self) -> int:
        return self.depth.shape[0]
    
    @property
    def width(self) -> int:
        return self.depth.shape[1]
    
    def normalize(self, 
                  target_min: float = 0.1, 
                  target_max: float = 10.0) -> 'DepthMap':
        """
        归一化深度值
        
        Args:
            target_min: 目标最小深度
            target_max: 目标最大深度
        
        Returns:
            归一化后的深度图
        """
        valid_mask = self.depth > 0
        
        if not valid_mask.any():
            return self
        
        # 获取有效深度的范围
        d_min = self.depth[valid_mask].min()
        d_max = self.depth[valid_mask].max()
        
        if d_max == d_min:
            # 避免除零
            normalized = np.ones_like(self.depth) * (target_min + target_max) / 2
        else:
            # 线性映射
            normalized = target_min + (self.depth - d_min) / (d_max - d_min) * (target_max - target_min)
        
        # 无效深度保持 0
        normalized[~valid_mask] = 0.0
        
        return DepthMap(
            depth=normalized,
            confidence=self.confidence,
            min_depth=target_min,
            max_depth=target_max,
            is_relative=False,
            source_image=self.source_image
        )
    
    def smooth(self, sigma: float = 1.0) -> 'DepthMap':
        """
        平滑深度图（高斯模糊）
        
        Args:
            sigma: 高斯核标准差
        
        Returns:
            平滑后的深度图
        """
        try:
            from scipy.ndimage import gaussian_filter
            smoothed = gaussian_filter(self.depth, sigma=sigma)
        except ImportError:
            # 简单的均值滤波
            kernel_size = int(2 * sigma + 1)
            kernel_size = max(3, kernel_size)
            
            # 创建平均核
            padded = np.pad(self.depth, kernel_size // 2, mode='reflect')
            smoothed = np.zeros_like(self.depth)
            
            for i in range(self.height):
                for j in range(self.width):
                    smoothed[i, j] = padded[i:i+kernel_size, j:j+kernel_size].mean()
        
        return DepthMap(
            depth=smoothed,
            confidence=self.confidence,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
            is_relative=self.is_relative,
            source_image=self.source_image
        )
    
    def fill_holes(self, method: str = 'inpaint') -> 'DepthMap':
        """
        填充深度图中的孔洞（无效深度）
        
        Args:
            method: 填充方法 ('inpaint', 'nearest', 'zero')
        
        Returns:
            填充后的深度图
        """
        if method == 'zero':
            # 不填充，保持 0
            return self
        
        invalid_mask = (self.depth <= 0) | np.isnan(self.depth)
        
        if not invalid_mask.any():
            return self
        
        if method == 'nearest':
            # 使用最近邻填充
            try:
                from scipy.ndimage import distance_transform_edt
                
                # 计算到最近有效像素的距离和索引
                distances, indices = distance_transform_edt(
                    invalid_mask,
                    return_indices=True
                )
                
                # 使用最近有效像素的值填充
                filled = self.depth.copy()
                filled[invalid_mask] = self.depth[indices[0, invalid_mask], indices[1, invalid_mask]]
                
            except ImportError:
                # 简化版本：使用周围像素的均值
                filled = self.depth.copy()
                pad_width = 2
                padded = np.pad(filled, pad_width, mode='edge')
                
                for i in range(self.height):
                    for j in range(self.width):
                        if invalid_mask[i, j]:
                            # 取 5x5 邻域
                            neighborhood = padded[i:i+2*pad_width+1, j:j+2*pad_width+1]
                            valid = neighborhood[neighborhood > 0]
                            if len(valid) > 0:
                                filled[i, j] = valid.mean()
        else:
            # 简单的方法：使用相邻有效值
            filled = self.depth.copy()
            
            # 先从左到右
            for i in range(self.height):
                for j in range(1, self.width):
                    if invalid_mask[i, j] and not invalid_mask[i, j-1]:
                        filled[i, j] = filled[i, j-1]
            
            # 再从右到左
            for i in range(self.height):
                for j in range(self.width-2, -1, -1):
                    if invalid_mask[i, j] and not invalid_mask[i, j+1]:
                        filled[i, j] = filled[i, j+1]
            
            # 从上到下
            for j in range(self.width):
                for i in range(1, self.height):
                    if invalid_mask[i, j] and not invalid_mask[i-1, j]:
                        filled[i, j] = filled[i-1, j]
            
            # 从下到上
            for j in range(self.width):
                for i in range(self.height-2, -1, -1):
                    if invalid_mask[i, j] and not invalid_mask[i+1, j]:
                        filled[i, j] = filled[i+1, j]
            
            # 剩余的孔洞用全局均值填充
            remaining_invalid = filled <= 0
            if remaining_invalid.any():
                valid_mean = filled[filled > 0].mean() if (filled > 0).any() else 1.0
                filled[remaining_invalid] = valid_mean
        
        return DepthMap(
            depth=filled,
            confidence=self.confidence,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
            is_relative=self.is_relative,
            source_image=self.source_image
        )
    
    def resize(self, new_height: int, new_width: int) -> 'DepthMap':
        """
        调整深度图大小
        
        Args:
            new_height: 新高度
            new_width: 新宽度
        
        Returns:
            调整大小后的深度图
        """
        try:
            from PIL import Image
            
            # 使用 PIL 调整大小（双线性插值）
            depth_pil = Image.fromarray(self.depth)
            depth_resized = np.array(depth_pil.resize((new_width, new_height), Image.BILINEAR))
            
            confidence_resized = None
            if self.confidence is not None:
                conf_pil = Image.fromarray(self.confidence)
                confidence_resized = np.array(conf_pil.resize((new_width, new_height), Image.BILINEAR))
        
        except ImportError:
            # 使用简单的最近邻
            from scipy.ndimage import zoom
            
            scale_h = new_height / self.height
            scale_w = new_width / self.width
            
            depth_resized = zoom(self.depth, (scale_h, scale_w), order=1)
            confidence_resized = None
            if self.confidence is not None:
                confidence_resized = zoom(self.confidence, (scale_h, scale_w), order=1)
        
        return DepthMap(
            depth=depth_resized,
            confidence=confidence_resized,
            min_depth=self.min_depth,
            max_depth=self.max_depth,
            is_relative=self.is_relative,
            source_image=self.source_image
        )
    
    def to_colormap(self, colormap: str = 'magma') -> np.ndarray:
        """
        将深度图转换为彩色可视化
        
        Args:
            colormap: 颜色映射名称
        
        Returns:
            彩色深度图 (H, W, 3)
        """
        try:
            import matplotlib.pyplot as plt
            from matplotlib import cm
        except ImportError:
            # 简单的灰度到颜色的映射
            d = self.depth.copy()
            valid_mask = d > 0
            
            if valid_mask.any():
                d_min = d[valid_mask].min()
                d_max = d[valid_mask].max()
                d[valid_mask] = (d[valid_mask] - d_min) / (d_max - d_min)
            
            # 简单的蓝色到红色的映射
            colored = np.zeros((*d.shape, 3), dtype=np.float32)
            colored[..., 0] = d  # 红色通道
            colored[..., 2] = 1.0 - d  # 蓝色通道
            colored[~valid_mask] = 0.0  # 无效区域为黑色
            
            return colored
        
        # 使用 matplotlib colormap
        d = self.depth.copy()
        valid_mask = d > 0
        
        if valid_mask.any():
            d_min = d[valid_mask].min()
            d_max = d[valid_mask].max()
            d_normalized = (d - d_min) / (d_max - d_min + 1e-8)
        else:
            d_normalized = d
        
        # 获取 colormap
        cmap = cm.get_cmap(colormap)
        
        # 应用 colormap
        colored = cmap(d_normalized)  # (H, W, 4) - RGBA
        colored = colored[..., :3]  # (H, W, 3) - RGB
        
        # 无效区域设为黑色
        colored[~valid_mask] = 0.0
        
        return colored
    
    @classmethod
    def from_simple_gradient(cls,
                              height: int = 256,
                              width: int = 256,
                              depth_type: str = 'center') -> 'DepthMap':
        """
        创建简单的深度图（用于测试）
        
        Args:
            height: 高度
            width: 宽度
            depth_type: 深度类型 ('center', 'linear', 'radial')
        
        Returns:
            深度图
        """
        y, x = np.mgrid[0:height, 0:width]
        
        if depth_type == 'center':
            # 中心近，边缘远
            cy, cx = height / 2, width / 2
            dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
            max_dist = np.sqrt(cy**2 + cx**2)
            depth = 1.0 - dist / max_dist  # 近 = 1, 远 = 0
        
        elif depth_type == 'linear':
            # 从上到下线性变化
            depth = 1.0 - y / height  # 上 = 1, 下 = 0
        
        elif depth_type == 'radial':
            # 径向深度
            cy, cx = height / 2, width / 2
            dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
            depth = np.exp(-dist / 100.0)
        
        else:
            # 恒定深度
            depth = np.ones((height, width), dtype=np.float32) * 0.5
        
        # 添加置信度（假设中心区域更可信）
        confidence = np.exp(-dist / 200.0) if depth_type != 'linear' else np.ones_like(depth)
        
        return cls(
            depth=depth,
            confidence=confidence,
            min_depth=0.0,
            max_depth=1.0,
            is_relative=True
        )


# =========================================================================
# 简化的单目深度估计网络
# =========================================================================

if TORCH_AVAILABLE:
    
    class DoubleConv(nn.Module):
        """
        双卷积块（U-Net 风格）
        """
        
        def __init__(self,
                     in_channels: int,
                     out_channels: int,
                     mid_channels: Optional[int] = None):
            """
            初始化双卷积块
            
            Args:
                in_channels: 输入通道数
                out_channels: 输出通道数
                mid_channels: 中间通道数
            """
            super().__init__()
            
            if mid_channels is None:
                mid_channels = out_channels
            
            self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(mid_channels)
            self.relu = nn.ReLU(inplace=True)
            
            self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(out_channels)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu(x)
            
            return x
    
    
    class Down(nn.Module):
        """
        下采样块
        """
        
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            
            self.maxpool_conv = nn.Sequential(
                nn.MaxPool2d(2),
                DoubleConv(in_channels, out_channels)
            )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.maxpool_conv(x)
    
    
    class Up(nn.Module):
        """
        上采样块
        """
        
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        
        def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
            x1 = self.up(x1)
            
            # 填充以匹配 x2 的大小
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]
            
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                           diffY // 2, diffY - diffY // 2])
            
            x = torch.cat([x2, x1], dim=1)
            return self.conv(x)
    
    
    class OutConv(nn.Module):
        """
        输出卷积
        """
        
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)
    
    
    class MonocularDepthNet(nn.Module):
        """
        简化的单目深度估计网络
        
        基于 U-Net 架构，轻量级但有效。
        
        在 2026 年，这可以作为：
        1. 快速原型的基础网络
        2. 蒸馏大模型（如 DPT、MiDaS）的学生网络
        3. 边缘设备的轻量级模型
        """
        
        def __init__(self,
                     in_channels: int = 3,
                     base_channels: int = 64,
                     num_scales: int = 4,
                     predict_confidence: bool = True):
            """
            初始化单目深度估计网络
            
            Args:
                in_channels: 输入通道数（RGB 为 3）
                base_channels: 基础通道数
                num_scales: 缩放级别数
                predict_confidence: 是否预测置信度
            """
            super().__init__()
            
            self.in_channels = in_channels
            self.base_channels = base_channels
            self.num_scales = num_scales
            self.predict_confidence = predict_confidence
            
            # 编码器
            self.inc = DoubleConv(in_channels, base_channels)
            
            self.down_layers = nn.ModuleList()
            for i in range(num_scales):
                in_ch = base_channels * (2 ** i)
                out_ch = base_channels * (2 ** (i + 1))
                self.down_layers.append(Down(in_ch, out_ch))
            
            # 解码器
            self.up_layers = nn.ModuleList()
            for i in range(num_scales, 0, -1):
                in_ch = base_channels * (2 ** (i + 1))
                out_ch = base_channels * (2 ** (i - 1))
                self.up_layers.append(Up(in_ch, out_ch))
            
            # 输出头
            # 深度输出（1 通道）
            self.out_depth = OutConv(base_channels, 1)
            
            # 置信度输出（1 通道）
            if predict_confidence:
                self.out_confidence = OutConv(base_channels, 1)
            else:
                self.out_confidence = None
        
        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            """
            前向传播
            
            Args:
                x: 输入图像 (batch_size, 3, H, W)，归一化到 [0, 1]
            
            Returns:
                包含 'depth' 和可选 'confidence' 的字典
            """
            # 编码器
            x1 = self.inc(x)
            
            encoder_outputs = [x1]
            for down in self.down_layers:
                encoder_outputs.append(down(encoder_outputs[-1]))
            
            # 解码器
            x = encoder_outputs[-1]
            for i, up in enumerate(self.up_layers):
                x = up(x, encoder_outputs[-(i + 2)])
            
            # 输出
            result = {}
            
            # 深度（使用 sigmoid 确保为正）
            depth = torch.sigmoid(self.out_depth(x))  # (B, 1, H, W)，范围 [0, 1]
            result['depth'] = depth.squeeze(1)  # (B, H, W)
            
            # 置信度（可选）
            if self.predict_confidence and self.out_confidence is not None:
                confidence = torch.sigmoid(self.out_confidence(x))  # (B, 1, H, W)
                result['confidence'] = confidence.squeeze(1)  # (B, H, W)
            
            return result
    
    
    class DepthEstimator:
        """
        深度估计器
        
        包装深度估计网络，提供便捷的推理接口。
        
        支持：
        1. 使用内置的轻量级网络
        2. 接口支持集成预训练模型（如 DPT、MiDaS）
        """
        
        def __init__(self,
                     model_type: str = 'lightweight',
                     device: Optional[str] = None,
                     pretrained_path: Optional[str] = None):
            """
            初始化深度估计器
            
            Args:
                model_type: 模型类型 ('lightweight', 'dpt', 'midas', 'zoedepth')
                device: 运行设备 ('cuda', 'cpu')
                pretrained_path: 预训练模型路径
            """
            self.model_type = model_type
            self.pretrained_path = pretrained_path
            
            # 设置设备
            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.device = torch.device(device)
            
            # 加载模型
            self.model = self._load_model()
            self.model.to(self.device)
            self.model.eval()
            
            # 图像预处理参数
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        
        def _load_model(self) -> nn.Module:
            """
            加载模型
            
            Returns:
                深度估计模型
            """
            if self.model_type == 'lightweight':
                # 使用内置的轻量级网络
                model = MonocularDepthNet(
                    in_channels=3,
                    base_channels=32,
                    num_scales=3,
                    predict_confidence=True
                )
                
                # 如果有预训练权重，加载
                if self.pretrained_path is not None:
                    try:
                        state_dict = torch.load(self.pretrained_path, map_location='cpu')
                        model.load_state_dict(state_dict)
                        print(f"Loaded pretrained weights from {self.pretrained_path}")
                    except Exception as e:
                        print(f"Could not load pretrained weights: {e}")
                
                return model
            
            elif self.model_type in ['dpt', 'midas', 'zoedepth']:
                # 这些是外部模型，在 2026 年可以通过 torch.hub 加载
                # 这里返回一个占位符，实际使用时需要安装相应的库
                print(f"Model type '{self.model_type}' requires external libraries.")
                print("Using lightweight model as fallback.")
                return MonocularDepthNet(
                    in_channels=3,
                    base_channels=32,
                    num_scales=3,
                    predict_confidence=True
                )
            
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
        
        def _preprocess(self, image: np.ndarray) -> torch.Tensor:
            """
            图像预处理
            
            Args:
                image: 输入图像 (H, W, 3)，范围 [0, 255] 或 [0, 1]
            
            Returns:
                预处理后的张量 (1, 3, H, W)
            """
            # 转换为 [0, 1]
            if image.max() > 1.0:
                image = image.astype(np.float32) / 255.0
            
            # 转换为张量
            x = torch.tensor(image, dtype=torch.float32, device=self.device)
            x = x.permute(2, 0, 1).unsqueeze(0)  # (H, W, 3) -> (1, 3, H, W)
            
            # 归一化（ImageNet 标准）
            x = (x - self.mean) / self.std
            
            return x
        
        def estimate(self,
                     image: np.ndarray,
                     min_depth: float = 0.1,
                     max_depth: float = 10.0,
                     smooth_sigma: float = 0.0) -> DepthMap:
            """
            估计深度
            
            Args:
                image: 输入图像 (H, W, 3)
                min_depth: 最小深度（用于归一化）
                max_depth: 最大深度（用于归一化）
                smooth_sigma: 平滑 sigma（0 表示不平滑）
            
            Returns:
                深度图
            """
            with torch.no_grad():
                # 预处理
                x = self._preprocess(image)
                
                # 推理
                output = self.model(x)
                
                # 获取深度
                depth = output['depth'][0].cpu().numpy()  # (H, W)
                
                # 获取置信度
                confidence = None
                if 'confidence' in output:
                    confidence = output['confidence'][0].cpu().numpy()  # (H, W)
            
            # 创建深度图
            depth_map = DepthMap(
                depth=depth,
                confidence=confidence,
                is_relative=True,
                source_image=image.copy() if image is not None else None
            )
            
            # 归一化到指定范围
            depth_map = depth_map.normalize(target_min=min_depth, target_max=max_depth)
            
            # 平滑（如果需要）
            if smooth_sigma > 0:
                depth_map = depth_map.smooth(sigma=smooth_sigma)
            
            return depth_map
        
        def estimate_video(self,
                           images: List[np.ndarray],
                           min_depth: float = 0.1,
                           max_depth: float = 10.0,
                           smooth_sigma: float = 0.0,
                           temporal_smooth: bool = True) -> List[DepthMap]:
            """
            估计视频序列的深度
            
            Args:
                images: 图像列表 [(H, W, 3), ...]
                min_depth: 最小深度
                max_depth: 最大深度
                smooth_sigma: 空间平滑 sigma
                temporal_smooth: 是否应用时间平滑
            
            Returns:
                深度图列表
            """
            # 逐个估计
            depth_maps = []
            for img in images:
                dm = self.estimate(
                    image=img,
                    min_depth=min_depth,
                    max_depth=max_depth,
                    smooth_sigma=smooth_sigma
                )
                depth_maps.append(dm)
            
            # 时间平滑（简单的指数移动平均）
            if temporal_smooth and len(depth_maps) > 1:
                alpha = 0.3  # 平滑系数
                
                smoothed_maps = [depth_maps[0]]
                for i in range(1, len(depth_maps)):
                    prev_depth = smoothed_maps[-1].depth
                    curr_depth = depth_maps[i].depth
                    
                    # 指数移动平均
                    smoothed_depth = alpha * curr_depth + (1 - alpha) * prev_depth
                    
                    smoothed_map = DepthMap(
                        depth=smoothed_depth,
                        confidence=depth_maps[i].confidence,
                        min_depth=min_depth,
                        max_depth=max_depth,
                        is_relative=False,
                        source_image=depth_maps[i].source_image
                    )
                    smoothed_maps.append(smoothed_map)
                
                depth_maps = smoothed_maps
            
            return depth_maps


# =========================================================================
# 不依赖 PyTorch 的简化深度估计（用于回退）
# =========================================================================

class SimpleDepthEstimator:
    """
    简化的深度估计器（不依赖 PyTorch）
    
    基于图像特征的启发式方法，用于：
    1. 快速原型
    2. 没有 PyTorch 环境时的回退方案
    """
    
    def __init__(self):
        """
        初始化简化深度估计器
        """
        pass
    
    def estimate(self,
                 image: np.ndarray,
                 min_depth: float = 0.1,
                 max_depth: float = 10.0,
                 smooth_sigma: float = 0.0,
                 method: str = 'gradient') -> DepthMap:
        """
        估计深度（简化版本）
        
        Args:
            image: 输入图像 (H, W, 3)
            min_depth: 最小深度
            max_depth: 最大深度
            smooth_sigma: 平滑 sigma（用于 API 兼容性，简化版本忽略）
            method: 估计方法
        
        Returns:
            深度图
        """
        # 转换为灰度
        if image.ndim == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        H, W = gray.shape
        
        if method == 'gradient':
            # 基于图像梯度的方法
            # 假设边缘区域离相机更近
            # 计算 x 和 y 方向的梯度
            gx = np.abs(np.gradient(gray, axis=1))
            gy = np.abs(np.gradient(gray, axis=0))
            
            # 组合梯度
            gradient = gx + gy
            
            # 归一化
            g_min = gradient.min()
            g_max = gradient.max()
            
            if g_max > g_min:
                # 梯度大 = 近，梯度小 = 远
                depth = (gradient - g_min) / (g_max - g_min)
                # 反转：远处应该有更大的深度值
                depth = 1.0 - depth
            else:
                depth = np.ones_like(gradient) * 0.5
        
        elif method == 'center':
            # 中心近，边缘远
            cy, cx = H / 2, W / 2
            y, x = np.mgrid[0:H, 0:W]
            
            dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
            max_dist = np.sqrt(cy ** 2 + cx ** 2)
            
            # 归一化
            depth = 1.0 - dist / max_dist  # 中心 = 1（近），边缘 = 0（远）
        
        elif method == 'linear':
            # 从上到下的线性变化
            y, x = np.mgrid[0:H, 0:W]
            depth = 1.0 - y / H  # 上 = 1（近），下 = 0（远）
        
        else:
            # 恒定深度
            depth = np.ones((H, W), dtype=np.float32) * 0.5
        
        # 创建置信度（中心区域更可信）
        cy, cx = H / 2, W / 2
        y, x = np.mgrid[0:H, 0:W]
        dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        confidence = np.exp(-dist / (max(H, W) / 4))
        
        # 创建深度图
        depth_map = DepthMap(
            depth=depth,
            confidence=confidence,
            is_relative=True,
            source_image=image.copy()
        )
        
        # 归一化
        depth_map = depth_map.normalize(target_min=min_depth, target_max=max_depth)
        
        return depth_map
    
    def estimate_video(self,
                       images: List[np.ndarray],
                       min_depth: float = 0.1,
                       max_depth: float = 10.0,
                       smooth_sigma: float = 0.0,
                       temporal_smooth: bool = True,
                       method: str = 'gradient') -> List[DepthMap]:
        """
        估计视频序列的深度
        
        Args:
            images: 图像列表
            min_depth: 最小深度
            max_depth: 最大深度
            smooth_sigma: 平滑 sigma（用于 API 兼容性，简化版本忽略）
            temporal_smooth: 是否时间平滑（用于 API 兼容性，简化版本忽略）
            method: 估计方法
        
        Returns:
            深度图列表
        """
        return [self.estimate(img, min_depth, max_depth, smooth_sigma, method) for img in images]


# =========================================================================
# 工厂函数
# =========================================================================

def create_depth_estimator(use_torch: bool = True,
                           model_type: str = 'lightweight') -> Any:
    """
    创建深度估计器
    
    Args:
        use_torch: 是否使用 PyTorch 版本
        model_type: 模型类型
    
    Returns:
        深度估计器实例
    """
    if use_torch and TORCH_AVAILABLE:
        return DepthEstimator(model_type=model_type)
    else:
        print("PyTorch not available, using simple depth estimator.")
        return SimpleDepthEstimator()
