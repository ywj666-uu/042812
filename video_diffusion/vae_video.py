"""
视频VAE（Variational Autoencoder）
用于将视频编码到潜在空间，并从潜在空间解码回视频

参考：
- Stable Video Diffusion 的视频编码器/解码器
- VideoFusion
"""

import math
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    raise ImportError("PyTorch is required for video VAE")


# =========================================================================
# 辅助层
# =========================================================================

class ResnetBlock3D(nn.Module):
    """
    3D残差块
    用于视频编码器和解码器
    """
    
    def __init__(self,
                 in_channels: int,
                 out_channels: Optional[int] = None,
                 dropout: float = 0.0,
                 temb_channels: Optional[int] = None,
                 groups: int = 32):
        """
        初始化3D残差块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            dropout: Dropout率
            temb_channels: 时间嵌入通道数（可选）
            groups: GroupNorm的组数
        """
        super().__init__()
        
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # 第一个卷积块
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels)
        self.conv1 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=3, padding=1
        )
        
        # 时间嵌入投影（如果提供）
        if temb_channels is not None:
            self.temb_proj = nn.Linear(temb_channels, out_channels)
        else:
            self.temb_proj = None
        
        # 第二个卷积块
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels,
            kernel_size=3, padding=1
        )
        
        # 残差连接
        if in_channels != out_channels:
            self.conv_shortcut = nn.Conv3d(
                in_channels, out_channels,
                kernel_size=1, padding=0
            )
        else:
            self.conv_shortcut = None
        
        self.nonlinearity = nn.SiLU()
    
    def forward(self,
                x: torch.Tensor,
                temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, frames, height, width)
            temb: 时间嵌入张量 (batch_size, temb_channels)
        
        Returns:
            输出张量
        """
        h = x
        
        # 第一个块
        h = self.norm1(h)
        h = self.nonlinearity(h)
        h = self.conv1(h)
        
        # 添加时间嵌入
        if temb is not None and self.temb_proj is not None:
            temb = self.temb_proj(self.nonlinearity(temb))
            h = h + temb[:, :, None, None, None]
        
        # 第二个块
        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        # 残差连接
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        
        return x + h


class AttentionBlock3D(nn.Module):
    """
    3D注意力块
    用于视频编码器和解码器
    """
    
    def __init__(self,
                 channels: int,
                 num_head_channels: int = 32,
                 groups: int = 32):
        """
        初始化3D注意力块
        
        Args:
            channels: 通道数
            num_head_channels: 每个头的通道数
            groups: GroupNorm的组数
        """
        super().__init__()
        
        self.channels = channels
        self.num_heads = max(1, channels // num_head_channels)
        self.num_head_channels = num_head_channels
        
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels)
        
        # QKV投影
        self.q = nn.Conv3d(channels, channels, kernel_size=1, padding=0)
        self.k = nn.Conv3d(channels, channels, kernel_size=1, padding=0)
        self.v = nn.Conv3d(channels, channels, kernel_size=1, padding=0)
        
        # 输出投影
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1, padding=0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, frames, height, width)
        
        Returns:
            输出张量
        """
        batch_size, channels, frames, height, width = x.shape
        
        # 归一化
        h = self.norm(x)
        
        # 计算QKV
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        
        # 重塑为序列形式
        # (batch_size, channels, frames, height, width) ->
        # (batch_size, num_heads, seq_len, head_channels)
        seq_len = frames * height * width
        
        q = q.view(batch_size, self.num_heads, self.num_head_channels, seq_len)
        q = q.permute(0, 1, 3, 2)  # (batch_size, num_heads, seq_len, head_channels)
        
        k = k.view(batch_size, self.num_heads, self.num_head_channels, seq_len)
        v = v.view(batch_size, self.num_heads, self.num_head_channels, seq_len)
        
        # 计算注意力
        scale = 1 / math.sqrt(self.num_head_channels)
        attn = torch.einsum('b h i d, b h d j -> b h i j', q * scale, k)
        attn = attn.softmax(dim=-1)
        
        h = torch.einsum('b h i j, b h d j -> b h i d', attn, v)
        h = h.permute(0, 1, 3, 2)
        
        # 恢复形状
        h = h.reshape(batch_size, channels, frames, height, width)
        
        # 输出投影
        h = self.proj_out(h)
        
        return x + h


class Downsample3D(nn.Module):
    """
    3D下采样
    使用卷积实现
    """
    
    def __init__(self,
                 channels: int,
                 use_conv: bool = True,
                 spatial_kernel: int = 3,
                 temporal_kernel: int = 1):
        """
        初始化下采样
        
        Args:
            channels: 通道数
            use_conv: 是否使用卷积
            spatial_kernel: 空间核大小
            temporal_kernel: 时间核大小
        """
        super().__init__()
        
        self.use_conv = use_conv
        
        if use_conv:
            # 使用跨步卷积下采样
            # 空间下采样2倍，时间可选下采样
            stride = (temporal_kernel if temporal_kernel > 1 else 1, 2, 2)
            self.conv = nn.Conv3d(
                channels, channels,
                kernel_size=(temporal_kernel, spatial_kernel, spatial_kernel),
                stride=stride,
                padding=(temporal_kernel // 2, spatial_kernel // 2, spatial_kernel // 2)
            )
        else:
            self.conv = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
        
        Returns:
            下采样后的张量
        """
        if self.use_conv:
            return self.conv(x)
        else:
            # 平均池化
            return F.avg_pool3d(x, (1, 2, 2), stride=(1, 2, 2))


class Upsample3D(nn.Module):
    """
    3D上采样
    使用反卷积或插值
    """
    
    def __init__(self,
                 channels: int,
                 use_conv: bool = True,
                 use_conv_transpose: bool = False,
                 spatial_scale: int = 2,
                 temporal_scale: int = 1):
        """
        初始化上采样
        
        Args:
            channels: 通道数
            use_conv: 是否使用卷积
            use_conv_transpose: 是否使用反卷积
            spatial_scale: 空间上采样倍率
            temporal_scale: 时间上采样倍率
        """
        super().__init__()
        
        self.use_conv = use_conv
        self.use_conv_transpose = use_conv_transpose
        self.spatial_scale = spatial_scale
        self.temporal_scale = temporal_scale
        
        if use_conv:
            if use_conv_transpose:
                # 反卷积
                self.conv = nn.ConvTranspose3d(
                    channels, channels,
                    kernel_size=(temporal_scale if temporal_scale > 1 else 1, 4, 4),
                    stride=(temporal_scale if temporal_scale > 1 else 1, spatial_scale, spatial_scale),
                    padding=(0 if temporal_scale == 1 else temporal_scale // 2, 1, 1)
                )
            else:
                # 普通卷积（上采样后应用）
                self.conv = nn.Conv3d(
                    channels, channels,
                    kernel_size=3, padding=1
                )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
        
        Returns:
            上采样后的张量
        """
        if self.use_conv_transpose:
            return self.conv(x)
        else:
            # 插值上采样
            if self.temporal_scale > 1:
                # 时间和空间都上采样
                x = F.interpolate(
                    x,
                    scale_factor=(self.temporal_scale, self.spatial_scale, self.spatial_scale),
                    mode='nearest'
                )
            else:
                # 只空间上采样
                x = F.interpolate(
                    x,
                    scale_factor=(1, self.spatial_scale, self.spatial_scale),
                    mode='nearest'
                )
            
            if self.use_conv:
                x = self.conv(x)
            
            return x


# =========================================================================
# 空间编码器
# =========================================================================

class SpatialEncoder(nn.Module):
    """
    空间编码器
    对每帧图像独立进行编码（类似Stable Diffusion的图像编码器）
    
    将图像编码到潜在空间：
    - 输入: (batch_size, channels, frames, height, width)
    - 输出: (batch_size, latent_channels, frames, latent_height, latent_width)
    
    空间下采样倍率：8x (height/8, width/8)
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 latent_channels: int = 4,
                 base_channels: int = 128,
                 num_res_blocks: int = 2,
                 attention_resolutions: Tuple[int, ...] = (),
                 dropout: float = 0.0,
                 double_z: bool = True):
        """
        初始化空间编码器
        
        Args:
            in_channels: 输入通道数（RGB: 3）
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_res_blocks: 每个分辨率的残差块数量
            attention_resolutions: 应用注意力的分辨率
            dropout: Dropout率
            double_z: 是否输出双倍通道（用于方差预测）
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.double_z = double_z
        
        # 输入卷积
        self.conv_in = nn.Conv3d(
            in_channels, base_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
        
        # 编码器块
        self.down_blocks = nn.ModuleList()
        
        current_channels = base_channels
        current_res = 1  # 当前分辨率相对于输入
        
        # 构建下采样路径
        channel_multiplier = (1, 2, 4, 4)  # 通道倍率
        
        for i_level, multiplier in enumerate(channel_multiplier):
            # 残差块
            for _ in range(num_res_blocks):
                # 添加残差块
                self.down_blocks.append(
                    ResnetBlock3D(
                        in_channels=current_channels,
                        out_channels=base_channels * multiplier,
                        dropout=dropout
                    )
                )
                current_channels = base_channels * multiplier
                
                # 添加注意力块（如果需要）
                if current_res in attention_resolutions:
                    self.down_blocks.append(
                        AttentionBlock3D(channels=current_channels)
                    )
            
            # 不是最后一层时添加下采样
            if i_level != len(channel_multiplier) - 1:
                self.down_blocks.append(
                    Downsample3D(channels=current_channels, use_conv=True)
                )
                current_res *= 2
        
        # 中间块
        self.mid_block = nn.ModuleList([
            ResnetBlock3D(in_channels=current_channels, out_channels=current_channels, dropout=dropout),
            AttentionBlock3D(channels=current_channels),
            ResnetBlock3D(in_channels=current_channels, out_channels=current_channels, dropout=dropout)
        ])
        
        # 输出层
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=current_channels)
        self.conv_out = nn.Conv3d(
            current_channels,
            2 * latent_channels if double_z else latent_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
        
        self.nonlinearity = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, frames, height, width)
               图像值范围: [0, 1] 或 [-1, 1]
        
        Returns:
            潜在表示 (batch_size, 2*latent_channels, frames, latent_h, latent_w)
            或 (batch_size, latent_channels, frames, latent_h, latent_w)
        """
        # 输入归一化：将[0, 1]转换为[-1, 1]
        if x.min() >= 0.0 and x.max() <= 1.0:
            x = 2 * x - 1.0
        
        # 输入卷积
        h = self.conv_in(x)
        
        # 下采样
        for block in self.down_blocks:
            if isinstance(block, (ResnetBlock3D, AttentionBlock3D, Downsample3D)):
                h = block(h)
        
        # 中间块
        for block in self.mid_block:
            h = block(h)
        
        # 输出
        h = self.norm_out(h)
        h = self.nonlinearity(h)
        h = self.conv_out(h)
        
        return h


# =========================================================================
# 空间解码器
# =========================================================================

class SpatialDecoder(nn.Module):
    """
    空间解码器
    将潜在空间解码回图像空间
    
    将潜在表示解码为图像：
    - 输入: (batch_size, latent_channels, frames, latent_height, latent_width)
    - 输出: (batch_size, channels, frames, height, width)
    
    空间上采样倍率：8x
    """
    
    def __init__(self,
                 out_channels: int = 3,
                 latent_channels: int = 4,
                 base_channels: int = 128,
                 num_res_blocks: int = 2,
                 attention_resolutions: Tuple[int, ...] = (),
                 dropout: float = 0.0):
        """
        初始化空间解码器
        
        Args:
            out_channels: 输出通道数（RGB: 3）
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_res_blocks: 每个分辨率的残差块数量
            attention_resolutions: 应用注意力的分辨率
            dropout: Dropout率
        """
        super().__init__()
        
        self.out_channels = out_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        
        # 通道配置（与编码器对称）
        channel_multiplier = (1, 2, 4, 4)
        reversed_multiplier = list(reversed(channel_multiplier))
        
        # 最大通道数
        max_channels = base_channels * max(channel_multiplier)
        current_channels = max_channels
        
        # 输入卷积
        self.conv_in = nn.Conv3d(
            latent_channels, max_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
        
        # 中间块
        self.mid_block = nn.ModuleList([
            ResnetBlock3D(in_channels=current_channels, out_channels=current_channels, dropout=dropout),
            AttentionBlock3D(channels=current_channels),
            ResnetBlock3D(in_channels=current_channels, out_channels=current_channels, dropout=dropout)
        ])
        
        # 上采样块
        self.up_blocks = nn.ModuleList()
        
        current_res = 8  # 从最低分辨率开始（8x下采样）
        
        for i_level, multiplier in enumerate(reversed_multiplier):
            # 残差块
            for _ in range(num_res_blocks + 1):  # +1 因为解码器通常多一个块
                # 添加残差块
                self.up_blocks.append(
                    ResnetBlock3D(
                        in_channels=current_channels,
                        out_channels=base_channels * multiplier,
                        dropout=dropout
                    )
                )
                current_channels = base_channels * multiplier
                
                # 添加注意力块（如果需要）
                if current_res in attention_resolutions:
                    self.up_blocks.append(
                        AttentionBlock3D(channels=current_channels)
                    )
            
            # 不是最后一层时添加上采样
            if i_level != len(reversed_multiplier) - 1:
                self.up_blocks.append(
                    Upsample3D(channels=current_channels, use_conv=True)
                )
                current_res //= 2
        
        # 输出层
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=current_channels)
        self.conv_out = nn.Conv3d(
            current_channels, out_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
        
        self.nonlinearity = nn.SiLU()
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在表示 (batch_size, latent_channels, frames, latent_h, latent_w)
        
        Returns:
            解码后的图像 (batch_size, out_channels, frames, height, width)
            值范围: [-1, 1]
        """
        # 输入卷积
        h = self.conv_in(z)
        
        # 中间块
        for block in self.mid_block:
            h = block(h)
        
        # 上采样
        for block in self.up_blocks:
            if isinstance(block, (ResnetBlock3D, AttentionBlock3D, Upsample3D)):
                h = block(h)
        
        # 输出
        h = self.norm_out(h)
        h = self.nonlinearity(h)
        h = self.conv_out(h)
        
        return h


# =========================================================================
# 时间编码器
# =========================================================================

class TemporalEncoder(nn.Module):
    """
    时间编码器
    在潜在空间中对时间维度进行编码
    
    参考：
    - Stable Video Diffusion 的时间处理
    - 使用3D卷积捕获时间相关性
    """
    
    def __init__(self,
                 latent_channels: int = 4,
                 base_channels: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.0):
        """
        初始化时间编码器
        
        Args:
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_layers: 层数
            dropout: Dropout率
        """
        super().__init__()
        
        self.latent_channels = latent_channels
        
        # 输入卷积（融合时间和空间）
        self.conv_in = nn.Conv3d(
            latent_channels, base_channels,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1)
        )
        
        # 时间残差块
        self.layers = nn.ModuleList()
        current_channels = base_channels
        
        for _ in range(num_layers):
            self.layers.append(
                ResnetBlock3D(
                    in_channels=current_channels,
                    out_channels=current_channels,
                    dropout=dropout
                )
            )
        
        # 输出卷积
        self.conv_out = nn.Conv3d(
            base_channels, latent_channels,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1)
        )
        
        self.nonlinearity = nn.SiLU()
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在表示 (batch_size, latent_channels, frames, height, width)
        
        Returns:
            时间编码后的潜在表示
        """
        h = self.conv_in(z)
        
        for layer in self.layers:
            h = layer(h)
        
        h = self.nonlinearity(h)
        h = self.conv_out(h)
        
        # 残差连接
        return z + h


# =========================================================================
# 视频编码器
# =========================================================================

class VideoEncoder(nn.Module):
    """
    视频编码器
    结合空间编码器和时间编码器
    
    将视频编码到时空潜在空间：
    - 输入: (batch_size, 3, frames, height, width)
    - 输出: (batch_size, 4, frames, height//8, width//8)
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 latent_channels: int = 4,
                 base_channels: int = 128,
                 num_res_blocks: int = 2,
                 use_temporal_encoder: bool = True,
                 double_z: bool = True):
        """
        初始化视频编码器
        
        Args:
            in_channels: 输入通道数
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_res_blocks: 残差块数量
            use_temporal_encoder: 是否使用时间编码器
            double_z: 是否输出双倍通道
        """
        super().__init__()
        
        self.use_temporal_encoder = use_temporal_encoder
        self.double_z = double_z
        self.latent_channels = latent_channels
        
        # 空间编码器
        self.spatial_encoder = SpatialEncoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            double_z=double_z
        )
        
        # 时间编码器（可选）
        if use_temporal_encoder:
            self.temporal_encoder = TemporalEncoder(
                latent_channels=latent_channels * 2 if double_z else latent_channels,
                base_channels=64
            )
        else:
            self.temporal_encoder = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入视频 (batch_size, 3, frames, height, width)
        
        Returns:
            潜在表示 (batch_size, latent_channels*2, frames, h//8, w//8)
        """
        # 空间编码
        z = self.spatial_encoder(x)
        
        # 时间编码（如果启用）
        if self.temporal_encoder is not None:
            z = self.temporal_encoder(z)
        
        return z


# =========================================================================
# 视频解码器
# =========================================================================

class VideoDecoder(nn.Module):
    """
    视频解码器
    将时空潜在表示解码回视频
    
    - 输入: (batch_size, 4, frames, height//8, width//8)
    - 输出: (batch_size, 3, frames, height, width)
    """
    
    def __init__(self,
                 out_channels: int = 3,
                 latent_channels: int = 4,
                 base_channels: int = 128,
                 num_res_blocks: int = 2,
                 use_temporal_decoder: bool = True):
        """
        初始化视频解码器
        
        Args:
            out_channels: 输出通道数
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_res_blocks: 残差块数量
            use_temporal_decoder: 是否使用时间解码器
        """
        super().__init__()
        
        self.use_temporal_decoder = use_temporal_decoder
        self.latent_channels = latent_channels
        
        # 时间解码器（可选）
        if use_temporal_decoder:
            self.temporal_decoder = TemporalEncoder(
                latent_channels=latent_channels,
                base_channels=64
            )
        else:
            self.temporal_decoder = None
        
        # 空间解码器
        self.spatial_decoder = SpatialDecoder(
            out_channels=out_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            z: 潜在表示 (batch_size, latent_channels, frames, h//8, w//8)
        
        Returns:
            解码后的视频 (batch_size, 3, frames, height, width)
        """
        # 时间解码（如果启用）
        if self.temporal_decoder is not None:
            z = self.temporal_decoder(z)
        
        # 空间解码
        x = self.spatial_decoder(z)
        
        return x


# =========================================================================
# 完整的视频VAE
# =========================================================================

class VideoAutoencoderKL(nn.Module):
    """
    视频VAE
    使用KL散度正则化
    
    参考：
    - Stable Diffusion VAE
    - VideoFusion
    
    特点：
    1. 空间下采样 8x
    2. 时间可选处理
    3. KL散度正则化
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 out_channels: int = 3,
                 latent_channels: int = 4,
                 base_channels: int = 128,
                 num_res_blocks: int = 2,
                 use_temporal_modeling: bool = True,
                 scaling_factor: float = 0.18215):
        """
        初始化视频VAE
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            latent_channels: 潜在空间通道数
            base_channels: 基础通道数
            num_res_blocks: 残差块数量
            use_temporal_modeling: 是否使用时间建模
            scaling_factor: 潜在空间缩放因子（用于Stable Diffusion兼容性）
        """
        super().__init__()
        
        self.latent_channels = latent_channels
        self.scaling_factor = scaling_factor
        self.use_temporal_modeling = use_temporal_modeling
        
        # 编码器
        self.encoder = VideoEncoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            use_temporal_encoder=use_temporal_modeling,
            double_z=True  # 输出均值和对数方差
        )
        
        # 解码器
        self.decoder = VideoDecoder(
            out_channels=out_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
            num_res_blocks=num_res_blocks,
            use_temporal_decoder=use_temporal_modeling
        )
        
        # 后验分布参数
        self.quant_conv = nn.Conv3d(
            2 * latent_channels, 2 * latent_channels,
            kernel_size=1
        )
        
        self.post_quant_conv = nn.Conv3d(
            latent_channels, latent_channels,
            kernel_size=1
        )
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码视频到潜在空间
        
        Args:
            x: 输入视频 (batch_size, 3, frames, height, width)
               值范围: [0, 1] 或 [-1, 1]
        
        Returns:
            (mean, logvar) - 潜在分布的均值和对数方差
        """
        # 归一化到[-1, 1]
        if x.min() >= 0.0 and x.max() <= 1.0:
            x = 2 * x - 1.0
        
        # 编码
        h = self.encoder(x)
        h = self.quant_conv(h)
        
        # 分离均值和对数方差
        mean, logvar = torch.chunk(h, 2, dim=1)
        
        return mean, logvar
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        从潜在空间解码回视频
        
        Args:
            z: 潜在表示 (batch_size, latent_channels, frames, h//8, w//8)
        
        Returns:
            解码后的视频 (batch_size, 3, frames, height, width)
            值范围: [-1, 1]
        """
        z = self.post_quant_conv(z)
        x = self.decoder(z)
        return x
    
    def sample(self,
               mean: torch.Tensor,
               logvar: torch.Tensor,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        从后验分布采样
        
        Args:
            mean: 均值
            logvar: 对数方差
            generator: 随机数生成器
        
        Returns:
            采样的潜在表示
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(
            mean.shape,
            generator=generator,
            device=mean.device,
            dtype=mean.dtype
        )
        return mean + std * eps
    
    def forward(self,
                x: torch.Tensor,
                sample_posterior: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入视频
            sample_posterior: 是否采样后验
        
        Returns:
            (reconstructed, mean, logvar)
        """
        # 编码
        mean, logvar = self.encode(x)
        
        # 采样
        if sample_posterior:
            z = self.sample(mean, logvar)
        else:
            z = mean
        
        # 应用缩放因子
        z = z * self.scaling_factor
        
        # 解码
        x_recon = self.decode(z)
        
        return x_recon, mean, logvar
    
    def get_latent_shape(self,
                          input_shape: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
        """
        计算潜在空间形状
        
        Args:
            input_shape: (frames, height, width, channels) 或 (frames, height, width)
        
        Returns:
            潜在空间形状 (frames, latent_height, latent_width)
        """
        if len(input_shape) == 4:
            frames, height, width, _ = input_shape
        else:
            frames, height, width = input_shape
        
        # 空间下采样8倍
        latent_height = height // 8
        latent_width = width // 8
        
        return (frames, latent_height, latent_width)


# =========================================================================
# 简化的视频VAE（用于没有PyTorch的情况）
# =========================================================================

class SimpleVideoVAE:
    """
    简化的视频VAE
    不依赖PyTorch，使用numpy实现
    用于演示和测试
    """
    
    def __init__(self):
        """初始化简化VAE"""
        self.scaling_factor = 0.18215
        self.device = "cpu"
    
    def encode(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        编码视频帧到潜在空间（简化版本）
        
        Args:
            frames: 帧列表 [(H, W, C), ...]
        
        Returns:
            潜在表示 (frames, latent_h, latent_w, latent_c)
        """
        num_frames = len(frames)
        height, width, channels = frames[0].shape
        
        # 空间下采样8倍
        latent_h = height // 8
        latent_w = width // 8
        latent_c = 4
        
        # 创建潜在表示
        latents = np.zeros((num_frames, latent_h, latent_w, latent_c), dtype=np.float32)
        
        for i, frame in enumerate(frames):
            # 简单的下采样
            small_frame = frame[::8, ::8]  # 每8个像素取一个
            
            # 归一化
            small_frame = small_frame.astype(np.float32) / 127.5 - 1.0
            
            # 简单的特征提取
            for c in range(min(latent_c, small_frame.shape[-1])):
                latents[i, :, :, c] = small_frame[:, :, c]
            
            # 填充剩余通道
            for c in range(small_frame.shape[-1], latent_c):
                latents[i, :, :, c] = np.mean(small_frame, axis=-1)
        
        # 应用缩放因子
        latents = latents * self.scaling_factor
        
        return latents
    
    def decode(self, latents: np.ndarray) -> List[np.ndarray]:
        """
        从潜在空间解码回帧（简化版本）
        
        Args:
            latents: 潜在表示 (frames, latent_h, latent_w, latent_c)
        
        Returns:
            解码后的帧列表
        """
        num_frames = latents.shape[0]
        latent_h, latent_w, latent_c = latents.shape[1:]
        
        # 空间上采样8倍
        height = latent_h * 8
        width = latent_w * 8
        
        frames = []
        
        for i in range(num_frames):
            # 简单的上采样（使用重复）
            small_frame = latents[i] / self.scaling_factor
            
            # 反归一化
            small_frame = np.clip(small_frame, -1.0, 1.0)
            small_frame = (small_frame + 1.0) * 127.5
            
            # 上采样到原始大小
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            for y in range(height):
                for x in range(width):
                    ly, lx = y // 8, x // 8
                    # 使用前3个通道
                    for c in range(3):
                        if c < small_frame.shape[-1]:
                            frame[y, x, c] = np.clip(small_frame[ly, lx, c], 0, 255)
                        else:
                            frame[y, x, c] = 128
            
            frames.append(frame)
        
        return frames
