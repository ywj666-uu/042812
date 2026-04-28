"""
时空扩散模型架构
基于 Diffusion Transformer (DiT) 和 Stable Video Diffusion 风格

包含：
1. 注意力机制（空间注意力、时间注意力、交叉注意力）
2. 位置编码（时间步、空间、时间）
3. DiT风格的Transformer块
4. 时空U-Net架构
5. 时空Transformer架构
"""

import math
import numpy as np
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    raise ImportError("PyTorch is required for video diffusion models")


# =========================================================================
# 基础组件
# =========================================================================

class TimestepEmbedding(nn.Module):
    """
    时间步嵌入
    将扩散时间步转换为嵌入向量
    
    参考：Stable Diffusion 的时间步嵌入
    """
    
    def __init__(self,
                 embedding_dim: int,
                 hidden_dim: Optional[int] = None,
                 out_dim: Optional[int] = None,
                 frequency_embedding_size: int = 256):
        """
        初始化时间步嵌入
        
        Args:
            embedding_dim: 嵌入维度
            hidden_dim: 隐藏层维度
            out_dim: 输出维度
            frequency_embedding_size: 频率嵌入大小
        """
        super().__init__()
        
        hidden_dim = hidden_dim or embedding_dim * 4
        out_dim = out_dim or embedding_dim
        
        self.frequency_embedding_size = frequency_embedding_size
        
        # 两层MLP
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
    
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            timesteps: 时间步张量 (batch_size,)
        
        Returns:
            时间步嵌入 (batch_size, out_dim)
        """
        # 计算正弦余弦位置编码
        half_dim = self.frequency_embedding_size // 2
        emb = torch.log(torch.tensor(10000, dtype=torch.float32)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
        
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # 通过MLP
        return self.mlp(emb)


class PositionalEncoding(nn.Module):
    """
    位置编码
    支持空间位置编码和时间位置编码
    
    参考：Attention Is All You Need
    """
    
    def __init__(self,
                 embedding_dim: int,
                 max_len: int = 10000,
                 dropout: float = 0.1):
        """
        初始化位置编码
        
        Args:
            embedding_dim: 嵌入维度
            max_len: 最大长度
            dropout: Dropout率
        """
        super().__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        
        # 计算位置编码
        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float() * 
            (-math.log(10000.0) / embedding_dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为缓冲区
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, embedding_dim)
    
    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, seq_len, embedding_dim)
            offset: 位置偏移
        
        Returns:
            加入位置编码后的张量
        """
        seq_len = x.shape[1]
        x = x + self.pe[:, offset:offset + seq_len, :]
        return self.dropout(x)


class SpatioTemporalPositionalEncoding(nn.Module):
    """
    时空位置编码
    同时编码空间位置和时间位置
    
    用于视频数据：(batch_size, num_frames, height, width, channels)
    """
    
    def __init__(self,
                 embedding_dim: int,
                 max_frames: int = 64,
                 max_height: int = 128,
                 max_width: int = 128):
        """
        初始化时空位置编码
        
        Args:
            embedding_dim: 嵌入维度
            max_frames: 最大帧数
            max_height: 最大高度
            max_width: 最大宽度
        """
        super().__init__()
        
        # 确保embedding_dim可以被3整除（时间、高度、宽度）
        assert embedding_dim % 3 == 0, "embedding_dim must be divisible by 3"
        
        self.frame_emb_size = embedding_dim // 3
        self.height_emb_size = embedding_dim // 3
        self.width_emb_size = embedding_dim - self.frame_emb_size - self.height_emb_size
        
        # 注册位置编码缓冲区
        self._create_positional_encodings(max_frames, max_height, max_width)
    
    def _create_positional_encodings(self,
                                      max_frames: int,
                                      max_height: int,
                                      max_width: int):
        """
        创建位置编码
        
        Args:
            max_frames: 最大帧数
            max_height: 最大高度
            max_width: 最大宽度
        """
        device = torch.device('cpu')  # 临时创建
        
        # 帧位置编码
        frame_pe = self._get_1d_encoding(max_frames, self.frame_emb_size, device)
        self.register_buffer('frame_pe', frame_pe)
        
        # 高度位置编码
        height_pe = self._get_1d_encoding(max_height, self.height_emb_size, device)
        self.register_buffer('height_pe', height_pe)
        
        # 宽度位置编码
        width_pe = self._get_1d_encoding(max_width, self.width_emb_size, device)
        self.register_buffer('width_pe', width_pe)
    
    def _get_1d_encoding(self, max_len: int, dim: int, device) -> torch.Tensor:
        """
        获取1D位置编码
        
        Args:
            max_len: 最大长度
            dim: 维度
            device: 设备
        
        Returns:
            位置编码张量 (max_len, dim)
        """
        pe = torch.zeros(max_len, dim, device=device)
        position = torch.arange(0, max_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32, device=device) * 
            (-math.log(10000.0) / dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe
    
    def forward(self,
                x: torch.Tensor,
                frame_offset: int = 0,
                spatial_offset: Tuple[int, int] = (0, 0)) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, num_frames, height, width, channels)
               或 (batch_size, num_frames, height * width, channels)
            frame_offset: 帧偏移
            spatial_offset: 空间偏移 (offset_h, offset_w)
        
        Returns:
            加入位置编码后的张量
        """
        batch_size, num_frames = x.shape[0], x.shape[1]
        
        if x.dim() == 5:
            # (batch_size, num_frames, height, width, channels)
            height, width = x.shape[2], x.shape[3]
            
            # 获取位置编码
            frame_encoding = self.frame_pe[frame_offset:frame_offset + num_frames]  # (num_frames, frame_emb_size)
            height_encoding = self.height_pe[spatial_offset[0]:spatial_offset[0] + height]  # (height, height_emb_size)
            width_encoding = self.width_pe[spatial_offset[1]:spatial_offset[1] + width]  # (width, width_emb_size)
            
            # 扩展维度以广播
            frame_encoding = frame_encoding[None, :, None, None, :]  # (1, num_frames, 1, 1, frame_emb_size)
            height_encoding = height_encoding[None, None, :, None, :]  # (1, 1, height, 1, height_emb_size)
            width_encoding = width_encoding[None, None, None, :, :]  # (1, 1, 1, width, width_emb_size)
            
            # 拼接
            pe = torch.cat([
                frame_encoding.expand(batch_size, num_frames, height, width, -1),
                height_encoding.expand(batch_size, num_frames, height, width, -1),
                width_encoding.expand(batch_size, num_frames, height, width, -1),
            ], dim=-1)
            
            return x + pe
        
        elif x.dim() == 4:
            # (batch_size, num_frames, seq_len, channels)
            # seq_len = height * width
            seq_len = x.shape[2]
            
            # 简化版本：只应用帧位置编码
            frame_encoding = self.frame_pe[frame_offset:frame_offset + num_frames]  # (num_frames, frame_emb_size)
            frame_encoding = frame_encoding[None, :, None, :]  # (1, num_frames, 1, frame_emb_size)
            
            # 对其余部分用零填充
            padding = torch.zeros(
                batch_size, num_frames, seq_len,
                self.height_emb_size + self.width_emb_size,
                device=x.device
            )
            
            pe = torch.cat([
                frame_encoding.expand(batch_size, num_frames, seq_len, -1),
                padding
            ], dim=-1)
            
            return x + pe
        
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")


# =========================================================================
# 注意力机制
# =========================================================================

class Attention(nn.Module):
    """
    基础注意力机制
    
    支持：
    - 自注意力 (Self-Attention)
    - 交叉注意力 (Cross-Attention)
    """
    
    def __init__(self,
                 query_dim: int,
                 context_dim: Optional[int] = None,
                 heads: int = 8,
                 dim_head: int = 64,
                 dropout: float = 0.0,
                 bias: bool = True):
        """
        初始化注意力机制
        
        Args:
            query_dim: 查询维度
            context_dim: 上下文维度（用于交叉注意力）
            heads: 注意力头数
            dim_head: 每个头的维度
            dropout: Dropout率
            bias: 是否使用偏置
        """
        super().__init__()
        
        inner_dim = dim_head * heads
        context_dim = context_dim or query_dim
        
        self.heads = heads
        self.scale = dim_head ** -0.5
        
        # QKV投影
        self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=bias)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=bias)
        
        # 输出投影
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self,
                x: torch.Tensor,
                context: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 查询张量 (batch_size, seq_len, query_dim)
            context: 上下文张量 (batch_size, context_seq_len, context_dim)
            mask: 注意力掩码
        
        Returns:
            注意力输出 (batch_size, seq_len, query_dim)
        """
        h = self.heads
        
        # 如果没有提供context，使用自注意力
        if context is None:
            context = x
        
        # 计算QKV
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        # 分头
        # (batch_size, seq_len, inner_dim) -> (batch_size, heads, seq_len, dim_head)
        q = q.view(q.shape[0], q.shape[1], h, -1).permute(0, 2, 1, 3)
        k = k.view(k.shape[0], k.shape[1], h, -1).permute(0, 2, 1, 3)
        v = v.view(v.shape[0], v.shape[1], h, -1).permute(0, 2, 1, 3)
        
        # 计算注意力分数
        q = q * self.scale
        sim = torch.einsum('b h i d, b h j d -> b h i j', q, k)
        
        # 应用掩码
        if mask is not None:
            sim = sim.masked_fill(~mask, -torch.finfo(sim.dtype).max)
        
        # Softmax
        attn = sim.softmax(dim=-1)
        
        # 计算输出
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        
        # 合并头
        out = out.permute(0, 2, 1, 3).contiguous()
        out = out.view(out.shape[0], out.shape[1], -1)
        
        # 输出投影
        return self.to_out(out)


class SpatialAttention(nn.Module):
    """
    空间注意力
    在空间维度上执行注意力操作
    
    用于视频特征图：(batch_size, num_frames, height, width, channels)
    """
    
    def __init__(self,
                 channels: int,
                 heads: int = 8,
                 dim_head: int = 64,
                 dropout: float = 0.0):
        """
        初始化空间注意力
        
        Args:
            channels: 通道数
            heads: 注意力头数
            dim_head: 每个头的维度
            dropout: Dropout率
        """
        super().__init__()
        
        self.channels = channels
        self.attention = Attention(
            query_dim=channels,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, num_frames, height, width, channels)
               或 (batch_size, height, width, channels)
        
        Returns:
            空间注意力输出
        """
        # 处理4D张量（单帧）
        if x.dim() == 4:
            batch_size, height, width, channels = x.shape
            num_frames = 1
            
            # 扩展为5D
            x = x.unsqueeze(1)  # (batch_size, 1, height, width, channels)
        else:
            batch_size, num_frames, height, width, channels = x.shape
        
        # 重塑为序列形式
        # (batch_size, num_frames, height, width, channels) ->
        # (batch_size * num_frames, height * width, channels)
        x_reshaped = x.view(batch_size * num_frames, height * width, channels)
        
        # 执行注意力
        out = self.attention(x_reshaped)
        
        # 恢复原始形状
        out = out.view(batch_size, num_frames, height, width, channels)
        
        # 如果输入是4D，移除帧维度
        if x.dim() == 4:
            out = out.squeeze(1)
        
        return out


class TemporalAttention(nn.Module):
    """
    时间注意力
    在时间维度上执行注意力操作
    
    用于视频特征图：(batch_size, num_frames, height, width, channels)
    """
    
    def __init__(self,
                 channels: int,
                 heads: int = 8,
                 dim_head: int = 64,
                 dropout: float = 0.0,
                 use_causal_mask: bool = False):
        """
        初始化时间注意力
        
        Args:
            channels: 通道数
            heads: 注意力头数
            dim_head: 每个头的维度
            dropout: Dropout率
            use_causal_mask: 是否使用因果掩码（只关注过去的帧）
        """
        super().__init__()
        
        self.channels = channels
        self.use_causal_mask = use_causal_mask
        
        self.attention = Attention(
            query_dim=channels,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, num_frames, height, width, channels)
        
        Returns:
            时间注意力输出
        """
        batch_size, num_frames, height, width, channels = x.shape
        
        # 重塑为序列形式
        # (batch_size, num_frames, height, width, channels) ->
        # (batch_size * height * width, num_frames, channels)
        x_reshaped = x.permute(0, 2, 3, 1, 4).contiguous()
        x_reshaped = x_reshaped.view(batch_size * height * width, num_frames, channels)
        
        # 创建因果掩码
        mask = None
        if self.use_causal_mask and num_frames > 1:
            # 下三角掩码
            mask = torch.ones(
                num_frames, num_frames,
                device=x.device, dtype=torch.bool
            )
            mask = torch.tril(mask)
            # 扩展维度以匹配注意力形状
            mask = mask[None, None, :, :]  # (1, 1, num_frames, num_frames)
        
        # 执行注意力
        out = self.attention(x_reshaped, mask=mask)
        
        # 恢复原始形状
        out = out.view(batch_size, height, width, num_frames, channels)
        out = out.permute(0, 3, 1, 2, 4).contiguous()
        
        return out


class CrossAttention(nn.Module):
    """
    交叉注意力
    用于条件生成（文本引导、图像引导）
    
    参考：Stable Diffusion 的交叉注意力
    """
    
    def __init__(self,
                 query_dim: int,
                 context_dim: int,
                 heads: int = 8,
                 dim_head: int = 64,
                 dropout: float = 0.0):
        """
        初始化交叉注意力
        
        Args:
            query_dim: 查询维度（特征图维度）
            context_dim: 上下文维度（文本/图像嵌入维度）
            heads: 注意力头数
            dim_head: 每个头的维度
            dropout: Dropout率
        """
        super().__init__()
        
        self.attention = Attention(
            query_dim=query_dim,
            context_dim=context_dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout
        )
    
    def forward(self,
                x: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 查询张量 (batch_size, num_frames, height, width, query_dim)
               或 (batch_size, seq_len, query_dim)
            context: 上下文张量 (batch_size, context_seq_len, context_dim)
        
        Returns:
            交叉注意力输出
        """
        # 处理5D张量（视频特征图）
        if x.dim() == 5:
            batch_size, num_frames, height, width, channels = x.shape
            
            # 重塑为序列形式
            x_reshaped = x.view(batch_size, num_frames * height * width, channels)
            
            # 执行注意力
            out = self.attention(x_reshaped, context)
            
            # 恢复原始形状
            out = out.view(batch_size, num_frames, height, width, channels)
            
            return out
        
        # 处理3D张量（序列形式）
        elif x.dim() == 3:
            return self.attention(x, context)
        
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")


# =========================================================================
# DiT风格的Transformer块
# =========================================================================

class DiTBlock(nn.Module):
    """
    Diffusion Transformer 块
    
    参考：
    - Scalable Diffusion Models with Transformers (DiT)
    - https://arxiv.org/abs/2212.09748
    
    结构：
    LayerNorm -> Attention -> Skip Connection
    LayerNorm -> MLP -> Skip Connection
    """
    
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0):
        """
        初始化DiT块
        
        Args:
            hidden_size: 隐藏层大小
            num_heads: 注意力头数
            mlp_ratio: MLP扩展倍率
            dropout: Dropout率
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # LayerNorm
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        
        # 注意力
        self.attn = Attention(
            query_dim=hidden_size,
            heads=num_heads,
            dim_head=hidden_size // num_heads,
            dropout=dropout
        )
        
        # MLP
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate='none'),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_size),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, seq_len, hidden_size)
        
        Returns:
            输出张量
        """
        # 注意力
        x = x + self.attn(self.norm1(x))
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        
        return x


class SpatioTemporalDiTBlock(nn.Module):
    """
    时空DiT块
    
    在空间和时间维度上分别执行注意力操作
    
    结构：
    LayerNorm -> SpatialAttention -> Skip Connection
    LayerNorm -> TemporalAttention -> Skip Connection
    LayerNorm -> MLP -> Skip Connection
    
    可选：Cross Attention 用于条件生成
    """
    
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0,
                 use_cross_attention: bool = False,
                 context_dim: Optional[int] = None):
        """
        初始化时空DiT块
        
        Args:
            hidden_size: 隐藏层大小
            num_heads: 注意力头数
            mlp_ratio: MLP扩展倍率
            dropout: Dropout率
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度（用于交叉注意力）
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_cross_attention = use_cross_attention
        
        # LayerNorms
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        
        if use_cross_attention:
            self.norm_cross = nn.LayerNorm(hidden_size)
            self.cross_attn = CrossAttention(
                query_dim=hidden_size,
                context_dim=context_dim or hidden_size,
                heads=num_heads,
                dim_head=hidden_size // num_heads,
                dropout=dropout
            )
        
        # 空间注意力
        self.spatial_attn = SpatialAttention(
            channels=hidden_size,
            heads=num_heads,
            dim_head=hidden_size // num_heads,
            dropout=dropout
        )
        
        # 时间注意力
        self.temporal_attn = TemporalAttention(
            channels=hidden_size,
            heads=num_heads,
            dim_head=hidden_size // num_heads,
            dropout=dropout
        )
        
        # MLP
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate='none'),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_size),
            nn.Dropout(dropout)
        )
    
    def forward(self,
                x: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, num_frames, height, width, hidden_size)
            context: 上下文张量（用于交叉注意力）
        
        Returns:
            输出张量
        """
        batch_size, num_frames, height, width, hidden_size = x.shape
        
        # 空间注意力
        # 先进行LayerNorm
        x_norm = self.norm1(x)
        x = x + self.spatial_attn(x_norm)
        
        # 时间注意力
        x_norm = self.norm2(x)
        x = x + self.temporal_attn(x_norm)
        
        # 交叉注意力（如果启用）
        if self.use_cross_attention and context is not None:
            x_norm = self.norm_cross(x)
            x = x + self.cross_attn(x_norm, context)
        
        # MLP
        x_norm = self.norm3(x)
        
        # MLP需要2D或3D输入，将5D展平为3D
        x_reshaped = x_norm.view(batch_size * num_frames, height * width, hidden_size)
        x_reshaped = self.mlp(x_reshaped)
        
        # 恢复形状并添加残差
        x_reshaped = x_reshaped.view(batch_size, num_frames, height, width, hidden_size)
        x = x + x_reshaped
        
        return x


# =========================================================================
# 时空UNet架构
# =========================================================================

class SpatioTemporalUNet(nn.Module):
    """
    时空UNet
    
    用于视频扩散模型的主干网络
    
    特点：
    1. 编码器-解码器结构（类似于UNet）
    2. 时空注意力块
    3. 时间步嵌入
    4. 交叉注意力（用于条件生成）
    
    参考：
    - Stable Video Diffusion
    - Runway Gen-2
    """
    
    def __init__(self,
                 in_channels: int = 4,
                 out_channels: int = 4,
                 model_channels: int = 256,
                 num_res_blocks: int = 2,
                 attention_resolutions: Tuple[int, ...] = (16, 8),
                 num_heads: int = 8,
                 num_frames: int = 16,
                 use_temporal_attention: bool = True,
                 use_cross_attention: bool = True,
                 context_dim: int = 768,
                 dropout: float = 0.0):
        """
        初始化时空UNet
        
        Args:
            in_channels: 输入通道数（潜在空间）
            out_channels: 输出通道数
            model_channels: 模型基础通道数
            num_res_blocks: 每个分辨率的残差块数量
            attention_resolutions: 应用注意力的分辨率（如16表示1/16分辨率）
            num_heads: 注意力头数
            num_frames: 最大帧数
            use_temporal_attention: 是否使用时间注意力
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度
            dropout: Dropout率
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.num_heads = num_heads
        self.use_temporal_attention = use_temporal_attention
        self.use_cross_attention = use_cross_attention
        self.context_dim = context_dim
        
        # 时间步嵌入
        self.time_embed = TimestepEmbedding(
            embedding_dim=model_channels,
            hidden_dim=model_channels * 4,
            out_dim=model_channels
        )
        
        # 输入卷积
        self.input_conv = nn.Conv3d(
            in_channels, model_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
        
        # 编码器
        self.encoder_blocks = nn.ModuleList()
        ch = model_channels
        ds = 1  # downsampling factor
        
        # 初始化时创建简单的卷积块
        # 实际实现中需要更复杂的残差块结构
        from video_diffusion.attention import Conv3DResBlock
        
        # 第一个分辨率级别
        for i in range(num_res_blocks):
            # 添加残差块
            self.encoder_blocks.append(
                Conv3DResBlock(
                    channels=ch,
                    emb_channels=model_channels,
                    dropout=dropout
                )
            )
        
        # 解码器
        self.decoder_blocks = nn.ModuleList()
        
        # 输出卷积
        self.output_conv = nn.Conv3d(
            model_channels, out_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
    
    def forward(self,
                x: torch.Tensor,
                timesteps: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, num_frames, height, width)
               注意：这是3D卷积的标准格式
            timesteps: 时间步 (batch_size,)
            context: 上下文张量 (batch_size, seq_len, context_dim)
        
        Returns:
            输出张量
        """
        # 计算时间步嵌入
        t_emb = self.time_embed(timesteps)
        
        # 输入卷积
        h = self.input_conv(x)
        
        # 简单的编码器-解码器结构示例
        # 实际实现中需要更复杂的下采样和上采样
        
        # 输出卷积
        out = self.output_conv(h)
        
        return out


class SpatioTemporalTransformer(nn.Module):
    """
    时空Transformer
    
    纯Transformer架构的视频扩散模型
    
    参考：
    - DiT (Diffusion Transformer)
    - Latte: Latent Diffusion Transformer for Video Generation
    
    特点：
    1. 纯Transformer结构，没有UNet的跳跃连接
    2. 时空位置编码
    3. 交替的空间和时间注意力
    4. 交叉注意力用于条件生成
    """
    
    def __init__(self,
                 input_size: Tuple[int, int, int] = (16, 32, 32),  # (frames, height, width)
                 patch_size: Tuple[int, int, int] = (1, 2, 2),
                 in_channels: int = 4,
                 hidden_size: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 use_cross_attention: bool = True,
                 context_dim: int = 768,
                 dropout: float = 0.0,
                 learn_sigma: bool = True):
        """
        初始化时空Transformer
        
        Args:
            input_size: 输入大小 (frames, height, width)
            patch_size: 补丁大小
            in_channels: 输入通道数
            hidden_size: 隐藏层大小
            depth: Transformer层数
            num_heads: 注意力头数
            mlp_ratio: MLP扩展倍率
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度
            dropout: Dropout率
            learn_sigma: 是否学习sigma
        """
        super().__init__()
        
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.learn_sigma = learn_sigma
        
        # 计算补丁数量
        num_patches_frames = input_size[0] // patch_size[0]
        num_patches_height = input_size[1] // patch_size[1]
        num_patches_width = input_size[2] // patch_size[2]
        num_patches = num_patches_frames * num_patches_height * num_patches_width
        
        # 补丁嵌入
        patch_dim = patch_size[0] * patch_size[1] * patch_size[2] * in_channels
        self.patch_embed = nn.Linear(patch_dim, hidden_size)
        
        # 时间步嵌入
        self.time_embed = TimestepEmbedding(
            embedding_dim=hidden_size,
            hidden_dim=hidden_size * 4,
            out_dim=hidden_size
        )
        
        # 时空位置编码
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size)
        )
        
        # Transformer块
        self.blocks = nn.ModuleList([
            SpatioTemporalDiTBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_cross_attention=use_cross_attention,
                context_dim=context_dim
            ) for _ in range(depth)
        ])
        
        # 最终LayerNorm
        self.final_norm = nn.LayerNorm(hidden_size)
        
        # 输出头
        out_channels = in_channels * 2 if learn_sigma else in_channels
        self.head = nn.Linear(hidden_size, out_channels * patch_size[0] * patch_size[1] * patch_size[2])
    
    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        反补丁化：将序列形式还原为视频张量
        
        Args:
            x: 输入张量 (batch_size, num_patches, out_channels * patch_size^3)
        
        Returns:
            视频张量 (batch_size, out_channels, num_frames, height, width)
        """
        p0, p1, p2 = self.patch_size
        f0 = self.input_size[0] // p0
        h0 = self.input_size[1] // p1
        w0 = self.input_size[2] // p2
        
        # (batch_size, num_patches, out_channels * p0 * p1 * p2) ->
        # (batch_size, f0, h0, w0, out_channels, p0, p1, p2)
        x = x.view(
            x.shape[0],
            f0, h0, w0,
            -1, p0, p1, p2
        )
        
        # 重排列维度
        x = x.permute(0, 4, 5, 1, 6, 2, 7, 3).contiguous()
        
        # 合并补丁
        out_channels = x.shape[1]
        x = x.view(
            x.shape[0],
            out_channels,
            f0 * p0,
            h0 * p1,
            w0 * p2
        )
        
        return x
    
    def forward(self,
                x: torch.Tensor,
                timesteps: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, num_frames, height, width)
            timesteps: 时间步 (batch_size,)
            context: 上下文张量 (batch_size, seq_len, context_dim)
        
        Returns:
            输出张量 (batch_size, out_channels, num_frames, height, width)
        """
        batch_size = x.shape[0]
        p0, p1, p2 = self.patch_size
        
        # 将输入划分为补丁
        # (batch_size, channels, frames, height, width) ->
        # (batch_size, frames//p0, height//p1, width//p2, channels, p0, p1, p2)
        x = x.unfold(2, p0, p0).unfold(3, p1, p1).unfold(4, p2, p2)
        x = x.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous()
        
        # 展平为序列形式
        # (batch_size, f0, h0, w0, c, p0, p1, p2) ->
        # (batch_size, f0 * h0 * w0, c * p0 * p1 * p2)
        x = x.view(batch_size, -1, x.shape[4] * x.shape[5] * x.shape[6] * x.shape[7])
        
        # 补丁嵌入
        x = self.patch_embed(x)
        
        # 添加位置编码
        x = x + self.pos_embed
        
        # 计算时间步嵌入
        t_emb = self.time_embed(timesteps)
        
        # 这里简化处理：将时间步嵌入广播到每个位置
        # 实际实现中应该更巧妙地融合
        x = x + t_emb.unsqueeze(1)
        
        # 通过Transformer块
        for block in self.blocks:
            # 注意：这里需要将x转换为5D张量以适应SpatioTemporalDiTBlock
            # 简化实现：直接使用原始的DiTBlock
            # 实际的时空注意力需要更复杂的处理
            pass
        
        # 简化版本：使用线性变换
        x = self.final_norm(x)
        x = self.head(x)
        
        # 反补丁化
        x = self.unpatchify(x)
        
        return x


# =========================================================================
# 辅助函数
# =========================================================================

def create_sinusoidal_embedding(n: int, d: int) -> torch.Tensor:
    """
    创建正弦位置嵌入
    
    Args:
        n: 位置数
        d: 维度
    
    Returns:
        位置嵌入张量
    """
    pe = torch.zeros(n, d)
    position = torch.arange(0, n, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe


class Conv3DResBlock(nn.Module):
    """
    3D卷积残差块
    
    用于时空UNet
    """
    
    def __init__(self,
                 channels: int,
                 emb_channels: int,
                 dropout: float = 0.0,
                 use_scale_shift_norm: bool = True):
        """
        初始化3D卷积残差块
        
        Args:
            channels: 通道数
            emb_channels: 嵌入通道数
            dropout: Dropout率
            use_scale_shift_norm: 是否使用缩放移位归一化
        """
        super().__init__()
        
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.use_scale_shift_norm = use_scale_shift_norm
        
        # 层归一化和卷积
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        )
        
        # 时间步嵌入投影
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * channels if use_scale_shift_norm else channels
            )
        )
        
        # 输出层
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        )
    
    def forward(self,
                x: torch.Tensor,
                emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, frames, height, width)
            emb: 嵌入张量 (batch_size, emb_channels)
        
        Returns:
            输出张量
        """
        h = self.in_layers(x)
        
        # 时间步嵌入
        emb_out = self.emb_layers(emb)
        
        # 扩展维度以匹配
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        
        # 应用缩放移位归一化
        if self.use_scale_shift_norm:
            scale, shift = emb_out.chunk(2, dim=1)
            h = h * (1 + scale) + shift
        else:
            h = h + emb_out
        
        # 输出层
        h = self.out_layers(h)
        
        return x + h
