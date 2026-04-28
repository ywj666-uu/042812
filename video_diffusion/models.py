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
# 时间步嵌入深度融合：AdaIN 和 FiLM 层
# =========================================================================

class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization (AdaIN)
    
    参考：
    - Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization
    - https://arxiv.org/abs/1703.06868
    
    将时间步嵌入转换为均值和标准差，用于归一化特征图
    
    公式：
        AdaIN(x, s) = y * normalize(x) + b
        其中 y, b 从时间步嵌入 s 计算得到
    """
    
    def __init__(self,
                 channels: int,
                 embedding_dim: int,
                 use_bias: bool = True):
        """
        初始化AdaIN层
        
        Args:
            channels: 特征图通道数
            embedding_dim: 时间步嵌入维度
            use_bias: 是否使用偏置项
        """
        super().__init__()
        
        self.channels = channels
        self.embedding_dim = embedding_dim
        self.use_bias = use_bias
        
        # 将时间步嵌入投影为缩放因子和偏置
        # output = 2 * channels 是因为需要 scale (gamma) 和 shift (beta)
        self.linear = nn.Linear(embedding_dim, 2 * channels if use_bias else channels)
        
        # 初始化权重
        nn.init.zeros_(self.linear.weight)
        if self.linear.bias is not None:
            # 初始化为1和0，这样初始时不改变特征
            if use_bias:
                nn.init.constant_(self.linear.bias[:channels], 1.0)
                nn.init.constant_(self.linear.bias[channels:], 0.0)
            else:
                nn.init.constant_(self.linear.bias, 1.0)
    
    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 特征图 (batch_size, channels, ...) 或 (batch_size, ..., channels)
            time_emb: 时间步嵌入 (batch_size, embedding_dim)
        
        Returns:
            归一化后的特征图
        """
        batch_size = x.shape[0]
        
        # 投影时间步嵌入
        emb = self.linear(time_emb)
        
        # 处理不同的输入形状
        if x.dim() == 5:
            # (batch_size, channels, frames, height, width) - 3D卷积格式
            _, channels, _, _, _ = x.shape
            emb = emb.view(batch_size, -1, 1, 1, 1)
            
            # 计算实例归一化
            mean = x.mean(dim=[2, 3, 4], keepdim=True)
            var = x.var(dim=[2, 3, 4], keepdim=True)
            x_normalized = (x - mean) * torch.rsqrt(var + 1e-6)
            
            # 应用AdaIN
            if self.use_bias:
                scale = emb[:, :self.channels]
                shift = emb[:, self.channels:]
                return scale * x_normalized + shift
            else:
                return emb * x_normalized
        
        elif x.dim() == 4:
            # (batch_size, frames, height, width, channels) -> 不对，应该是3D或2D
            if x.shape[1] == self.channels:
                # (batch_size, channels, height, width)
                emb = emb.view(batch_size, -1, 1, 1)
                spatial_dims = [2, 3]
            else:
                # (batch_size, height, width, channels)
                emb = emb.view(batch_size, 1, 1, -1)
                spatial_dims = [1, 2]
            
            mean = x.mean(dim=spatial_dims, keepdim=True)
            var = x.var(dim=spatial_dims, keepdim=True)
            x_normalized = (x - mean) * torch.rsqrt(var + 1e-6)
            
            if self.use_bias:
                if emb.shape[1] == 2 * self.channels:
                    scale = emb[:, :self.channels]
                    shift = emb[:, self.channels:]
                else:
                    scale = emb[..., :self.channels]
                    shift = emb[..., self.channels:]
                return scale * x_normalized + shift
            else:
                return emb * x_normalized
        
        elif x.dim() == 3:
            # (batch_size, seq_len, channels) - 序列格式
            _, seq_len, channels = x.shape
            emb = emb.view(batch_size, 1, -1)
            
            # 计算均值和方差
            mean = x.mean(dim=[1], keepdim=True)
            var = x.var(dim=[1], keepdim=True)
            x_normalized = (x - mean) * torch.rsqrt(var + 1e-6)
            
            # 应用AdaIN
            if self.use_bias:
                scale = emb[..., :self.channels]
                shift = emb[..., self.channels:]
                return scale * x_normalized + shift
            else:
                return emb * x_normalized
        
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM)
    
    参考：
    - FiLM: Visual Reasoning with a General Conditioning Layer
    - https://arxiv.org/abs/1709.07871
    
    与AdaIN类似，但不进行显式的归一化，直接应用线性变换
    
    公式：
        FiLM(x, s) = gamma * x + beta
        其中 gamma, beta 从时间步嵌入 s 计算得到
    """
    
    def __init__(self,
                 channels: int,
                 embedding_dim: int,
                 use_bias: bool = True):
        """
        初始化FiLM层
        
        Args:
            channels: 特征图通道数
            embedding_dim: 时间步嵌入维度
            use_bias: 是否使用偏置项
        """
        super().__init__()
        
        self.channels = channels
        self.embedding_dim = embedding_dim
        self.use_bias = use_bias
        
        # 将时间步嵌入投影为缩放因子和偏置
        self.linear = nn.Linear(embedding_dim, 2 * channels if use_bias else channels)
        
        # 初始化权重
        nn.init.zeros_(self.linear.weight)
        if self.linear.bias is not None:
            if use_bias:
                nn.init.constant_(self.linear.bias[:channels], 1.0)
                nn.init.constant_(self.linear.bias[channels:], 0.0)
            else:
                nn.init.constant_(self.linear.bias, 1.0)
    
    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 特征图 (batch_size, channels, ...)
            time_emb: 时间步嵌入 (batch_size, embedding_dim)
        
        Returns:
            调制后的特征图
        """
        batch_size = x.shape[0]
        
        # 投影时间步嵌入
        emb = self.linear(time_emb)
        
        # 根据输入维度调整
        if x.dim() == 5:
            emb = emb.view(batch_size, -1, 1, 1, 1)
            if self.use_bias:
                scale = emb[:, :self.channels]
                shift = emb[:, self.channels:]
                return scale * x + shift
            else:
                return emb * x
        
        elif x.dim() == 4:
            if x.shape[1] == self.channels:
                emb = emb.view(batch_size, -1, 1, 1)
            else:
                emb = emb.view(batch_size, 1, 1, -1)
            
            if self.use_bias:
                if emb.shape[1] == 2 * self.channels:
                    scale = emb[:, :self.channels]
                    shift = emb[:, self.channels:]
                else:
                    scale = emb[..., :self.channels]
                    shift = emb[..., self.channels:]
                return scale * x + shift
            else:
                return emb * x
        
        elif x.dim() == 3:
            emb = emb.view(batch_size, 1, -1)
            if self.use_bias:
                scale = emb[..., :self.channels]
                shift = emb[..., self.channels:]
                return scale * x + shift
            else:
                return emb * x
        
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")


class ScaleShiftNorm(nn.Module):
    """
    缩放移位归一化
    
    结合了GroupNorm和FiLM调制
    
    参考：
    - Improved Denoising Diffusion Probabilistic Models
    - https://arxiv.org/abs/2102.09672
    
    这是Stable Diffusion中使用的方法
    """
    
    def __init__(self,
                 channels: int,
                 embedding_dim: int,
                 norm_groups: int = 32,
                 eps: float = 1e-6):
        """
        初始化缩放移位归一化层
        
        Args:
            channels: 通道数
            embedding_dim: 嵌入维度
            norm_groups: GroupNorm的组数
            eps: 数值稳定的epsilon
        """
        super().__init__()
        
        self.channels = channels
        self.eps = eps
        
        # GroupNorm
        self.norm = nn.GroupNorm(norm_groups, channels, eps=eps)
        
        # 时间步嵌入投影
        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embedding_dim, 2 * channels)
        )
        
        # 初始化权重为0，这样初始时是恒等变换
        nn.init.zeros_(self.emb_proj[1].weight)
        nn.init.constant_(self.emb_proj[1].bias[:channels], 1.0)
        nn.init.constant_(self.emb_proj[1].bias[channels:], 0.0)
    
    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 特征图 (batch_size, channels, frames, height, width) 或 (batch_size, channels, ...)
            time_emb: 时间步嵌入 (batch_size, embedding_dim)
        
        Returns:
            调制后的特征图
        """
        batch_size = x.shape[0]
        channels = x.shape[1]
        
        # 计算缩放和移位
        emb = self.emb_proj(time_emb)
        
        # 扩展维度
        if x.dim() == 5:
            emb = emb.view(batch_size, -1, 1, 1, 1)
        elif x.dim() == 4:
            emb = emb.view(batch_size, -1, 1, 1)
        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")
        
        # 分离gamma和beta
        gamma = emb[:, :channels]
        beta = emb[:, channels:]
        
        # GroupNorm
        x_norm = self.norm(x)
        
        # 应用线性调制
        return gamma * x_norm + beta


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
    AdaIN/FiLM -> LayerNorm -> Attention -> Skip Connection
    AdaIN/FiLM -> LayerNorm -> MLP -> Skip Connection
    
    关键改进：使用AdaIN/FiLM深度融合时间步嵌入
    """
    
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 time_emb_dim: int,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0,
                 use_adain: bool = True,
                 norm_groups: int = 32):
        """
        初始化DiT块
        
        Args:
            hidden_size: 隐藏层大小
            num_heads: 注意力头数
            time_emb_dim: 时间步嵌入维度
            mlp_ratio: MLP扩展倍率
            dropout: Dropout率
            use_adain: 是否使用AdaIN（否则使用ScaleShiftNorm）
            norm_groups: GroupNorm的组数
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_adain = use_adain
        
        # 时间步嵌入调制层
        if use_adain:
            self.adain1 = AdaIN(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                use_bias=True
            )
            self.adain2 = AdaIN(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                use_bias=True
            )
        else:
            self.norm_mod1 = ScaleShiftNorm(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                norm_groups=min(norm_groups, hidden_size // 4)
            )
            self.norm_mod2 = ScaleShiftNorm(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                norm_groups=min(norm_groups, hidden_size // 4)
            )
        
        # LayerNorm
        self.norm_attn = nn.LayerNorm(hidden_size)
        self.norm_mlp = nn.LayerNorm(hidden_size)
        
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
    
    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor) -> torch.Tensor:
        """
        前向传播（支持时间步嵌入）
        
        Args:
            x: 输入张量 (batch_size, seq_len, hidden_size)
            time_emb: 时间步嵌入 (batch_size, time_emb_dim)
        
        Returns:
            输出张量
        """
        # 保存残差
        residual = x
        
        # 第一部分：注意力 + AdaIN/FiLM
        # 应用时间步嵌入调制
        if self.use_adain:
            # AdaIN需要5D/4D格式，我们需要调整
            # 对于3D的 (batch_size, seq_len, hidden_size)
            x_modulated = self.adain1(x, time_emb)
        else:
            # ScaleShiftNorm需要 (batch_size, channels, ...) 格式
            # 先转换：(batch_size, seq_len, channels) -> (batch_size, channels, seq_len)
            x_for_norm = x.permute(0, 2, 1).contiguous()
            x_modulated = self.norm_mod1(x_for_norm.unsqueeze(-1).unsqueeze(-1), time_emb)
            # 恢复形状：(batch_size, channels, seq_len, 1, 1) -> (batch_size, seq_len, channels)
            x_modulated = x_modulated.squeeze(-1).squeeze(-1).permute(0, 2, 1).contiguous()
        
        # LayerNorm
        x_norm = self.norm_attn(x_modulated)
        
        # 注意力
        x_attn = self.attn(x_norm)
        
        # 残差连接
        x = residual + x_attn
        
        # 第二部分：MLP + AdaIN/FiLM
        residual = x
        
        # 应用时间步嵌入调制
        if self.use_adain:
            x_modulated = self.adain2(x, time_emb)
        else:
            x_for_norm = x.permute(0, 2, 1).contiguous()
            x_modulated = self.norm_mod2(x_for_norm.unsqueeze(-1).unsqueeze(-1), time_emb)
            x_modulated = x_modulated.squeeze(-1).squeeze(-1).permute(0, 2, 1).contiguous()
        
        # LayerNorm
        x_norm = self.norm_mlp(x_modulated)
        
        # MLP
        x_mlp = self.mlp(x_norm)
        
        # 残差连接
        x = residual + x_mlp
        
        return x


class SpatioTemporalDiTBlock(nn.Module):
    """
    时空DiT块
    
    在空间和时间维度上分别执行注意力操作
    
    结构：
    AdaIN/FiLM -> LayerNorm -> SpatialAttention -> Skip Connection
    AdaIN/FiLM -> LayerNorm -> TemporalAttention -> Skip Connection
    AdaIN/FiLM -> LayerNorm -> CrossAttention -> Skip Connection（可选）
    AdaIN/FiLM -> LayerNorm -> MLP -> Skip Connection
    
    关键改进：使用AdaIN/FiLM深度融合时间步嵌入
    """
    
    def __init__(self,
                 hidden_size: int,
                 num_heads: int,
                 time_emb_dim: int,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0,
                 use_cross_attention: bool = False,
                 context_dim: Optional[int] = None,
                 use_adain: bool = True,
                 use_causal_temporal_mask: bool = False):
        """
        初始化时空DiT块（支持时间步嵌入）
        
        Args:
            hidden_size: 隐藏层大小
            num_heads: 注意力头数
            time_emb_dim: 时间步嵌入维度
            mlp_ratio: MLP扩展倍率
            dropout: Dropout率
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度（用于交叉注意力）
            use_adain: 是否使用AdaIN
            use_causal_temporal_mask: 时间注意力是否使用因果掩码
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_cross_attention = use_cross_attention
        self.use_adain = use_adain
        
        # LayerNorms
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        
        # 时间步嵌入调制层 - AdaIN 或 ScaleShiftNorm
        if use_adain:
            # 空间注意力的AdaIN
            self.adain_spatial = AdaIN(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                use_bias=True
            )
            # 时间注意力的AdaIN
            self.adain_temporal = AdaIN(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                use_bias=True
            )
            # MLP的AdaIN
            self.adain_mlp = AdaIN(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                use_bias=True
            )
            
            # 交叉注意力的AdaIN（如果启用）
            if use_cross_attention:
                self.adain_cross = AdaIN(
                    channels=hidden_size,
                    embedding_dim=time_emb_dim,
                    use_bias=True
                )
        else:
            # 使用ScaleShiftNorm
            self.norm_mod1 = ScaleShiftNorm(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                norm_groups=min(32, hidden_size // 4)
            )
            self.norm_mod2 = ScaleShiftNorm(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                norm_groups=min(32, hidden_size // 4)
            )
            self.norm_mod3 = ScaleShiftNorm(
                channels=hidden_size,
                embedding_dim=time_emb_dim,
                norm_groups=min(32, hidden_size // 4)
            )
            
            if use_cross_attention:
                self.norm_mod_cross = ScaleShiftNorm(
                    channels=hidden_size,
                    embedding_dim=time_emb_dim,
                    norm_groups=min(32, hidden_size // 4)
                )
        
        # 交叉注意力（可选）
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
            dropout=dropout,
            use_causal_mask=use_causal_temporal_mask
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
                time_emb: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播（完整实现，支持时间步嵌入）
        
        Args:
            x: 输入张量 (batch_size, num_frames, height, width, hidden_size)
            time_emb: 时间步嵌入 (batch_size, time_emb_dim)
            context: 上下文张量（用于交叉注意力）
        
        Returns:
            输出张量
        """
        batch_size, num_frames, height, width, hidden_size = x.shape
        
        # =====================================================================
        # 第一部分：空间注意力 + AdaIN/FiLM
        # =====================================================================
        residual = x
        
        # 应用时间步嵌入调制
        if self.use_adain:
            # AdaIN需要 (batch_size, channels, ...) 格式
            # 转换：(batch_size, num_frames, height, width, channels) ->
            #        (batch_size, channels, num_frames, height, width)
            x_for_adain = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.adain_spatial(x_for_adain, time_emb)
            # 恢复形状
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        else:
            # ScaleShiftNorm
            x_for_norm = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.norm_mod1(x_for_norm, time_emb)
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        
        # LayerNorm
        x_norm = self.norm1(x_modulated)
        
        # 空间注意力
        x_attn = self.spatial_attn(x_norm)
        
        # 残差连接
        x = residual + x_attn
        
        # =====================================================================
        # 第二部分：时间注意力 + AdaIN/FiLM
        # =====================================================================
        residual = x
        
        # 应用时间步嵌入调制
        if self.use_adain:
            x_for_adain = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.adain_temporal(x_for_adain, time_emb)
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        else:
            x_for_norm = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.norm_mod2(x_for_norm, time_emb)
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        
        # LayerNorm
        x_norm = self.norm2(x_modulated)
        
        # 时间注意力
        x_attn = self.temporal_attn(x_norm)
        
        # 残差连接
        x = residual + x_attn
        
        # =====================================================================
        # 第三部分：交叉注意力（可选） + AdaIN/FiLM
        # =====================================================================
        if self.use_cross_attention and context is not None:
            residual = x
            
            # 应用时间步嵌入调制
            if self.use_adain:
                x_for_adain = x.permute(0, 4, 1, 2, 3).contiguous()
                x_modulated = self.adain_cross(x_for_adain, time_emb)
                x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
            else:
                x_for_norm = x.permute(0, 4, 1, 2, 3).contiguous()
                x_modulated = self.norm_mod_cross(x_for_norm, time_emb)
                x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
            
            # LayerNorm
            x_norm = self.norm_cross(x_modulated)
            
            # 交叉注意力
            x_attn = self.cross_attn(x_norm, context)
            
            # 残差连接
            x = residual + x_attn
        
        # =====================================================================
        # 第四部分：MLP + AdaIN/FiLM
        # =====================================================================
        residual = x
        
        # 应用时间步嵌入调制
        if self.use_adain:
            x_for_adain = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.adain_mlp(x_for_adain, time_emb)
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        else:
            x_for_norm = x.permute(0, 4, 1, 2, 3).contiguous()
            x_modulated = self.norm_mod3(x_for_norm, time_emb)
            x_modulated = x_modulated.permute(0, 2, 3, 4, 1).contiguous()
        
        # LayerNorm
        x_norm = self.norm3(x_modulated)
        
        # 将5D展平为3D进行MLP
        x_reshaped = x_norm.reshape(-1, hidden_size)
        
        # MLP
        x_mlp = self.mlp(x_reshaped)
        
        # 恢复形状
        x_mlp = x_mlp.reshape(batch_size, num_frames, height, width, hidden_size)
        
        # 残差连接
        x = residual + x_mlp
        
        return x


# =========================================================================
# 3D下采样和上采样
# =========================================================================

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
            stride = (temporal_kernel if temporal_kernel > 1 else 1, 2, 2)
            self.conv = nn.Conv3d(
                channels, channels,
                kernel_size=(temporal_kernel, spatial_kernel, spatial_kernel),
                stride=stride,
                padding=(temporal_kernel // 2, spatial_kernel // 2, spatial_kernel // 2)
            )
    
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
                self.conv = nn.ConvTranspose3d(
                    channels, channels,
                    kernel_size=(temporal_scale if temporal_scale > 1 else 1, 4, 4),
                    stride=(temporal_scale if temporal_scale > 1 else 1, spatial_scale, spatial_scale),
                    padding=(0 if temporal_scale == 1 else temporal_scale // 2, 1, 1)
                )
            else:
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
            if self.temporal_scale > 1:
                x = F.interpolate(
                    x,
                    scale_factor=(self.temporal_scale, self.spatial_scale, self.spatial_scale),
                    mode='nearest'
                )
            else:
                x = F.interpolate(
                    x,
                    scale_factor=(1, self.spatial_scale, self.spatial_scale),
                    mode='nearest'
                )
            
            if self.use_conv:
                x = self.conv(x)
            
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
        
        # 通道倍率
        channel_mult = (1, 2, 4, 4)
        
        # 编码器
        self.encoder_blocks = nn.ModuleList()
        self.encoder_channels = [model_channels]
        ch = model_channels
        ds = 1  # downsampling factor
        
        # 构建编码器
        for i_level, mult in enumerate(channel_mult):
            # 添加残差块
            for _ in range(num_res_blocks):
                out_ch = model_channels * mult
                
                # 添加Conv3DResBlock（使用文件内定义的类）
                self.encoder_blocks.append(
                    Conv3DResBlock(
                        channels=ch,
                        emb_channels=model_channels,
                        dropout=dropout,
                        use_scale_shift_norm=True
                    )
                )
                ch = out_ch
                self.encoder_channels.append(ch)
                
                # 如果需要，添加注意力块
                if ds in attention_resolutions:
                    self.encoder_blocks.append(
                        SpatioTemporalDiTBlock(
                            hidden_size=ch,
                            num_heads=num_heads,
                            time_emb_dim=model_channels,
                            dropout=dropout,
                            use_cross_attention=use_cross_attention,
                            context_dim=context_dim,
                            use_adain=True
                        )
                    )
            
            # 不是最后一层时添加下采样
            if i_level != len(channel_mult) - 1:
                self.encoder_blocks.append(
                    Downsample3D(channels=ch, use_conv=True)
                )
                ds *= 2
        
        # 中间层
        self.middle_blocks = nn.ModuleList([
            # 残差块
            Conv3DResBlock(
                channels=ch,
                emb_channels=model_channels,
                dropout=dropout,
                use_scale_shift_norm=True
            ),
            # 注意力块
            SpatioTemporalDiTBlock(
                hidden_size=ch,
                num_heads=num_heads,
                time_emb_dim=model_channels,
                dropout=dropout,
                use_cross_attention=use_cross_attention,
                context_dim=context_dim,
                use_adain=True
            ),
            # 另一个残差块
            Conv3DResBlock(
                channels=ch,
                emb_channels=model_channels,
                dropout=dropout,
                use_scale_shift_norm=True
            )
        ])
        
        # 解码器
        self.decoder_blocks = nn.ModuleList()
        
        # 反转通道倍率
        reversed_channel_mult = list(reversed(channel_mult))
        
        for i_level, mult in enumerate(reversed_channel_mult):
            out_ch = model_channels * mult
            
            # 每个分辨率添加额外的残差块
            for _ in range(num_res_blocks + 1):
                # 解码器有跳跃连接，所以输入通道是两倍
                in_ch = ch + self.encoder_channels.pop()
                
                self.decoder_blocks.append(
                    Conv3DResBlock(
                        channels=in_ch,
                        emb_channels=model_channels,
                        dropout=dropout,
                        use_scale_shift_norm=True
                    )
                )
                ch = out_ch
                
                # 添加注意力块
                if ds in attention_resolutions:
                    self.decoder_blocks.append(
                        SpatioTemporalDiTBlock(
                            hidden_size=ch,
                            num_heads=num_heads,
                            time_emb_dim=model_channels,
                            dropout=dropout,
                            use_cross_attention=use_cross_attention,
                            context_dim=context_dim,
                            use_adain=True
                        )
                    )
            
            # 不是最后一层时添加上采样
            if i_level != len(reversed_channel_mult) - 1:
                self.decoder_blocks.append(
                    Upsample3D(channels=ch, use_conv=True)
                )
                ds //= 2
        
        # 最终归一化和卷积
        self.final_norm = nn.GroupNorm(32, ch)
        self.final_act = nn.SiLU()
        self.output_conv = nn.Conv3d(
            ch, out_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1)
        )
    
    def forward(self,
                x: torch.Tensor,
                timesteps: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播（完整实现）
        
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
        
        # =====================================================================
        # 编码器
        # =====================================================================
        # 保存用于跳跃连接的张量
        hs = [h]
        
        for block in self.encoder_blocks:
            if isinstance(block, Conv3DResBlock):
                # Conv3DResBlock: (batch_size, channels, frames, height, width)
                h = block(h, t_emb)
            elif isinstance(block, SpatioTemporalDiTBlock):
                # SpatioTemporalDiTBlock 需要 5D 但维度顺序不同
                # (batch_size, channels, frames, height, width) ->
                # (batch_size, frames, height, width, channels)
                h_permuted = h.permute(0, 2, 3, 4, 1).contiguous()
                h_permuted = block(h_permuted, t_emb, context)
                # 恢复维度
                h = h_permuted.permute(0, 4, 1, 2, 3).contiguous()
            elif isinstance(block, Downsample3D):
                # 下采样
                h = block(h)
            
            # 保存用于跳跃连接
            hs.append(h)
        
        # =====================================================================
        # 中间层
        # =====================================================================
        for block in self.middle_blocks:
            if isinstance(block, Conv3DResBlock):
                h = block(h, t_emb)
            elif isinstance(block, SpatioTemporalDiTBlock):
                h_permuted = h.permute(0, 2, 3, 4, 1).contiguous()
                h_permuted = block(h_permuted, t_emb, context)
                h = h_permuted.permute(0, 4, 1, 2, 3).contiguous()
        
        # =====================================================================
        # 解码器
        # =====================================================================
        for block in self.decoder_blocks:
            if isinstance(block, Conv3DResBlock):
                # 跳跃连接：从 hs 中取出并拼接
                h_skip = hs.pop()
                
                # 确保形状匹配
                if h.shape != h_skip.shape:
                    # 裁剪或插值以匹配
                    if h.shape[2] != h_skip.shape[2] or h.shape[3] != h_skip.shape[3] or h.shape[4] != h_skip.shape[4]:
                        h = F.interpolate(
                            h,
                            size=(h_skip.shape[2], h_skip.shape[3], h_skip.shape[4]),
                            mode='nearest'
                        )
                
                # 拼接
                h = torch.cat([h, h_skip], dim=1)
                
                # 通过残差块
                h = block(h, t_emb)
                
            elif isinstance(block, SpatioTemporalDiTBlock):
                h_permuted = h.permute(0, 2, 3, 4, 1).contiguous()
                h_permuted = block(h_permuted, t_emb, context)
                h = h_permuted.permute(0, 4, 1, 2, 3).contiguous()
                
            elif isinstance(block, Upsample3D):
                # 上采样
                h = block(h)
        
        # =====================================================================
        # 输出
        # =====================================================================
        h = self.final_norm(h)
        h = self.final_act(h)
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
        self.num_patches_frames = input_size[0] // patch_size[0]
        self.num_patches_height = input_size[1] // patch_size[1]
        self.num_patches_width = input_size[2] // patch_size[2]
        num_patches = self.num_patches_frames * self.num_patches_height * self.num_patches_width
        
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
                time_emb_dim=hidden_size,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_cross_attention=use_cross_attention,
                context_dim=context_dim,
                use_adain=True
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
        
        # 将3D序列形式转换为5D以适应SpatioTemporalDiTBlock
        # (batch_size, num_patches, hidden_size) ->
        # (batch_size, num_patches_frames, num_patches_height, num_patches_width, hidden_size)
        batch_size = x.shape[0]
        x_5d = x.view(
            batch_size,
            self.num_patches_frames,
            self.num_patches_height,
            self.num_patches_width,
            self.hidden_size
        )
        
        # 通过Transformer块
        # 关键改进：时间步嵌入通过AdaIN/FiLM深度融合到特征图中，而不是简单相加
        for block in self.blocks:
            x_5d = block(x_5d, t_emb, context)
        
        # 转换回3D序列形式
        x = x_5d.view(batch_size, -1, self.hidden_size)
        
        # 最终LayerNorm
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
