"""
扩散过程实现
包含：
1. 噪声调度器 (Noise Scheduler)
2. 前向扩散 (Forward Diffusion)
3. 反向采样 (Reverse Sampling)
4. 不同的采样器实现

参考：
- Stable Diffusion
- Elucidating the Design Space of Diffusion-Based Generative Models (Karras et al.)
"""

import math
import numpy as np
from typing import Optional, Tuple, Dict, Any, List, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    raise ImportError("PyTorch is required for diffusion models")


# =========================================================================
# 辅助函数
# =========================================================================

def betas_for_alpha_bar(num_diffusion_timesteps: int,
                         max_beta: float = 0.999) -> torch.Tensor:
    """
    创建beta值用于前向扩散
    
    参考：Improved Denoising Diffusion Probabilistic Models
    
    Args:
        num_diffusion_timesteps: 扩散步数
        max_beta: 最大beta值
    
    Returns:
        beta值张量
    """
    
    def alpha_bar(t):
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    
    return torch.tensor(betas, dtype=torch.float32)


def extract_into_tensor(a: torch.Tensor,
                         t: torch.Tensor,
                         x_shape: Tuple[int, ...]) -> torch.Tensor:
    """
    从张量中提取值并扩展形状
    
    Args:
        a: 源张量 (T,)
        t: 时间步张量 (batch_size,)
        x_shape: 目标形状
    
    Returns:
        扩展后的张量
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


# =========================================================================
# 噪声调度器
# =========================================================================

@dataclass
class NoiseSchedule:
    """噪声调度参数"""
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    log_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_log_variance_clipped: torch.Tensor
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor


class NoiseScheduler:
    """
    噪声调度器
    
    支持不同的噪声调度策略：
    - linear: 线性调度
    - scaled_linear: 缩放线性调度
    - cosine: 余弦调度
    """
    
    def __init__(self,
                 num_train_timesteps: int = 1000,
                 beta_start: float = 0.00085,
                 beta_end: float = 0.012,
                 schedule: str = "scaled_linear",
                 clip_sample: bool = True,
                 set_alpha_to_one: bool = True):
        """
        初始化噪声调度器
        
        Args:
            num_train_timesteps: 训练时的扩散步数
            beta_start: beta起始值
            beta_end: beta结束值
            schedule: 调度策略 ('linear', 'scaled_linear', 'cosine')
            clip_sample: 是否裁剪样本
            set_alpha_to_one: 是否将alpha设置为1
        """
        self.num_train_timesteps = num_train_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule = schedule
        self.clip_sample = clip_sample
        self.set_alpha_to_one = set_alpha_to_one
        
        # 计算beta
        if schedule == "linear":
            self.betas = torch.linspace(
                beta_start, beta_end, num_train_timesteps,
                dtype=torch.float32
            )
        elif schedule == "scaled_linear":
            self.betas = torch.linspace(
                beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps,
                dtype=torch.float32
            ) ** 2
        elif schedule == "cosine":
            self.betas = betas_for_alpha_bar(num_train_timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        # 计算预定义值
        self._compute_alphas()
        
        # 推理时的时间步
        self.num_inference_steps = None
        self.timesteps = None
    
    def _compute_alphas(self):
        """计算alpha相关值"""
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        if self.set_alpha_to_one:
            # 第一个alpha_cumprod设为1.0
            self.alphas_cumprod = torch.cat(
                [torch.tensor([1.0], dtype=self.alphas_cumprod.dtype),
                 self.alphas_cumprod[:-1]]
            )
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # 后验分布参数
        self.alphas_cumprod_prev = F.pad(
            self.alphas_cumprod[:-1], (1, 0), value=1.0
        )
        
        # 后验方差：q(x_{t-1}|x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) /
            (1.0 - self.alphas_cumprod)
        )
        
        # 对数后验方差（裁剪以避免数值不稳定）
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        
        # 后验均值系数
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) /
            (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) /
            (1.0 - self.alphas_cumprod)
        )
    
    def set_timesteps(self,
                       num_inference_steps: int,
                       device: Optional[torch.device] = None):
        """
        设置推理时的时间步
        
        Args:
            num_inference_steps: 推理步数
            device: 设备
        """
        self.num_inference_steps = num_inference_steps
        
        # 计算时间步
        step_ratio = self.num_train_timesteps // num_inference_steps
        timesteps = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        
        self.timesteps = torch.from_numpy(timesteps).to(device)
    
    def add_noise(self,
                  original_samples: torch.Tensor,
                  noise: torch.Tensor,
                  timesteps: torch.Tensor) -> torch.Tensor:
        """
        前向扩散：添加噪声
        
        x_t = sqrt(alpha_cumprod_t) * x_0 + sqrt(1 - alpha_cumprod_t) * epsilon
        
        Args:
            original_samples: 原始样本 x_0
            noise: 噪声 epsilon
            timesteps: 时间步 t
        
        Returns:
            带噪声的样本 x_t
        """
        sqrt_alpha_prod = extract_into_tensor(
            self.sqrt_alphas_cumprod.to(original_samples.device),
            timesteps,
            original_samples.shape
        )
        sqrt_one_minus_alpha_prod = extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod.to(original_samples.device),
            timesteps,
            original_samples.shape
        )
        
        return sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
    
    def step(self,
             model_output: torch.Tensor,
             timestep: torch.Tensor,
             sample: torch.Tensor,
             generator: Optional[torch.Generator] = None,
             return_dict: bool = True) -> Dict[str, torch.Tensor]:
        """
        执行一步反向扩散
        
        Args:
            model_output: 模型预测（通常是噪声预测）
            timestep: 当前时间步
            sample: 当前样本 x_t
            generator: 随机数生成器
            return_dict: 是否返回字典
        
        Returns:
            前一时间步的样本 x_{t-1}
        """
        t = timestep
        
        # 从timesteps中找到索引
        prev_t = t - self.num_train_timesteps // self.num_inference_steps
        
        # 提取参数
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else torch.tensor(1.0)
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t
        
        # 预测原始样本 x_0
        # x_0 = (x_t - sqrt(1 - alpha_cumprod_t) * epsilon) / sqrt(alpha_cumprod_t)
        pred_original_sample = (
            sample - beta_prod_t ** 0.5 * model_output
        ) / alpha_prod_t ** 0.5
        
        # 裁剪原始样本
        if self.clip_sample:
            pred_original_sample = torch.clamp(pred_original_sample, -1.0, 1.0)
        
        # 计算前一时间步的均值
        # mu = coef1 * x_0 + coef2 * x_t
        pred_original_sample_coeff = (
            (alpha_prod_t_prev ** 0.5 * current_beta_t) / beta_prod_t
        )
        current_sample_coeff = (
            current_alpha_t ** 0.5 * beta_prod_t_prev / beta_prod_t
        )
        
        pred_prev_sample = (
            pred_original_sample_coeff * pred_original_sample +
            current_sample_coeff * sample
        )
        
        # 添加噪声（如果不是最后一步）
        variance = 0
        if t > 0:
            noise = torch.randn(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype
            )
            variance = (
                (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * current_beta_t
            ) ** 0.5 * noise
        
        pred_prev_sample = pred_prev_sample + variance
        
        if not return_dict:
            return {"prev_sample": pred_prev_sample}
        
        return {
            "prev_sample": pred_prev_sample,
            "pred_original_sample": pred_original_sample
        }


# =========================================================================
# 扩散采样器基类
# =========================================================================

class DiffusionSampler(ABC):
    """
    扩散采样器基类
    """
    
    def __init__(self,
                 scheduler: NoiseScheduler,
                 device: Optional[torch.device] = None):
        """
        初始化采样器
        
        Args:
            scheduler: 噪声调度器
            device: 设备
        """
        self.scheduler = scheduler
        self.device = device or torch.device('cpu')
    
    @abstractmethod
    def sample(self,
               model: nn.Module,
               shape: Tuple[int, ...],
               context: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50,
               guidance_scale: float = 1.0,
               generator: Optional[torch.Generator] = None,
               callback: Optional[Callable[[int, int, torch.Tensor], None]] = None) -> torch.Tensor:
        """
        采样生成样本
        
        Args:
            model: 扩散模型（UNet或Transformer）
            shape: 输出形状 (batch_size, channels, frames, height, width)
            context: 条件上下文（文本嵌入等）
            num_inference_steps: 推理步数
            guidance_scale: 引导强度（Classifier-Free Guidance）
            generator: 随机数生成器
            callback: 回调函数
        
        Returns:
            生成的样本
        """
        pass


# =========================================================================
# DDPM采样器
# =========================================================================

class DDPMDiffusion(DiffusionSampler):
    """
    DDPM (Denoising Diffusion Probabilistic Models) 采样器
    
    参考：
    - Denoising Diffusion Probabilistic Models (Ho et al.)
    """
    
    def __init__(self,
                 scheduler: NoiseScheduler,
                 device: Optional[torch.device] = None):
        super().__init__(scheduler, device)
    
    def sample(self,
               model: nn.Module,
               shape: Tuple[int, ...],
               context: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50,
               guidance_scale: float = 1.0,
               generator: Optional[torch.Generator] = None,
               callback: Optional[Callable[[int, int, torch.Tensor], None]] = None) -> torch.Tensor:
        """
        DDPM采样
        """
        batch_size = shape[0]
        
        # 设置时间步
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        
        # 初始化随机噪声
        sample = torch.randn(
            shape,
            generator=generator,
            device=self.device,
            dtype=torch.float32
        )
        
        # 逐步去噪
        for i, t in enumerate(timesteps):
            # 扩展时间步
            t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # 模型预测
            with torch.no_grad():
                # 无条件预测（用于CFG）
                if guidance_scale > 1.0 and context is not None:
                    # 复制样本用于条件和无条件预测
                    sample_double = torch.cat([sample] * 2)
                    t_double = torch.cat([t_tensor] * 2)
                    
                    # 构建条件和无条件上下文
                    if context is not None:
                        # 无条件上下文为零
                        uncond_context = torch.zeros_like(context)
                        context_double = torch.cat([uncond_context, context])
                    else:
                        context_double = None
                    
                    # 模型预测
                    model_output = model(sample_double, t_double, context_double)
                    
                    # 分离条件和无条件预测
                    noise_pred_uncond, noise_pred_cond = model_output.chunk(2)
                    
                    # CFG: epsilon = epsilon_uncond + guidance_scale * (epsilon_cond - epsilon_uncond)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    # 普通预测
                    noise_pred = model(sample, t_tensor, context)
            
            # 执行一步去噪
            step_output = self.scheduler.step(
                noise_pred,
                t,
                sample,
                generator=generator
            )
            
            sample = step_output["prev_sample"]
            
            # 回调
            if callback is not None:
                callback(i, num_inference_steps, sample)
        
        return sample
    
    def add_noise_to_sample(self,
                             x0: torch.Tensor,
                             t: int,
                             generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        为训练准备带噪声的样本
        
        Args:
            x0: 原始样本
            t: 时间步
            generator: 随机数生成器
        
        Returns:
            (带噪声的样本, 噪声)
        """
        noise = torch.randn(
            x0.shape,
            generator=generator,
            device=x0.device,
            dtype=x0.dtype
        )
        
        t_tensor = torch.full((x0.shape[0],), t, device=x0.device, dtype=torch.long)
        x_t = self.scheduler.add_noise(x0, noise, t_tensor)
        
        return x_t, noise


# =========================================================================
# DDIM采样器（确定性采样）
# =========================================================================

class DDIMSampler(DiffusionSampler):
    """
    DDIM (Denoising Diffusion Implicit Models) 采样器
    
    支持确定性采样，可以用更少的步数生成高质量样本
    
    参考：
    - Denoising Diffusion Implicit Models (Song et al.)
    """
    
    def __init__(self,
                 scheduler: NoiseScheduler,
                 device: Optional[torch.device] = None,
                 eta: float = 0.0):
        """
        初始化DDIM采样器
        
        Args:
            scheduler: 噪声调度器
            device: 设备
            eta: 随机因子 (0.0 = 确定性, 1.0 = 接近DDPM)
        """
        super().__init__(scheduler, device)
        self.eta = eta
    
    def sample(self,
               model: nn.Module,
               shape: Tuple[int, ...],
               context: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50,
               guidance_scale: float = 1.0,
               generator: Optional[torch.Generator] = None,
               callback: Optional[Callable[[int, int, torch.Tensor], None]] = None) -> torch.Tensor:
        """
        DDIM采样
        """
        batch_size = shape[0]
        
        # 设置时间步
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        
        # 初始化随机噪声
        sample = torch.randn(
            shape,
            generator=generator,
            device=self.device,
            dtype=torch.float32
        )
        
        # 逐步去噪
        for i, t in enumerate(timesteps):
            # 扩展时间步
            t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # 模型预测
            with torch.no_grad():
                # CFG
                if guidance_scale > 1.0 and context is not None:
                    sample_double = torch.cat([sample] * 2)
                    t_double = torch.cat([t_tensor] * 2)
                    
                    uncond_context = torch.zeros_like(context)
                    context_double = torch.cat([uncond_context, context])
                    
                    model_output = model(sample_double, t_double, context_double)
                    noise_pred_uncond, noise_pred_cond = model_output.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = model(sample, t_tensor, context)
            
            # 计算前一时间步
            prev_t = t - self.scheduler.num_train_timesteps // num_inference_steps
            
            # 获取alpha值
            alpha_prod_t = self.scheduler.alphas_cumprod[t]
            alpha_prod_t_prev = self.scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else torch.tensor(1.0)
            
            # 预测x0
            pred_x0 = (sample - torch.sqrt(1 - alpha_prod_t) * noise_pred) / torch.sqrt(alpha_prod_t)
            
            # 裁剪
            if self.scheduler.clip_sample:
                pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
            
            # 计算方向
            pred_dir_xt = torch.sqrt(1 - alpha_prod_t_prev - self.eta**2 * (1 - alpha_prod_t_prev) * (1 - alpha_prod_t) / (1 - alpha_prod_t)) * noise_pred
            
            # 计算前一样本
            x_prev = torch.sqrt(alpha_prod_t_prev) * pred_x0 + pred_dir_xt
            
            # 添加随机噪声（如果eta > 0）
            if self.eta > 0:
                noise = torch.randn(
                    sample.shape,
                    generator=generator,
                    device=sample.device,
                    dtype=sample.dtype
                )
                x_prev = x_prev + self.eta * torch.sqrt((1 - alpha_prod_t_prev) / (1 - alpha_prod_t)) * torch.sqrt(1 - alpha_prod_t) * noise
            
            sample = x_prev
            
            # 回调
            if callback is not None:
                callback(i, num_inference_steps, sample)
        
        return sample


# =========================================================================
# Euler Ancestral采样器（用于SD）
# =========================================================================

class EulerAncestralSampler(DiffusionSampler):
    """
    Euler Ancestral 采样器
    
    参考：
    - Elucidating the Design Space of Diffusion-Based Generative Models (Karras et al.)
    - Stable Diffusion 中使用的采样器
    """
    
    def __init__(self,
                 scheduler: NoiseScheduler,
                 device: Optional[torch.device] = None):
        super().__init__(scheduler, device)
    
    def sample(self,
               model: nn.Module,
               shape: Tuple[int, ...],
               context: Optional[torch.Tensor] = None,
               num_inference_steps: int = 50,
               guidance_scale: float = 1.0,
               generator: Optional[torch.Generator] = None,
               callback: Optional[Callable[[int, int, torch.Tensor], None]] = None) -> torch.Tensor:
        """
        Euler Ancestral采样
        """
        batch_size = shape[0]
        
        # 设置时间步
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        
        # 初始化随机噪声
        sample = torch.randn(
            shape,
            generator=generator,
            device=self.device,
            dtype=torch.float32
        )
        
        # 逐步去噪
        for i, t in enumerate(timesteps):
            # 扩展时间步
            t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # 模型预测
            with torch.no_grad():
                # CFG
                if guidance_scale > 1.0 and context is not None:
                    sample_double = torch.cat([sample] * 2)
                    t_double = torch.cat([t_tensor] * 2)
                    
                    uncond_context = torch.zeros_like(context)
                    context_double = torch.cat([uncond_context, context])
                    
                    model_output = model(sample_double, t_double, context_double)
                    noise_pred_uncond, noise_pred_cond = model_output.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = model(sample, t_tensor, context)
            
            # 获取sigma值
            sigma = self.scheduler.sqrt_one_minus_alphas_cumprod[t] / self.scheduler.sqrt_alphas_cumprod[t]
            sigma_up = self._get_sigma_up(t, timesteps, i)
            sigma_down = self._get_sigma_down(t, timesteps, i)
            
            # Euler步骤
            denoised = sample - sigma * noise_pred
            d = (sample - denoised) / sigma
            
            dt = sigma_down - sigma
            sample = sample + d * dt
            
            # 添加祖先噪声
            if sigma_up > 0:
                noise = torch.randn(
                    sample.shape,
                    generator=generator,
                    device=sample.device,
                    dtype=sample.dtype
                )
                sample = sample + noise * torch.sqrt(sigma_up ** 2 - sigma_down ** 2)
            
            # 回调
            if callback is not None:
                callback(i, num_inference_steps, sample)
        
        return sample
    
    def _get_sigma_up(self, t: int, timesteps: torch.Tensor, i: int) -> float:
        """获取前一个sigma值"""
        if i == 0:
            # 第一步，返回初始sigma
            return float(self.scheduler.sqrt_one_minus_alphas_cumprod[t] / self.scheduler.sqrt_alphas_cumprod[t])
        else:
            # 否则返回前一个时间步的sigma
            prev_t = timesteps[i - 1]
            return float(self.scheduler.sqrt_one_minus_alphas_cumprod[prev_t] / self.scheduler.sqrt_alphas_cumprod[prev_t])
    
    def _get_sigma_down(self, t: int, timesteps: torch.Tensor, i: int) -> float:
        """获取后一个sigma值"""
        if i == len(timesteps) - 1:
            # 最后一步，返回0
            return 0.0
        else:
            next_t = timesteps[i + 1]
            return float(self.scheduler.sqrt_one_minus_alphas_cumprod[next_t] / self.scheduler.sqrt_alphas_cumprod[next_t])


# =========================================================================
# 时空扩散模型
# =========================================================================

class SpatioTemporalDiffusion(nn.Module):
    """
    时空扩散模型
    
    整合UNet/Transformer、噪声调度器和采样器
    
    特点：
    1. 支持视频数据 (batch, channels, frames, height, width)
    2. 支持条件生成（文本引导、图像引导）
    3. 多种采样策略
    """
    
    def __init__(self,
                 unet: Optional[nn.Module] = None,
                 transformer: Optional[nn.Module] = None,
                 scheduler: Optional[NoiseScheduler] = None,
                 device: Optional[torch.device] = None):
        """
        初始化时空扩散模型
        
        Args:
            unet: 时空UNet模型
            transformer: 时空Transformer模型
            scheduler: 噪声调度器
            device: 设备
        """
        super().__init__()
        
        self.unet = unet
        self.transformer = transformer
        self.device = device or torch.device('cpu')
        
        # 检查模型
        if self.unet is None and self.transformer is None:
            raise ValueError("Either unet or transformer must be provided")
        
        # 默认使用UNet
        self.model = self.unet if self.unet is not None else self.transformer
        
        # 噪声调度器
        self.scheduler = scheduler or NoiseScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            schedule="scaled_linear"
        )
        
        # 采样器
        self.ddpm_sampler = DDPMDiffusion(self.scheduler, self.device)
        self.ddim_sampler = DDIMSampler(self.scheduler, self.device, eta=0.0)
        self.euler_sampler = EulerAncestralSampler(self.scheduler, self.device)
    
    def to(self, device: torch.device):
        """移动到设备"""
        super().to(device)
        self.device = device
        if self.unet is not None:
            self.unet.to(device)
        if self.transformer is not None:
            self.transformer.to(device)
        
        # 更新采样器的设备
        self.ddpm_sampler = DDPMDiffusion(self.scheduler, self.device)
        self.ddim_sampler = DDIMSampler(self.scheduler, self.device, eta=0.0)
        self.euler_sampler = EulerAncestralSampler(self.scheduler, self.device)
        
        return self
    
    def forward(self,
                x: torch.Tensor,
                timesteps: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, channels, frames, height, width)
            timesteps: 时间步 (batch_size,)
            context: 条件上下文
        
        Returns:
            模型输出（噪声预测）
        """
        return self.model(x, timesteps, context)
    
    def generate(self,
                 shape: Tuple[int, int, int, int, int],
                 context: Optional[torch.Tensor] = None,
                 num_inference_steps: int = 50,
                 guidance_scale: float = 1.0,
                 sampler: str = "euler",
                 generator: Optional[torch.Generator] = None,
                 callback: Optional[Callable[[int, int, torch.Tensor], None]] = None) -> torch.Tensor:
        """
        生成视频
        
        Args:
            shape: 输出形状 (batch_size, channels, frames, height, width)
            context: 条件上下文（文本嵌入等）
            num_inference_steps: 推理步数
            guidance_scale: CFG强度
            sampler: 采样器类型 ('ddpm', 'ddim', 'euler')
            generator: 随机数生成器
            callback: 回调函数
        
        Returns:
            生成的视频张量
        """
        # 选择采样器
        if sampler == "ddpm":
            sampler_obj = self.ddpm_sampler
        elif sampler == "ddim":
            sampler_obj = self.ddim_sampler
        elif sampler == "euler":
            sampler_obj = self.euler_sampler
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
        
        # 采样
        samples = sampler_obj.sample(
            model=self.model,
            shape=shape,
            context=context,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback=callback
        )
        
        return samples
    
    def prepare_training_batch(self,
                                x0: torch.Tensor,
                                context: Optional[torch.Tensor] = None,
                                generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        """
        为训练准备批次
        
        Args:
            x0: 原始样本 (batch_size, channels, frames, height, width)
            context: 条件上下文
            generator: 随机数生成器
        
        Returns:
            训练用的字典，包含：
            - x_t: 带噪声的样本
            - t: 时间步
            - noise: 噪声
            - context: 上下文
        """
        batch_size = x0.shape[0]
        
        # 随机选择时间步
        t = torch.randint(
            0, self.scheduler.num_train_timesteps,
            (batch_size,),
            device=x0.device,
            dtype=torch.long
        )
        
        # 生成噪声
        noise = torch.randn(
            x0.shape,
            generator=generator,
            device=x0.device,
            dtype=x0.dtype
        )
        
        # 添加噪声
        x_t = self.scheduler.add_noise(x0, noise, t)
        
        return {
            "x_t": x_t,
            "t": t,
            "noise": noise,
            "context": context
        }


# =========================================================================
# 简化的模拟扩散模型（用于没有PyTorch的情况）
# =========================================================================

class SimpleVideoDiffusion:
    """
    简化的视频扩散模型
    
    不依赖PyTorch，用于演示和测试
    
    使用基于规则的视频生成模拟扩散过程
    """
    
    def __init__(self):
        """初始化简化模型"""
        self.device = "cpu"
        self.model_loaded = True
        
        # 预定义的运动模式
        self.motion_patterns = {
            'flowing_water': {'direction': 'horizontal', 'speed': 3.0, 'wave': True},
            'floating_clouds': {'direction': 'horizontal', 'speed': 0.8, 'wave': False},
            'waving_trees': {'direction': 'vertical', 'speed': 2.0, 'wave': True},
            'rain': {'direction': 'vertical', 'speed': 8.0, 'wave': False},
        }
    
    def is_available(self) -> bool:
        """检查模型是否可用"""
        return True
    
    def generate_video_from_image(self,
                                   image: np.ndarray,
                                   scene_type: str = 'mountain',
                                   num_frames: int = 16,
                                   fps: float = 10.0,
                                   motion_type: Optional[str] = None) -> Dict[str, Any]:
        """
        从图像生成视频
        
        Args:
            image: 输入图像 (H, W, C)
            scene_type: 场景类型
            num_frames: 帧数
            fps: 帧率
            motion_type: 运动类型
        
        Returns:
            生成结果字典
        """
        height, width, channels = image.shape
        
        # 确定运动类型
        if motion_type is None:
            # 根据场景类型选择默认运动
            if scene_type == 'mountain':
                motion_type = 'floating_clouds'
            elif scene_type == 'ocean':
                motion_type = 'flowing_water'
            elif scene_type == 'forest':
                motion_type = 'waving_trees'
            else:
                motion_type = 'floating_clouds'
        
        # 获取运动参数
        motion_params = self.motion_patterns.get(
            motion_type,
            {'direction': 'horizontal', 'speed': 1.0, 'wave': False}
        )
        
        # 生成视频帧
        video_frames = []
        
        for frame_idx in range(num_frames):
            # 计算时间参数
            t = frame_idx / num_frames
            progress = frame_idx / fps
            
            # 复制原始图像
            frame = image.copy().astype(np.float32)
            
            # 应用运动效果
            if motion_params['direction'] == 'horizontal':
                # 水平流动（如水流、云）
                shift = int(motion_params['speed'] * progress * width * 0.05)
                shift = shift % width
                
                # 循环移动
                frame = np.roll(frame, shift, axis=1)
                
                # 添加波浪效果
                if motion_params['wave']:
                    wave_amplitude = 5.0
                    wave_freq = 2.0
                    for y in range(height):
                        wave_shift = int(wave_amplitude * np.sin(2 * np.pi * wave_freq * t + y * 0.05))
                        if wave_shift != 0:
                            row = frame[y].copy()
                            frame[y] = np.roll(row, wave_shift, axis=0)
            
            elif motion_params['direction'] == 'vertical':
                # 垂直流动（如雨）
                if motion_type == 'rain':
                    # 模拟雨粒子
                    rain_mask = np.zeros((height, width), dtype=np.float32)
                    
                    # 每一帧生成新的雨滴
                    num_drops = int(width * height * 0.02)
                    drop_x = np.random.randint(0, width, num_drops)
                    drop_y = np.random.randint(0, height, num_drops)
                    drop_len = np.random.randint(3, 8, num_drops)
                    
                    for i in range(num_drops):
                        x, y, length = drop_x[i], drop_y[i], drop_len[i]
                        end_y = min(y + length, height)
                        rain_mask[y:end_y, x] = 1.0
                    
                    # 应用雨效果
                    rain_effect = np.stack([
                        rain_mask * 200,
                        rain_mask * 200,
                        rain_mask * 255
                    ], axis=-1)
                    
                    frame = np.clip(frame + rain_effect * 0.3, 0, 255)
                
                else:
                    # 垂直波动（如树木摇曳）
                    wave_amplitude = 3.0
                    wave_freq = 1.5
                    
                    for x in range(width):
                        wave_shift = int(wave_amplitude * np.sin(2 * np.pi * wave_freq * t + x * 0.03))
                        if wave_shift != 0:
                            col = frame[:, x].copy()
                            frame[:, x] = np.roll(col, wave_shift, axis=0)
            
            # 添加细微噪声模拟扩散过程
            noise = np.random.normal(0, 2, frame.shape).astype(np.float32)
            frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
            
            video_frames.append(frame)
        
        # 转换为numpy数组
        video_array = np.stack(video_frames, axis=0)  # (num_frames, H, W, C)
        
        # 生成元数据
        metadata = {
            'num_frames': num_frames,
            'fps': fps,
            'scene_type': scene_type,
            'motion_type': motion_type,
            'resolution': (height, width),
            'model_used': 'SimpleVideoDiffusion (Rule-based)'
        }
        
        return {
            'video_frames': video_array,
            'frames': [frame for frame in video_frames],
            'metadata': metadata,
            'success': True
        }
