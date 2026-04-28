"""
时空视频扩散模块
基于 Diffusion Transformer (DiT) 和 Stable Video Diffusion 架构

核心功能：
1. 时空潜在扩散模型 (Spatio-Temporal Latent Diffusion)
2. 从静态图像生成多帧连贯视频
3. 模型内在的物理先验知识
4. 支持可控视频生成
"""

# 尝试导入依赖PyTorch的组件
try:
    from video_diffusion.models import (
        SpatioTemporalUNet,
        SpatioTemporalTransformer,
        DiTBlock,
        TemporalAttention,
        SpatialAttention,
        CrossAttention,
        PositionalEncoding,
        TimestepEmbedding
    )
    
    from video_diffusion.diffusion import (
        SpatioTemporalDiffusion,
        DiffusionSampler,
        NoiseScheduler,
        EulerAncestralSampler,
        DDIMSampler,
        DDPMDiffusion
    )
    
    from video_diffusion.vae_video import (
        VideoAutoencoderKL,
        VideoEncoder,
        VideoDecoder,
        SpatialEncoder,
        TemporalEncoder
    )
    
    from video_diffusion.trainer import (
        VideoDiffusionTrainer,
        TrainingConfig,
        create_video_dataset
    )
    
    from video_diffusion.inference import (
        VideoDiffusionInference,
        VideoGenerationPipeline,
        VideoGenerationResult
    )
    
    TORCH_AVAILABLE = True
    print("✓ 时空视频扩散模块加载完成（PyTorch可用）")
    
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"⚠  时空视频扩散模块依赖不可用: {e}")
    print("  提示: 需要安装 PyTorch")
    
    # 占位符
    SpatioTemporalUNet = None
    SpatioTemporalTransformer = None
    DiTBlock = None
    TemporalAttention = None
    SpatialAttention = None
    CrossAttention = None
    PositionalEncoding = None
    TimestepEmbedding = None
    
    SpatioTemporalDiffusion = None
    DiffusionSampler = None
    NoiseScheduler = None
    EulerAncestralSampler = None
    DDIMSampler = None
    DDPMDiffusion = None
    
    VideoAutoencoderKL = None
    VideoEncoder = None
    VideoDecoder = None
    SpatialEncoder = None
    TemporalEncoder = None
    
    VideoDiffusionTrainer = None
    TrainingConfig = None
    create_video_dataset = None
    
    VideoDiffusionInference = None
    VideoGenerationPipeline = None
    VideoGenerationResult = None


__all__ = [
    # 标记
    'TORCH_AVAILABLE',
]

# 如果PyTorch可用，添加相关组件
if TORCH_AVAILABLE:
    __all__.extend([
        # 模型架构
        'SpatioTemporalUNet',
        'SpatioTemporalTransformer',
        'DiTBlock',
        'TemporalAttention',
        'SpatialAttention',
        'CrossAttention',
        'PositionalEncoding',
        'TimestepEmbedding',
        # 扩散过程
        'SpatioTemporalDiffusion',
        'DiffusionSampler',
        'NoiseScheduler',
        'EulerAncestralSampler',
        'DDIMSampler',
        'DDPMDiffusion',
        # 视频VAE
        'VideoAutoencoderKL',
        'VideoEncoder',
        'VideoDecoder',
        'SpatialEncoder',
        'TemporalEncoder',
        # 训练器
        'VideoDiffusionTrainer',
        'TrainingConfig',
        'create_video_dataset',
        # 推理
        'VideoDiffusionInference',
        'VideoGenerationPipeline',
        'VideoGenerationResult',
    ])
