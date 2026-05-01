"""
深度学习模块配置
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """模型配置"""
    # 图像参数
    image_size: int = 256
    input_channels: int = 3
    output_channels: int = 3
    
    # 生成器参数
    generator_filters: int = 64
    generator_layers: int = 8
    use_dropout: bool = True
    dropout_rate: float = 0.5
    
    # 判别器参数
    discriminator_filters: int = 64
    discriminator_layers: int = 3
    
    # AdaIN参数
    adain_style_dim: int = 256
    adain_num_layers: int = 5
    
    # 归一化
    use_instance_norm: bool = True
    use_bias: bool = True


@dataclass
class TrainingConfig:
    """训练配置"""
    # 训练参数
    epochs: int = 200
    batch_size: int = 4
    learning_rate: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    
    # 损失权重
    lambda_gan: float = 1.0
    lambda_l1: float = 100.0
    lambda_perceptual: float = 10.0
    lambda_style: float = 100.0
    lambda_tv: float = 0.0001
    
    # 学习率调度
    lr_decay_epoch: int = 100
    lr_decay_rate: float = 0.1
    
    # 数据增强
    use_augmentation: bool = True
    flip_probability: float = 0.5
    jitter_amount: int = 30
    
    # 检查点
    checkpoint_dir: str = "checkpoints"
    save_freq: int = 10
    keep_checkpoints: int = 5
    
    # 日志
    log_dir: str = "logs"
    sample_freq: int = 100
    print_freq: int = 10
    
    # 验证
    val_split: float = 0.1
    val_freq: int = 5
    
    # 设备
    device: str = "cuda"  # "cuda" 或 "cpu"
    use_amp: bool = True  # 自动混合精度


@dataclass
class InferenceConfig:
    """推理配置"""
    # 模型路径
    model_path: Optional[str] = None
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "latest"
    
    # 推理参数
    image_size: int = 256
    device: str = "cuda"
    
    # 风格控制
    style_min: float = 0.0
    style_max: float = 1.0
    style_default: float = 0.5
    
    # 风格参考图像（用于AdaIN）
    style_references: dict = field(default_factory=lambda: {
        "realistic": None,  # 写实风格
        "impressionist": None,  # 印象派
        "vangogh": None,  # 梵高风格
        "watercolor": None,  # 水彩风格
        "oil_painting": None,  # 油画风格
    })
    
    # 后处理
    use_post_processing: bool = True
    sharpen_amount: float = 0.3
    
    # 缓存
    use_cache: bool = False
    cache_size: int = 10


def get_config() -> tuple:
    """获取默认配置"""
    return ModelConfig(), TrainingConfig(), InferenceConfig()


def create_directories(config: TrainingConfig):
    """创建必要的目录"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.join(config.log_dir, "samples"), exist_ok=True)
