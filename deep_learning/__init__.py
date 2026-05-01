"""
深度学习模块 - 基于Pix2Pix + AdaIN的图像到图像转换

该模块包含：
1. 模型架构 (models.py) - Generator, Discriminator, AdaINGenerator, VGG19Features
   - ConditionalUNetGenerator: 条件U-Net（AdaIN嵌入解码器）
   - AdaINDecoderBlock: 带有AdaIN的反卷积块
   - StyleEncoder: 风格编码器
   - AdaptiveStyleGenerator: 自适应风格生成器
2. 损失函数 (losses.py) - GANLoss, PerceptualLoss, StyleLoss等
3. 数据处理 (dataset.py) - 数据集类、图像变换
4. 训练器 (trainer.py) - 模型训练逻辑
5. 推理引擎 (inference.py) - 模型加载和推理
6. 风格插值器 (style_interpolator.py) - 独立的风格插值（不依赖PyTorch）
7. 配置 (config.py) - 模型和训练配置
"""

# 首先导入不依赖PyTorch的组件
from deep_learning.style_interpolator import StyleInterpolator

# 尝试导入依赖PyTorch的组件
try:
    from deep_learning.models import (
        Generator,
        Discriminator,
        AdaINGenerator,
        Encoder,
        Decoder,
        VGG19Features,
        AdaIN,
        ConvBlock,
        ResidualBlock,
        AdaINDecoderBlock,
        StyleEncoder,
        ConditionalUNetGenerator,
        AdaptiveStyleGenerator
    )
    
    from deep_learning.losses import (
        GANLoss,
        PerceptualLoss,
        StyleLoss,
        TotalVariationLoss,
        ContentLoss
    )
    
    from deep_learning.dataset import (
        SketchLandscapeDataset,
        UnpairedSketchLandscapeDataset,
        SyntheticSketchGenerator,
        get_data_loader,
        image_transform,
        image_to_tensor,
        tensor_to_image
    )
    
    from deep_learning.trainer import (
        Trainer,
        AdaINTrainer,
        ConditionalUNetTrainer,
        train_conditional_unet
    )
    
    from deep_learning.inference import (
        DeepLearningInferenceEngine,
        InferenceResult,
        get_global_engine,
        InferenceEngine
    )
    
    from deep_learning.config import (
        TrainingConfig,
        InferenceConfig,
        ModelConfig
    )
    
    TORCH_AVAILABLE = True
    print("✓ 深度学习模块加载完成（PyTorch可用）")
    
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"⚠  PyTorch相关组件不可用: {e}")
    print("  提示: 可以运行 'pip install torch torchvision' 安装PyTorch")
    
    # 设置占位符
    Generator = None
    Discriminator = None
    AdaINGenerator = None
    Encoder = None
    Decoder = None
    VGG19Features = None
    AdaIN = None
    ConvBlock = None
    ResidualBlock = None
    AdaINDecoderBlock = None
    StyleEncoder = None
    ConditionalUNetGenerator = None
    AdaptiveStyleGenerator = None
    
    GANLoss = None
    PerceptualLoss = None
    StyleLoss = None
    TotalVariationLoss = None
    ContentLoss = None
    
    SketchLandscapeDataset = None
    UnpairedSketchLandscapeDataset = None
    SyntheticSketchGenerator = None
    get_data_loader = None
    image_transform = None
    image_to_tensor = None
    tensor_to_image = None
    
    Trainer = None
    AdaINTrainer = None
    ConditionalUNetTrainer = None
    train_conditional_unet = None
    
    DeepLearningInferenceEngine = None
    InferenceResult = None
    get_global_engine = None
    InferenceEngine = None
    
    TrainingConfig = None
    InferenceConfig = None
    ModelConfig = None


__all__ = [
    # 不依赖PyTorch的组件（始终可用）
    'StyleInterpolator',
    'TORCH_AVAILABLE',
]

# 如果PyTorch可用，添加相关组件到__all__
if TORCH_AVAILABLE:
    __all__.extend([
        # Models
        'Generator',
        'Discriminator',
        'AdaINGenerator',
        'Encoder',
        'Decoder',
        'VGG19Features',
        'AdaIN',
        'ConvBlock',
        'ResidualBlock',
        'AdaINDecoderBlock',
        'StyleEncoder',
        'ConditionalUNetGenerator',
        'AdaptiveStyleGenerator',
        # Losses
        'GANLoss',
        'PerceptualLoss',
        'StyleLoss',
        'TotalVariationLoss',
        'ContentLoss',
        # Dataset
        'SketchLandscapeDataset',
        'UnpairedSketchLandscapeDataset',
        'SyntheticSketchGenerator',
        'get_data_loader',
        'image_transform',
        'image_to_tensor',
        'tensor_to_image',
        # Training
        'Trainer',
        'AdaINTrainer',
        'ConditionalUNetTrainer',
        'train_conditional_unet',
        # Inference
        'DeepLearningInferenceEngine',
        'InferenceResult',
        'get_global_engine',
        'InferenceEngine',
        # Config
        'TrainingConfig',
        'InferenceConfig',
        'ModelConfig'
    ])
