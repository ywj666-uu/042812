"""
多模态梦境编辑器模块
集视、听、动、改于一体的沉浸式全感官梦境编辑系统

包含五大创新功能：
1. 动态梦境演化 - 静态涂鸦 → 符合物理规律的动态视频
2. 听觉通感映射 - 音乐节奏情感 → 画面动态幅度与风格变换
3. 多模态意图补全 - 自然语言提示词 + 涂鸦 → 自动填充画面细节
4. 交互式局部重绘 - 二次涂抹修改 → 实时响应
5. 物理光流约束 - 确保运动逻辑符合真实世界物理法则
"""

# 尝试导入依赖PyTorch的组件
try:
    from multimodal.video_generation import (
        DynamicDreamEvolver,
        TemporalGenerator,
        VideoSequence,
        MotionType
    )
    
    from multimodal.audio_visual import (
        AudioVisualMapper,
        AudioAnalyzer,
        VisualDynamicsController,
        EmotionType,
        AudioFeatures
    )
    
    from multimodal.text_to_image import (
        MultimodalIntentCompleter,
        PromptConditionedGenerator,
        PromptStyle
    )
    
    from multimodal.inpainting import (
        InteractiveInpainter,
        MaskGenerator,
        InpaintingResult
    )
    
    from multimodal.physics_constraint import (
        OpticalFlowEstimator,
        PhysicsConstraint,
        MotionValidator,
        FlowField
    )
    
    DEPENDENCIES_AVAILABLE = True
    print("✓ 多模态模块加载完成")
    
except ImportError as e:
    DEPENDENCIES_AVAILABLE = False
    print(f"⚠  多模态模块依赖不可用: {e}")
    print("  提示: 部分功能需要额外依赖:")
    print("    - 视频生成: opencv-python, moviepy")
    print("    - 音频处理: librosa, soundfile")
    
    # 占位符
    DynamicDreamEvolver = None
    TemporalGenerator = None
    VideoSequence = None
    MotionType = None
    AudioVisualMapper = None
    AudioAnalyzer = None
    VisualDynamicsController = None
    EmotionType = None
    AudioFeatures = None
    PromptStyle = None
    MultimodalIntentCompleter = None
    PromptConditionedGenerator = None
    InteractiveInpainter = None
    MaskGenerator = None
    InpaintingResult = None
    OpticalFlowEstimator = None
    PhysicsConstraint = None
    MotionValidator = None
    FlowField = None


__all__ = [
    # 始终可用的标记
    'DEPENDENCIES_AVAILABLE',
]

# 如果依赖可用，添加相关组件
if DEPENDENCIES_AVAILABLE:
    __all__.extend([
        # 动态梦境演化
        'DynamicDreamEvolver',
        'TemporalGenerator',
        'VideoSequence',
        'MotionType',
        # 听觉通感映射
        'AudioVisualMapper',
        'AudioAnalyzer',
        'VisualDynamicsController',
        'EmotionType',
        'AudioFeatures',
        # 多模态意图补全
        'PromptStyle',
        'MultimodalIntentCompleter',
        'PromptConditionedGenerator',
        # 交互式局部重绘
        'InteractiveInpainter',
        'MaskGenerator',
        'InpaintingResult',
        # 物理光流约束
        'OpticalFlowEstimator',
        'PhysicsConstraint',
        'MotionValidator',
        'FlowField',
    ])
