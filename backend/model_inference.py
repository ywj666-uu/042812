import os
import time
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import Tuple, Optional, Dict, Any, List

from backend.config import MODEL_CONFIG, STYLE_CONFIG

# 风格插值器是独立的，不依赖PyTorch
from deep_learning.style_interpolator import StyleInterpolator

# 深度学习相关组件需要PyTorch
try:
    from deep_learning import (
        DeepLearningInferenceEngine,
        get_global_engine,
        TORCH_AVAILABLE
    )
    DEEP_LEARNING_AVAILABLE = TORCH_AVAILABLE
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    DeepLearningInferenceEngine = None
    get_global_engine = None

# 多模态模块（可选依赖）
MULTIMODAL_AVAILABLE = False
DynamicDreamEvolver = None
AudioVisualMapper = None
MultimodalIntentCompleter = None
InteractiveInpainter = None
PhysicsConstraint = None
MotionType = None
EmotionType = None
PromptStyle = None
InpaintMode = None

try:
    from multimodal.video_generation import DynamicDreamEvolver, MotionType
    from multimodal.text_to_image import MultimodalIntentCompleter, PromptStyle
    
    # 尝试导入需要额外依赖的模块
    try:
        from multimodal.audio_visual import AudioVisualMapper, EmotionType
    except ImportError:
        AudioVisualMapper = None
        EmotionType = None
    
    try:
        from multimodal.inpainting import InteractiveInpainter, InpaintMode
    except ImportError:
        InteractiveInpainter = None
        InpaintMode = None
    
    try:
        from multimodal.physics_constraint import PhysicsConstraint
    except ImportError:
        PhysicsConstraint = None
    
    MULTIMODAL_AVAILABLE = True
    print("  ✓ 多模态模块已加载")
    
except ImportError as e:
    print(f"  ⚠  多模态模块加载受限: {e}")
    MULTIMODAL_AVAILABLE = False

# 视频扩散模块（可选依赖PyTorch）
VIDEO_DIFFUSION_AVAILABLE = False
VideoDiffusionInference = None
VideoGenerationResult = None
VideoGenerationPipeline = None

try:
    from video_diffusion import (
        VideoDiffusionInference,
        VideoGenerationResult,
        VideoGenerationPipeline,
        TORCH_AVAILABLE as DIFFUSION_TORCH_AVAILABLE
    )
    VIDEO_DIFFUSION_AVAILABLE = True
    print("  ✓ 视频扩散模块已加载")
except ImportError as e:
    print(f"  ⚠  视频扩散模块加载受限: {e}")
    VIDEO_DIFFUSION_AVAILABLE = False


class DreamReconstructor:
    """梦境重构器 - 负责将涂鸦转换为逼真风景"""
    
    def __init__(self, 
                 model_name: Optional[str] = None,
                 use_deep_learning: bool = True,
                 checkpoint_path: Optional[str] = None):
        """
        初始化梦境重构器
        
        Args:
            model_name: 模型名称，默认为配置文件中的默认模型
            use_deep_learning: 是否使用深度学习模型
            checkpoint_path: 检查点路径（用于深度学习模型）
        """
        self.model_name = model_name or MODEL_CONFIG["default_model"]
        self.image_size = MODEL_CONFIG["image_size"]
        self.input_channels = MODEL_CONFIG["input_channels"]
        self.output_channels = MODEL_CONFIG["output_channels"]
        
        self.use_deep_learning = use_deep_learning and DEEP_LEARNING_AVAILABLE
        
        # 深度学习引擎
        self.dl_engine: Optional[DeepLearningInferenceEngine] = None
        
        # 场景生成器（作为回退方案）
        self.scene_generator = SceneGenerator()
        
        # 风格插值器
        self.style_interpolator = StyleInterpolator()
        
        # ========== 多模态组件 ==========
        # 动态梦境演化器
        self.dynamic_evolver: Optional[DynamicDreamEvolver] = None
        if DynamicDreamEvolver is not None:
            self.dynamic_evolver = DynamicDreamEvolver()
        
        # 多模态意图补全器
        self.intent_completer: Optional[MultimodalIntentCompleter] = None
        if MultimodalIntentCompleter is not None:
            self.intent_completer = MultimodalIntentCompleter()
        
        # 交互式重绘器
        self.inpainter: Optional[InteractiveInpainter] = None
        if InteractiveInpainter is not None:
            self.inpainter = InteractiveInpainter()
        
        # 物理约束器
        self.physics_constraint: Optional[PhysicsConstraint] = None
        if PhysicsConstraint is not None:
            self.physics_constraint = PhysicsConstraint()
        
        # 音频视觉映射器
        self.av_mapper: Optional[AudioVisualMapper] = None
        if AudioVisualMapper is not None:
            self.av_mapper = AudioVisualMapper()
        
        # 缓存的音频特征
        self._cached_audio_features = None
        
        # ========== 视频扩散组件（新） ==========
        self.video_diffusion: Optional[VideoDiffusionInference] = None
        self.use_diffusion = False
        
        if VideoDiffusionInference is not None:
            try:
                # 初始化视频扩散推理引擎
                self.video_diffusion = VideoDiffusionInference(
                    use_diffusion=DIFFUSION_TORCH_AVAILABLE
                )
                self.use_diffusion = VIDEO_DIFFUSION_AVAILABLE
                print("    ✓ 视频扩散推理引擎已初始化")
            except Exception as e:
                print(f"    ⚠  视频扩散引擎初始化失败: {e}")
        
        # 初始化
        if self.use_deep_learning:
            self._init_deep_learning_engine(checkpoint_path)
        
        print(f"梦境重构器已初始化")
        print(f"  - 模型: {self.model_name}")
        print(f"  - 深度学习模式: {'启用' if self.use_deep_learning else '禁用'}")
        print(f"  - 多模态功能: {'可用' if MULTIMODAL_AVAILABLE else '受限'}")
        print(f"  - 视频扩散: {'可用' if self.use_diffusion else '受限'}")
    
    def _init_deep_learning_engine(self, checkpoint_path: Optional[str] = None):
        """
        初始化深度学习引擎
        
        Args:
            checkpoint_path: 检查点路径
        """
        try:
            print("  - 初始化深度学习推理引擎...")
            
            # 尝试使用全局引擎
            self.dl_engine = get_global_engine()
            
            # 如果指定了检查点路径，尝试加载
            if checkpoint_path:
                self.dl_engine.load_model(checkpoint_path)
            
            # 检查模型是否加载成功
            if self.dl_engine.is_loaded:
                print("    ✓ 深度学习模型加载成功")
            else:
                print("    ⚠  深度学习模型未加载，将使用模拟模式")
                print("      提示: 可以通过训练获得模型，或使用 --checkpoint 参数加载预训练模型")
                
        except Exception as e:
            print(f"    ✗ 深度学习引擎初始化失败: {e}")
            print("      将使用传统场景生成器作为回退方案")
            self.use_deep_learning = False
    
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        预处理输入图像
        
        Args:
            image: PIL图像对象
            
        Returns:
            预处理后的图像数组
        """
        # 调整图像大小
        image = image.resize((self.image_size, self.image_size))
        
        # 转换为数组
        image_array = np.array(image)
        
        # 确保是3通道
        if len(image_array.shape) == 2:
            image_array = np.stack([image_array] * 3, axis=-1)
        elif image_array.shape[2] > 3:
            image_array = image_array[:, :, :3]
        
        # 归一化到 [-1, 1]
        image_array = (image_array / 127.5) - 1.0
        
        return image_array
    
    def postprocess_image(self, image_array: np.ndarray) -> Image.Image:
        """
        后处理输出图像
        
        Args:
            image_array: 模型输出的图像数组
            
        Returns:
            PIL图像对象
        """
        # 反归一化到 [0, 255]
        image_array = (image_array + 1.0) * 127.5
        
        # 确保像素值在有效范围内
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)
        
        # 转换为PIL图像
        image = Image.fromarray(image_array)
        
        return image
    
    def reconstruct(self, 
                   sketch_image: Image.Image, 
                   style_ratio: float = 0.5,
                   scene_type: Optional[str] = None) -> Image.Image:
        """
        将涂鸦重构为逼真风景
        
        Args:
            sketch_image: 输入的涂鸦图像
            style_ratio: 风格比例 (0.0=现实, 1.0=艺术化)
            scene_type: 场景类型 (mountain, ocean, forest, 等)
            
        Returns:
            重构后的风景图像
        """
        # 限制风格比例范围
        style_ratio = max(0.0, min(1.0, style_ratio))
        
        # 尝试使用深度学习模型
        if self.use_deep_learning and self.dl_engine is not None:
            try:
                result = self._reconstruct_with_deep_learning(
                    sketch_image, style_ratio, scene_type
                )
                return result
            except Exception as e:
                print(f"深度学习推理失败，使用回退方案: {e}")
        
        # 回退到传统场景生成器
        return self._reconstruct_with_scene_generator(
            sketch_image, style_ratio, scene_type
        )
    
    def _reconstruct_with_deep_learning(self,
                                        sketch_image: Image.Image,
                                        style_ratio: float,
                                        scene_type: Optional[str]) -> Image.Image:
        """
        使用深度学习模型进行重构
        
        Args:
            sketch_image: 涂鸦图像
            style_ratio: 风格比例
            scene_type: 场景类型
        
        Returns:
            生成的图像
        """
        if self.dl_engine is None:
            raise ValueError("深度学习引擎未初始化")
        
        # 执行推理
        result = self.dl_engine.infer(
            image=sketch_image,
            style_ratio=style_ratio,
            scene_type=scene_type,
            use_cache=False
        )
        
        # 如果模型没有真正加载，结果可能是模拟的
        # 检查是否需要进一步处理
        if not self.dl_engine.is_loaded:
            # 模型未加载，使用场景生成器增强结果
            # 分析涂鸦特征
            preprocessed = self.preprocess_image(sketch_image)
            features = self._analyze_sketch(preprocessed)
            
            if scene_type is None:
                scene_type = self._determine_scene_type(features)
            
            # 生成场景并与深度学习结果混合
            base_scene = self.scene_generator.generate_scene(
                scene_type=scene_type,
                size=sketch_image.size,
                style_ratio=style_ratio
            )
            
            # 混合两种结果
            result_image = self._blend_images(result.image, base_scene, style_ratio)
            return result_image
        
        return result.image
    
    def _reconstruct_with_scene_generator(self,
                                          sketch_image: Image.Image,
                                          style_ratio: float,
                                          scene_type: Optional[str]) -> Image.Image:
        """
        使用传统场景生成器进行重构（回退方案）
        
        Args:
            sketch_image: 涂鸦图像
            style_ratio: 风格比例
            scene_type: 场景类型
        
        Returns:
            生成的图像
        """
        # 预处理输入图像
        preprocessed = self.preprocess_image(sketch_image)
        
        # 分析涂鸦的特征（颜色、线条、构图）
        sketch_features = self._analyze_sketch(preprocessed)
        
        # 根据特征确定场景类型（如果未指定）
        if scene_type is None:
            scene_type = self._determine_scene_type(sketch_features)
        
        # 生成基础场景
        base_scene = self.scene_generator.generate_scene(
            scene_type=scene_type,
            size=(self.image_size, self.image_size),
            style_ratio=style_ratio
        )
        
        # 根据涂鸦特征调整场景
        adjusted_scene = self._adjust_scene_to_sketch(
            base_scene, 
            preprocessed, 
            sketch_features,
            style_ratio
        )
        
        # 应用风格效果
        styled_image = self._apply_style_effects(adjusted_scene, style_ratio)
        
        # 后处理
        result = self.postprocess_image(np.array(styled_image))
        
        # 调整大小以匹配输入
        result = result.resize(sketch_image.size, Image.Resampling.LANCZOS)
        
        return result
    
    def _blend_images(self,
                      image1: Image.Image,
                      image2: Image.Image,
                      blend_ratio: float) -> Image.Image:
        """
        混合两张图像
        
        Args:
            image1: 第一张图像
            image2: 第二张图像
            blend_ratio: 混合比例 (0.0=image1, 1.0=image2)
        
        Returns:
            混合后的图像
        """
        # 确保大小一致
        if image1.size != image2.size:
            image2 = image2.resize(image1.size, Image.Resampling.LANCZOS)
        
        # 转换为数组
        arr1 = np.array(image1).astype(np.float32)
        arr2 = np.array(image2).astype(np.float32)
        
        # 混合
        blended = arr1 * (1 - blend_ratio) + arr2 * blend_ratio
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        
        return Image.fromarray(blended)
    
    def _analyze_sketch(self, sketch_array: np.ndarray) -> Dict[str, Any]:
        """
        分析涂鸦的特征
        
        Args:
            sketch_array: 预处理后的涂鸦数组
            
        Returns:
            包含特征信息的字典
        """
        # 计算灰度图像
        gray = np.mean(sketch_array, axis=2)
        
        # 分析颜色分布
        colors = self._analyze_colors(sketch_array)
        
        # 分析线条密度
        line_density = self._analyze_lines(gray)
        
        # 分析构图
        composition = self._analyze_composition(gray)
        
        return {
            "colors": colors,
            "line_density": line_density,
            "composition": composition,
            "overall_brightness": np.mean(gray),
        }
    
    def _analyze_colors(self, image_array: np.ndarray) -> Dict[str, Any]:
        """分析颜色特征"""
        # 计算各通道的平均值
        r_mean = np.mean(image_array[:, :, 0])
        g_mean = np.mean(image_array[:, :, 1])
        b_mean = np.mean(image_array[:, :, 2])
        
        # 计算颜色趋势
        dominant_color = self._get_dominant_color(r_mean, g_mean, b_mean)
        
        return {
            "r_mean": r_mean,
            "g_mean": g_mean,
            "b_mean": b_mean,
            "dominant": dominant_color,
        }
    
    def _get_dominant_color(self, r: float, g: float, b: float) -> str:
        """确定主导颜色"""
        # 归一化到 [0, 1]
        r_norm = (r + 1) / 2
        g_norm = (g + 1) / 2
        b_norm = (b + 1) / 2
        
        # 简单的颜色判断
        if r_norm > 0.6 and g_norm > 0.6 and b_norm > 0.6:
            return "white"
        elif r_norm < 0.4 and g_norm < 0.4 and b_norm < 0.4:
            return "black"
        elif r_norm > g_norm and r_norm > b_norm:
            return "red"
        elif g_norm > r_norm and g_norm > b_norm:
            return "green"
        elif b_norm > r_norm and b_norm > g_norm:
            return "blue"
        else:
            return "neutral"
    
    def _analyze_lines(self, gray_array: np.ndarray) -> Dict[str, Any]:
        """分析线条特征"""
        # 计算边缘密度
        edges = self._detect_edges(gray_array)
        density = np.mean(edges)
        
        # 计算线条方向
        direction = self._analyze_line_direction(gray_array)
        
        return {
            "density": density,
            "direction": direction,
        }
    
    def _detect_edges(self, gray_array: np.ndarray) -> np.ndarray:
        """简单的边缘检测"""
        # 使用Sobel算子的简化版本
        dx = np.abs(np.diff(gray_array, axis=0))
        dy = np.abs(np.diff(gray_array, axis=1))
        
        # 填充边界
        dx_pad = np.pad(dx, ((0, 1), (0, 0)), mode='constant')
        dy_pad = np.pad(dy, ((0, 0), (0, 1)), mode='constant')
        
        edges = dx_pad + dy_pad
        return edges
    
    def _analyze_line_direction(self, gray_array: np.ndarray) -> str:
        """分析线条方向"""
        # 简化的方向分析
        height, width = gray_array.shape
        
        # 水平线条检测
        horizontal_diff = np.mean(np.diff(gray_array, axis=0))
        
        # 垂直线条检测
        vertical_diff = np.mean(np.diff(gray_array, axis=1))
        
        if abs(horizontal_diff) > abs(vertical_diff) * 1.5:
            return "horizontal"
        elif abs(vertical_diff) > abs(horizontal_diff) * 1.5:
            return "vertical"
        else:
            return "mixed"
    
    def _analyze_composition(self, gray_array: np.ndarray) -> Dict[str, Any]:
        """分析构图特征"""
        height, width = gray_array.shape
        center_y = height // 2
        
        # 分析上下部分的亮度
        upper = np.mean(gray_array[:center_y, :])
        lower = np.mean(gray_array[center_y:, :])
        
        # 分析左右部分的亮度
        center_x = width // 2
        left = np.mean(gray_array[:, :center_x])
        right = np.mean(gray_array[:, center_x:])
        
        return {
            "upper_lower_ratio": upper / (lower + 0.001),
            "left_right_ratio": left / (right + 0.001),
            "upper_brightness": upper,
            "lower_brightness": lower,
        }
    
    def _determine_scene_type(self, features: Dict[str, Any]) -> str:
        """根据涂鸦特征确定场景类型"""
        colors = features["colors"]
        composition = features["composition"]
        
        # 根据主导颜色判断
        dominant = colors["dominant"]
        upper_lower_ratio = composition["upper_lower_ratio"]
        
        # 简单的场景判断逻辑
        if dominant == "blue":
            if upper_lower_ratio > 1.2:  # 上方更亮，可能是天空+海洋
                return "ocean"
            else:
                return "mountain"  # 蓝色可能是山脉阴影
        elif dominant == "green":
            return "forest"
        elif dominant == "red":
            return "sunset"
        elif dominant == "black" or features["overall_brightness"] < -0.5:
            return "night"
        else:
            # 默认根据构图判断
            if upper_lower_ratio > 1.1:
                return "ocean"  # 天空+海洋
            else:
                return "mountain"  # 山脉景观
    
    def _adjust_scene_to_sketch(self, 
                                scene: Image.Image, 
                                sketch: np.ndarray, 
                                features: Dict[str, Any],
                                style_ratio: float) -> Image.Image:
        """根据涂鸦特征调整场景"""
        # 转换为数组
        scene_array = np.array(scene) / 127.5 - 1.0
        sketch_gray = np.mean(sketch, axis=2)
        
        # 根据涂鸦的亮度调整场景
        brightness_factor = 1.0 + (features["overall_brightness"] * 0.3)
        
        # 根据线条密度调整细节
        line_density = features["line_density"]["density"]
        detail_factor = 0.5 + line_density * 0.5
        
        # 应用调整
        adjusted = scene_array * brightness_factor * detail_factor
        
        # 确保在范围内
        adjusted = np.clip(adjusted, -1.0, 1.0)
        
        # 转换回PIL图像
        adjusted_image = Image.fromarray(((adjusted + 1.0) * 127.5).astype(np.uint8))
        
        return adjusted_image
    
    def _apply_style_effects(self, image: Image.Image, style_ratio: float) -> Image.Image:
        """应用风格效果"""
        # style_ratio: 0.0 = 完全现实, 1.0 = 完全艺术化
        
        # 使用风格插值器
        return self.style_interpolator.interpolate(
            image=image,
            style_ratio=style_ratio,
            style1='realistic',
            style2='vangogh'
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            包含模型信息的字典
        """
        info = {
            'model_name': self.model_name,
            'use_deep_learning': self.use_deep_learning,
            'image_size': self.image_size,
            'multimodal_available': MULTIMODAL_AVAILABLE,
        }
        
        if self.dl_engine is not None:
            info['dl_engine'] = self.dl_engine.get_model_info()
        
        info['video_diffusion_available'] = self.use_diffusion
        
        return info
    
    # =========================================================================
    # 视频扩散功能方法（新）
    # =========================================================================
    
    # ========== 6. 时空视频扩散 ==========
    def generate_video_with_diffusion(self,
                                       static_image: Image.Image,
                                       scene_type: str = None,
                                       motion_type: str = None,
                                       num_frames: int = 16,
                                       fps: float = 10.0,
                                       prompt: str = None,
                                       style_params: Dict[str, float] = None,
                                       seed: int = None,
                                       use_legacy_method: bool = False) -> Dict:
        """
        使用时空扩散模型生成视频 - 将静态图像转化为动态视频
        
        这是核心方法，支持：
        1. 时空潜在扩散模型 (Spatio-Temporal Latent Diffusion)
        2. Diffusion Transformer (DiT) 风格架构
        3. 模型内在的物理先验知识
        
        Args:
            static_image: 静态图像
            scene_type: 场景类型（mountain, ocean, forest, sunset, night）
            motion_type: 运动类型（flowing_water, floating_clouds, waving_trees, rain, snow, fire, breathing, pulsating, dreamy）
            num_frames: 生成的帧数
            fps: 帧率
            prompt: 文本提示词（如"赛博朋克"、"梵高风格"）
            style_params: 风格参数（saturation, contrast, brightness）
            seed: 随机种子
            use_legacy_method: 是否使用旧的动态梦境演化方法
        
        Returns:
            包含视频序列和元数据的字典
        """
        # 如果指定使用旧方法，或者视频扩散不可用，使用旧方法
        if use_legacy_method or not self.use_diffusion or self.video_diffusion is None:
            # 回退到旧的动态梦境演化方法
            return self.generate_dynamic_video(
                static_image=static_image,
                scene_type=scene_type,
                motion_type_str=motion_type,
                num_frames=num_frames,
                fps=fps,
                validate_physics=True
            )
        
        try:
            # 将PIL图像转换为numpy数组
            image_np = np.array(static_image.convert('RGB'))
            
            # 分析图像特征，确定场景类型（如果未指定）
            if scene_type is None:
                preprocessed = self.preprocess_image(static_image)
                features = self._analyze_sketch(preprocessed)
                scene_type = self._determine_scene_type(features)
            
            # 使用视频扩散生成视频
            generation_start = time.time()
            
            result = self.video_diffusion.generate_from_image(
                image=image_np,
                num_frames=num_frames,
                fps=fps,
                scene_type=scene_type,
                motion_type=motion_type,
                prompt=prompt,
                style_params=style_params,
                seed=seed
            )
            
            generation_time = time.time() - generation_start
            
            # 验证物理一致性
            physics_valid = None
            if self.physics_constraint is not None and len(result.frames) >= 2:
                # 检查前两帧的运动
                frame1 = Image.fromarray(result.frames[0])
                frame2 = Image.fromarray(result.frames[1])
                
                physics_check = self.physics_constraint.check_motion_validity(
                    frame1, frame2, scene_type
                )
                physics_valid = physics_check.get('valid', True)
            
            # 准备返回结果
            return {
                'success': True,
                'video': result,
                'frames': result.frames,
                'num_frames': result.num_frames,
                'fps': result.fps,
                'height': result.height,
                'width': result.width,
                'generation_time': generation_time,
                'scene_type': scene_type,
                'motion_type': motion_type,
                'prompt': prompt,
                'physics_valid': physics_valid,
                'method': 'video_diffusion',
                'model_info': {
                    'use_diffusion': self.use_diffusion,
                    'torch_available': TORCH_AVAILABLE if 'TORCH_AVAILABLE' in dir() else False
                }
            }
            
        except Exception as e:
            print(f"视频扩散生成失败，尝试旧方法: {e}")
            # 回退到旧方法
            return self.generate_dynamic_video(
                static_image=static_image,
                scene_type=scene_type,
                motion_type_str=motion_type,
                num_frames=num_frames,
                fps=fps,
                validate_physics=True
            )
    
    def list_available_motions(self) -> List[Dict[str, Any]]:
        """
        列出所有可用的运动类型
        
        Returns:
            运动类型列表，包含详细信息
        """
        # 如果视频扩散可用，使用它的列表
        if self.use_diffusion and self.video_diffusion is not None:
            try:
                motions = self.video_diffusion.get_available_motions()
                result = []
                for motion in motions:
                    info = self.video_diffusion.get_motion_info(motion)
                    result.append({
                        'motion_type': motion,
                        'info': info
                    })
                return result
            except Exception:
                pass
        
        # 回退到旧方法
        if self.dynamic_evolver is not None:
            return self.dynamic_evolver.list_available_motions()
        
        # 返回默认列表
        return [
            {'motion_type': 'flowing_water', 'name': '流水', 'description': '水平流动的水效果'},
            {'motion_type': 'floating_clouds', 'name': '流云', 'description': '缓慢流动的云效果'},
            {'motion_type': 'waving_trees', 'name': '摇曳树木', 'description': '随风摇曳的树木'},
            {'motion_type': 'rain', 'name': '雨', 'description': '下雨效果'},
            {'motion_type': 'snow', 'name': '雪', 'description': '下雪效果'},
            {'motion_type': 'fire', 'name': '火焰', 'description': '火焰效果'},
            {'motion_type': 'breathing', 'name': '呼吸', 'description': '呼吸式缩放'},
            {'motion_type': 'pulsating', 'name': '脉动', 'description': '脉动效果'},
            {'motion_type': 'dreamy', 'name': '梦幻', 'description': '梦幻效果'},
        ]
    
    def get_motion_info(self, motion_type: str) -> Dict[str, Any]:
        """
        获取特定运动类型的详细信息
        
        Args:
            motion_type: 运动类型
        
        Returns:
            运动参数信息
        """
        if self.use_diffusion and self.video_diffusion is not None:
            try:
                return self.video_diffusion.get_motion_info(motion_type)
            except Exception:
                pass
        
        # 返回默认信息
        return {
            'motion_type': motion_type,
            'available': True
        }
    
    def save_video_as_gif(self,
                           video_result: Any,
                           filepath: str,
                           duration: int = 100,
                           loop: int = 0) -> bool:
        """
        将视频结果保存为GIF
        
        Args:
            video_result: 视频生成结果（来自 generate_video_with_diffusion）
            filepath: 输出文件路径
            duration: 每帧持续时间（毫秒）
            loop: 循环次数（0表示无限循环）
        
        Returns:
            是否成功
        """
        # 检查是否是 VideoGenerationResult
        if VideoGenerationResult is not None and isinstance(video_result, VideoGenerationResult):
            return video_result.save_as_gif(filepath, duration, loop)
        
        # 检查是否是 VideoSequence（来自旧方法）
        # 尝试导入并检查
        try:
            from multimodal.video_generation import VideoSequence
            if isinstance(video_result, VideoSequence):
                video_result.save_as_gif(filepath, duration=duration)
                return True
        except ImportError:
            pass
        
        # 检查是否是字典格式
        if isinstance(video_result, dict):
            if 'video' in video_result:
                video = video_result['video']
                
                # 检查是否是 VideoGenerationResult
                if VideoGenerationResult is not None and isinstance(video, VideoGenerationResult):
                    return video.save_as_gif(filepath, duration, loop)
                
                # 检查是否是 VideoSequence
                try:
                    from multimodal.video_generation import VideoSequence
                    if isinstance(video, VideoSequence):
                        video.save_as_gif(filepath, duration=duration)
                        return True
                except ImportError:
                    pass
                
                # 尝试从 VideoSequence 提取帧
                try:
                    frames = video.frames if hasattr(video, 'frames') else None
                    if frames and len(frames) > 0:
                        # 保存帧
                        from PIL import Image
                        
                        pil_frames = []
                        for frame in frames:
                            if isinstance(frame, np.ndarray):
                                if frame.dtype != np.uint8:
                                    frame = (np.clip(frame, 0, 255)).astype(np.uint8)
                                pil_frames.append(Image.fromarray(frame))
                            elif isinstance(frame, Image.Image):
                                pil_frames.append(frame)
                        
                        if pil_frames:
                            pil_frames[0].save(
                                filepath,
                                save_all=True,
                                append_images=pil_frames[1:],
                                duration=duration,
                                loop=loop
                            )
                            return True
                except Exception:
                    pass
            
            # 尝试从 frames 字段创建
            if 'frames' in video_result:
                try:
                    from PIL import Image
                    
                    frames = video_result['frames']
                    pil_frames = []
                    for frame in frames:
                        if isinstance(frame, np.ndarray):
                            if frame.dtype != np.uint8:
                                frame = (np.clip(frame, 0, 255)).astype(np.uint8)
                            pil_frames.append(Image.fromarray(frame))
                        elif isinstance(frame, Image.Image):
                            pil_frames.append(frame)
                    
                    if pil_frames:
                        pil_frames[0].save(
                            filepath,
                            save_all=True,
                            append_images=pil_frames[1:],
                            duration=duration,
                            loop=loop
                        )
                        return True
                except Exception as e:
                    print(f"保存GIF失败: {e}")
                    return False
        
        return False
    
    def save_video_as_mp4(self,
                           video_result: Any,
                           filepath: str,
                           fps: float = None) -> bool:
        """
        将视频结果保存为MP4
        
        Args:
            video_result: 视频生成结果
            filepath: 输出文件路径
            fps: 帧率（默认使用视频的fps）
        
        Returns:
            是否成功
        """
        if VideoGenerationResult is not None and isinstance(video_result, VideoGenerationResult):
            return video_result.save_as_mp4(filepath, fps)
        
        if isinstance(video_result, dict):
            if 'video' in video_result:
                video = video_result['video']
                if VideoGenerationResult is not None and isinstance(video, VideoGenerationResult):
                    return video.save_as_mp4(filepath, fps)
        
        # 尝试使用OpenCV保存
        try:
            import cv2
            
            frames = None
            use_fps = fps or 10.0
            
            if isinstance(video_result, dict):
                if 'frames' in video_result:
                    frames = video_result['frames']
                    use_fps = video_result.get('fps', use_fps)
            
            if frames is None or len(frames) == 0:
                return False
            
            # 获取第一帧的尺寸
            first_frame = frames[0]
            if isinstance(first_frame, np.ndarray):
                height, width = first_frame.shape[:2]
            elif isinstance(first_frame, Image.Image):
                width, height = first_frame.size
            else:
                return False
            
            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filepath, fourcc, use_fps, (width, height))
            
            for frame in frames:
                if isinstance(frame, np.ndarray):
                    # 确保是uint8
                    if frame.dtype != np.uint8:
                        frame = (np.clip(frame, 0, 255)).astype(np.uint8)
                    # 转换为BGR
                    if len(frame.shape) == 3 and frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame)
                elif isinstance(frame, Image.Image):
                    frame_np = np.array(frame.convert('RGB'))
                    frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)
            
            out.release()
            return True
            
        except ImportError:
            print("OpenCV未安装，无法保存MP4")
            return False
        except Exception as e:
            print(f"保存MP4失败: {e}")
            return False
    
    # =========================================================================
    # 多模态功能方法
    # =========================================================================
    
    # ========== 1. 动态梦境演化 ==========
    def generate_dynamic_video(self,
                                static_image: Image.Image,
                                scene_type: str = None,
                                motion_type_str: str = None,
                                num_frames: int = 60,
                                fps: float = 30.0,
                                validate_physics: bool = True) -> Dict:
        """
        生成动态视频 - 将静态图像转化为动态视频
        
        Args:
            static_image: 静态图像
            scene_type: 场景类型（mountain, ocean, forest, sunset, night）
            motion_type_str: 运动类型字符串
            num_frames: 帧数
            fps: 帧率
            validate_physics: 是否验证物理一致性
        
        Returns:
            包含视频序列和元数据的字典
        """
        if self.dynamic_evolver is None:
            return {
                'success': False,
                'error': '动态梦境演化器不可用',
                'video': None,
                'physics_valid': None,
            }
        
        # 解析运动类型
        motion_type = None
        if motion_type_str and MotionType is not None:
            try:
                motion_type = MotionType(motion_type_str)
            except ValueError:
                # 尝试根据场景类型推断
                pass
        
        try:
            # 生成视频序列
            video_sequence = self.dynamic_evolver.evolve(
                image=static_image,
                scene_type=scene_type,
                motion_type=motion_type,
                num_frames=num_frames,
                fps=fps
            )
            
            # 验证物理一致性
            physics_valid = None
            if validate_physics and self.physics_constraint is not None:
                # 检查前几帧的运动
                if len(video_sequence) >= 2:
                    physics_result = self.physics_constraint.check_motion_validity(
                        video_sequence[0],
                        video_sequence[1],
                        scene_type=scene_type
                    )
                    physics_valid = physics_result.get('valid', True)
            
            return {
                'success': True,
                'video': video_sequence,
                'num_frames': len(video_sequence),
                'fps': fps,
                'duration': video_sequence.duration,
                'motion_type': video_sequence.motion_type.value if video_sequence.motion_type else None,
                'physics_valid': physics_valid,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'video': None,
                'physics_valid': None,
            }
    
    def list_available_motions(self) -> List[Dict]:
        """
        列出所有可用的运动类型
        
        Returns:
            运动类型列表
        """
        if self.dynamic_evolver is None:
            return []
        
        return self.dynamic_evolver.list_available_motions()
    
    # ========== 2. 多模态意图补全 ==========
    def complete_with_prompt(self,
                              base_image: Image.Image,
                              prompt_text: str,
                              negative_prompt: str = "",
                              scene_type: str = None,
                              sketch_features: Dict = None) -> Dict:
        """
        使用文本提示词补全图像细节
        
        Args:
            base_image: 基础图像
            prompt_text: 提示词文本（如"赛博朋克"、"梵高风格"）
            negative_prompt: 否定提示词
            scene_type: 场景类型
            sketch_features: 涂鸦特征（可选）
        
        Returns:
            包含补全结果的字典
        """
        if self.intent_completer is None:
            # 回退：使用风格插值器
            try:
                # 分析提示词中的风格关键词
                prompt_lower = prompt_text.lower()
                
                # 检测风格关键词
                style_adjustments = {
                    'style_ratio': 0.5,
                    'saturation': 1.0,
                    'contrast': 1.0,
                }
                
                if '赛博朋克' in prompt_text or 'cyberpunk' in prompt_lower:
                    style_adjustments['style_ratio'] = 0.8
                    style_adjustments['saturation'] = 1.5
                    style_adjustments['contrast'] = 1.3
                elif '梵高' in prompt_text or 'vangogh' in prompt_lower or 'van gogh' in prompt_lower:
                    style_adjustments['style_ratio'] = 1.0
                    style_adjustments['saturation'] = 1.4
                elif '水彩' in prompt_text or 'watercolor' in prompt_lower:
                    style_adjustments['style_ratio'] = 0.3
                    style_adjustments['saturation'] = 1.1
                elif '写实' in prompt_text or 'realistic' in prompt_lower:
                    style_adjustments['style_ratio'] = 0.0
                    style_adjustments['saturation'] = 1.0
                elif '超现实' in prompt_text or 'surreal' in prompt_lower:
                    style_adjustments['style_ratio'] = 0.9
                    style_adjustments['saturation'] = 1.6
                    style_adjustments['contrast'] = 1.4
                
                # 应用风格调整
                result = base_image.copy()
                
                # 风格插值
                if style_adjustments['style_ratio'] != 0.5:
                    result = self.style_interpolator.interpolate(
                        image=result,
                        style_ratio=style_adjustments['style_ratio']
                    )
                
                # 饱和度
                if style_adjustments['saturation'] != 1.0:
                    enhancer = ImageEnhance.Color(result)
                    result = enhancer.enhance(style_adjustments['saturation'])
                
                # 对比度
                if style_adjustments['contrast'] != 1.0:
                    enhancer = ImageEnhance.Contrast(result)
                    result = enhancer.enhance(style_adjustments['contrast'])
                
                return {
                    'success': True,
                    'image': result,
                    'prompt': prompt_text,
                    'detected_style': None,
                    'style_applied': style_adjustments,
                }
                
            except Exception as e:
                return {
                    'success': False,
                    'error': f'意图补全不可用: {e}',
                    'image': base_image,
                }
        
        try:
            # 使用多模态意图补全器
            result = self.intent_completer.complete(
                image=base_image,
                prompt_text=prompt_text,
                negative_prompt=negative_prompt,
                scene_type=scene_type,
                sketch_features=sketch_features
            )
            
            return {
                'success': True,
                'image': result.image,
                'prompt': result.prompt.text,
                'detected_style': result.style_applied.value if result.style_applied else None,
                'attributes': result.prompt.attributes,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'image': base_image,
            }
    
    def list_preset_styles(self) -> List[Dict]:
        """
        列出所有预设风格
        
        Returns:
            风格列表
        """
        if self.intent_completer is None:
            # 返回默认风格
            return [
                {'style': 'realistic', 'name': '写实风格', 'description': '摄影级写实'},
                {'style': 'vangogh', 'name': '梵高风格', 'description': '艺术化笔触'},
                {'style': 'watercolor', 'name': '水彩风格', 'description': '柔和水彩效果'},
                {'style': 'cyberpunk', 'name': '赛博朋克', 'description': '霓虹科技感'},
                {'style': 'surreal', 'name': '超现实', 'description': '梦幻非现实'},
            ]
        
        return self.intent_completer.list_preset_styles()
    
    # ========== 3. 交互式局部重绘 ==========
    def inpaint_interactive(self,
                            image: Image.Image,
                            mask_points: List[List[Tuple[int, int]]] = None,
                            mask_image: Image.Image = None,
                            brush_radius: int = 5,
                            mode_str: str = 'content_aware') -> Dict:
        """
        执行交互式局部重绘
        
        Args:
            image: 原始图像
            mask_points: 蒙版点列表（每个笔触是一个点列表）
            mask_image: 蒙版图像（白色为重绘区域）
            brush_radius: 笔触半径
            mode_str: 重绘模式
        
        Returns:
            包含重绘结果的字典
        """
        # 解析模式
        mode = None
        if InpaintMode is not None:
            try:
                mode = InpaintMode(mode_str)
            except ValueError:
                mode = InpaintMode.CONTENT_AWARE
        
        # 如果没有提供重绘器，返回原图
        if self.inpainter is None:
            # 简化的重绘：使用邻域平均
            if mask_image is not None:
                try:
                    import numpy as np
                    from PIL import ImageFilter
                    
                    img_array = np.array(image).astype(np.float32)
                    mask_array = np.array(mask_image)
                    
                    # 找到需要重绘的区域
                    to_fill = mask_array > 128
                    
                    # 简单扩散
                    for _ in range(5):
                        new_array = img_array.copy()
                        for y in range(1, img_array.shape[0] - 1):
                            for x in range(1, img_array.shape[1] - 1):
                                if to_fill[y, x].any() if len(to_fill.shape) == 3 else to_fill[y, x]:
                                    # 取邻域平均
                                    neighbors = []
                                    for dy in [-1, 0, 1]:
                                        for dx in [-1, 0, 1]:
                                            if dy == 0 and dx == 0:
                                                continue
                                            ny, nx = y + dy, x + dx
                                            fill_check = to_fill[ny, nx].any() if len(to_fill.shape) == 3 else to_fill[ny, nx]
                                            if not fill_check:
                                                neighbors.append(img_array[ny, nx])
                                    
                                    if neighbors:
                                        new_array[y, x] = np.mean(neighbors, axis=0)
                        
                        img_array = new_array
                    
                    result = Image.fromarray(img_array.astype(np.uint8))
                    
                    return {
                        'success': True,
                        'image': result,
                        'mode': mode_str,
                        'modified': True,
                    }
                    
                except Exception as e:
                    return {
                        'success': False,
                        'error': f'重绘器不可用: {e}',
                        'image': image,
                    }
            
            return {
                'success': False,
                'error': '重绘器不可用',
                'image': image,
            }
        
        try:
            # 清除之前的笔触
            self.inpainter.clear_strokes()
            
            # 添加蒙版点
            if mask_points:
                for points in mask_points:
                    if len(points) > 0:
                        self.inpainter.add_stroke(
                            points=points,
                            radius=brush_radius,
                            mode=mode
                        )
            
            # 执行重绘
            result = self.inpainter.inpaint(
                image=image,
                mask=mask_image,
                mode=mode
            )
            
            return {
                'success': True,
                'image': result.image,
                'mask': result.mask,
                'mode': result.metadata.get('inpaint_mode', mode_str),
                'modified_region': result.modified_region,
                'processing_time': result.processing_time,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'image': image,
            }
    
    # ========== 4. 听觉通感映射 ==========
    def analyze_audio(self, audio_filepath: str, duration: float = None) -> Dict:
        """
        分析音频文件
        
        Args:
            audio_filepath: 音频文件路径
            duration: 分析时长（秒）
        
        Returns:
            音频特征字典
        """
        if self.av_mapper is None:
            return {
                'success': False,
                'error': '音频分析器不可用（需要安装 librosa）',
                'features': None,
            }
        
        try:
            features = self.av_mapper.analyze_music(audio_filepath, duration)
            self._cached_audio_features = features
            
            # 获取情感信息
            emotion_info = self.av_mapper.get_emotion_info(features)
            
            return {
                'success': True,
                'features': features.to_dict(),
                'emotion': emotion_info,
                'tempo': features.tempo,
                'duration': features.duration,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'features': None,
            }
    
    def generate_visual_from_audio(self,
                                     base_image: Image.Image,
                                     audio_features: Dict = None,
                                     time_position: float = 0.0) -> Dict:
        """
        根据音频特征生成视觉效果
        
        Args:
            base_image: 基础图像
            audio_features: 音频特征字典（可选，使用缓存的特征）
            time_position: 时间位置（秒）
        
        Returns:
            包含视觉效果的字典
        """
        if self.av_mapper is None:
            # 简化版本：基于时间位置模拟效果
            try:
                # 模拟基于时间的效果
                result = base_image.copy()
                
                # 计算模拟的节奏因子
                rhythm_factor = 0.5 + 0.5 * np.sin(time_position * 2)
                
                # 应用效果
                brightness = 1.0 + rhythm_factor * 0.2
                saturation = 1.0 + rhythm_factor * 0.3
                
                enhancer = ImageEnhance.Brightness(result)
                result = enhancer.enhance(brightness)
                
                enhancer = ImageEnhance.Color(result)
                result = enhancer.enhance(saturation)
                
                return {
                    'success': True,
                    'image': result,
                    'time_position': time_position,
                    'visual_params': {
                        'brightness': brightness,
                        'saturation': saturation,
                    },
                    'emotion': 'neutral',
                }
                
            except Exception as e:
                return {
                    'success': False,
                    'error': f'音频视觉映射不可用: {e}',
                    'image': base_image,
                }
        
        try:
            # 使用缓存的音频特征
            features = self._cached_audio_features
            
            if features is None and audio_features is None:
                return {
                    'success': False,
                    'error': '没有可用的音频特征，请先调用 analyze_audio',
                    'image': base_image,
                }
            
            # 获取视觉参数
            visual_params = self.av_mapper.get_visual_params_at_time(
                features, time_position
            )
            
            # 应用参数
            result = self.av_mapper.controller.apply_visual_params(
                base_image, visual_params
            )
            
            return {
                'success': True,
                'image': result,
                'time_position': time_position,
                'visual_params': visual_params,
                'emotion': features.emotion.value if features.emotion else 'neutral',
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'image': base_image,
            }
    
    # ========== 5. 物理光流约束 ==========
    def check_physics_validity(self,
                                frame1: Image.Image,
                                frame2: Image.Image,
                                scene_type: str = None) -> Dict:
        """
        检查两帧之间的运动是否符合物理规律
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            scene_type: 场景类型
        
        Returns:
            物理有效性检查结果
        """
        if self.physics_constraint is None:
            return {
                'success': False,
                'error': '物理约束器不可用（需要安装 OpenCV）',
                'valid': True,
            }
        
        try:
            result = self.physics_constraint.check_motion_validity(
                frame1, frame2, scene_type
            )
            
            return {
                'success': True,
                'valid': result.get('valid', True),
                'flow_field': result.get('flow_field'),
                'velocity_check': result.get('velocity_check'),
                'continuity_check': result.get('continuity_check'),
                'scene_check': result.get('scene_check'),
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'valid': True,
            }
    
    def visualize_optical_flow(self,
                                frame1: Image.Image,
                                frame2: Image.Image) -> Dict:
        """
        可视化两帧之间的光流
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
        
        Returns:
            包含光流可视化的字典
        """
        if self.physics_constraint is None:
            return {
                'success': False,
                'error': '光流可视化不可用',
                'visualization': None,
            }
        
        try:
            visualization = self.physics_constraint.visualize_flow_between_frames(
                frame1, frame2
            )
            
            return {
                'success': True,
                'visualization': visualization,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'visualization': None,
            }


class SceneGenerator:
    """场景生成器 - 生成各种类型的风景场景"""
    
    def __init__(self):
        """初始化场景生成器"""
        self.scenes = {
            "mountain": self._generate_mountain_scene,
            "ocean": self._generate_ocean_scene,
            "forest": self._generate_forest_scene,
            "sunset": self._generate_sunset_scene,
            "night": self._generate_night_scene,
        }
    
    def generate_scene(self, 
                       scene_type: str, 
                       size: Tuple[int, int],
                       style_ratio: float = 0.5) -> Image.Image:
        """
        生成指定类型的场景
        
        Args:
            scene_type: 场景类型
            size: 图像大小 (宽, 高)
            style_ratio: 风格比例
            
        Returns:
            生成的场景图像
        """
        generator = self.scenes.get(scene_type, self._generate_mountain_scene)
        return generator(size, style_ratio)
    
    def _generate_gradient(self, 
                          size: Tuple[int, int],
                          colors: list,
                          direction: str = "vertical") -> np.ndarray:
        """生成渐变背景"""
        width, height = size
        image = np.zeros((height, width, 3), dtype=np.float32)
        
        if direction == "vertical":
            for y in range(height):
                ratio = y / (height - 1)
                color = self._interpolate_colors(colors, ratio)
                image[y, :] = color
        elif direction == "horizontal":
            for x in range(width):
                ratio = x / (width - 1)
                color = self._interpolate_colors(colors, ratio)
                image[:, x] = color
        
        return image
    
    def _interpolate_colors(self, colors: list, ratio: float) -> np.ndarray:
        """在颜色列表中插值"""
        if len(colors) == 1:
            return np.array(colors[0])
        
        # 计算在哪个颜色段
        segment = ratio * (len(colors) - 1)
        idx = int(segment)
        local_ratio = segment - idx
        
        if idx >= len(colors) - 1:
            return np.array(colors[-1])
        
        # 线性插值
        color1 = np.array(colors[idx])
        color2 = np.array(colors[idx + 1])
        
        return color1 + (color2 - color1) * local_ratio
    
    def _add_noise(self, image: np.ndarray, amount: float = 0.05) -> np.ndarray:
        """添加噪声"""
        noise = np.random.normal(0, amount, image.shape)
        noisy = image + noise
        return np.clip(noisy, -1.0, 1.0)
    
    def _generate_mountain_scene(self, 
                                 size: Tuple[int, int], 
                                 style_ratio: float) -> Image.Image:
        """生成山脉场景"""
        width, height = size
        
        # 天空渐变（从浅蓝到深蓝）
        sky_colors = [
            (0.9, 0.95, 1.0),   # 浅蓝白
            (0.5, 0.7, 0.9),    # 天蓝
            (0.3, 0.5, 0.8),    # 深蓝
        ]
        sky = self._generate_gradient(size, sky_colors, "vertical")
        
        # 添加云朵
        sky = self._add_clouds(sky, density=0.3 + style_ratio * 0.3)
        
        # 生成山脉轮廓
        mountain_layer = np.zeros((height, width, 3), dtype=np.float32)
        horizon = int(height * 0.4)
        
        # 远山（较低，较淡）
        for layer_idx in range(3):
            base_y = horizon + layer_idx * 30
            height_factor = 0.3 - layer_idx * 0.08
            color_factor = 0.6 + layer_idx * 0.15
            
            # 生成山脉轮廓
            contour = self._generate_mountain_contour(width, height_factor)
            
            # 填充山脉
            for x in range(width):
                mountain_height = int(contour[x] * height * 0.4)
                start_y = base_y - mountain_height
                
                # 根据艺术化程度调整颜色
                if style_ratio < 0.5:
                    # 现实风格：棕灰色调
                    color = np.array([
                        0.3 + color_factor * 0.1,
                        0.35 + color_factor * 0.1,
                        0.3 + color_factor * 0.1
                    ])
                else:
                    # 艺术风格：紫蓝色调
                    color = np.array([
                        0.2 + color_factor * 0.1,
                        0.2 + color_factor * 0.15,
                        0.4 + color_factor * 0.2
                    ])
                
                for y in range(start_y, height):
                    # 添加一些纹理变化
                    shade = 1.0 - (y - start_y) / (height - start_y + 1) * 0.3
                    mountain_layer[y, x] = color * shade
        
        # 前景草地
        ground = self._generate_ground(size, style_ratio, "grass")
        
        # 组合各层
        combined = sky.copy()
        for y in range(height):
            for x in range(width):
                if np.any(mountain_layer[y, x] != 0):
                    combined[y, x] = mountain_layer[y, x]
                elif y > int(height * 0.75):
                    combined[y, x] = ground[y, x]
        
        # 添加噪声
        combined = self._add_noise(combined, 0.03)
        
        # 转换为PIL图像
        image = Image.fromarray(((combined + 1.0) * 127.5).astype(np.uint8))
        return image
    
    def _generate_mountain_contour(self, width: int, height_factor: float) -> list:
        """生成山脉轮廓"""
        contour = []
        
        # 生成多个山峰
        num_peaks = 3 + int(np.random.rand() * 3)
        peaks = []
        
        for _ in range(num_peaks):
            peak_x = int(np.random.rand() * width)
            peak_height = height_factor * (0.5 + np.random.rand() * 0.5)
            peaks.append((peak_x, peak_height))
        
        peaks.sort()
        
        # 确保山峰在边界内
        if peaks[0][0] > 0:
            peaks.insert(0, (0, peaks[0][1] * 0.5))
        if peaks[-1][0] < width - 1:
            peaks.append((width - 1, peaks[-1][1] * 0.5))
        
        # 插值生成轮廓
        current_peak_idx = 0
        for x in range(width):
            while current_peak_idx < len(peaks) - 1 and peaks[current_peak_idx + 1][0] < x:
                current_peak_idx += 1
            
            if current_peak_idx >= len(peaks) - 1:
                contour.append(peaks[-1][1])
                continue
            
            # 在两个山峰之间插值
            peak1_x, peak1_h = peaks[current_peak_idx]
            peak2_x, peak2_h = peaks[current_peak_idx + 1]
            
            if peak1_x == peak2_x:
                contour.append(peak1_h)
                continue
            
            ratio = (x - peak1_x) / (peak2_x - peak1_x)
            # 使用正弦曲线使山峰更圆润
            ratio = (1 - np.cos(ratio * np.pi)) / 2
            
            contour_h = peak1_h + (peak2_h - peak1_h) * ratio
            contour.append(contour_h)
        
        return contour
    
    def _add_clouds(self, sky: np.ndarray, density: float = 0.3) -> np.ndarray:
        """添加云朵"""
        height, width, _ = sky.shape
        clouds = np.zeros_like(sky)
        
        num_clouds = int(3 + density * 10)
        
        for _ in range(num_clouds):
            # 云朵位置
            cx = int(np.random.rand() * width)
            cy = int(np.random.rand() * height * 0.5)  # 只在上半部分
            
            # 云朵大小
            cloud_width = int(40 + np.random.rand() * 100)
            cloud_height = int(20 + np.random.rand() * 40)
            
            # 生成云朵形状
            for y in range(max(0, cy - cloud_height // 2), 
                          min(height, cy + cloud_height // 2)):
                for x in range(max(0, cx - cloud_width // 2),
                              min(width, cx + cloud_width // 2)):
                    # 计算到中心的距离
                    dx = (x - cx) / (cloud_width / 2)
                    dy = (y - cy) / (cloud_height / 2)
                    
                    # 椭圆形云朵
                    dist = np.sqrt(dx * dx + dy * dy)
                    
                    if dist < 1.0:
                        # 云朵透明度
                        opacity = 0.5 * (1 - dist)
                        
                        # 白色云朵
                        clouds[y, x] = np.array([1.0, 1.0, 1.0]) * opacity
        
        # 混合云朵和天空
        for y in range(height):
            for x in range(width):
                if np.any(clouds[y, x] != 0):
                    sky[y, x] = sky[y, x] * (1 - np.max(clouds[y, x])) + clouds[y, x]
        
        return sky
    
    def _generate_ground(self, 
                        size: Tuple[int, int], 
                        style_ratio: float,
                        ground_type: str = "grass") -> np.ndarray:
        """生成地面"""
        width, height = size
        ground = np.zeros((height, width, 3), dtype=np.float32)
        
        # 地面颜色根据类型和风格调整
        if ground_type == "grass":
            if style_ratio < 0.5:
                # 现实风格的绿色草地
                base_color = np.array([0.2, 0.5, 0.2])
            else:
                # 艺术风格的更鲜艳的绿色
                base_color = np.array([0.15, 0.6, 0.25])
        elif ground_type == "sand":
            if style_ratio < 0.5:
                base_color = np.array([0.85, 0.8, 0.6])
            else:
                base_color = np.array([0.9, 0.85, 0.5])
        else:
            base_color = np.array([0.3, 0.3, 0.3])
        
        # 填充地面并添加纹理
        for y in range(height):
            # 越往下颜色越深
            depth_factor = 0.7 + (y / height) * 0.6
            
            for x in range(width):
                # 添加一些随机纹理
                texture = (np.random.rand() - 0.5) * 0.1
                color = base_color * depth_factor + texture
                ground[y, x] = np.clip(color, -1.0, 1.0)
        
        return ground
    
    def _generate_ocean_scene(self, 
                              size: Tuple[int, int], 
                              style_ratio: float) -> Image.Image:
        """生成海洋场景"""
        width, height = size
        
        # 天空渐变
        sky_colors = [
            (0.95, 0.9, 0.85),   # 日出/日落色调
            (0.7, 0.85, 0.95),   # 浅蓝
            (0.4, 0.65, 0.9),    # 天蓝
        ]
        sky = self._generate_gradient(size, sky_colors, "vertical")
        
        # 添加太阳
        sky = self._add_sun(sky, style_ratio)
        
        # 生成海洋
        ocean = np.zeros((height, width, 3), dtype=np.float32)
        horizon = int(height * 0.45)
        
        for y in range(horizon, height):
            # 海洋颜色从浅到深
            depth_ratio = (y - horizon) / (height - horizon)
            
            if style_ratio < 0.5:
                # 现实风格：深蓝色调
                base_color = np.array([
                    0.1 + (1 - depth_ratio) * 0.2,
                    0.3 + (1 - depth_ratio) * 0.25,
                    0.5 + (1 - depth_ratio) * 0.3,
                ])
            else:
                # 艺术风格：蓝绿色调
                base_color = np.array([
                    0.0 + (1 - depth_ratio) * 0.15,
                    0.4 + (1 - depth_ratio) * 0.3,
                    0.6 + (1 - depth_ratio) * 0.3,
                ])
            
            for x in range(width):
                # 波浪效果
                wave = np.sin(x * 0.1 + y * 0.05) * 0.02
                
                # 闪烁效果（模拟阳光反射）
                if (x + int(y * 0.5)) % 13 == 0 and style_ratio > 0.3:
                    sparkle = 0.3 * style_ratio
                else:
                    sparkle = 0
                
                color = base_color + wave + sparkle
                ocean[y, x] = np.clip(color, -1.0, 1.0)
        
        # 组合各层
        combined = sky.copy()
        for y in range(horizon, height):
            for x in range(width):
                combined[y, x] = ocean[y, x]
        
        # 添加噪声
        combined = self._add_noise(combined, 0.02)
        
        # 转换为PIL图像
        image = Image.fromarray(((combined + 1.0) * 127.5).astype(np.uint8))
        return image
    
    def _add_sun(self, sky: np.ndarray, style_ratio: float) -> np.ndarray:
        """添加太阳"""
        height, width, _ = sky.shape
        
        # 太阳位置
        sun_x = int(width * 0.7)
        sun_y = int(height * 0.2)
        sun_radius = int(20 + style_ratio * 10)
        
        # 太阳颜色
        if style_ratio < 0.5:
            sun_color = np.array([1.0, 0.95, 0.8])  # 黄色太阳
        else:
            sun_color = np.array([1.0, 0.8, 0.5])   # 橙色太阳（艺术风格）
        
        # 绘制太阳
        for y in range(max(0, sun_y - sun_radius - 20), 
                      min(height, sun_y + sun_radius + 20)):
            for x in range(max(0, sun_x - sun_radius - 20),
                          min(width, sun_x + sun_radius + 20)):
                dx = x - sun_x
                dy = y - sun_y
                dist = np.sqrt(dx * dx + dy * dy)
                
                if dist < sun_radius:
                    # 太阳核心
                    opacity = 1.0
                elif dist < sun_radius + 20:
                    # 光晕
                    opacity = 0.5 * (1 - (dist - sun_radius) / 20)
                else:
                    opacity = 0
                
                if opacity > 0:
                    sky[y, x] = sky[y, x] * (1 - opacity) + sun_color * opacity
        
        return sky
    
    def _generate_forest_scene(self, 
                               size: Tuple[int, int], 
                               style_ratio: float) -> Image.Image:
        """生成森林场景"""
        width, height = size
        
        # 天空（森林中天空较少）
        sky_colors = [
            (0.7, 0.8, 0.9),   # 浅蓝
            (0.5, 0.65, 0.8),  # 天蓝
        ]
        sky = self._generate_gradient(size, sky_colors, "vertical")
        
        # 生成森林层次（从远到近）
        forest = np.zeros((height, width, 3), dtype=np.float32)
        
        # 远景树木（较小，较淡）
        for layer in range(4):
            base_y = int(height * (0.3 + layer * 0.15))
            tree_count = 15 - layer * 3
            height_factor = 0.25 + layer * 0.1
            color_factor = 0.4 + layer * 0.2
            
            for _ in range(tree_count):
                tree_x = int(np.random.rand() * width)
                tree_height = int(height * height_factor * (0.7 + np.random.rand() * 0.3))
                
                # 根据风格调整颜色
                if style_ratio < 0.5:
                    # 现实风格：深绿色
                    trunk_color = np.array([0.2, 0.15, 0.1]) * color_factor
                    leaf_color = np.array([0.15, 0.35, 0.1]) * color_factor
                else:
                    # 艺术风格：翠绿色
                    trunk_color = np.array([0.25, 0.15, 0.05]) * color_factor
                    leaf_color = np.array([0.1, 0.5, 0.15]) * color_factor
                
                # 绘制树干
                trunk_width = int(5 + np.random.rand() * 5)
                for y in range(base_y - tree_height, base_y):
                    for x in range(tree_x - trunk_width // 2, 
                                  tree_x + trunk_width // 2):
                        if 0 <= x < width and 0 <= y < height:
                            forest[y, x] = trunk_color
                
                # 绘制树叶（三角形）
                leaf_height = int(tree_height * 0.6)
                leaf_base = base_y - tree_height + int(tree_height * 0.4)
                
                for y in range(leaf_base - leaf_height, leaf_base):
                    row_width = int((leaf_base - y) / leaf_height * width * 0.1)
                    for x in range(tree_x - row_width, tree_x + row_width):
                        if 0 <= x < width and 0 <= y < height:
                            # 稍微变化颜色
                            variation = (np.random.rand() - 0.5) * 0.1
                            forest[y, x] = np.clip(leaf_color + variation, -1.0, 1.0)
        
        # 前景地面
        ground = self._generate_ground(size, style_ratio, "grass")
        
        # 组合各层
        combined = sky.copy()
        for y in range(height):
            for x in range(width):
                if np.any(forest[y, x] != 0):
                    combined[y, x] = forest[y, x]
                elif y > int(height * 0.85):
                    combined[y, x] = ground[y, x]
        
        # 添加噪声
        combined = self._add_noise(combined, 0.03)
        
        # 转换为PIL图像
        image = Image.fromarray(((combined + 1.0) * 127.5).astype(np.uint8))
        return image
    
    def _generate_sunset_scene(self, 
                               size: Tuple[int, int], 
                               style_ratio: float) -> Image.Image:
        """生成日落场景"""
        width, height = size
        
        # 日落天空渐变（橙红色调）
        sky_colors = [
            (1.0, 0.4, 0.2),    # 亮橙红
            (1.0, 0.6, 0.3),    # 橙色
            (0.9, 0.3, 0.4),    # 粉红
            (0.5, 0.2, 0.4),    # 深紫
        ]
        sky = self._generate_gradient(size, sky_colors, "vertical")
        
        # 添加大太阳（日落时）
        sky = self._add_sun(sky, 1.0)  # 使用艺术风格的太阳
        
        # 地平线剪影
        silhouette = np.zeros((height, width, 3), dtype=np.float32)
        horizon = int(height * 0.5)
        
        # 生成地平线轮廓（山脉或树木剪影）
        contour = self._generate_mountain_contour(width, 0.2)
        
        for x in range(width):
            silhouette_height = int(contour[x] * height * 0.3)
            for y in range(horizon - silhouette_height, height):
                silhouette[y, x] = np.array([-0.9, -0.9, -0.9])  # 接近黑色
        
        # 组合各层
        combined = sky.copy()
        for y in range(height):
            for x in range(width):
                if np.any(silhouette[y, x] != 0):
                    combined[y, x] = silhouette[y, x]
        
        # 添加噪声
        combined = self._add_noise(combined, 0.02)
        
        # 转换为PIL图像
        image = Image.fromarray(((combined + 1.0) * 127.5).astype(np.uint8))
        return image
    
    def _generate_night_scene(self, 
                              size: Tuple[int, int], 
                              style_ratio: float) -> Image.Image:
        """生成夜景场景"""
        width, height = size
        
        # 夜空渐变
        sky_colors = [
            (-0.6, -0.6, -0.3),   # 深蓝（地平线处稍亮）
            (-0.9, -0.9, -0.7),   # 深蓝
            (-1.0, -1.0, -0.9),   # 接近黑色
        ]
        sky = self._generate_gradient(size, sky_colors, "vertical")
        
        # 添加星星
        sky = self._add_stars(sky, style_ratio)
        
        # 添加月亮
        sky = self._add_moon(sky, style_ratio)
        
        # 地平线剪影
        silhouette = np.zeros((height, width, 3), dtype=np.float32)
        horizon = int(height * 0.55)
        
        # 生成简单的地平线轮廓
        contour = self._generate_mountain_contour(width, 0.15)
        
        for x in range(width):
            silhouette_height = int(contour[x] * height * 0.25)
            for y in range(horizon - silhouette_height, height):
                silhouette[y, x] = np.array([-0.95, -0.95, -0.95])  # 几乎全黑
        
        # 组合各层
        combined = sky.copy()
        for y in range(height):
            for x in range(width):
                if np.any(silhouette[y, x] != 0):
                    combined[y, x] = silhouette[y, x]
        
        # 添加噪声
        combined = self._add_noise(combined, 0.01)
        
        # 转换为PIL图像
        image = Image.fromarray(((combined + 1.0) * 127.5).astype(np.uint8))
        return image
    
    def _add_stars(self, sky: np.ndarray, style_ratio: float) -> np.ndarray:
        """添加星星"""
        height, width, _ = sky.shape
        
        # 星星数量
        star_count = int(50 + style_ratio * 100)
        
        for _ in range(star_count):
            x = int(np.random.rand() * width)
            y = int(np.random.rand() * height * 0.6)  # 只在上半部分
            
            # 星星亮度
            brightness = 0.5 + np.random.rand() * 0.5
            
            # 星星大小
            size = 1 + int(np.random.rand() * 2)
            
            for dy in range(-size, size + 1):
                for dx in range(-size, size + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        dist = np.sqrt(dx * dx + dy * dy)
                        if dist <= size:
                            opacity = brightness * (1 - dist / (size + 1))
                            sky[ny, nx] = np.clip(
                                sky[ny, nx] * (1 - opacity) + 
                                np.array([1.0, 1.0, 1.0]) * opacity,
                                -1.0, 1.0
                            )
        
        return sky
    
    def _add_moon(self, sky: np.ndarray, style_ratio: float) -> np.ndarray:
        """添加月亮"""
        height, width, _ = sky.shape
        
        # 月亮位置
        moon_x = int(width * 0.2)
        moon_y = int(height * 0.15)
        moon_radius = int(15 + style_ratio * 5)
        
        # 月亮颜色（偏黄的白色）
        moon_color = np.array([0.95, 0.95, 0.85])
        
        # 绘制月亮
        for y in range(max(0, moon_y - moon_radius - 10), 
                      min(height, moon_y + moon_radius + 10)):
            for x in range(max(0, moon_x - moon_radius - 10),
                          min(width, moon_x + moon_radius + 10)):
                dx = x - moon_x
                dy = y - moon_y
                dist = np.sqrt(dx * dx + dy * dy)
                
                if dist < moon_radius:
                    # 月亮本体
                    opacity = 1.0
                elif dist < moon_radius + 10:
                    # 月晕
                    opacity = 0.3 * (1 - (dist - moon_radius) / 10)
                else:
                    opacity = 0
                
                if opacity > 0:
                    sky[y, x] = np.clip(
                        sky[y, x] * (1 - opacity) + moon_color * opacity,
                        -1.0, 1.0
                    )
        
        return sky


# 便捷函数
def reconstruct_dream(sketch_image: Image.Image, 
                      style_ratio: float = 0.5,
                      scene_type: Optional[str] = None) -> Image.Image:
    """
    便捷函数：重构梦境
    
    Args:
        sketch_image: 涂鸦图像
        style_ratio: 风格比例
        scene_type: 场景类型
        
    Returns:
        重构后的图像
    """
    reconstructor = DreamReconstructor()
    return reconstructor.reconstruct(sketch_image, style_ratio, scene_type)
