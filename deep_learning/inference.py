"""
推理引擎模块
用于加载训练好的模型并进行图像转换
支持风格控制和实时推理
"""

import os
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from deep_learning.models import Generator, AdaINGenerator
from deep_learning.dataset import image_to_tensor, tensor_to_image
from deep_learning.config import InferenceConfig, ModelConfig


@dataclass
class InferenceResult:
    """推理结果"""
    image: Image.Image
    style_ratio: float
    scene_type: Optional[str] = None
    processing_time: float = 0.0
    metadata: Dict = None


class DeepLearningInferenceEngine:
    """
    深度学习推理引擎
    支持Pix2Pix和AdaIN两种模型
    """
    
    def __init__(self,
                 config: Optional[InferenceConfig] = None,
                 model_type: str = 'pix2pix',
                 device: Optional[str] = None):
        """
        初始化推理引擎
        
        Args:
            config: 推理配置
            model_type: 模型类型 ('pix2pix' 或 'adain')
            device: 运行设备
        """
        self.config = config or InferenceConfig()
        self.model_type = model_type
        
        # 设置设备
        if device is None:
            device = self.config.device
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"推理引擎使用设备: {self.device}")
        
        # 模型
        self.generator = None
        self.adain_generator = None
        
        # 模型状态
        self.is_loaded = False
        self.model_path = None
        
        # 缓存
        self.cache = {}
        self.cache_size = self.config.cache_size
        
        # 风格参数
        self.style_min = self.config.style_min
        self.style_max = self.config.style_max
        self.style_default = self.config.style_default
        
        print(f"推理引擎初始化完成 (模型类型: {model_type})")
    
    def load_model(self, 
                   checkpoint_path: Optional[str] = None,
                   model_config: Optional[ModelConfig] = None) -> bool:
        """
        加载训练好的模型
        
        Args:
            checkpoint_path: 检查点路径
            model_config: 模型配置
        
        Returns:
            是否成功加载
        """
        if model_config is None:
            model_config = ModelConfig()
        
        # 确定检查点路径
        if checkpoint_path is None:
            # 尝试从默认位置加载
            if self.config.model_path:
                checkpoint_path = self.config.model_path
            else:
                # 尝试加载latest或best
                latest_path = os.path.join(self.config.checkpoint_dir, 'latest.pth')
                best_path = os.path.join(self.config.checkpoint_dir, 'best.pth')
                
                if os.path.exists(latest_path):
                    checkpoint_path = latest_path
                elif os.path.exists(best_path):
                    checkpoint_path = best_path
                else:
                    print(f"警告: 未找到检查点，将使用模拟模式")
                    return False
        
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            print(f"警告: 检查点不存在: {checkpoint_path}，将使用模拟模式")
            return False
        
        print(f"加载检查点: {checkpoint_path}")
        
        try:
            # 加载检查点
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # 从检查点恢复模型配置
            if 'model_config' in checkpoint:
                saved_config = checkpoint['model_config']
                for key, value in saved_config.items():
                    if hasattr(model_config, key):
                        setattr(model_config, key, value)
            
            # 创建模型
            if self.model_type == 'pix2pix':
                self.generator = Generator(
                    input_channels=model_config.input_channels,
                    output_channels=model_config.output_channels,
                    num_filters=model_config.generator_filters,
                    num_layers=model_config.generator_layers,
                    use_dropout=model_config.use_dropout,
                    dropout_rate=model_config.dropout_rate,
                    use_instance_norm=model_config.use_instance_norm
                ).to(self.device)
                
                # 加载权重
                if 'generator_state_dict' in checkpoint:
                    self.generator.load_state_dict(checkpoint['generator_state_dict'])
                else:
                    self.generator.load_state_dict(checkpoint)
                
                # 设置为评估模式
                self.generator.eval()
                
            elif self.model_type == 'adain':
                self.adain_generator = AdaINGenerator(
                    input_channels=model_config.input_channels,
                    output_channels=model_config.output_channels,
                    style_dim=model_config.adain_style_dim,
                    num_filters=model_config.generator_filters,
                    num_layers=model_config.adain_num_layers
                ).to(self.device)
                
                # 加载权重
                if 'generator_state_dict' in checkpoint:
                    self.adain_generator.load_state_dict(checkpoint['generator_state_dict'])
                
                # 加载风格参数
                if 'style_params' in checkpoint:
                    self.adain_generator.set_style_parameters(checkpoint['style_params'])
                
                # 设置为评估模式
                self.adain_generator.eval()
            
            self.is_loaded = True
            self.model_path = checkpoint_path
            print(f"模型加载成功!")
            
            return True
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False
    
    def _simulate_inference(self,
                            image: Image.Image,
                            style_ratio: float = 0.5,
                            scene_type: Optional[str] = None) -> Image.Image:
        """
        模拟推理（当没有训练好的模型时使用）
        
        Args:
            image: 输入图像
            style_ratio: 风格比例
            scene_type: 场景类型
        
        Returns:
            生成的图像
        """
        # 这是一个简化的模拟版本
        # 在实际项目中，这里应该调用真实的模型推理
        
        # 复制输入图像
        result = image.copy()
        
        # 根据风格比例应用不同的效果
        if style_ratio < 0.3:
            # 现实风格：锐化
            enhancer = ImageEnhance.Sharpness(result)
            result = enhancer.enhance(1.5)
        elif style_ratio > 0.7:
            # 艺术风格：增加饱和度和对比度
            enhancer = ImageEnhance.Color(result)
            result = enhancer.enhance(1.5)
            
            enhancer = ImageEnhance.Contrast(result)
            result = enhancer.enhance(1.3)
        else:
            # 平衡风格
            enhancer = ImageEnhance.Sharpness(result)
            result = enhancer.enhance(1.2)
        
        return result
    
    def infer(self,
              image: Image.Image,
              style_ratio: Optional[float] = None,
              scene_type: Optional[str] = None,
              use_cache: bool = False) -> InferenceResult:
        """
        执行推理
        
        Args:
            image: 输入图像（涂鸦）
            style_ratio: 风格比例 (0.0=现实, 1.0=艺术化)
            scene_type: 场景类型
            use_cache: 是否使用缓存
        
        Returns:
            推理结果
        """
        import time
        start_time = time.time()
        
        # 设置默认风格比例
        if style_ratio is None:
            style_ratio = self.style_default
        
        # 限制风格比例范围
        style_ratio = max(self.style_min, min(self.style_max, style_ratio))
        
        # 检查缓存
        cache_key = None
        if use_cache and self.config.use_cache:
            # 创建缓存键（图像哈希 + 风格比例）
            import hashlib
            image_hash = hashlib.md5(image.tobytes()).hexdigest()
            cache_key = f"{image_hash}_{style_ratio}_{scene_type}"
            
            if cache_key in self.cache:
                print("使用缓存结果")
                return self.cache[cache_key]
        
        # 执行推理
        if self.is_loaded:
            # 使用真实模型
            result_image = self._run_model_inference(image, style_ratio, scene_type)
        else:
            # 使用模拟模式
            result_image = self._simulate_inference(image, style_ratio, scene_type)
        
        # 后处理
        if self.config.use_post_processing:
            result_image = self._post_process(result_image, style_ratio)
        
        # 计算处理时间
        processing_time = time.time() - start_time
        
        # 创建结果
        result = InferenceResult(
            image=result_image,
            style_ratio=style_ratio,
            scene_type=scene_type,
            processing_time=processing_time,
            metadata={
                'model_loaded': self.is_loaded,
                'model_type': self.model_type,
                'device': str(self.device)
            }
        )
        
        # 缓存结果
        if use_cache and self.config.use_cache and cache_key:
            self.cache[cache_key] = result
            # 限制缓存大小
            if len(self.cache) > self.cache_size:
                # 删除最早的缓存项
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
        
        return result
    
    def _run_model_inference(self,
                             image: Image.Image,
                             style_ratio: float,
                             scene_type: Optional[str] = None) -> Image.Image:
        """
        运行真实模型推理
        
        Args:
            image: 输入图像
            style_ratio: 风格比例
            scene_type: 场景类型
        
        Returns:
            生成的图像
        """
        # 预处理
        tensor = image_to_tensor(
            image,
            image_size=self.config.image_size,
            normalize=True
        ).to(self.device)
        
        # 推理
        with torch.no_grad():
            if self.model_type == 'pix2pix' and self.generator is not None:
                output_tensor = self.generator(tensor)
            elif self.model_type == 'adain' and self.adain_generator is not None:
                output_tensor = self.adain_generator(
                    content_image=tensor,
                    style_ratio=style_ratio,
                    use_learned_style=True
                )
            else:
                # 回退到输入
                output_tensor = tensor
        
        # 后处理
        result_image = tensor_to_image(output_tensor, normalize=True)
        
        # 调整大小以匹配输入
        result_image = result_image.resize(image.size, Image.Resampling.LANCZOS)
        
        return result_image
    
    def _post_process(self,
                      image: Image.Image,
                      style_ratio: float) -> Image.Image:
        """
        后处理
        
        Args:
            image: 输入图像
            style_ratio: 风格比例
        
        Returns:
            处理后的图像
        """
        # 锐化
        if self.config.sharpen_amount > 0:
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.0 + self.config.sharpen_amount)
        
        # 根据风格比例调整
        if style_ratio > 0.5:
            # 艺术风格：增加一点饱和度
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.1)
        
        return image
    
    def infer_batch(self,
                   images: List[Image.Image],
                   style_ratios: Optional[List[float]] = None,
                   scene_types: Optional[List[str]] = None) -> List[InferenceResult]:
        """
        批量推理
        
        Args:
            images: 输入图像列表
            style_ratios: 风格比例列表
            scene_types: 场景类型列表
        
        Returns:
            推理结果列表
        """
        results = []
        
        for i, image in enumerate(images):
            style_ratio = style_ratios[i] if style_ratios and i < len(style_ratios) else None
            scene_type = scene_types[i] if scene_types and i < len(scene_types) else None
            
            result = self.infer(image, style_ratio, scene_type)
            results.append(result)
        
        return results
    
    def clear_cache(self):
        """清除缓存"""
        self.cache.clear()
        print("缓存已清除")
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            'model_type': self.model_type,
            'is_loaded': self.is_loaded,
            'model_path': self.model_path,
            'device': str(self.device),
            'style_range': (self.style_min, self.style_max),
            'cache_size': len(self.cache),
            'max_cache_size': self.cache_size
        }


class StyleInterpolator:
    """
    风格插值器
    用于在不同风格之间进行平滑插值
    """
    
    def __init__(self,
                 style_references: Optional[Dict[str, Image.Image]] = None):
        """
        初始化风格插值器
        
        Args:
            style_references: 风格参考图像字典
        """
        self.style_references = style_references or {}
        
        # 默认风格参数（用于没有参考图像时）
        self.style_params = {
            'realistic': {'saturation': 1.0, 'contrast': 1.0, 'sharpness': 1.5},
            'impressionist': {'saturation': 1.3, 'contrast': 1.1, 'sharpness': 0.8},
            'vangogh': {'saturation': 1.8, 'contrast': 1.3, 'sharpness': 1.0},
            'watercolor': {'saturation': 1.2, 'contrast': 0.9, 'sharpness': 0.7},
            'oil_painting': {'saturation': 1.5, 'contrast': 1.2, 'sharpness': 0.9},
        }
    
    def interpolate(self,
                    image: Image.Image,
                    style_ratio: float,
                    style1: str = 'realistic',
                    style2: str = 'vangogh') -> Image.Image:
        """
        在两种风格之间插值
        
        Args:
            image: 输入图像
            style_ratio: 插值比例 (0.0=style1, 1.0=style2)
            style1: 第一种风格
            style2: 第二种风格
        
        Returns:
            插值后的图像
        """
        # 获取风格参数
        params1 = self.style_params.get(style1, self.style_params['realistic'])
        params2 = self.style_params.get(style2, self.style_params['vangogh'])
        
        # 插值参数
        interpolated_params = {}
        for key in params1:
            interpolated_params[key] = params1[key] * (1 - style_ratio) + params2[key] * style_ratio
        
        # 应用参数
        result = image.copy()
        
        # 饱和度
        if interpolated_params['saturation'] != 1.0:
            enhancer = ImageEnhance.Color(result)
            result = enhancer.enhance(interpolated_params['saturation'])
        
        # 对比度
        if interpolated_params['contrast'] != 1.0:
            enhancer = ImageEnhance.Contrast(result)
            result = enhancer.enhance(interpolated_params['contrast'])
        
        # 锐度
        if interpolated_params['sharpness'] != 1.0:
            enhancer = ImageEnhance.Sharpness(result)
            result = enhancer.enhance(interpolated_params['sharpness'])
        
        return result
    
    def add_style_reference(self, name: str, image: Image.Image):
        """
        添加风格参考图像
        
        Args:
            name: 风格名称
            image: 参考图像
        """
        self.style_references[name] = image
        print(f"已添加风格参考: {name}")
    
    def list_available_styles(self) -> List[str]:
        """
        列出可用的风格
        
        Returns:
            风格名称列表
        """
        return list(self.style_params.keys())


def create_inference_engine(model_type: str = 'pix2pix',
                             checkpoint_path: Optional[str] = None,
                             device: str = 'cuda') -> DeepLearningInferenceEngine:
    """
    便捷函数：创建推理引擎
    
    Args:
        model_type: 模型类型
        checkpoint_path: 检查点路径
        device: 设备
    
    Returns:
        推理引擎实例
    """
    config = InferenceConfig(device=device)
    
    engine = DeepLearningInferenceEngine(
        config=config,
        model_type=model_type,
        device=device
    )
    
    if checkpoint_path:
        engine.load_model(checkpoint_path)
    
    return engine


# 全局推理引擎实例（用于API调用）
_global_engine: Optional[DeepLearningInferenceEngine] = None


def get_global_engine() -> DeepLearningInferenceEngine:
    """
    获取全局推理引擎实例
    
    Returns:
        推理引擎
    """
    global _global_engine
    
    if _global_engine is None:
        _global_engine = DeepLearningInferenceEngine(
            model_type='pix2pix'
        )
        # 尝试加载模型
        _global_engine.load_model()
    
    return _global_engine
