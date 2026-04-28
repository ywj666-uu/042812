"""
风格插值器模块
不依赖 PyTorch，可在任何环境下运行
用于在不同风格之间进行平滑插值
"""

from typing import Optional, Tuple, Dict, List
from PIL import Image, ImageEnhance, ImageFilter


class StyleInterpolator:
    """
    风格插值器
    用于在不同风格之间进行平滑插值
    不依赖 PyTorch，可在任何环境下运行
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
        # 这些参数控制图像的视觉效果：
        # - saturation: 饱和度（越高越鲜艳）
        # - contrast: 对比度（越高明暗对比越强）
        # - sharpness: 锐度（越高边缘越清晰）
        # - brightness: 亮度（越高越亮）
        self.style_params = {
            # 写实风格：自然、平衡的参数
            'realistic': {
                'saturation': 1.0,
                'contrast': 1.0,
                'sharpness': 1.5,
                'brightness': 1.0
            },
            # 印象派风格：稍微提高饱和度，降低锐度
            'impressionist': {
                'saturation': 1.3,
                'contrast': 1.1,
                'sharpness': 0.8,
                'brightness': 1.05
            },
            # 梵高风格：高饱和度、高对比度（模拟梵高的笔触风格）
            'vangogh': {
                'saturation': 1.8,
                'contrast': 1.3,
                'sharpness': 1.0,
                'brightness': 1.1
            },
            # 水彩风格：中等饱和度，低锐度（模拟水彩效果）
            'watercolor': {
                'saturation': 1.2,
                'contrast': 0.9,
                'sharpness': 0.7,
                'brightness': 1.02
            },
            # 油画风格：高饱和度，中等锐度（模拟油画质感）
            'oil_painting': {
                'saturation': 1.5,
                'contrast': 1.2,
                'sharpness': 0.9,
                'brightness': 1.0
            },
            # 素描风格：低饱和度，高锐度（模拟素描效果）
            'sketch': {
                'saturation': 0.0,
                'contrast': 1.5,
                'sharpness': 2.0,
                'brightness': 1.0
            },
            # 复古风格：低饱和度，中等对比度（模拟复古照片）
            'vintage': {
                'saturation': 0.6,
                'contrast': 1.1,
                'sharpness': 0.8,
                'brightness': 0.95
            },
            # 高动态范围风格：高对比度，高饱和度
            'hdr': {
                'saturation': 1.4,
                'contrast': 1.4,
                'sharpness': 1.8,
                'brightness': 1.05
            },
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
        # 确保比例在 [0, 1] 范围内
        style_ratio = max(0.0, min(1.0, style_ratio))
        
        # 获取风格参数（如果风格不存在，使用默认值）
        params1 = self.style_params.get(style1, self.style_params['realistic'])
        params2 = self.style_params.get(style2, self.style_params['vangogh'])
        
        # 线性插值参数
        interpolated_params = {}
        for key in params1:
            interpolated_params[key] = params1[key] * (1 - style_ratio) + params2[key] * style_ratio
        
        # 应用参数到图像
        result = image.copy()
        
        # 调整亮度
        if interpolated_params['brightness'] != 1.0:
            enhancer = ImageEnhance.Brightness(result)
            result = enhancer.enhance(interpolated_params['brightness'])
        
        # 调整饱和度
        if interpolated_params['saturation'] != 1.0:
            enhancer = ImageEnhance.Color(result)
            result = enhancer.enhance(interpolated_params['saturation'])
        
        # 调整对比度
        if interpolated_params['contrast'] != 1.0:
            enhancer = ImageEnhance.Contrast(result)
            result = enhancer.enhance(interpolated_params['contrast'])
        
        # 调整锐度
        if interpolated_params['sharpness'] != 1.0:
            enhancer = ImageEnhance.Sharpness(result)
            result = enhancer.enhance(interpolated_params['sharpness'])
        
        return result
    
    def apply_style(self,
                    image: Image.Image,
                    style_name: str) -> Image.Image:
        """
        应用指定风格
        
        Args:
            image: 输入图像
            style_name: 风格名称
        
        Returns:
            风格化后的图像
        """
        return self.interpolate(image, style_ratio=1.0, style2=style_name)
    
    def get_style_params(self, style_name: str) -> Dict[str, float]:
        """
        获取指定风格的参数
        
        Args:
            style_name: 风格名称
        
        Returns:
            风格参数字典
        """
        return self.style_params.get(style_name, self.style_params['realistic'])
    
    def list_available_styles(self) -> List[str]:
        """
        列出所有可用的风格
        
        Returns:
            风格名称列表
        """
        return list(self.style_params.keys())
    
    def add_style_reference(self, name: str, image: Image.Image):
        """
        添加风格参考图像
        
        Args:
            name: 风格名称
            image: 参考图像
        """
        self.style_references[name] = image
        print(f"已添加风格参考: {name}")
    
    def interpolate_with_reference(self,
                                    image: Image.Image,
                                    style_ratio: float,
                                    style1: str = 'realistic',
                                    style2: str = 'vangogh') -> Image.Image:
        """
        使用参考图像进行风格插值（如果有参考图像）
        
        Args:
            image: 输入图像
            style_ratio: 插值比例
            style1: 第一种风格
            style2: 第二种风格
        
        Returns:
            插值后的图像
        """
        # 如果两种风格都有参考图像，可以使用更高级的混合
        if style1 in self.style_references and style2 in self.style_references:
            # 这里可以实现基于像素的混合
            # 简化版本：先应用参数插值
            return self.interpolate(image, style_ratio, style1, style2)
        
        # 否则使用参数插值
        return self.interpolate(image, style_ratio, style1, style2)
