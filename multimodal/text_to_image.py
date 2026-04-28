"""
多模态意图补全模块
允许通过自然语言提示词（如"赛博朋克"）联合涂鸦语义自动填充画面细节

核心功能：
1. 文本提示词编码
2. 多模态融合（文本 + 图像）
3. 风格和内容补全
4. 条件生成控制
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PromptStyle(Enum):
    """提示词风格枚举"""
    REALISTIC = "realistic"           # 写实
    PAINTING = "painting"             # 绘画
    ANIME = "anime"                   # 动漫
    CYBERPUNK = "cyberpunk"           # 赛博朋克
    WATERCOLOR = "watercolor"         # 水彩
    OIL_PAINTING = "oil_painting"     # 油画
    FANTASY = "fantasy"               # 奇幻
    SCI_FI = "sci_fi"                 # 科幻
    NOIR = "noir"                     # 黑色电影风格
    VINTAGE = "vintage"               # 复古
    MINIMALIST = "minimalist"         # 极简
    SURREAL = "surreal"               # 超现实


@dataclass
class TextPrompt:
    """文本提示词数据类"""
    text: str
    style: Optional[PromptStyle] = None
    negative_text: str = ""
    weight: float = 1.0
    attributes: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """解析提示词属性"""
        self.attributes = self._extract_attributes()
    
    def _extract_attributes(self) -> Dict:
        """从文本中提取属性"""
        attributes = {}
        
        # 检测常见关键词
        keywords = {
            '时间': ['早晨', '下午', '傍晚', '黄昏', '夜晚', '黎明', '正午'],
            '天气': ['晴天', '雨天', '雪天', '雾天', '阴天', '暴风雨', '多云'],
            '季节': ['春天', '夏天', '秋天', '冬天', '春季', '夏季', '秋季', '冬季'],
            '氛围': ['神秘', '浪漫', '恐怖', '温馨', '紧张', '宁静', '欢乐', '忧郁'],
            '视角': ['俯视', '仰视', '平视', '广角', '特写', '全景'],
        }
        
        # 英文关键词
        en_keywords = {
            'time': ['morning', 'afternoon', 'evening', 'dawn', 'dusk', 'night', 'noon'],
            'weather': ['sunny', 'rainy', 'snowy', 'foggy', 'cloudy', 'storm'],
            'season': ['spring', 'summer', 'autumn', 'winter', 'fall'],
            'atmosphere': ['mysterious', 'romantic', 'scary', 'peaceful', 'tense', 'happy', 'sad'],
            'view': ['birdview', 'topview', 'lowangle', 'wide', 'closeup', 'panoramic'],
        }
        
        # 检查中文关键词
        for category, words in keywords.items():
            for word in words:
                if word in self.text:
                    attributes[category] = word
                    break
        
        # 检查英文关键词
        text_lower = self.text.lower()
        for category, words in en_keywords.items():
            for word in words:
                if word in text_lower:
                    attributes[category] = word
                    break
        
        # 检测风格关键词
        style_keywords = {
            '赛博朋克': PromptStyle.CYBERPUNK,
            'cyberpunk': PromptStyle.CYBERPUNK,
            '水彩': PromptStyle.WATERCOLOR,
            'watercolor': PromptStyle.WATERCOLOR,
            '油画': PromptStyle.OIL_PAINTING,
            'oil painting': PromptStyle.OIL_PAINTING,
            '动漫': PromptStyle.ANIME,
            'anime': PromptStyle.ANIME,
            '奇幻': PromptStyle.FANTASY,
            'fantasy': PromptStyle.FANTASY,
            '科幻': PromptStyle.SCI_FI,
            'sci-fi': PromptStyle.SCI_FI,
            '复古': PromptStyle.VINTAGE,
            'vintage': PromptStyle.VINTAGE,
            '超现实': PromptStyle.SURREAL,
            'surreal': PromptStyle.SURREAL,
        }
        
        for keyword, style in style_keywords.items():
            if keyword.lower() in text_lower:
                attributes['detected_style'] = style
                if self.style is None:
                    self.style = style
                break
        
        return attributes


@dataclass
class MultimodalResult:
    """多模态补全结果"""
    image: Image.Image
    prompt: TextPrompt
    style_applied: PromptStyle
    modification_mask: Optional[np.ndarray] = None
    metadata: Dict = field(default_factory=dict)


class PromptEncoder:
    """提示词编码器（基于规则和关键词）"""
    
    def __init__(self):
        # 风格到视觉参数的映射
        self.style_visual_map = {
            PromptStyle.REALISTIC: {
                'style_ratio': 0.0,
                'saturation': 1.0,
                'contrast': 1.0,
                'sharpness': 1.5,
                'description': '摄影级写实风格',
            },
            PromptStyle.PAINTING: {
                'style_ratio': 0.5,
                'saturation': 1.2,
                'contrast': 1.1,
                'sharpness': 0.9,
                'description': '绘画风格',
            },
            PromptStyle.ANIME: {
                'style_ratio': 0.7,
                'saturation': 1.5,
                'contrast': 1.2,
                'sharpness': 1.3,
                'description': '动漫风格',
            },
            PromptStyle.CYBERPUNK: {
                'style_ratio': 0.8,
                'saturation': 1.6,
                'contrast': 1.4,
                'sharpness': 1.2,
                'color_shift': 'neon',
                'description': '赛博朋克风格 - 霓虹色彩、高对比',
            },
            PromptStyle.WATERCOLOR: {
                'style_ratio': 0.4,
                'saturation': 1.1,
                'contrast': 0.9,
                'sharpness': 0.7,
                'description': '水彩风格 - 柔和过渡、低锐度',
            },
            PromptStyle.OIL_PAINTING: {
                'style_ratio': 0.6,
                'saturation': 1.4,
                'contrast': 1.2,
                'sharpness': 0.8,
                'description': '油画风格 - 丰富色彩、笔触质感',
            },
            PromptStyle.FANTASY: {
                'style_ratio': 0.7,
                'saturation': 1.5,
                'contrast': 1.3,
                'sharpness': 1.1,
                'description': '奇幻风格 - 梦幻色彩、魔法氛围',
            },
            PromptStyle.SCI_FI: {
                'style_ratio': 0.6,
                'saturation': 1.3,
                'contrast': 1.3,
                'sharpness': 1.3,
                'description': '科幻风格 - 未来感、科技感',
            },
            PromptStyle.NOIR: {
                'style_ratio': 0.5,
                'saturation': 0.3,
                'contrast': 1.5,
                'sharpness': 1.0,
                'description': '黑色电影风格 - 高对比、低饱和',
            },
            PromptStyle.VINTAGE: {
                'style_ratio': 0.3,
                'saturation': 0.7,
                'contrast': 1.1,
                'sharpness': 0.9,
                'warmth': 0.2,
                'description': '复古风格 - 怀旧色调、柔和',
            },
            PromptStyle.MINIMALIST: {
                'style_ratio': 0.2,
                'saturation': 0.9,
                'contrast': 0.9,
                'sharpness': 1.0,
                'description': '极简风格 - 简洁、干净',
            },
            PromptStyle.SURREAL: {
                'style_ratio': 0.9,
                'saturation': 1.7,
                'contrast': 1.4,
                'sharpness': 1.0,
                'description': '超现实风格 - 梦幻、非现实',
            },
        }
        
        # 默认参数
        self.default_params = {
            'style_ratio': 0.5,
            'saturation': 1.0,
            'contrast': 1.0,
            'sharpness': 1.0,
        }
    
    def encode(self, prompt: TextPrompt) -> Dict:
        """
        编码提示词
        
        Args:
            prompt: 文本提示词
        
        Returns:
            编码后的参数
        """
        # 获取基础风格参数
        if prompt.style and prompt.style in self.style_visual_map:
            params = self.style_visual_map[prompt.style].copy()
        else:
            params = self.default_params.copy()
        
        # 应用权重
        params['weight'] = prompt.weight
        
        # 添加解析的属性
        params['attributes'] = prompt.attributes.copy()
        params['original_text'] = prompt.text
        params['negative_text'] = prompt.negative_text
        
        # 处理否定提示词
        if prompt.negative_text:
            params['negative_adjustments'] = self._process_negative_prompt(prompt.negative_text)
        
        return params
    
    def _process_negative_prompt(self, negative_text: str) -> Dict:
        """
        处理否定提示词
        
        Args:
            negative_text: 否定提示词
        
        Returns:
            调整参数
        """
        adjustments = {}
        
        negative_lower = negative_text.lower()
        
        # 常见否定关键词
        neg_keywords = {
            'blurry': {'sharpness': 1.5},
            'blur': {'sharpness': 1.5},
            '模糊': {'sharpness': 1.5},
            'dark': {'brightness': 1.2},
            '昏暗': {'brightness': 1.2},
            'dull': {'saturation': 1.3},
            '暗淡': {'saturation': 1.3},
            'low contrast': {'contrast': 1.2},
            '低对比': {'contrast': 1.2},
        }
        
        for keyword, adj in neg_keywords.items():
            if keyword in negative_lower:
                for key, value in adj.items():
                    adjustments[key] = value
        
        return adjustments
    
    def get_style_params(self, style: PromptStyle) -> Dict:
        """
        获取指定风格的参数
        
        Args:
            style: 风格类型
        
        Returns:
            视觉参数字典
        """
        return self.style_visual_map.get(style, self.default_params).copy()
    
    def list_available_styles(self) -> List[Dict]:
        """
        列出所有可用风格
        
        Returns:
            风格列表
        """
        return [
            {
                'style': style.value,
                'name': style.name.replace('_', ' ').title(),
                'description': self.style_visual_map[style]['description'],
                'params': {k: v for k, v in self.style_visual_map[style].items() if k != 'description'}
            }
            for style in PromptStyle
        ]


class PromptConditionedGenerator:
    """提示词条件生成器"""
    
    def __init__(self):
        self.encoder = PromptEncoder()
        
        # 场景类型到默认风格的映射
        self.scene_style_map = {
            'mountain': PromptStyle.REALISTIC,
            'ocean': PromptStyle.REALISTIC,
            'forest': PromptStyle.REALISTIC,
            'sunset': PromptStyle.PAINTING,
            'night': PromptStyle.NOIR,
        }
    
    def parse_prompt(self, text: str, negative_text: str = "") -> TextPrompt:
        """
        解析文本提示词
        
        Args:
            text: 提示词文本
            negative_text: 否定提示词
        
        Returns:
            TextPrompt 对象
        """
        return TextPrompt(
            text=text,
            negative_text=negative_text,
            weight=1.0
        )
    
    def apply_style_to_image(self,
                             image: Image.Image,
                             prompt: TextPrompt,
                             style_ratio_override: float = None) -> Image.Image:
        """
        将提示词风格应用到图像
        
        Args:
            image: 输入图像
            prompt: 文本提示词
            style_ratio_override: 覆盖风格比例
        
        Returns:
            处理后的图像
        """
        # 编码提示词
        params = self.encoder.encode(prompt)
        
        # 应用风格比例覆盖
        if style_ratio_override is not None:
            params['style_ratio'] = style_ratio_override
        
        result = image.copy()
        
        # 调整饱和度
        saturation = params.get('saturation', 1.0)
        if saturation != 1.0:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Color(result)
            result = enhancer.enhance(saturation)
        
        # 调整对比度
        contrast = params.get('contrast', 1.0)
        if contrast != 1.0:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(result)
            result = enhancer.enhance(contrast)
        
        # 调整锐度
        sharpness = params.get('sharpness', 1.0)
        if sharpness != 1.0:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Sharpness(result)
            result = enhancer.enhance(sharpness)
        
        # 应用特殊效果
        if 'color_shift' in params:
            if params['color_shift'] == 'neon':
                result = self._apply_neon_effect(result)
        
        if 'warmth' in params:
            warmth = params['warmth']
            result = self._apply_warmth_effect(result, warmth)
        
        return result
    
    def _apply_neon_effect(self, image: Image.Image) -> Image.Image:
        """
        应用霓虹效果（赛博朋克风格）
        
        Args:
            image: 输入图像
        
        Returns:
            处理后的图像
        """
        import numpy as np
        
        arr = np.array(image).astype(np.float32)
        
        # 分离RGB通道
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        
        # 增强蓝紫色调
        r = r * 0.9
        g = g * 0.95
        b = b * 1.2
        
        # 重新组合
        arr[..., 0] = np.clip(r, 0, 255)
        arr[..., 1] = np.clip(g, 0, 255)
        arr[..., 2] = np.clip(b, 0, 255)
        
        return Image.fromarray(arr.astype(np.uint8))
    
    def _apply_warmth_effect(self, image: Image.Image, warmth: float) -> Image.Image:
        """
        应用暖色调效果
        
        Args:
            image: 输入图像
            warmth: 暖度参数 (-1.0 ~ 1.0)
        
        Returns:
            处理后的图像
        """
        import numpy as np
        
        arr = np.array(image).astype(np.float32)
        
        # 调整色温
        if warmth > 0:
            # 变暖：增强红色和绿色，减少蓝色
            arr[..., 0] = np.clip(arr[..., 0] + warmth * 30, 0, 255)
            arr[..., 1] = np.clip(arr[..., 1] + warmth * 15, 0, 255)
            arr[..., 2] = np.clip(arr[..., 2] - warmth * 20, 0, 255)
        else:
            # 变冷：增强蓝色，减少红色
            arr[..., 0] = np.clip(arr[..., 0] + warmth * 30, 0, 255)
            arr[..., 1] = np.clip(arr[..., 1] + warmth * 10, 0, 255)
            arr[..., 2] = np.clip(arr[..., 2] - warmth * 25, 0, 255)
        
        return Image.fromarray(arr.astype(np.uint8))
    
    def generate_completion_prompt(self,
                                    sketch_features: Dict,
                                    base_prompt: str = "") -> str:
        """
        根据涂鸦特征生成补全提示词
        
        Args:
            sketch_features: 涂鸦特征
            base_prompt: 基础提示词
        
        Returns:
            生成的提示词
        """
        prompt_parts = []
        
        if base_prompt:
            prompt_parts.append(base_prompt)
        
        # 根据场景类型添加
        scene_type = sketch_features.get('scene_type', '')
        scene_keywords = {
            'mountain': ['山脉', '山峰', '山顶', '山景'],
            'ocean': ['海洋', '大海', '海浪', '海景'],
            'forest': ['森林', '树林', '树木', '树海'],
            'sunset': ['日落', '黄昏', '夕阳'],
            'night': ['夜景', '夜晚', '星空'],
        }
        
        if scene_type in scene_keywords:
            # 可以根据需要添加场景关键词
            pass
        
        # 根据颜色特征添加
        colors = sketch_features.get('colors', {})
        if colors:
            dominant_color = max(colors.items(), key=lambda x: x[1])[0] if colors else None
            if dominant_color:
                # 可以根据主色调添加描述
                pass
        
        # 组合
        if prompt_parts:
            return ', '.join(prompt_parts)
        
        return base_prompt or '风景'


class MultimodalIntentCompleter:
    """
    多模态意图补全器 - 主接口类
    
    联合文本提示词和涂鸦语义自动补全画面细节
    """
    
    def __init__(self):
        self.prompt_generator = PromptConditionedGenerator()
        self.encoder = PromptEncoder()
        
        # 缓存的解析结果
        self._cached_prompts: Dict[str, TextPrompt] = {}
    
    def complete(self,
                 image: Image.Image,
                 prompt_text: str,
                 negative_prompt: str = "",
                 scene_type: str = None,
                 sketch_features: Dict = None) -> MultimodalResult:
        """
        执行多模态补全
        
        Args:
            image: 输入图像
            prompt_text: 提示词文本
            negative_prompt: 否定提示词
            scene_type: 场景类型
            sketch_features: 涂鸦特征
        
        Returns:
            MultimodalResult 对象
        """
        # 解析提示词
        prompt = self._parse_or_cache(prompt_text, negative_prompt)
        
        # 获取风格
        style = prompt.style
        if style is None and scene_type:
            # 使用场景的默认风格
            style = self.prompt_generator.scene_style_map.get(scene_type, PromptStyle.REALISTIC)
            prompt.style = style
        
        # 如果有涂鸦特征，增强提示词
        if sketch_features:
            enhanced_prompt = self.prompt_generator.generate_completion_prompt(
                sketch_features, prompt.text
            )
            prompt.text = enhanced_prompt
        
        # 应用风格到图像
        result_image = self.prompt_generator.apply_style_to_image(image, prompt)
        
        return MultimodalResult(
            image=result_image,
            prompt=prompt,
            style_applied=style or PromptStyle.REALISTIC,
            metadata={
                'style_params': self.encoder.encode(prompt),
                'scene_type': scene_type,
            }
        )
    
    def _parse_or_cache(self, text: str, negative_text: str) -> TextPrompt:
        """
        解析或从缓存获取提示词
        
        Args:
            text: 提示词文本
            negative_text: 否定提示词
        
        Returns:
            TextPrompt 对象
        """
        cache_key = f"{text}|||{negative_text}"
        
        if cache_key in self._cached_prompts:
            return self._cached_prompts[cache_key]
        
        prompt = self.prompt_generator.parse_prompt(text, negative_text)
        self._cached_prompts[cache_key] = prompt
        
        # 限制缓存大小
        if len(self._cached_prompts) > 100:
            # 清空一半缓存
            keys = list(self._cached_prompts.keys())[:50]
            for key in keys:
                del self._cached_prompts[key]
        
        return prompt
    
    def list_preset_styles(self) -> List[Dict]:
        """
        列出预设风格
        
        Returns:
            风格列表
        """
        return self.encoder.list_available_styles()
    
    def get_style_info(self, style_name: str) -> Dict:
        """
        获取指定风格的信息
        
        Args:
            style_name: 风格名称或值
        
        Returns:
            风格信息
        """
        # 尝试根据名称或值查找
        for style in PromptStyle:
            if style.value == style_name or style.name.lower() == style_name.lower():
                params = self.encoder.get_style_params(style)
                return {
                    'style': style.value,
                    'name': style.name.replace('_', ' ').title(),
                    'params': params,
                }
        
        return {
            'style': 'unknown',
            'name': 'Unknown',
            'params': self.encoder.default_params,
        }
    
    def analyze_prompt(self, text: str) -> Dict:
        """
        分析提示词
        
        Args:
            text: 提示词文本
        
        Returns:
            分析结果
        """
        prompt = self.prompt_generator.parse_prompt(text)
        params = self.encoder.encode(prompt)
        
        return {
            'original_text': text,
            'detected_style': prompt.style.value if prompt.style else None,
            'attributes': prompt.attributes,
            'params': params,
        }


# 便捷函数
def apply_style_prompt(image: Image.Image,
                        prompt_text: str,
                        negative_prompt: str = "") -> Image.Image:
    """
    便捷函数：应用风格提示词
    
    Args:
        image: 输入图像
        prompt_text: 提示词
        negative_prompt: 否定提示词
    
    Returns:
        处理后的图像
    """
    completer = MultimodalIntentCompleter()
    result = completer.complete(image, prompt_text, negative_prompt)
    return result.image


def get_style_from_prompt(prompt_text: str) -> Optional[PromptStyle]:
    """
    便捷函数：从提示词中检测风格
    
    Args:
        prompt_text: 提示词文本
    
    Returns:
        检测到的风格
    """
    completer = MultimodalIntentCompleter()
    analysis = completer.analyze_prompt(prompt_text)
    style_str = analysis.get('detected_style')
    
    if style_str:
        for style in PromptStyle:
            if style.value == style_str:
                return style
    
    return None
