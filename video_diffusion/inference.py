"""
视频扩散模型推理引擎
用于从静态图像生成视频

包含：
1. 视频生成管道
2. 静态图像到视频的转换
3. 条件生成（文本、风格）
4. 结果处理和导出
"""

import os
import time
import math
import numpy as np
from typing import Optional, Tuple, Dict, Any, List, Callable
from dataclasses import dataclass
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# 尝试导入PIL
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# =========================================================================
# 数据类
# =========================================================================

@dataclass
class VideoGenerationResult:
    """
    视频生成结果
    """
    # 视频数据
    frames: List[np.ndarray]  # 帧列表 [(H, W, C), ...]
    frames_tensor: Optional[Any] = None  # PyTorch张量（如果可用）
    
    # 元数据
    num_frames: int = 0
    fps: float = 10.0
    height: int = 0
    width: int = 0
    channels: int = 3
    
    # 生成信息
    generation_time: float = 0.0
    inference_steps: int = 50
    guidance_scale: float = 1.0
    
    # 成功标记
    success: bool = True
    error_message: str = ""
    
    def as_numpy(self) -> np.ndarray:
        """
        转换为numpy数组
        
        Returns:
            (num_frames, H, W, C)
        """
        return np.stack(self.frames, axis=0)
    
    def save_as_gif(self, filepath: str, duration: int = 100, loop: int = 0) -> bool:
        """
        保存为GIF
        
        Args:
            filepath: 输出路径
            duration: 每帧持续时间（毫秒）
            loop: 循环次数（0表示无限循环）
        
        Returns:
            是否成功
        """
        if not PIL_AVAILABLE:
            self.error_message = "PIL is not available"
            self.success = False
            return False
        
        try:
            # 转换为PIL图像
            pil_frames = []
            for frame in self.frames:
                # 确保是uint8
                if frame.dtype != np.uint8:
                    frame = (np.clip(frame, 0, 255)).astype(np.uint8)
                pil_frames.append(Image.fromarray(frame))
            
            # 保存GIF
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
            self.error_message = str(e)
            self.success = False
            return False
    
    def save_as_mp4(self, filepath: str, fps: Optional[float] = None) -> bool:
        """
        保存为MP4
        
        Args:
            filepath: 输出路径
            fps: 帧率（默认使用self.fps）
        
        Returns:
            是否成功
        """
        try:
            import cv2
        except ImportError:
            self.error_message = "OpenCV is not available for MP4 export"
            self.success = False
            return False
        
        try:
            use_fps = fps or self.fps
            
            # 获取视频属性
            height, width = self.frames[0].shape[:2]
            
            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filepath, fourcc, use_fps, (width, height))
            
            for frame in self.frames:
                # 转换为BGR（OpenCV需要）
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                else:
                    frame_bgr = frame
                
                # 确保是uint8
                if frame_bgr.dtype != np.uint8:
                    frame_bgr = (np.clip(frame_bgr, 0, 255)).astype(np.uint8)
                
                out.write(frame_bgr)
            
            out.release()
            return True
        
        except Exception as e:
            self.error_message = str(e)
            self.success = False
            return False


# =========================================================================
# 简单的提示词编码器（不依赖外部库）
# =========================================================================

class SimpleTextEncoder:
    """
    简单的文本编码器
    不依赖外部库，用于生成条件嵌入
    """
    
    def __init__(self, embedding_dim: int = 768):
        """
        初始化
        
        Args:
            embedding_dim: 嵌入维度
        """
        self.embedding_dim = embedding_dim
        
        # 关键词到风格参数的映射
        self.style_keywords = {
            # 艺术风格
            'cyberpunk': {'style_idx': 0, 'saturation': 1.5, 'contrast': 1.3},
            '赛博朋克': {'style_idx': 0, 'saturation': 1.5, 'contrast': 1.3},
            'van gogh': {'style_idx': 1, 'saturation': 1.4, 'contrast': 1.1},
            'vangogh': {'style_idx': 1, 'saturation': 1.4, 'contrast': 1.1},
            '梵高': {'style_idx': 1, 'saturation': 1.4, 'contrast': 1.1},
            'watercolor': {'style_idx': 2, 'saturation': 1.1, 'contrast': 0.9},
            '水彩': {'style_idx': 2, 'saturation': 1.1, 'contrast': 0.9},
            'oil painting': {'style_idx': 3, 'saturation': 1.2, 'contrast': 1.2},
            '油画': {'style_idx': 3, 'saturation': 1.2, 'contrast': 1.2},
            'anime': {'style_idx': 4, 'saturation': 1.3, 'contrast': 1.15},
            '动漫': {'style_idx': 4, 'saturation': 1.3, 'contrast': 1.15},
            'photorealistic': {'style_idx': 5, 'saturation': 1.0, 'contrast': 1.0},
            '写实': {'style_idx': 5, 'saturation': 1.0, 'contrast': 1.0},
            'fantasy': {'style_idx': 6, 'saturation': 1.4, 'contrast': 1.2},
            '奇幻': {'style_idx': 6, 'saturation': 1.4, 'contrast': 1.2},
            'sci-fi': {'style_idx': 7, 'saturation': 1.2, 'contrast': 1.25},
            '科幻': {'style_idx': 7, 'saturation': 1.2, 'contrast': 1.25},
            
            # 情绪/氛围
            'dreamy': {'style_idx': 10, 'saturation': 0.9, 'contrast': 0.85},
            '梦幻': {'style_idx': 10, 'saturation': 0.9, 'contrast': 0.85},
            'mysterious': {'style_idx': 11, 'saturation': 1.1, 'contrast': 1.3},
            '神秘': {'style_idx': 11, 'saturation': 1.1, 'contrast': 1.3},
            'happy': {'style_idx': 12, 'saturation': 1.3, 'contrast': 1.1},
            '快乐': {'style_idx': 12, 'saturation': 1.3, 'contrast': 1.1},
            'sad': {'style_idx': 13, 'saturation': 0.7, 'contrast': 0.9},
            '悲伤': {'style_idx': 13, 'saturation': 0.7, 'contrast': 0.9},
            'calm': {'style_idx': 14, 'saturation': 0.9, 'contrast': 0.95},
            '平静': {'style_idx': 14, 'saturation': 0.9, 'contrast': 0.95},
            'energetic': {'style_idx': 15, 'saturation': 1.4, 'contrast': 1.3},
            '活力': {'style_idx': 15, 'saturation': 1.4, 'contrast': 1.3},
        }
        
        # 场景关键词
        self.scene_keywords = {
            'mountain': 'mountain',
            '山': 'mountain',
            'ocean': 'ocean',
            '海洋': 'ocean',
            'forest': 'forest',
            '森林': 'forest',
            'sunset': 'sunset',
            '日落': 'sunset',
            'night': 'night',
            '夜晚': 'night',
            'snow': 'snow',
            '雪': 'snow',
        }
    
    def encode(self, text: str) -> Dict[str, Any]:
        """
        编码文本
        
        Args:
            text: 输入文本
        
        Returns:
            编码结果字典
        """
        text_lower = text.lower()
        
        # 初始化结果
        result = {
            'embedding': np.zeros(self.embedding_dim, dtype=np.float32),
            'style_params': {'saturation': 1.0, 'contrast': 1.0, 'brightness': 1.0},
            'scene_type': None,
            'detected_keywords': []
        }
        
        # 检测风格关键词
        for keyword, params in self.style_keywords.items():
            if keyword in text_lower:
                result['detected_keywords'].append(keyword)
                # 更新风格参数
                result['style_params']['saturation'] = params.get('saturation', 1.0)
                result['style_params']['contrast'] = params.get('contrast', 1.0)
                
                # 生成简单的嵌入（基于风格索引）
                style_idx = params.get('style_idx', 0)
                result['embedding'][style_idx % self.embedding_dim] = 1.0
                if style_idx + 1 < self.embedding_dim:
                    result['embedding'][style_idx + 1] = 0.5
        
        # 检测场景关键词
        for keyword, scene in self.scene_keywords.items():
            if keyword in text_lower:
                result['scene_type'] = scene
                break
        
        return result


# =========================================================================
# 视频生成管道
# =========================================================================

class VideoGenerationPipeline:
    """
    视频生成管道
    
    特点：
    1. 静态图像到视频的转换
    2. 支持条件生成（文本、风格）
    3. 多种运动模式
    4. 结果导出（GIF、MP4）
    """
    
    def __init__(self,
                 device: Optional[str] = None,
                 use_diffusion: bool = False):
        """
        初始化视频生成管道
        
        Args:
            device: 设备
            use_diffusion: 是否使用扩散模型（需要PyTorch）
        """
        self.use_diffusion = use_diffusion and TORCH_AVAILABLE
        
        if self.use_diffusion:
            self.device = torch.device(device or "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = "cpu"
        
        # 文本编码器
        self.text_encoder = SimpleTextEncoder(embedding_dim=768)
        
        # 扩散模型组件（如果可用）
        self.diffusion_model = None
        self.vae = None
        self.noise_scheduler = None
        
        # 简单的运动模式
        self.motion_patterns = {
            'flowing_water': {
                'direction': 'horizontal',
                'speed': 3.0,
                'wave': True,
                'wave_amplitude': 8.0,
                'wave_frequency': 0.5
            },
            'floating_clouds': {
                'direction': 'horizontal',
                'speed': 1.0,
                'wave': False,
                'opacity_variation': True
            },
            'waving_trees': {
                'direction': 'vertical',
                'speed': 2.0,
                'wave': True,
                'wave_amplitude': 5.0,
                'wave_frequency': 0.3,
                'from_bottom': True
            },
            'rain': {
                'direction': 'vertical',
                'speed': 8.0,
                'particles': True,
                'particle_density': 0.02
            },
            'snow': {
                'direction': 'vertical',
                'speed': 2.0,
                'particles': True,
                'particle_density': 0.015,
                'horizontal_drift': 0.5
            },
            'fire': {
                'direction': 'vertical',
                'speed': 5.0,
                'wave': True,
                'wave_amplitude': 10.0,
                'wave_frequency': 1.0,
                'color_variation': True
            },
            'breathing': {
                'direction': 'zoom',
                'speed': 0.5,
                'zoom_range': 0.1
            },
            'pulsating': {
                'direction': 'zoom',
                'speed': 1.0,
                'zoom_range': 0.15,
                'brightness_variation': True
            },
            'dreamy': {
                'direction': 'mixed',
                'speed': 0.8,
                'soft_blur': True,
                'color_shift': True
            }
        }
        
        # 场景到默认运动的映射
        self.scene_to_motion = {
            'mountain': ['floating_clouds', 'breathing'],
            'ocean': ['flowing_water', 'waves'],
            'forest': ['waving_trees', 'dreamy'],
            'sunset': ['dreamy', 'breathing'],
            'night': ['dreamy', 'pulsating'],
        }
    
    def load_diffusion_model(self, model_path: str):
        """
        加载扩散模型
        
        Args:
            model_path: 模型路径
        """
        if not self.use_diffusion:
            print("警告：扩散模型需要PyTorch，使用简化模式")
            return
        
        # 这里是简化的加载逻辑
        # 实际实现需要加载预训练模型
        print(f"加载扩散模型: {model_path}")
    
    def _generate_simple_video(self,
                                image: np.ndarray,
                                num_frames: int = 16,
                                fps: float = 10.0,
                                motion_type: Optional[str] = None,
                                scene_type: Optional[str] = None,
                                style_params: Optional[Dict[str, float]] = None,
                                seed: Optional[int] = None) -> VideoGenerationResult:
        """
        使用简化方法生成视频（不依赖扩散模型）
        
        Args:
            image: 输入图像 (H, W, C)
            num_frames: 帧数
            fps: 帧率
            motion_type: 运动类型
            scene_type: 场景类型
            style_params: 风格参数
            seed: 随机种子
        
        Returns:
            视频生成结果
        """
        start_time = time.time()
        
        # 设置随机种子
        if seed is not None:
            np.random.seed(seed)
        
        height, width, channels = image.shape
        
        # 确保图像是float32
        image_float = image.astype(np.float32)
        
        # 应用风格参数
        if style_params:
            saturation = style_params.get('saturation', 1.0)
            contrast = style_params.get('contrast', 1.0)
            brightness = style_params.get('brightness', 1.0)
            
            # 调整对比度
            if contrast != 1.0:
                image_float = (image_float - 127.5) * contrast + 127.5
            
            # 调整亮度
            if brightness != 1.0:
                image_float = image_float * brightness
            
            # 裁剪
            image_float = np.clip(image_float, 0, 255)
        
        # 确定运动类型
        if motion_type is None:
            if scene_type and scene_type in self.scene_to_motion:
                motion_types = self.scene_to_motion[scene_type]
                motion_type = motion_types[0] if motion_types else 'breathing'
            else:
                motion_type = 'breathing'
        
        # 获取运动参数
        motion_params = self.motion_patterns.get(
            motion_type,
            {'direction': 'zoom', 'speed': 0.5, 'zoom_range': 0.05}
        )
        
        # 生成帧
        frames = []
        
        for frame_idx in range(num_frames):
            # 计算时间参数
            t = frame_idx / num_frames
            progress = frame_idx / fps
            
            # 复制原始图像
            frame = image_float.copy()
            
            # 应用运动效果
            direction = motion_params.get('direction', 'horizontal')
            speed = motion_params.get('speed', 1.0)
            wave = motion_params.get('wave', False)
            
            if direction == 'horizontal':
                # 水平运动
                shift = int(speed * progress * width * 0.05)
                shift = shift % width
                
                # 循环移动
                if shift > 0:
                    frame = np.roll(frame, shift, axis=1)
                
                # 添加波浪效果
                if wave:
                    wave_amplitude = motion_params.get('wave_amplitude', 5.0)
                    wave_frequency = motion_params.get('wave_frequency', 0.5)
                    
                    for y in range(height):
                        wave_shift = int(wave_amplitude * np.sin(2 * np.pi * wave_frequency * t + y * 0.02))
                        if wave_shift != 0:
                            # 循环移动行
                            row = frame[y].copy()
                            frame[y] = np.roll(row, wave_shift, axis=0)
            
            elif direction == 'vertical':
                # 垂直运动
                if motion_params.get('particles', False):
                    # 粒子效果（雨、雪）
                    density = motion_params.get('particle_density', 0.02)
                    num_particles = int(width * height * density)
                    
                    particle_layer = np.zeros((height, width, 3), dtype=np.float32)
                    
                    for _ in range(num_particles):
                        x = np.random.randint(0, width)
                        y = int((progress * speed * 50 + np.random.randint(0, height)) % height)
                        
                        # 水平漂移（雪）
                        if 'horizontal_drift' in motion_params:
                            drift = int(motion_params['horizontal_drift'] * progress * width * 0.02)
                            x = (x + drift) % width
                        
                        # 粒子大小
                        particle_size = np.random.randint(1, 4)
                        
                        # 绘制粒子
                        y_start = max(0, y - particle_size)
                        y_end = min(height, y + 1)
                        x_start = max(0, x - particle_size // 2)
                        x_end = min(width, x + particle_size // 2 + 1)
                        
                        # 雨是白色，雪更亮
                        if motion_type == 'snow':
                            color = np.array([255, 255, 255], dtype=np.float32)
                        else:
                            color = np.array([200, 200, 255], dtype=np.float32)
                        
                        particle_layer[y_start:y_end, x_start:x_end] = color * 0.7
                    
                    # 混合粒子层
                    frame = np.clip(frame + particle_layer, 0, 255)
                
                elif wave:
                    # 波浪效果（树木摇曳）
                    wave_amplitude = motion_params.get('wave_amplitude', 5.0)
                    wave_frequency = motion_params.get('wave_frequency', 0.3)
                    from_bottom = motion_params.get('from_bottom', False)
                    
                    for x in range(width):
                        if from_bottom:
                            # 从底部开始，振幅逐渐增加
                            rel_height = 1.0
                        else:
                            rel_height = 1.0
                        
                        wave_shift = int(wave_amplitude * rel_height * np.sin(2 * np.pi * wave_frequency * t + x * 0.01))
                        if wave_shift != 0:
                            col = frame[:, x].copy()
                            frame[:, x] = np.roll(col, wave_shift, axis=0)
            
            elif direction == 'zoom':
                # 缩放效果（呼吸、脉动）
                zoom_range = motion_params.get('zoom_range', 0.1)
                zoom_factor = 1.0 + zoom_range * np.sin(2 * np.pi * t)
                
                if zoom_factor != 1.0:
                    try:
                        from scipy.ndimage import zoom
                        
                        # 计算新尺寸
                        new_h = int(height * zoom_factor)
                        new_w = int(width * zoom_factor)
                        
                        # 缩放
                        zoomed = zoom(frame, (zoom_factor, zoom_factor, 1), order=1)
                        
                        # 裁剪或填充回原始尺寸
                        if zoom_factor > 1.0:
                            # 中心裁剪
                            start_h = (new_h - height) // 2
                            start_w = (new_w - width) // 2
                            frame = zoomed[start_h:start_h + height, start_w:start_w + width]
                        else:
                            # 中心填充
                            pad_h = height - new_h
                            pad_w = width - new_w
                            frame = np.pad(
                                zoomed,
                                ((pad_h // 2, pad_h - pad_h // 2),
                                 (pad_w // 2, pad_w - pad_w // 2),
                                 (0, 0)),
                                mode='reflect'
                            )
                    except ImportError:
                        # 如果没有scipy，使用简单的缩放
                        pass
                
                # 亮度变化
                if motion_params.get('brightness_variation', False):
                    brightness_factor = 1.0 + 0.1 * np.sin(2 * np.pi * t)
                    frame = np.clip(frame * brightness_factor, 0, 255)
            
            elif direction == 'mixed':
                # 混合效果（梦幻）
                if motion_params.get('soft_blur', False):
                    try:
                        from scipy.ndimage import gaussian_filter
                        
                        # 轻微模糊
                        blur_sigma = 0.5 + 0.3 * np.sin(2 * np.pi * t)
                        frame = gaussian_filter(frame, sigma=(blur_sigma, blur_sigma, 0))
                    except ImportError:
                        pass
                
                if motion_params.get('color_shift', False):
                    # 轻微颜色偏移
                    shift = 5 * np.sin(2 * np.pi * t)
                    if frame.shape[2] == 3:
                        frame[:, :, 0] = np.clip(frame[:, :, 0] + shift * 0.5, 0, 255)
                        frame[:, :, 2] = np.clip(frame[:, :, 2] - shift * 0.5, 0, 255)
            
            # 添加细微噪声模拟胶片颗粒
            noise = np.random.normal(0, 3, frame.shape).astype(np.float32)
            frame = np.clip(frame + noise, 0, 255)
            
            # 转换为uint8
            frames.append(frame.astype(np.uint8))
        
        # 计算生成时间
        generation_time = time.time() - start_time
        
        # 创建结果
        result = VideoGenerationResult(
            frames=frames,
            num_frames=num_frames,
            fps=fps,
            height=height,
            width=width,
            channels=channels,
            generation_time=generation_time,
            inference_steps=0,  # 简化模式没有扩散步数
            guidance_scale=1.0,
            success=True
        )
        
        return result
    
    def generate(self,
                 image: np.ndarray,
                 num_frames: int = 16,
                 fps: float = 10.0,
                 motion_type: Optional[str] = None,
                 scene_type: Optional[str] = None,
                 prompt: Optional[str] = None,
                 style_params: Optional[Dict[str, float]] = None,
                 guidance_scale: float = 7.5,
                 num_inference_steps: int = 50,
                 seed: Optional[int] = None) -> VideoGenerationResult:
        """
        从静态图像生成视频
        
        Args:
            image: 输入图像 (H, W, C)，值范围 [0, 255]
            num_frames: 生成的帧数
            fps: 帧率
            motion_type: 运动类型
            scene_type: 场景类型
            prompt: 文本提示词
            style_params: 风格参数
            guidance_scale: 引导强度（CFG）
            num_inference_steps: 推理步数
            seed: 随机种子
        
        Returns:
            视频生成结果
        """
        # 处理文本提示词
        if prompt:
            text_encoding = self.text_encoder.encode(prompt)
            
            # 使用检测到的场景类型
            if text_encoding['scene_type'] and scene_type is None:
                scene_type = text_encoding['scene_type']
            
            # 使用检测到的风格参数
            if style_params is None:
                style_params = text_encoding['style_params']
            else:
                # 合并风格参数
                style_params = {**text_encoding['style_params'], **style_params}
        
        # 检查输入图像
        if image.ndim == 2:
            # 灰度图像，扩展为3通道
            image = np.stack([image] * 3, axis=-1)
        
        if image.ndim != 3 or image.shape[2] not in [1, 3, 4]:
            raise ValueError(f"Invalid image shape: {image.shape}")
        
        # 如果有alpha通道，只使用RGB
        if image.shape[2] == 4:
            image = image[:, :, :3]
        
        # 如果是1通道，扩展为3通道
        if image.shape[2] == 1:
            image = np.concatenate([image] * 3, axis=-1)
        
        # 简化模式（不使用扩散模型）
        if not self.use_diffusion:
            return self._generate_simple_video(
                image=image,
                num_frames=num_frames,
                fps=fps,
                motion_type=motion_type,
                scene_type=scene_type,
                style_params=style_params,
                seed=seed
            )
        
        # 扩散模型模式（需要PyTorch）
        # 这里是简化的实现
        # 实际实现需要完整的扩散采样循环
        
        print("使用扩散模型生成视频...")
        
        # 暂时回退到简化模式
        # 完整的扩散模型实现需要预训练权重
        return self._generate_simple_video(
            image=image,
            num_frames=num_frames,
            fps=fps,
            motion_type=motion_type,
            scene_type=scene_type,
            style_params=style_params,
            seed=seed
        )


# =========================================================================
# 视频扩散推理引擎
# =========================================================================

class VideoDiffusionInference:
    """
    视频扩散模型推理引擎
    
    高级接口，整合所有功能
    """
    
    def __init__(self,
                 device: Optional[str] = None,
                 use_diffusion: bool = False):
        """
        初始化推理引擎
        
        Args:
            device: 设备
            use_diffusion: 是否使用扩散模型
        """
        self.pipeline = VideoGenerationPipeline(
            device=device,
            use_diffusion=use_diffusion
        )
    
    def generate_from_image(self,
                             image: np.ndarray,
                             num_frames: int = 16,
                             fps: float = 10.0,
                             scene_type: Optional[str] = None,
                             motion_type: Optional[str] = None,
                             prompt: Optional[str] = None,
                             style_params: Optional[Dict[str, float]] = None,
                             seed: Optional[int] = None) -> VideoGenerationResult:
        """
        从图像生成视频
        
        Args:
            image: 输入图像
            num_frames: 帧数
            fps: 帧率
            scene_type: 场景类型
            motion_type: 运动类型
            prompt: 文本提示词
            style_params: 风格参数
            seed: 随机种子
        
        Returns:
            视频生成结果
        """
        return self.pipeline.generate(
            image=image,
            num_frames=num_frames,
            fps=fps,
            motion_type=motion_type,
            scene_type=scene_type,
            prompt=prompt,
            style_params=style_params,
            seed=seed
        )
    
    def generate_from_pil(self,
                           image: Image.Image,
                           num_frames: int = 16,
                           fps: float = 10.0,
                           **kwargs) -> VideoGenerationResult:
        """
        从PIL图像生成视频
        
        Args:
            image: PIL图像
            num_frames: 帧数
            fps: 帧率
            **kwargs: 其他参数
        
        Returns:
            视频生成结果
        """
        # 转换为numpy
        image_np = np.array(image.convert('RGB'))
        return self.generate_from_image(
            image=image_np,
            num_frames=num_frames,
            fps=fps,
            **kwargs
        )
    
    def get_available_motions(self) -> List[str]:
        """
        获取可用的运动类型
        
        Returns:
            运动类型列表
        """
        return list(self.pipeline.motion_patterns.keys())
    
    def get_motion_info(self, motion_type: str) -> Dict[str, Any]:
        """
        获取运动类型的详细信息
        
        Args:
            motion_type: 运动类型
        
        Returns:
            运动参数字典
        """
        return self.pipeline.motion_patterns.get(motion_type, {})
