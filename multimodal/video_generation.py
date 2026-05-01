"""
动态梦境演化模块
利用时序生成模型将静态涂鸦转化为符合物理规律的动态视频

核心功能：
1. 静态图像 → 动态视频序列
2. 物理一致的运动生成（流水、流云、飘动的树叶等）
3. 可控制的运动参数（速度、方向、幅度）
4. 平滑的帧间过渡
"""

import os
import numpy as np
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image, ImageEnhance, ImageFilter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class MotionType(Enum):
    """运动类型枚举"""
    FLOWING_WATER = "flowing_water"      # 流水
    FLOATING_CLOUDS = "floating_clouds"   # 流云
    WAVING_TREES = "waving_trees"         # 摇曳的树木
    RISING_SUN = "rising_sun"             # 升起的太阳
    SETTING_SUN = "setting_sun"           # 落日
    FALLING_LEAVES = "falling_leaves"     # 飘落的树叶
    RIPPLES = "ripples"                    # 涟漪
    WAVES = "waves"                         # 波浪
    BREATHING = "breathing"                # 呼吸式缩放
    PULSATING = "pulsating"                # 脉动
    RAIN = "rain"                           # 雨
    SNOW = "snow"                           # 雪
    FOG = "fog"                             # 雾流动


@dataclass
class VideoSequence:
    """视频序列数据类"""
    frames: List[Image.Image]
    fps: float = 30.0
    duration: float = 0.0
    motion_type: MotionType = MotionType.FLOWING_WATER
    metadata: Dict = field(default_factory=dict)
    
    def __len__(self) -> int:
        return len(self.frames)
    
    def __getitem__(self, idx: int) -> Image.Image:
        return self.frames[idx]
    
    def save_as_gif(self, filepath: str, duration: int = 100) -> str:
        """
        保存为GIF动画
        
        Args:
            filepath: 输出文件路径
            duration: 每帧持续时间（毫秒）
        
        Returns:
            保存的文件路径
        """
        if len(self.frames) > 1:
            self.frames[0].save(
                filepath,
                save_all=True,
                append_images=self.frames[1:],
                duration=duration,
                loop=0
            )
        else:
            self.frames[0].save(filepath)
        
        return filepath
    
    def save_as_video(self, filepath: str, codec: str = 'mp4v') -> str:
        """
        保存为视频文件
        
        Args:
            filepath: 输出文件路径
            codec: 视频编码器
        
        Returns:
            保存的文件路径
        """
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV (cv2) is required for video saving")
        
        if len(self.frames) == 0:
            raise ValueError("No frames to save")
        
        # 获取第一帧尺寸
        frame = np.array(self.frames[0])
        height, width = frame.shape[:2]
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(filepath, fourcc, self.fps, (width, height))
        
        for frame in self.frames:
            frame_bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
        
        writer.release()
        
        return filepath


class MotionGenerator:
    """运动生成器 - 基于物理模型的运动效果"""
    
    def __init__(self):
        # 物理参数
        self.gravity = 9.8
        self.viscosity = 0.01  # 粘度
        self.turbulence = 0.3  # 湍流强度
        
        # 缓动函数
        self.easing_functions = {
            'linear': lambda t: t,
            'ease_in': lambda t: t ** 2,
            'ease_out': lambda t: 1 - (1 - t) ** 2,
            'ease_in_out': lambda t: 2 * t ** 2 if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2,
            'elastic': lambda t: np.sin(13 * np.pi / 2 * t) * (2 ** (10 * (t - 1))),
            'bounce': self._bounce_ease,
        }
    
    def _bounce_ease(self, t: float) -> float:
        """弹跳缓动函数"""
        n1 = 7.5625
        d1 = 2.75
        
        if t < 1 / d1:
            return n1 * t * t
        elif t < 2 / d1:
            t -= 1.5 / d1
            return n1 * t * t + 0.75
        elif t < 2.5 / d1:
            t -= 2.25 / d1
            return n1 * t * t + 0.9375
        else:
            t -= 2.625 / d1
            return n1 * t * t + 0.984375
    
    def generate_water_flow(self,
                            image: Image.Image,
                            num_frames: int,
                            speed: float = 1.0,
                            direction: Tuple[int, int] = (1, 0),
                            turbulence: float = 0.3) -> List[Image.Image]:
        """
        生成流水效果
        
        Args:
            image: 输入图像
            num_frames: 帧数
            speed: 流动速度
            direction: 流动方向 (dx, dy)
            turbulence: 湍流强度
        
        Returns:
            帧列表
        """
        frames = []
        width, height = image.size
        arr = np.array(image).astype(np.float32)
        
        # 方向归一化
        dir_norm = np.sqrt(direction[0] ** 2 + direction[1] ** 2)
        if dir_norm > 0:
            dx = direction[0] / dir_norm * speed * 2
            dy = direction[1] / dir_norm * speed * 2
        else:
            dx, dy = 2.0, 0.0
        
        # 创建网格
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        for frame_idx in range(num_frames):
            t = frame_idx / num_frames
            
            # 基础位移
            offset_x = dx * frame_idx
            offset_y = dy * frame_idx
            
            # 湍流扰动
            if turbulence > 0:
                # 使用正弦波模拟湍流
                wave_freq = 0.05
                wave_amp = turbulence * 10
                turb_x = wave_amp * np.sin(x_coords * wave_freq + t * 5)
                turb_y = wave_amp * np.sin(y_coords * wave_freq + t * 5 + np.pi / 2)
            else:
                turb_x = 0
                turb_y = 0
            
            # 计算映射坐标
            map_x = (x_coords - offset_x - turb_x).astype(np.float32)
            map_y = (y_coords - offset_y - turb_y).astype(np.float32)
            
            # 边界处理 - 循环/镜面/拉伸
            # 使用镜面反射使边界更自然
            map_x = np.abs(map_x) % (2 * (width - 1))
            map_x = np.where(map_x > width - 1, 2 * (width - 1) - map_x, map_x)
            
            map_y = np.abs(map_y) % (2 * (height - 1))
            map_y = np.where(map_y > height - 1, 2 * (height - 1) - map_y, map_y)
            
            # 双线性插值
            if CV2_AVAILABLE:
                # 使用OpenCV的remap
                mapped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR)
            else:
                # 手动双线性插值（简化）
                mapped = self._bilinear_interpolate(arr, map_x, map_y)
            
            # 添加轻微的亮度变化模拟波浪反光
            brightness = 1.0 + 0.05 * np.sin(t * 4 + x_coords * 0.02)
            mapped = np.clip(mapped * brightness[..., np.newaxis], 0, 255)
            
            frames.append(Image.fromarray(mapped.astype(np.uint8)))
        
        return frames
    
    def _bilinear_interpolate(self, arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
        """双线性插值（备用方法）"""
        height, width = arr.shape[:2]
        
        x0 = np.floor(map_x).astype(int)
        y0 = np.floor(map_y).astype(int)
        x1 = x0 + 1
        y1 = y0 + 1
        
        # 边界检查
        x0 = np.clip(x0, 0, width - 1)
        x1 = np.clip(x1, 0, width - 1)
        y0 = np.clip(y0, 0, height - 1)
        y1 = np.clip(y1, 0, height - 1)
        
        # 小数部分
        dx = map_x - x0
        dy = map_y - y0
        
        # 插值
        result = np.zeros_like(arr)
        for c in range(arr.shape[2]):
            v00 = arr[y0, x0, c]
            v01 = arr[y0, x1, c]
            v10 = arr[y1, x0, c]
            v11 = arr[y1, x1, c]
            
            # 双线性插值
            v0 = v00 * (1 - dx) + v01 * dx
            v1 = v10 * (1 - dx) + v11 * dx
            result[..., c] = v0 * (1 - dy) + v1 * dy
        
        return result
    
    def generate_clouds(self,
                        image: Image.Image,
                        num_frames: int,
                        speed: float = 0.5,
                        direction: Tuple[int, int] = (1, 0)) -> List[Image.Image]:
        """
        生成流云效果
        
        Args:
            image: 输入图像
            num_frames: 帧数
            speed: 流动速度
            direction: 流动方向
        
        Returns:
            帧列表
        """
        # 云的流动更缓慢、更平滑
        return self.generate_water_flow(
            image, num_frames,
            speed=speed * 0.5,
            direction=direction,
            turbulence=0.1  # 云的湍流更少
        )
    
    def generate_waving(self,
                        image: Image.Image,
                        num_frames: int,
                        amplitude: float = 5.0,
                        frequency: float = 1.0,
                        direction: str = 'horizontal') -> List[Image.Image]:
        """
        生成摇曳效果（适用于树木、旗帜等）
        
        Args:
            image: 输入图像
            num_frames: 帧数
            amplitude: 摇曳幅度
            frequency: 摇曳频率
            direction: 方向 ('horizontal', 'vertical')
        
        Returns:
            帧列表
        """
        frames = []
        width, height = image.size
        arr = np.array(image).astype(np.float32)
        
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        for frame_idx in range(num_frames):
            t = frame_idx / num_frames * 2 * np.pi * frequency
            
            # 摇曳效果 - 从底部到顶部幅度逐渐增大（模拟物理摆）
            if direction == 'horizontal':
                # 水平摇曳 - 越往顶部摆动越大
                wave = amplitude * np.sin(t + x_coords * 0.01)
                # 高度因子 - 底部(0)不动，顶部(1)最大
                height_factor = (y_coords / height) ** 1.5
                offset_x = wave * height_factor
                offset_y = np.zeros_like(offset_x)
            else:
                # 垂直摇曳
                wave = amplitude * np.sin(t + y_coords * 0.01)
                width_factor = np.abs(x_coords - width / 2) / (width / 2)
                offset_y = wave * width_factor
                offset_x = np.zeros_like(offset_y)
            
            # 映射坐标
            map_x = (x_coords + offset_x).astype(np.float32)
            map_y = (y_coords + offset_y).astype(np.float32)
            
            # 边界处理
            map_x = np.clip(map_x, 0, width - 1)
            map_y = np.clip(map_y, 0, height - 1)
            
            if CV2_AVAILABLE:
                mapped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR)
            else:
                mapped = self._bilinear_interpolate(arr, map_x, map_y)
            
            frames.append(Image.fromarray(mapped.astype(np.uint8)))
        
        return frames
    
    def generate_ripples(self,
                         image: Image.Image,
                         num_frames: int,
                         center: Tuple[int, int] = None,
                         speed: float = 1.0,
                         amplitude: float = 3.0) -> List[Image.Image]:
        """
        生成涟漪效果
        
        Args:
            image: 输入图像
            num_frames: 帧数
            center: 涟漪中心 (x, y)
            speed: 扩散速度
            amplitude: 涟漪幅度
        
        Returns:
            帧列表
        """
        frames = []
        width, height = image.size
        arr = np.array(image).astype(np.float32)
        
        if center is None:
            center = (width // 2, height // 2)
        
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        # 计算到中心的距离
        dx = x_coords - center[0]
        dy = y_coords - center[1]
        distance = np.sqrt(dx ** 2 + dy ** 2)
        
        for frame_idx in range(num_frames):
            t = frame_idx / num_frames * 4 * np.pi  # 2个完整周期
            
            # 涟漪波函数：sin(r - t) * exp(-r * damping)
            wavelength = 30.0  # 波长
            damping = 0.005    # 衰减系数
            
            wave = amplitude * np.sin(distance / wavelength * 2 * np.pi - t * speed)
            wave = wave * np.exp(-distance * damping)
            
            # 计算法向量位移
            nx = dx / (distance + 1e-6)  # 避免除以0
            ny = dy / (distance + 1e-6)
            
            # 位移
            offset_x = wave * nx
            offset_y = wave * ny
            
            # 映射坐标
            map_x = (x_coords + offset_x).astype(np.float32)
            map_y = (y_coords + offset_y).astype(np.float32)
            
            map_x = np.clip(map_x, 0, width - 1)
            map_y = np.clip(map_y, 0, height - 1)
            
            if CV2_AVAILABLE:
                mapped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR)
            else:
                mapped = self._bilinear_interpolate(arr, map_x, map_y)
            
            frames.append(Image.fromarray(mapped.astype(np.uint8)))
        
        return frames
    
    def generate_breathing(self,
                           image: Image.Image,
                           num_frames: int,
                           amplitude: float = 0.05,
                           frequency: float = 1.0) -> List[Image.Image]:
        """
        生成呼吸式缩放效果
        
        Args:
            image: 输入图像
            num_frames: 帧数
            amplitude: 缩放幅度 (0.05 = 5%)
            frequency: 呼吸频率
        
        Returns:
            帧列表
        """
        frames = []
        width, height = image.size
        
        for frame_idx in range(num_frames):
            t = frame_idx / num_frames * 2 * np.pi * frequency
            
            # 呼吸缩放：基于正弦波
            scale = 1.0 + amplitude * np.sin(t)
            
            # 中心缩放
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # 调整大小
            resized = image.resize((new_width, new_height), Image.LANCZOS)
            
            # 裁剪或填充回原尺寸
            if scale > 1.0:
                # 裁剪中心
                left = (new_width - width) // 2
                top = (new_height - height) // 2
                frame = resized.crop((left, top, left + width, top + height))
            else:
                # 居中粘贴
                frame = Image.new('RGB', (width, height), (0, 0, 0))
                left = (width - new_width) // 2
                top = (height - new_height) // 2
                frame.paste(resized, (left, top))
            
            frames.append(frame)
        
        return frames
    
    def generate_particle_rain(self,
                                image: Image.Image,
                                num_frames: int,
                                particle_count: int = 100,
                                speed: float = 5.0,
                                particle_size: int = 2) -> List[Image.Image]:
        """
        生成雨/雪粒子效果
        
        Args:
            image: 输入图像
            num_frames: 帧数
            particle_count: 粒子数量
            speed: 下落速度
            particle_size: 粒子大小
        
        Returns:
            帧列表
        """
        frames = []
        width, height = image.size
        arr = np.array(image).astype(np.float32)
        
        # 初始化粒子
        np.random.seed(42)
        particles = []
        for _ in range(particle_count):
            particles.append({
                'x': np.random.randint(0, width),
                'y': np.random.randint(-height, 0),  # 从屏幕上方开始
                'speed': speed * (0.5 + np.random.random()),  # 随机速度
                'opacity': 0.3 + 0.7 * np.random.random()  # 随机透明度
            })
        
        for frame_idx in range(num_frames):
            frame_arr = arr.copy()
            
            # 更新和绘制粒子
            for p in particles:
                # 更新位置
                p['y'] += p['speed']
                
                # 循环回到顶部
                if p['y'] > height:
                    p['y'] = -5
                    p['x'] = np.random.randint(0, width)
                
                # 绘制粒子（简化）
                y_int = int(p['y'])
                x_int = int(p['x'])
                
                if 0 <= y_int < height and 0 <= x_int < width:
                    # 雨滴是白色/灰色的
                    color = int(255 * p['opacity'])
                    for dy in range(-particle_size, particle_size + 1):
                        for dx in range(-1, 2):  # 雨滴细长
                            ny, nx = y_int + dy, x_int + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                # 混合
                                alpha = p['opacity'] * (1.0 - abs(dy) / (particle_size + 1))
                                for c in range(3):
                                    frame_arr[ny, nx, c] = frame_arr[ny, nx, c] * (1 - alpha) + color * alpha
            
            frames.append(Image.fromarray(frame_arr.astype(np.uint8)))
        
        return frames


class TemporalGenerator:
    """时序生成器 - 管理运动类型和参数"""
    
    def __init__(self):
        self.motion_generator = MotionGenerator()
        
        # 运动类型到生成函数的映射
        self.motion_handlers = {
            MotionType.FLOWING_WATER: self._handle_flowing_water,
            MotionType.FLOATING_CLOUDS: self._handle_floating_clouds,
            MotionType.WAVING_TREES: self._handle_waving_trees,
            MotionType.RIPPLES: self._handle_ripples,
            MotionType.BREATHING: self._handle_breathing,
            MotionType.PULSATING: self._handle_pulsating,
            MotionType.RAIN: self._handle_rain,
            MotionType.SNOW: self._handle_snow,
        }
    
    def _handle_flowing_water(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理流水效果"""
        return self.motion_generator.generate_water_flow(
            image, num_frames,
            speed=params.get('speed', 1.0),
            direction=params.get('direction', (1, 0)),
            turbulence=params.get('turbulence', 0.3)
        )
    
    def _handle_floating_clouds(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理流云效果"""
        return self.motion_generator.generate_clouds(
            image, num_frames,
            speed=params.get('speed', 0.5),
            direction=params.get('direction', (1, 0))
        )
    
    def _handle_waving_trees(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理摇曳树木效果"""
        return self.motion_generator.generate_waving(
            image, num_frames,
            amplitude=params.get('amplitude', 5.0),
            frequency=params.get('frequency', 1.0),
            direction=params.get('direction', 'horizontal')
        )
    
    def _handle_ripples(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理涟漪效果"""
        return self.motion_generator.generate_ripples(
            image, num_frames,
            center=params.get('center'),
            speed=params.get('speed', 1.0),
            amplitude=params.get('amplitude', 3.0)
        )
    
    def _handle_breathing(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理呼吸效果"""
        return self.motion_generator.generate_breathing(
            image, num_frames,
            amplitude=params.get('amplitude', 0.05),
            frequency=params.get('frequency', 1.0)
        )
    
    def _handle_pulsating(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理脉动效果（呼吸+亮度变化）"""
        frames = self.motion_generator.generate_breathing(
            image, num_frames,
            amplitude=params.get('amplitude', 0.03),
            frequency=params.get('frequency', 1.0)
        )
        
        # 添加亮度脉动
        enhanced_frames = []
        for i, frame in enumerate(frames):
            t = i / num_frames * 2 * np.pi
            brightness = 1.0 + 0.1 * np.sin(t)
            enhancer = ImageEnhance.Brightness(frame)
            enhanced_frames.append(enhancer.enhance(brightness))
        
        return enhanced_frames
    
    def _handle_rain(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理雨效果"""
        return self.motion_generator.generate_particle_rain(
            image, num_frames,
            particle_count=params.get('particle_count', 150),
            speed=params.get('speed', 8.0),
            particle_size=params.get('particle_size', 2)
        )
    
    def _handle_snow(self, image: Image.Image, num_frames: int, params: Dict) -> List[Image.Image]:
        """处理雪效果（更慢、更大的粒子）"""
        return self.motion_generator.generate_particle_rain(
            image, num_frames,
            particle_count=params.get('particle_count', 80),
            speed=params.get('speed', 2.0),
            particle_size=params.get('particle_size', 4)
        )
    
    def generate(self,
                 image: Image.Image,
                 motion_type: MotionType,
                 num_frames: int = 30,
                 fps: float = 30.0,
                 **kwargs) -> VideoSequence:
        """
        生成动态视频序列
        
        Args:
            image: 输入静态图像
            motion_type: 运动类型
            num_frames: 帧数
            fps: 帧率
            **kwargs: 运动参数
        
        Returns:
            VideoSequence 对象
        """
        # 获取处理函数
        handler = self.motion_handlers.get(motion_type)
        
        if handler is None:
            # 默认使用呼吸效果
            handler = self._handle_breathing
        
        # 生成帧
        frames = handler(image, num_frames, kwargs)
        
        # 创建视频序列
        duration = num_frames / fps
        
        return VideoSequence(
            frames=frames,
            fps=fps,
            duration=duration,
            motion_type=motion_type,
            metadata={
                'num_frames': num_frames,
                'params': kwargs
            }
        )
    
    def generate_multiple_motions(self,
                                   image: Image.Image,
                                   motion_configs: List[Dict],
                                   num_frames: int = 30,
                                   fps: float = 30.0) -> VideoSequence:
        """
        组合多种运动效果
        
        Args:
            image: 输入图像
            motion_configs: 运动配置列表，每项包含 'type' 和 'params'
            num_frames: 帧数
            fps: 帧率
        
        Returns:
            VideoSequence 对象
        """
        # 首先生成基础帧
        base_frames = [image.copy() for _ in range(num_frames)]
        
        # 应用每种运动
        for config in motion_configs:
            motion_type = config.get('type', MotionType.BREATHING)
            params = config.get('params', {})
            weight = config.get('weight', 1.0)
            
            # 生成这种运动的帧
            handler = self.motion_handlers.get(motion_type, self._handle_breathing)
            motion_frames = handler(image, num_frames, params)
            
            # 混合（简化：直接替换，实际应该更复杂）
            # 这里简单处理：如果有多种运动，取最后一种
            base_frames = motion_frames
        
        return VideoSequence(
            frames=base_frames,
            fps=fps,
            duration=num_frames / fps,
            motion_type=MotionType.BREATHING,
            metadata={
                'motion_configs': motion_configs
            }
        )


class DynamicDreamEvolver:
    """
    动态梦境演化器 - 主接口类
    
    将静态涂鸦转化为符合物理规律的动态视频
    """
    
    def __init__(self):
        self.temporal_generator = TemporalGenerator()
        
        # 场景类型到默认运动类型的映射
        self.scene_motion_map = {
            'mountain': [
                {'type': MotionType.FLOATING_CLOUDS, 'params': {'speed': 0.3, 'direction': (1, 0)}},
                {'type': MotionType.WAVING_TREES, 'params': {'amplitude': 3.0, 'frequency': 0.8}}
            ],
            'ocean': [
                {'type': MotionType.WAVES, 'params': {'amplitude': 5.0, 'speed': 1.0}},
                {'type': MotionType.FLOWING_WATER, 'params': {'speed': 1.5, 'direction': (1, 0)}}
            ],
            'forest': [
                {'type': MotionType.WAVING_TREES, 'params': {'amplitude': 4.0, 'frequency': 0.6}},
                {'type': MotionType.FLOATING_CLOUDS, 'params': {'speed': 0.2, 'direction': (0.5, 0)}}
            ],
            'sunset': [
                {'type': MotionType.SETTING_SUN, 'params': {}},
                {'type': MotionType.BREATHING, 'params': {'amplitude': 0.02, 'frequency': 0.5}}
            ],
            'night': [
                {'type': MotionType.PULSATING, 'params': {'amplitude': 0.03, 'frequency': 0.8}},
            ],
        }
    
    def evolve(self,
               image: Image.Image,
               scene_type: str = None,
               motion_type: MotionType = None,
               num_frames: int = 60,
               fps: float = 30.0,
               **kwargs) -> VideoSequence:
        """
        将静态图像演化为动态视频
        
        Args:
            image: 输入静态图像
            scene_type: 场景类型 ('mountain', 'ocean', 'forest', 'sunset', 'night')
            motion_type: 强制指定运动类型（可选）
            num_frames: 帧数
            fps: 帧率
            **kwargs: 额外参数
        
        Returns:
            VideoSequence 对象
        """
        # 如果指定了运动类型，直接使用
        if motion_type is not None:
            return self.temporal_generator.generate(
                image, motion_type, num_frames, fps, **kwargs
            )
        
        # 根据场景类型选择默认运动
        if scene_type and scene_type in self.scene_motion_map:
            motion_configs = self.scene_motion_map[scene_type]
            
            # 如果只有一种运动配置，使用简单生成
            if len(motion_configs) == 1:
                config = motion_configs[0]
                params = {**config.get('params', {}), **kwargs}
                return self.temporal_generator.generate(
                    image, config['type'], num_frames, fps, **params
                )
            else:
                # 多种运动组合
                return self.temporal_generator.generate_multiple_motions(
                    image, motion_configs, num_frames, fps
                )
        
        # 默认使用呼吸效果
        return self.temporal_generator.generate(
            image, MotionType.BREATHING, num_frames, fps, **kwargs
        )
    
    def evolve_to_gif(self,
                      image: Image.Image,
                      output_path: str,
                      scene_type: str = None,
                      motion_type: MotionType = None,
                      num_frames: int = 60,
                      fps: float = 30.0,
                      duration: int = 100) -> str:
        """
        演化并保存为GIF
        
        Args:
            image: 输入图像
            output_path: 输出路径
            scene_type: 场景类型
            motion_type: 运动类型
            num_frames: 帧数
            fps: 帧率
            duration: 每帧持续时间（毫秒）
        
        Returns:
            保存的文件路径
        """
        video = self.evolve(
            image, scene_type, motion_type, num_frames, fps
        )
        
        return video.save_as_gif(output_path, duration)
    
    def list_available_motions(self) -> List[Dict]:
        """
        列出所有可用的运动类型
        
        Returns:
            运动类型列表
        """
        return [
            {
                'type': motion.value,
                'name': motion.name.replace('_', ' ').title(),
                'description': self._get_motion_description(motion)
            }
            for motion in MotionType
        ]
    
    def _get_motion_description(self, motion_type: MotionType) -> str:
        """获取运动类型描述"""
        descriptions = {
            MotionType.FLOWING_WATER: "模拟流水效果，支持速度、方向和湍流控制",
            MotionType.FLOATING_CLOUDS: "模拟流云效果，缓慢平滑的运动",
            MotionType.WAVING_TREES: "模拟树木摇曳，从底部到顶部幅度递增",
            MotionType.RIPPLES: "模拟水波涟漪，从中心向外扩散",
            MotionType.BREATHING: "呼吸式缩放效果，适合营造神秘感",
            MotionType.PULSATING: "脉动效果，缩放+亮度变化",
            MotionType.RAIN: "雨滴粒子效果",
            MotionType.SNOW: "雪花粒子效果，更慢更大",
            MotionType.WAVES: "波浪效果",
            MotionType.RISING_SUN: "日出效果",
            MotionType.SETTING_SUN: "日落效果",
            MotionType.FALLING_LEAVES: "落叶效果",
            MotionType.FOG: "雾流动效果",
        }
        return descriptions.get(motion_type, "通用运动效果")


# 便捷函数
def create_dynamic_video(image: Image.Image,
                         motion_type: str = 'breathing',
                         num_frames: int = 60,
                         fps: float = 30.0,
                         **kwargs) -> VideoSequence:
    """
    创建动态视频的便捷函数
    
    Args:
        image: 输入图像
        motion_type: 运动类型字符串
        num_frames: 帧数
        fps: 帧率
    
    Returns:
        VideoSequence 对象
    """
    evolver = DynamicDreamEvolver()
    
    # 转换字符串到枚举
    try:
        motion_enum = MotionType(motion_type)
    except ValueError:
        motion_enum = None
    
    return evolver.evolve(
        image,
        motion_type=motion_enum,
        num_frames=num_frames,
        fps=fps,
        **kwargs
    )
