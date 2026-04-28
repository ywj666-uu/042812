"""
听觉通感映射模块
根据输入音乐的节奏与情感实时驱动画面的动态幅度与风格变换

核心功能：
1. 音频特征分析（节奏、频谱、能量、情感）
2. 音乐情感识别（欢快、悲伤、平静、紧张等）
3. 视觉参数映射（节奏→运动速度，情感→风格，能量→幅度）
4. 实时同步驱动
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image, ImageEnhance

try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class EmotionType(Enum):
    """情感类型枚举"""
    HAPPY = "happy"           # 欢快
    SAD = "sad"               # 悲伤
    CALM = "calm"             # 平静
    TENSE = "tense"           # 紧张
    ENERGETIC = "energetic"   # 充满活力
    DREAMY = "dreamy"         # 梦幻
    MYSTERIOUS = "mysterious" # 神秘
    ROMANTIC = "romantic"     # 浪漫


@dataclass
class AudioFeatures:
    """音频特征数据类"""
    # 时间特征
    tempo: float = 120.0              # 速度 (BPM)
    beat_times: np.ndarray = field(default_factory=lambda: np.array([]))  # 节拍时间点
    onset_strength: np.ndarray = field(default_factory=lambda: np.array([]))  #  onset强度
    
    # 频谱特征
    spectral_centroid: np.ndarray = field(default_factory=lambda: np.array([]))  # 频谱质心（音色明亮度）
    spectral_bandwidth: np.ndarray = field(default_factory=lambda: np.array([]))  # 频谱带宽
    spectral_rolloff: np.ndarray = field(default_factory=lambda: np.array([]))    # 频谱滚降点
    mfcc: np.ndarray = field(default_factory=lambda: np.array([]))                # MFCC系数
    
    # 能量特征
    rms_energy: np.ndarray = field(default_factory=lambda: np.array([]))  # RMS能量
    energy_variance: float = 0.0      # 能量方差
    energy_mean: float = 0.0          # 能量均值
    
    # 情感特征
    emotion: EmotionType = EmotionType.CALM
    emotion_confidence: float = 0.0
    valence: float = 0.5              # 情感价 (0=消极, 1=积极)
    arousal: float = 0.5              # 情感唤醒度 (0=平静, 1=兴奋)
    
    # 元数据
    duration: float = 0.0
    sample_rate: int = 22050
    
    def to_dict(self) -> Dict:
        """转换为字典（用于序列化）"""
        return {
            'tempo': float(self.tempo),
            'energy_mean': float(self.energy_mean),
            'energy_variance': float(self.energy_variance),
            'emotion': self.emotion.value,
            'emotion_confidence': float(self.emotion_confidence),
            'valence': float(self.valence),
            'arousal': float(self.arousal),
            'duration': float(self.duration),
        }


class AudioAnalyzer:
    """音频分析器 - 提取音乐特征"""
    
    def __init__(self, sample_rate: int = 22050):
        """
        初始化音频分析器
        
        Args:
            sample_rate: 采样率
        """
        self.sample_rate = sample_rate
        
        # 情感规则映射（基于启发式规则）
        self.emotion_rules = [
            # (条件函数, 情感类型, 优先级)
            (lambda f: f.tempo > 140 and f.valence > 0.6, EmotionType.ENERGETIC, 10),
            (lambda f: f.tempo > 120 and f.valence > 0.5, EmotionType.HAPPY, 8),
            (lambda f: f.valence < 0.4 and f.arousal < 0.4, EmotionType.SAD, 8),
            (lambda f: f.arousal < 0.3 and f.valence > 0.4, EmotionType.CALM, 9),
            (lambda f: f.arousal > 0.7 and f.valence < 0.5, EmotionType.TENSE, 8),
            (lambda f: f.valence > 0.5 and f.arousal < 0.4, EmotionType.DREAMY, 7),
            (lambda f: f.energy_variance > 0.5 and f.arousal > 0.5, EmotionType.MYSTERIOUS, 6),
            (lambda f: f.valence > 0.6 and 0.3 < f.arousal < 0.6, EmotionType.ROMANTIC, 7),
        ]
    
    def load_audio(self, filepath: str, duration: Optional[float] = None) -> Tuple[np.ndarray, int]:
        """
        加载音频文件
        
        Args:
            filepath: 音频文件路径
            duration: 加载时长（秒），None表示加载全部
        
        Returns:
            (音频数据, 采样率)
        """
        if not LIBROSA_AVAILABLE:
            raise ImportError("librosa is required for audio analysis")
        
        y, sr = librosa.load(filepath, sr=self.sample_rate, duration=duration)
        return y, sr
    
    def analyze(self, audio_data: np.ndarray, sample_rate: int = None) -> AudioFeatures:
        """
        分析音频特征
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
        
        Returns:
            AudioFeatures 对象
        """
        if not LIBROSA_AVAILABLE:
            raise ImportError("librosa is required for audio analysis")
        
        sr = sample_rate or self.sample_rate
        features = AudioFeatures()
        features.sample_rate = sr
        features.duration = len(audio_data) / sr
        
        # 1. 时间特征
        # 检测速度和节拍
        tempo, beat_frames = librosa.beat.beat_track(y=audio_data, sr=sr)
        features.tempo = float(tempo)
        features.beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        
        # Onset强度
        onset_env = librosa.onset.onset_strength(y=audio_data, sr=sr)
        features.onset_strength = onset_env
        
        # 2. 频谱特征
        # 频谱质心 - 表示音色明亮度
        spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=sr)
        features.spectral_centroid = spectral_centroid[0]
        
        # 频谱带宽
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sr)
        features.spectral_bandwidth = spectral_bandwidth[0]
        
        # 频谱滚降点
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sr)
        features.spectral_rolloff = spectral_rolloff[0]
        
        # MFCC
        mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
        features.mfcc = mfcc
        
        # 3. 能量特征
        rms = librosa.feature.rms(y=audio_data)
        features.rms_energy = rms[0]
        features.energy_mean = float(np.mean(rms))
        features.energy_variance = float(np.var(rms))
        
        # 4. 情感估计（基于规则）
        features.valence, features.arousal = self._estimate_valence_arousal(features)
        features.emotion, features.emotion_confidence = self._classify_emotion(features)
        
        return features
    
    def _estimate_valence_arousal(self, features: AudioFeatures) -> Tuple[float, float]:
        """
        估计情感价和唤醒度
        
        Valence (价): 情感的积极/消极程度 (0-1)
        Arousal (唤醒度): 情感的兴奋/平静程度 (0-1)
        
        Returns:
            (valence, arousal)
        """
        # 基于频谱质心估计价（越明亮通常越积极）
        sc_mean = np.mean(features.spectral_centroid) if len(features.spectral_centroid) > 0 else 2000
        # 归一化：典型的频谱质心范围 500-8000
        valence = np.clip((sc_mean - 1000) / 5000, 0.0, 1.0)
        
        # 基于速度和能量估计唤醒度
        tempo_factor = np.clip((features.tempo - 60) / 120, 0.0, 1.0)
        energy_factor = np.clip(features.energy_mean * 10, 0.0, 1.0)
        arousal = (tempo_factor * 0.6 + energy_factor * 0.4)
        
        return valence, arousal
    
    def _classify_emotion(self, features: AudioFeatures) -> Tuple[EmotionType, float]:
        """
        基于规则的情感分类
        
        Returns:
            (情感类型, 置信度)
        """
        matched_emotions = []
        
        for condition, emotion, priority in self.emotion_rules:
            try:
                if condition(features):
                    matched_emotions.append((emotion, priority))
            except:
                continue
        
        if not matched_emotions:
            return EmotionType.CALM, 0.5
        
        # 按优先级排序
        matched_emotions.sort(key=lambda x: x[1], reverse=True)
        best_emotion, best_priority = matched_emotions[0]
        
        # 计算置信度（简化）
        confidence = min(best_priority / 10.0, 1.0)
        
        return best_emotion, confidence
    
    def analyze_file(self, filepath: str, duration: Optional[float] = None) -> AudioFeatures:
        """
        分析音频文件
        
        Args:
            filepath: 音频文件路径
            duration: 加载时长
        
        Returns:
            AudioFeatures 对象
        """
        y, sr = self.load_audio(filepath, duration)
        return self.analyze(y, sr)


class VisualDynamicsController:
    """
    视觉动态控制器
    将音频特征映射到视觉参数
    """
    
    def __init__(self):
        # 情感到视觉参数的映射
        self.emotion_visual_map = {
            EmotionType.HAPPY: {
                'style_ratio': 0.7,           # 较艺术化
                'brightness': 1.2,             # 更亮
                'saturation': 1.4,             # 更饱和
                'motion_speed': 1.5,           # 更快的运动
                'motion_amplitude': 1.3,       # 更大的幅度
                'color_temperature': 'warm',   # 暖色调
            },
            EmotionType.SAD: {
                'style_ratio': 0.3,
                'brightness': 0.8,
                'saturation': 0.6,
                'motion_speed': 0.5,
                'motion_amplitude': 0.5,
                'color_temperature': 'cool',
            },
            EmotionType.CALM: {
                'style_ratio': 0.5,
                'brightness': 1.0,
                'saturation': 1.0,
                'motion_speed': 0.6,
                'motion_amplitude': 0.6,
                'color_temperature': 'neutral',
            },
            EmotionType.TENSE: {
                'style_ratio': 0.8,
                'brightness': 1.1,
                'saturation': 1.3,
                'motion_speed': 1.8,
                'motion_amplitude': 1.5,
                'color_temperature': 'warm',
            },
            EmotionType.ENERGETIC: {
                'style_ratio': 0.6,
                'brightness': 1.3,
                'saturation': 1.5,
                'motion_speed': 2.0,
                'motion_amplitude': 1.8,
                'color_temperature': 'warm',
            },
            EmotionType.DREAMY: {
                'style_ratio': 0.4,
                'brightness': 0.9,
                'saturation': 0.9,
                'motion_speed': 0.4,
                'motion_amplitude': 0.4,
                'color_temperature': 'cool',
            },
            EmotionType.MYSTERIOUS: {
                'style_ratio': 0.7,
                'brightness': 0.85,
                'saturation': 1.1,
                'motion_speed': 0.7,
                'motion_amplitude': 0.8,
                'color_temperature': 'cool',
            },
            EmotionType.ROMANTIC: {
                'style_ratio': 0.5,
                'brightness': 1.05,
                'saturation': 1.2,
                'motion_speed': 0.6,
                'motion_amplitude': 0.7,
                'color_temperature': 'warm',
            },
        }
        
        # 默认参数
        self.default_params = {
            'style_ratio': 0.5,
            'brightness': 1.0,
            'saturation': 1.0,
            'motion_speed': 1.0,
            'motion_amplitude': 1.0,
            'color_temperature': 'neutral',
        }
    
    def map_audio_to_visual(self,
                             audio_features: AudioFeatures,
                             time_position: float = 0.0) -> Dict:
        """
        将音频特征映射到视觉参数
        
        Args:
            audio_features: 音频特征
            time_position: 当前时间位置（秒）
        
        Returns:
            视觉参数字典
        """
        # 获取基础情感映射
        base_params = self.emotion_visual_map.get(
            audio_features.emotion,
            self.default_params
        ).copy()
        
        # 1. 基于节拍的动态调整
        # 计算当前时间是否在节拍附近
        beat_times = audio_features.beat_times
        if len(beat_times) > 0:
            # 找到最近的节拍
            nearest_beat = np.min(np.abs(beat_times - time_position))
            # 节拍强度因子（离节拍越近，因子越大）
            beat_factor = np.exp(-nearest_beat * 5)  # 指数衰减
            
            # 根据节拍调整运动参数
            base_params['motion_speed'] *= (1.0 + beat_factor * 0.5)
            base_params['motion_amplitude'] *= (1.0 + beat_factor * 0.3)
            base_params['brightness'] *= (1.0 + beat_factor * 0.1)
        
        # 2. 基于能量的实时调整
        if len(audio_features.rms_energy) > 0:
            # 计算当前帧的能量
            frame_duration = 0.023  # 默认的hop_length / sr
            frame_idx = int(time_position / frame_duration)
            frame_idx = min(frame_idx, len(audio_features.rms_energy) - 1)
            
            current_energy = audio_features.rms_energy[frame_idx]
            # 归一化能量因子
            energy_factor = current_energy / (audio_features.energy_mean + 1e-6)
            energy_factor = np.clip(energy_factor, 0.5, 2.0)
            
            # 应用能量因子
            base_params['motion_amplitude'] *= energy_factor
            base_params['brightness'] *= (0.9 + energy_factor * 0.2)
        
        # 3. 基于频谱质心的色调调整
        if len(audio_features.spectral_centroid) > 0:
            sc_mean = np.mean(audio_features.spectral_centroid)
            # 频谱质心越高，色调越冷/越亮
            if sc_mean > 3000:
                base_params['saturation'] *= 1.1
            elif sc_mean < 1500:
                base_params['saturation'] *= 0.95
        
        # 4. 基于速度的整体节奏调整
        tempo_factor = audio_features.tempo / 120.0  # 归一化到120BPM
        tempo_factor = np.clip(tempo_factor, 0.5, 2.0)
        base_params['motion_speed'] *= tempo_factor
        
        # 裁剪参数到合理范围
        base_params['style_ratio'] = np.clip(base_params['style_ratio'], 0.0, 1.0)
        base_params['brightness'] = np.clip(base_params['brightness'], 0.5, 1.5)
        base_params['saturation'] = np.clip(base_params['saturation'], 0.3, 2.0)
        base_params['motion_speed'] = np.clip(base_params['motion_speed'], 0.1, 3.0)
        base_params['motion_amplitude'] = np.clip(base_params['motion_amplitude'], 0.1, 3.0)
        
        # 添加元数据
        base_params['emotion'] = audio_features.emotion.value
        base_params['tempo'] = audio_features.tempo
        base_params['valence'] = audio_features.valence
        base_params['arousal'] = audio_features.arousal
        base_params['time_position'] = time_position
        
        return base_params
    
    def apply_visual_params(self,
                            image: Image.Image,
                            visual_params: Dict) -> Image.Image:
        """
        将视觉参数应用到图像
        
        Args:
            image: 输入图像
            visual_params: 视觉参数字典
        
        Returns:
            处理后的图像
        """
        result = image.copy()
        
        # 调整亮度
        brightness = visual_params.get('brightness', 1.0)
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(result)
            result = enhancer.enhance(brightness)
        
        # 调整饱和度
        saturation = visual_params.get('saturation', 1.0)
        if saturation != 1.0:
            enhancer = ImageEnhance.Color(result)
            result = enhancer.enhance(saturation)
        
        # 调整对比度（基于情感）
        # 可以根据需要添加更多调整
        
        return result
    
    def get_emotion_description(self, emotion: EmotionType) -> str:
        """获取情感描述"""
        descriptions = {
            EmotionType.HAPPY: "欢快、积极、明亮",
            EmotionType.SAD: "悲伤、忧郁、暗淡",
            EmotionType.CALM: "平静、放松、宁静",
            EmotionType.TENSE: "紧张、刺激、激动",
            EmotionType.ENERGETIC: "活力、动感、热情",
            EmotionType.DREAMY: "梦幻、轻柔、飘渺",
            EmotionType.MYSTERIOUS: "神秘、深邃、未知",
            EmotionType.ROMANTIC: "浪漫、温馨、柔和",
        }
        return descriptions.get(emotion, "中性情感")


class AudioVisualMapper:
    """
    听觉通感映射器 - 主接口类
    
    实时将音乐转化为视觉动态
    """
    
    def __init__(self):
        self.analyzer = AudioAnalyzer()
        self.controller = VisualDynamicsController()
        
        # 缓存的音频特征
        self._cached_features: Optional[AudioFeatures] = None
        self._cached_filepath: Optional[str] = None
    
    def analyze_music(self, filepath: str, duration: Optional[float] = None) -> AudioFeatures:
        """
        分析音乐文件
        
        Args:
            filepath: 音频文件路径
            duration: 分析时长（秒）
        
        Returns:
            音频特征
        """
        # 检查缓存
        if filepath == self._cached_filepath and self._cached_features is not None:
            return self._cached_features
        
        # 分析音频
        features = self.analyzer.analyze_file(filepath, duration)
        
        # 缓存
        self._cached_features = features
        self._cached_filepath = filepath
        
        return features
    
    def get_visual_params_at_time(self,
                                   audio_features: AudioFeatures,
                                   time_position: float) -> Dict:
        """
        获取指定时间点的视觉参数
        
        Args:
            audio_features: 音频特征
            time_position: 时间位置（秒）
        
        Returns:
            视觉参数字典
        """
        return self.controller.map_audio_to_visual(audio_features, time_position)
    
    def generate_visual_sequence(self,
                                  image: Image.Image,
                                  audio_features: AudioFeatures,
                                  num_frames: int = 60,
                                  fps: float = 30.0) -> List[Image.Image]:
        """
        生成与音乐同步的视觉序列
        
        Args:
            image: 基础图像
            audio_features: 音频特征
            num_frames: 帧数
            fps: 帧率
        
        Returns:
            图像帧列表
        """
        frames = []
        duration = num_frames / fps
        
        for i in range(num_frames):
            # 计算当前时间位置
            time_position = (i / num_frames) * min(duration, audio_features.duration)
            
            # 获取视觉参数
            params = self.get_visual_params_at_time(audio_features, time_position)
            
            # 应用参数到图像
            processed = self.controller.apply_visual_params(image, params)
            
            frames.append(processed)
        
        return frames
    
    def get_emotion_info(self, audio_features: AudioFeatures) -> Dict:
        """
        获取情感信息
        
        Args:
            audio_features: 音频特征
        
        Returns:
            情感信息字典
        """
        return {
            'emotion': audio_features.emotion.value,
            'emotion_name': audio_features.emotion.name,
            'description': self.controller.get_emotion_description(audio_features.emotion),
            'confidence': audio_features.emotion_confidence,
            'valence': audio_features.valence,
            'arousal': audio_features.arousal,
            'tempo': audio_features.tempo,
            'energy_mean': audio_features.energy_mean,
        }


# 便捷函数
def analyze_music_file(filepath: str, duration: float = None) -> AudioFeatures:
    """
    便捷函数：分析音乐文件
    
    Args:
        filepath: 音频文件路径
        duration: 分析时长
    
    Returns:
        音频特征
    """
    mapper = AudioVisualMapper()
    return mapper.analyze_music(filepath, duration)


def get_visual_params_for_music(audio_features: AudioFeatures,
                                 time_position: float = 0.0) -> Dict:
    """
    便捷函数：获取音乐的视觉参数
    
    Args:
        audio_features: 音频特征
        time_position: 时间位置
    
    Returns:
        视觉参数字典
    """
    mapper = AudioVisualMapper()
    return mapper.get_visual_params_at_time(audio_features, time_position)
