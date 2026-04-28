"""
物理光流约束模块
确保生成内容的运动逻辑符合真实世界的物理法则

核心功能：
1. 光流估计（相邻帧之间的运动向量）
2. 物理约束验证（速度、加速度、惯性）
3. 运动一致性检查
4. 光流可视化
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MotionType(Enum):
    """运动类型枚举"""
    TRANSLATION = "translation"       # 平移
    ROTATION = "rotation"             # 旋转
    SCALING = "scaling"               # 缩放
    DEFORMATION = "deformation"       # 变形
    COMPLEX = "complex"               # 复杂运动
    UNKNOWN = "unknown"               # 未知


@dataclass
class FlowField:
    """光流场数据类"""
    # 光流数据
    flow: np.ndarray  # shape: (height, width, 2), [:, :, 0] = x方向流动, [:, :, 1] = y方向流动
    
    # 元数据
    frame_shape: Tuple[int, int]
    is_backward: bool = False  # True表示从后一帧到前一帧
    
    # 派生属性（延迟计算）
    _magnitude: Optional[np.ndarray] = None
    _angle: Optional[np.ndarray] = None
    
    @property
    def magnitude(self) -> np.ndarray:
        """获取光流大小"""
        if self._magnitude is None:
            self._magnitude = np.sqrt(self.flow[..., 0] ** 2 + self.flow[..., 1] ** 2)
        return self._magnitude
    
    @property
    def angle(self) -> np.ndarray:
        """获取光流角度"""
        if self._angle is None:
            self._angle = np.arctan2(self.flow[..., 1], self.flow[..., 0])
        return self._angle
    
    def get_average_motion(self) -> Tuple[float, float]:
        """
        获取平均运动向量
        
        Returns:
            (平均x运动, 平均y运动)
        """
        return (float(np.mean(self.flow[..., 0])),
                float(np.mean(self.flow[..., 1])))
    
    def get_max_motion(self) -> Tuple[float, Tuple[int, int]]:
        """
        获取最大运动
        
        Returns:
            (最大运动大小, (x, y)位置)
        """
        max_val = float(np.max(self.magnitude))
        max_pos = np.unravel_index(np.argmax(self.magnitude), self.magnitude.shape)
        return max_val, (int(max_pos[1]), int(max_pos[0]))
    
    def classify_motion_type(self) -> MotionType:
        """
        分类运动类型
        
        Returns:
            MotionType 枚举
        """
        mag = self.magnitude
        if np.max(mag) < 0.1:
            return MotionType.UNKNOWN
        
        # 检查运动方向一致性
        angle_std = np.std(self.angle)
        mag_std = np.std(mag[magnitude > np.median(mag) * 0.5])
        
        if angle_std < 0.3:  # 弧度
            return MotionType.TRANSLATION
        elif angle_std < 1.0 and mag_std < np.mean(mag) * 0.5:
            return MotionType.ROTATION
        elif np.allclose(mag, mag[0, 0]):
            return MotionType.SCALING
        else:
            return MotionType.DEFORMATION


@dataclass
class PhysicsConstraints:
    """物理约束参数"""
    # 速度约束
    max_velocity: float = 50.0      # 最大速度（像素/帧）
    max_angular_velocity: float = 0.1  # 最大角速度（弧度/帧）
    
    # 加速度约束
    max_acceleration: float = 10.0   # 最大加速度
    
    # 惯性约束
    inertia_factor: float = 0.9      # 惯性因子（0-1，越小惯性越大）
    
    # 运动连续性约束
    max_motion_jump: float = 20.0    # 帧间最大运动跳变
    
    # 场景特定约束
    water_velocity_range: Tuple[float, float] = (0.5, 10.0)
    cloud_velocity_range: Tuple[float, float] = (0.1, 5.0)
    leaf_velocity_range: Tuple[float, float] = (0.1, 15.0)


class OpticalFlowEstimator:
    """光流估计器"""
    
    def __init__(self):
        # 可用的光流方法
        self.available_methods = []
        
        if CV2_AVAILABLE:
            self.available_methods.extend(['farneback', 'lucas_kanade'])
    
    def estimate_flow(self,
                      frame1: Image.Image,
                      frame2: Image.Image,
                      method: str = 'farneback') -> Optional[FlowField]:
        """
        估计两帧之间的光流
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            method: 光流方法 ('farneback' 或 'lucas_kanade')
        
        Returns:
            FlowField 对象，如果方法不可用则返回None
        """
        if not CV2_AVAILABLE:
            return None
        
        # 转换为灰度图
        gray1 = cv2.cvtColor(np.array(frame1), cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(np.array(frame2), cv2.COLOR_RGB2GRAY)
        
        if method == 'farneback':
            # Gunnar Farneback 方法
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
        elif method == 'lucas_kanade':
            # Lucas-Kanade 方法（需要特征点）
            # 这里简化为使用Farneback
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
        else:
            raise ValueError(f"Unknown optical flow method: {method}")
        
        return FlowField(
            flow=flow,
            frame_shape=frame1.size[::-1],
            is_backward=False
        )
    
    def visualize_flow(self, flow_field: FlowField, colormap: bool = True) -> Image.Image:
        """
        可视化光流
        
        Args:
            flow_field: 光流场
            colormap: 是否使用颜色编码
        
        Returns:
            可视化图像
        """
        if not CV2_AVAILABLE:
            # 简单的灰度可视化
            mag = flow_field.magnitude
            mag_normalized = (mag / (np.max(mag) + 1e-6) * 255).astype(np.uint8)
            return Image.fromarray(mag_normalized)
        
        if colormap:
            # 使用HSL颜色编码
            hsv = np.zeros((flow_field.flow.shape[0], flow_field.flow.shape[1], 3), dtype=np.uint8)
            hsv[..., 1] = 255
            
            # 角度 -> 色调 (0-180度)
            hsv[..., 0] = ((flow_field.angle + np.pi) / (2 * np.pi) * 180).astype(np.uint8)
            
            # 大小 -> 亮度
            mag = flow_field.magnitude
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            # 转换为RGB
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            return Image.fromarray(rgb)
        else:
            # 灰度可视化
            mag = flow_field.magnitude
            mag_normalized = (mag / (np.max(mag) + 1e-6) * 255).astype(np.uint8)
            return Image.fromarray(mag_normalized)


class MotionValidator:
    """运动验证器 - 检查运动是否符合物理规律"""
    
    def __init__(self, constraints: PhysicsConstraints = None):
        """
        初始化运动验证器
        
        Args:
            constraints: 物理约束参数
        """
        self.constraints = constraints or PhysicsConstraints()
        
        # 历史记录（用于惯性和连续性检查）
        self._motion_history: List[Tuple[float, float]] = []
    
    def validate_velocity(self, flow_field: FlowField) -> Dict:
        """
        验证速度约束
        
        Args:
            flow_field: 光流场
        
        Returns:
            验证结果字典
        """
        mag = flow_field.magnitude
        
        max_mag = float(np.max(mag))
        mean_mag = float(np.mean(mag))
        std_mag = float(np.std(mag))
        
        # 检查最大速度
        max_velocity_ok = max_mag <= self.constraints.max_velocity
        
        # 检查速度分布是否合理
        # 速度应该在合理范围内，不是全零或极端值
        velocity_distribution_ok = (
            mean_mag > 0.01 and  # 有运动
            mean_mag < self.constraints.max_velocity * 0.5  # 平均速度不过大
        )
        
        return {
            'valid': max_velocity_ok and velocity_distribution_ok,
            'max_velocity': max_mag,
            'mean_velocity': mean_mag,
            'std_velocity': std_mag,
            'max_velocity_ok': max_velocity_ok,
            'velocity_distribution_ok': velocity_distribution_ok,
        }
    
    def validate_acceleration(self,
                              flow1: FlowField,
                              flow2: FlowField) -> Dict:
        """
        验证加速度约束
        
        Args:
            flow1: 前一帧光流
            flow2: 当前帧光流
        
        Returns:
            验证结果字典
        """
        # 计算平均运动
        motion1 = flow1.get_average_motion()
        motion2 = flow2.get_average_motion()
        
        # 计算加速度
        delta_x = motion2[0] - motion1[0]
        delta_y = motion2[1] - motion1[1]
        acceleration = np.sqrt(delta_x ** 2 + delta_y ** 2)
        
        # 检查加速度
        acceleration_ok = acceleration <= self.constraints.max_acceleration
        
        return {
            'valid': acceleration_ok,
            'acceleration': float(acceleration),
            'motion1': motion1,
            'motion2': motion2,
        }
    
    def validate_continuity(self,
                            current_flow: FlowField,
                            history_length: int = 5) -> Dict:
        """
        验证运动连续性
        
        Args:
            current_flow: 当前光流
            history_length: 历史长度
        
        Returns:
            验证结果字典
        """
        current_motion = current_flow.get_average_motion()
        
        if len(self._motion_history) < 2:
            # 没有足够的历史
            self._motion_history.append(current_motion)
            if len(self._motion_history) > history_length:
                self._motion_history.pop(0)
            return {
                'valid': True,
                'insufficient_history': True,
                'motion': current_motion,
            }
        
        # 计算与前一帧的差异
        prev_motion = self._motion_history[-1]
        jump = np.sqrt(
            (current_motion[0] - prev_motion[0]) ** 2 +
            (current_motion[1] - prev_motion[1]) ** 2
        )
        
        jump_ok = jump <= self.constraints.max_motion_jump
        
        # 检查惯性（运动应该与历史平滑过渡）
        if len(self._motion_history) >= 3:
            # 预测运动（基于惯性）
            inertia = self.constraints.inertia_factor
            predicted_x = prev_motion[0] * inertia + self._motion_history[-2][0] * (1 - inertia)
            predicted_y = prev_motion[1] * inertia + self._motion_history[-2][1] * (1 - inertia)
            
            prediction_error = np.sqrt(
                (current_motion[0] - predicted_x) ** 2 +
                (current_motion[1] - predicted_y) ** 2
            )
            inertia_ok = prediction_error < self.constraints.max_motion_jump * 0.5
        else:
            inertia_ok = True
        
        # 更新历史
        self._motion_history.append(current_motion)
        if len(self._motion_history) > history_length:
            self._motion_history.pop(0)
        
        return {
            'valid': jump_ok and inertia_ok,
            'motion_jump': float(jump),
            'jump_ok': jump_ok,
            'inertia_ok': inertia_ok,
            'current_motion': current_motion,
            'predicted_motion': (predicted_x, predicted_y) if len(self._motion_history) >= 3 else None,
        }
    
    def validate_scene_motion(self,
                               flow_field: FlowField,
                               scene_type: str) -> Dict:
        """
        根据场景类型验证运动
        
        Args:
            flow_field: 光流场
            scene_type: 场景类型 ('water', 'cloud', 'leaf', etc.)
        
        Returns:
            验证结果字典
        """
        mean_mag = float(np.mean(flow_field.magnitude))
        
        scene_ranges = {
            'water': self.constraints.water_velocity_range,
            'cloud': self.constraints.cloud_velocity_range,
            'leaf': self.constraints.leaf_velocity_range,
        }
        
        valid_range = scene_ranges.get(scene_type, None)
        
        if valid_range is None:
            # 未知场景，默认通过
            return {
                'valid': True,
                'scene_type': scene_type,
                'mean_velocity': mean_mag,
                'unknown_scene': True,
            }
        
        # 检查是否在合理范围内
        in_range = valid_range[0] <= mean_mag <= valid_range[1]
        
        return {
            'valid': in_range,
            'scene_type': scene_type,
            'mean_velocity': mean_mag,
            'valid_range': valid_range,
        }
    
    def clear_history(self):
        """清除历史记录"""
        self._motion_history = []


class PhysicsConstraint:
    """
    物理约束器 - 主接口类
    
    确保生成内容的运动逻辑符合真实世界的物理法则
    """
    
    def __init__(self, constraints: PhysicsConstraints = None):
        """
        初始化物理约束器
        
        Args:
            constraints: 物理约束参数
        """
        self.constraints = constraints or PhysicsConstraints()
        self.flow_estimator = OpticalFlowEstimator()
        self.validator = MotionValidator(self.constraints)
    
    def check_motion_validity(self,
                               frame1: Image.Image,
                               frame2: Image.Image,
                               scene_type: str = None) -> Dict:
        """
        检查两帧之间的运动有效性
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            scene_type: 场景类型（可选）
        
        Returns:
            验证结果字典
        """
        # 估计光流
        flow = self.flow_estimator.estimate_flow(frame1, frame2)
        
        if flow is None:
            return {
                'valid': True,  # 无法检查时默认通过
                'optical_flow_available': False,
            }
        
        # 速度验证
        velocity_result = self.validator.validate_velocity(flow)
        
        # 连续性验证
        continuity_result = self.validator.validate_continuity(flow)
        
        # 场景特定验证
        scene_result = None
        if scene_type:
            scene_result = self.validator.validate_scene_motion(flow, scene_type)
        
        # 综合结果
        overall_valid = velocity_result['valid'] and continuity_result['valid']
        if scene_result:
            overall_valid = overall_valid and scene_result['valid']
        
        return {
            'valid': overall_valid,
            'optical_flow_available': True,
            'flow_field': {
                'mean_motion': flow.get_average_motion(),
                'max_magnitude': float(np.max(flow.magnitude)),
                'motion_type': flow.classify_motion_type().value,
            },
            'velocity_check': velocity_result,
            'continuity_check': continuity_result,
            'scene_check': scene_result,
        }
    
    def correct_motion(self,
                       frame: Image.Image,
                       flow_field: FlowField,
                       correction_strength: float = 0.5) -> Image.Image:
        """
        校正不符合物理规律的运动
        
        Args:
            frame: 当前帧
            flow_field: 光流场
            correction_strength: 校正强度 (0-1)
        
        Returns:
            校正后的图像
        """
        if not CV2_AVAILABLE:
            return frame.copy()
        
        # 计算需要的校正
        # 简化实现：使用历史运动进行平滑
        
        if len(self.validator._motion_history) >= 2:
            # 使用惯性预测
            inertia = self.constraints.inertia_factor
            prev1 = self.validator._motion_history[-1]
            prev2 = self.validator._motion_history[-2]
            
            # 预测的运动
            predicted = (
                prev1[0] * inertia + prev2[0] * (1 - inertia),
                prev1[1] * inertia + prev2[1] * (1 - inertia)
            )
            
            # 当前运动
            current = flow_field.get_average_motion()
            
            # 计算校正向量
            correction_x = (predicted[0] - current[0]) * correction_strength
            correction_y = (predicted[1] - current[1]) * correction_strength
            
            # 应用校正（简单的仿射变换）
            img_array = np.array(frame)
            rows, cols = img_array.shape[:2]
            
            # 仿射变换矩阵
            M = np.float32([
                [1, 0, correction_x],
                [0, 1, correction_y]
            ])
            
            # 应用变换
            corrected = cv2.warpAffine(img_array, M, (cols, rows),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
            
            return Image.fromarray(corrected)
        
        return frame.copy()
    
    def validate_video_sequence(self,
                                 frames: List[Image.Image],
                                 scene_type: str = None) -> List[Dict]:
        """
        验证整个视频序列
        
        Args:
            frames: 帧列表
            scene_type: 场景类型
        
        Returns:
            每对相邻帧的验证结果列表
        """
        self.validator.clear_history()
        
        results = []
        
        for i in range(len(frames) - 1):
            result = self.check_motion_validity(
                frames[i], frames[i + 1], scene_type
            )
            results.append(result)
        
        return results
    
    def visualize_flow_between_frames(self,
                                       frame1: Image.Image,
                                       frame2: Image.Image) -> Optional[Image.Image]:
        """
        可视化两帧之间的光流
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
        
        Returns:
            可视化图像
        """
        flow = self.flow_estimator.estimate_flow(frame1, frame2)
        
        if flow is None:
            return None
        
        return self.flow_estimator.visualize_flow(flow)


# 便捷函数
def check_motion_physics(frame1: Image.Image,
                          frame2: Image.Image,
                          scene_type: str = None) -> Dict:
    """
    便捷函数：检查运动物理有效性
    
    Args:
        frame1: 第一帧
        frame2: 第二帧
        scene_type: 场景类型
    
    Returns:
        验证结果
    """
    constraint = PhysicsConstraint()
    return constraint.check_motion_validity(frame1, frame2, scene_type)


def estimate_optical_flow(frame1: Image.Image,
                          frame2: Image.Image) -> Optional[FlowField]:
    """
    便捷函数：估计光流
    
    Args:
        frame1: 第一帧
        frame2: 第二帧
    
    Returns:
        光流场
    """
    estimator = OpticalFlowEstimator()
    return estimator.estimate_flow(frame1, frame2)
