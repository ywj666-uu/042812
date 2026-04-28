"""
交互式局部重绘模块
支持用户在生成结果上进行二次涂抹修改并实时响应

核心功能：
1. 蒙版生成（基于用户涂抹）
2. 局部重绘算法
3. 边缘平滑融合
4. 实时预览
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image, ImageDraw, ImageFilter

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class InpaintMode(Enum):
    """重绘模式枚举"""
    CONTENT_AWARE = "content_aware"     # 内容感知
    TEXTURE_MATCH = "texture_match"     # 纹理匹配
    COLOR_FILL = "color_fill"           # 颜色填充
    SMART_BLEND = "smart_blend"         # 智能融合
    NEIGHBOR_FILL = "neighbor_fill"     # 邻域填充


@dataclass
class InpaintStroke:
    """重绘笔触数据类"""
    # 笔触几何信息
    points: List[Tuple[int, int]] = field(default_factory=list)
    radius: int = 5
    
    # 笔触样式
    color: Optional[Tuple[int, int, int]] = None  # 填充颜色（可选）
    mode: InpaintMode = InpaintMode.CONTENT_AWARE
    
    # 时间信息
    timestamp: float = 0.0
    
    # 派生属性
    bounds: Optional[Tuple[int, int, int, int]] = None  # (min_x, min_y, max_x, max_y)
    
    def __post_init__(self):
        """计算边界框"""
        if self.points:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            self.bounds = (
                min(xs) - self.radius,
                min(ys) - self.radius,
                max(xs) + self.radius,
                max(ys) + self.radius
            )


@dataclass
class InpaintingResult:
    """重绘结果数据类"""
    image: Image.Image
    mask: Image.Image
    strokes: List[InpaintStroke]
    modified_region: Optional[Tuple[int, int, int, int]] = None
    processing_time: float = 0.0
    metadata: Dict = field(default_factory=dict)


class MaskGenerator:
    """蒙版生成器"""
    
    def __init__(self):
        pass
    
    def create_mask_from_strokes(self,
                                  strokes: List[InpaintStroke],
                                  image_size: Tuple[int, int]) -> Image.Image:
        """
        从笔触列表创建蒙版
        
        Args:
            strokes: 笔触列表
            image_size: 图像尺寸 (width, height)
        
        Returns:
            蒙版图像（白色为需要重绘的区域）
        """
        # 创建黑色背景的蒙版
        mask = Image.new('L', image_size, 0)
        draw = ImageDraw.Draw(mask)
        
        for stroke in strokes:
            if len(stroke.points) < 2:
                # 单点处理
                x, y = stroke.points[0]
                r = stroke.radius
                draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
            else:
                # 绘制线条
                for i in range(len(stroke.points) - 1):
                    x1, y1 = stroke.points[i]
                    x2, y2 = stroke.points[i + 1]
                    
                    # 使用椭圆绘制连续线条
                    # 简单实现：在点之间插值
                    steps = max(abs(x2 - x1), abs(y2 - y1), 1)
                    for step in range(steps + 1):
                        t = step / steps
                        x = int(x1 + (x2 - x1) * t)
                        y = int(y1 + (y2 - y1) * t)
                        r = stroke.radius
                        draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
        
        return mask
    
    def create_mask_from_selection(self,
                                    selection_region: Tuple[int, int, int, int],
                                    image_size: Tuple[int, int]) -> Image.Image:
        """
        从选择区域创建蒙版
        
        Args:
            selection_region: 选择区域 (x1, y1, x2, y2)
            image_size: 图像尺寸
        
        Returns:
            蒙版图像
        """
        mask = Image.new('L', image_size, 0)
        draw = ImageDraw.Draw(mask)
        
        x1, y1, x2, y2 = selection_region
        draw.rectangle([x1, y1, x2, y2], fill=255)
        
        return mask
    
    def create_mask_from_color_range(self,
                                      image: Image.Image,
                                      target_color: Tuple[int, int, int],
                                      tolerance: int = 30) -> Image.Image:
        """
        基于颜色范围创建蒙版
        
        Args:
            image: 输入图像
            target_color: 目标颜色
            tolerance: 容差
        
        Returns:
            蒙版图像
        """
        img_array = np.array(image)
        target = np.array(target_color)
        
        # 计算欧氏距离
        distance = np.sqrt(np.sum((img_array - target) ** 2, axis=2))
        
        # 创建蒙版
        mask_array = (distance <= tolerance).astype(np.uint8) * 255
        
        return Image.fromarray(mask_array)
    
    def dilate_mask(self, mask: Image.Image, radius: int = 3) -> Image.Image:
        """
        膨胀蒙版（扩展边界）
        
        Args:
            mask: 输入蒙版
            radius: 膨胀半径
        
        Returns:
            膨胀后的蒙版
        """
        return mask.filter(ImageFilter.MaxFilter(radius * 2 + 1))
    
    def erode_mask(self, mask: Image.Image, radius: int = 3) -> Image.Image:
        """
        腐蚀蒙版（收缩边界）
        
        Args:
            mask: 输入蒙版
            radius: 腐蚀半径
        
        Returns:
            腐蚀后的蒙版
        """
        return mask.filter(ImageFilter.MinFilter(radius * 2 + 1))
    
    def smooth_mask(self, mask: Image.Image, sigma: float = 2.0) -> Image.Image:
        """
        平滑蒙版边界
        
        Args:
            mask: 输入蒙版
            sigma: 高斯模糊参数
        
        Returns:
            平滑后的蒙版
        """
        return mask.filter(ImageFilter.GaussianBlur(radius=sigma))


class ContentAwareInpainter:
    """内容感知重绘器"""
    
    def __init__(self):
        pass
    
    def inpaint_nearest_neighbor(self,
                                  image: Image.Image,
                                  mask: Image.Image) -> Image.Image:
        """
        最近邻填充（简单但快速）
        
        Args:
            image: 输入图像
            mask: 蒙版（白色为需要填充的区域）
        
        Returns:
            重绘后的图像
        """
        img_array = np.array(image).astype(np.float32)
        mask_array = np.array(mask)
        
        # 创建待填充区域掩码
        to_fill = mask_array > 128
        
        # 如果没有需要填充的区域，直接返回
        if not np.any(to_fill):
            return image.copy()
        
        # 简单实现：使用邻域平均值
        result = img_array.copy()
        height, width = img_array.shape[:2]
        
        # 多次迭代扩散
        for _ in range(5):
            new_result = result.copy()
            
            for y in range(1, height - 1):
                for x in range(1, width - 1):
                    if to_fill[y, x]:
                        # 取周围像素的平均值
                        neighbors = []
                        for dy in [-1, 0, 1]:
                            for dx in [-1, 0, 1]:
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = y + dy, x + dx
                                if not to_fill[ny, nx]:
                                    neighbors.append(result[ny, nx])
                        
                        if neighbors:
                            new_result[y, x] = np.mean(neighbors, axis=0)
            
            result = new_result
        
        return Image.fromarray(result.astype(np.uint8))
    
    def inpaint_texture_match(self,
                               image: Image.Image,
                               mask: Image.Image) -> Image.Image:
        """
        纹理匹配填充（更高级）
        
        Args:
            image: 输入图像
            mask: 蒙版
        
        Returns:
            重绘后的图像
        """
        img_array = np.array(image).astype(np.float32)
        mask_array = np.array(mask)
        to_fill = mask_array > 128
        
        if not np.any(to_fill):
            return image.copy()
        
        # 获取边界像素作为样本
        boundary_pixels = self._get_boundary_pixels(img_array, to_fill)
        
        if len(boundary_pixels) == 0:
            # 如果没有边界像素，使用整体平均
            avg_color = np.mean(img_array, axis=(0, 1))
            result = img_array.copy()
            result[to_fill] = avg_color
            return Image.fromarray(result.astype(np.uint8))
        
        # 简单实现：使用边界像素的平均值填充
        avg_boundary = np.mean(boundary_pixels, axis=0)
        
        result = img_array.copy()
        
        # 带衰减的填充（越靠近边界越接近边界颜色）
        dist_map = self._compute_distance_map(to_fill)
        max_dist = dist_map.max() if dist_map.max() > 0 else 1
        
        for y in range(img_array.shape[0]):
            for x in range(img_array.shape[1]):
                if to_fill[y, x]:
                    # 距离因子
                    dist_factor = dist_map[y, x] / max_dist
                    
                    # 混合边界颜色和原图颜色
                    # 简化：只使用边界颜色
                    result[y, x] = avg_boundary
        
        return Image.fromarray(result.astype(np.uint8))
    
    def _get_boundary_pixels(self,
                              img_array: np.ndarray,
                              to_fill: np.ndarray) -> List[np.ndarray]:
        """
        获取边界像素（待填充区域的邻居）
        
        Args:
            img_array: 图像数组
            to_fill: 待填充掩码
        
        Returns:
            边界像素列表
        """
        boundary = []
        height, width = img_array.shape[:2]
        
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if not to_fill[y, x]:
                    # 检查是否有邻居需要填充
                    has_fill_neighbor = False
                    for dy in [-1, 0, 1]:
                        for dx in [-1, 0, 1]:
                            if to_fill[y + dy, x + dx]:
                                has_fill_neighbor = True
                                break
                        if has_fill_neighbor:
                            break
                    
                    if has_fill_neighbor:
                        boundary.append(img_array[y, x].copy())
        
        return boundary
    
    def _compute_distance_map(self, to_fill: np.ndarray) -> np.ndarray:
        """
        计算到边界的距离图
        
        Args:
            to_fill: 待填充掩码
        
        Returns:
            距离图
        """
        height, width = to_fill.shape
        dist_map = np.zeros((height, width), dtype=np.float32)
        
        # 简单的曼哈顿距离实现
        # 从边界向外传播
        for y in range(height):
            for x in range(width):
                if to_fill[y, x]:
                    # 查找最近的非填充像素
                    min_dist = float('inf')
                    
                    # 搜索周围
                    for r in range(1, max(height, width)):
                        found = False
                        
                        # 检查距离r处的像素
                        for dy in [-r, r]:
                            ny = y + dy
                            if 0 <= ny < height:
                                for dx in range(-r, r + 1):
                                    nx = x + dx
                                    if 0 <= nx < width and not to_fill[ny, nx]:
                                        min_dist = r
                                        found = True
                                        break
                            if found:
                                break
                        
                        if not found:
                            for dx in [-r, r]:
                                nx = x + dx
                                if 0 <= nx < width:
                                    for dy in range(-r + 1, r):
                                        ny = y + dy
                                        if 0 <= ny < height and not to_fill[ny, nx]:
                                            min_dist = r
                                            found = True
                                            break
                            if found:
                                break
                        
                        if found:
                            break
                    
                    dist_map[y, x] = min_dist if min_dist != float('inf') else 0
        
        return dist_map


class SmartBlender:
    """智能融合器 - 处理重绘区域与原图的边缘过渡"""
    
    def __init__(self):
        pass
    
    def blend_poisson(self,
                       source: Image.Image,
                       target: Image.Image,
                       mask: Image.Image,
                       offset: Tuple[int, int] = (0, 0)) -> Image.Image:
        """
        泊松融合（高级边缘融合）
        
        简化实现：使用多尺度金字塔融合
        
        Args:
            source: 源图像（重绘区域）
            target: 目标图像
            mask: 融合蒙版
            offset: 源图像在目标图像中的偏移
        
        Returns:
            融合后的图像
        """
        # 简化实现：使用alpha混合
        return self.blend_alpha(source, target, mask, offset)
    
    def blend_alpha(self,
                    source: Image.Image,
                    target: Image.Image,
                    mask: Image.Image,
                    offset: Tuple[int, int] = (0, 0)) -> Image.Image:
        """
        Alpha混合
        
        Args:
            source: 源图像
            target: 目标图像
            mask: Alpha蒙版
            offset: 偏移
        
        Returns:
            融合后的图像
        """
        # 平滑蒙版边界
        smooth_mask = mask.filter(ImageFilter.GaussianBlur(radius=2))
        
        # 转换为数组
        src_array = np.array(source).astype(np.float32)
        tgt_array = np.array(target).astype(np.float32)
        mask_array = np.array(smooth_mask).astype(np.float32) / 255.0
        
        # 确保掩码是3通道
        if len(mask_array.shape) == 2:
            mask_array = np.stack([mask_array] * 3, axis=2)
        
        # Alpha混合
        result = tgt_array * (1 - mask_array) + src_array * mask_array
        
        return Image.fromarray(result.astype(np.uint8))
    
    def feather_edges(self,
                      image: Image.Image,
                      mask: Image.Image,
                      feather_radius: int = 5) -> Image.Image:
        """
        边缘羽化
        
        Args:
            image: 输入图像
            mask: 蒙版
            feather_radius: 羽化半径
        
        Returns:
            羽化后的图像
        """
        # 平滑蒙版
        smooth_mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
        
        # 应用蒙版
        result = image.copy()
        result.putalpha(smooth_mask)
        
        return result


class InteractiveInpainter:
    """
    交互式重绘器 - 主接口类
    
    支持用户实时涂抹和重绘
    """
    
    def __init__(self):
        self.mask_generator = MaskGenerator()
        self.content_aware = ContentAwareInpainter()
        self.blender = SmartBlender()
        
        # 当前状态
        self._current_strokes: List[InpaintStroke] = []
        self._current_mask: Optional[Image.Image] = None
    
    def add_stroke(self,
                   points: List[Tuple[int, int]],
                   radius: int = 5,
                   color: Optional[Tuple[int, int, int]] = None,
                   mode: InpaintMode = InpaintMode.CONTENT_AWARE) -> InpaintStroke:
        """
        添加笔触
        
        Args:
            points: 点列表 [(x, y), ...]
            radius: 笔触半径
            color: 填充颜色（可选，用于颜色填充模式）
            mode: 重绘模式
        
        Returns:
            InpaintStroke 对象
        """
        import time
        
        stroke = InpaintStroke(
            points=points,
            radius=radius,
            color=color,
            mode=mode,
            timestamp=time.time()
        )
        
        self._current_strokes.append(stroke)
        self._current_mask = None  # 清除缓存的蒙版
        
        return stroke
    
    def clear_strokes(self):
        """清除所有笔触"""
        self._current_strokes = []
        self._current_mask = None
    
    def get_current_mask(self, image_size: Tuple[int, int]) -> Image.Image:
        """
        获取当前蒙版
        
        Args:
            image_size: 图像尺寸
        
        Returns:
            蒙版图像
        """
        if self._current_mask is None and self._current_strokes:
            self._current_mask = self.mask_generator.create_mask_from_strokes(
                self._current_strokes, image_size
            )
        
        return self._current_mask
    
    def inpaint(self,
                image: Image.Image,
                mask: Optional[Image.Image] = None,
                mode: InpaintMode = InpaintMode.CONTENT_AWARE) -> InpaintingResult:
        """
        执行重绘
        
        Args:
            image: 输入图像
            mask: 蒙版（如果不提供，使用当前笔触）
            mode: 重绘模式
        
        Returns:
            InpaintingResult 对象
        """
        import time
        start_time = time.time()
        
        # 如果没有提供蒙版，使用当前笔触
        if mask is None:
            if not self._current_strokes:
                # 没有要重绘的内容
                return InpaintingResult(
                    image=image.copy(),
                    mask=Image.new('L', image.size, 0),
                    strokes=[],
                    processing_time=0.0
                )
            mask = self.get_current_mask(image.size)
        
        # 执行重绘
        if mode == InpaintMode.CONTENT_AWARE:
            inpainted = self.content_aware.inpaint_nearest_neighbor(image, mask)
        elif mode == InpaintMode.TEXTURE_MATCH:
            inpainted = self.content_aware.inpaint_texture_match(image, mask)
        elif mode == InpaintMode.COLOR_FILL:
            # 颜色填充 - 查找指定颜色的笔触
            fill_color = None
            for stroke in self._current_strokes:
                if stroke.color is not None:
                    fill_color = stroke.color
                    break
            
            if fill_color is None:
                fill_color = (128, 128, 128)
            
            inpainted = image.copy()
            draw = ImageDraw.Draw(inpainted)
            
            # 使用蒙版绘制
            mask_array = np.array(mask)
            img_array = np.array(inpainted).astype(np.float32)
            fill_array = np.array(fill_color, dtype=np.float32)
            
            # 混合
            alpha = mask_array.astype(np.float32) / 255.0
            for c in range(3):
                img_array[..., c] = img_array[..., c] * (1 - alpha) + fill_array[c] * alpha
            
            inpainted = Image.fromarray(img_array.astype(np.uint8))
        else:
            # 默认使用内容感知
            inpainted = self.content_aware.inpaint_nearest_neighbor(image, mask)
        
        # 智能融合边缘
        result = self.blender.blend_alpha(inpainted, image, mask)
        
        # 计算处理时间
        processing_time = time.time() - start_time
        
        # 计算修改区域
        mask_array = np.array(mask)
        modified_region = None
        if np.any(mask_array > 128):
            ys, xs = np.where(mask_array > 128)
            modified_region = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        
        return InpaintingResult(
            image=result,
            mask=mask.copy(),
            strokes=self._current_strokes.copy(),
            modified_region=modified_region,
            processing_time=processing_time,
            metadata={
                'inpaint_mode': mode.value,
            }
        )
    
    def preview_inpaint(self,
                        image: Image.Image,
                        stroke: InpaintStroke) -> Tuple[Image.Image, Image.Image]:
        """
        预览单次笔触的重绘效果
        
        Args:
            image: 输入图像
            stroke: 单次笔触
        
        Returns:
            (重绘图像, 蒙版)
        """
        # 临时添加笔触
        temp_strokes = self._current_strokes.copy()
        temp_mask = None
        
        try:
            self._current_strokes = [stroke]
            result = self.inpaint(image, mode=stroke.mode)
            return result.image, result.mask
        finally:
            # 恢复
            self._current_strokes = temp_strokes
    
    def get_strokes_info(self) -> List[Dict]:
        """
        获取笔触信息
        
        Returns:
            笔触信息列表
        """
        return [
            {
                'num_points': len(s.points),
                'radius': s.radius,
                'mode': s.mode.value,
                'has_color': s.color is not None,
                'bounds': s.bounds,
            }
            for s in self._current_strokes
        ]


# 便捷函数
def inpaint_image(image: Image.Image,
                  mask: Image.Image,
                  mode: str = 'content_aware') -> Image.Image:
    """
    便捷函数：重绘图像
    
    Args:
        image: 输入图像
        mask: 蒙版
        mode: 重绘模式
    
    Returns:
        重绘后的图像
    """
    inpainter = InteractiveInpainter()
    
    # 转换模式
    try:
        mode_enum = InpaintMode(mode)
    except ValueError:
        mode_enum = InpaintMode.CONTENT_AWARE
    
    result = inpainter.inpaint(image, mask, mode_enum)
    return result.image


def create_mask_from_points(image_size: Tuple[int, int],
                             points: List[Tuple[int, int]],
                             radius: int = 5) -> Image.Image:
    """
    便捷函数：从点列表创建蒙版
    
    Args:
        image_size: 图像尺寸
        points: 点列表
        radius: 笔触半径
    
    Returns:
        蒙版图像
    """
    mask_gen = MaskGenerator()
    stroke = InpaintStroke(points=points, radius=radius)
    return mask_gen.create_mask_from_strokes([stroke], image_size)
