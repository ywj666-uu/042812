"""
数据集处理模块
包含数据集类、数据加载器和图像变换
"""

import os
import random
from typing import Optional, Tuple, List, Callable

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def image_transform(image_size: int = 256,
                    is_training: bool = True,
                    use_augmentation: bool = True,
                    flip_probability: float = 0.5,
                    jitter_amount: int = 30) -> transforms.Compose:
    """
    创建图像变换流水线
    
    Args:
        image_size: 输出图像大小
        is_training: 是否为训练模式
        use_augmentation: 是否使用数据增强
        flip_probability: 随机翻转概率
        jitter_amount: 随机裁剪偏移量
    
    Returns:
        变换组合
    """
    transform_list = []
    
    if is_training and use_augmentation:
        # 训练时的数据增强
        # 随机缩放和裁剪
        transform_list.append(transforms.Resize((image_size + jitter_amount, image_size + jitter_amount)))
        transform_list.append(transforms.RandomCrop(image_size))
        
        # 随机水平翻转
        transform_list.append(transforms.RandomHorizontalFlip(p=flip_probability))
    else:
        # 验证/推理时的变换
        transform_list.append(transforms.Resize((image_size, image_size)))
    
    # 转换为张量
    transform_list.append(transforms.ToTensor())
    
    # 归一化到 [-1, 1]
    transform_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    
    return transforms.Compose(transform_list)


class SketchLandscapeDataset(Dataset):
    """
    涂鸦-风景成对数据集
    用于Pix2Pix等成对图像转换模型的训练
    """
    
    def __init__(self,
                 data_dir: str,
                 image_size: int = 256,
                 is_training: bool = True,
                 use_augmentation: bool = True,
                 sketch_folder: str = 'sketches',
                 landscape_folder: str = 'landscapes',
                 paired: bool = True,
                 file_extensions: List[str] = None):
        """
        初始化数据集
        
        Args:
            data_dir: 数据根目录
            image_size: 图像大小
            is_training: 是否为训练模式
            use_augmentation: 是否使用数据增强
            sketch_folder: 涂鸦图像文件夹名
            landscape_folder: 风景图像文件夹名
            paired: 是否为成对数据（涂鸦和风景一一对应）
            file_extensions: 支持的文件扩展名
        """
        super().__init__()
        
        self.data_dir = data_dir
        self.image_size = image_size
        self.is_training = is_training
        self.use_augmentation = use_augmentation
        self.paired = paired
        
        if file_extensions is None:
            self.file_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        else:
            self.file_extensions = file_extensions
        
        # 设置路径
        self.sketch_dir = os.path.join(data_dir, sketch_folder)
        self.landscape_dir = os.path.join(data_dir, landscape_folder)
        
        # 创建图像变换
        self.transform = image_transform(
            image_size=image_size,
            is_training=is_training,
            use_augmentation=use_augmentation
        )
        
        # 加载文件列表
        self.sketch_files, self.landscape_files = self._load_file_paths()
        
        print(f"数据集加载完成:")
        print(f"  - 涂鸦图像: {len(self.sketch_files)} 张")
        print(f"  - 风景图像: {len(self.landscape_files)} 张")
        print(f"  - 模式: {'训练' if is_training else '验证'}")
    
    def _load_file_paths(self) -> Tuple[List[str], List[str]]:
        """
        加载文件路径
        
        Returns:
            (涂鸦文件列表, 风景文件列表)
        """
        # 获取涂鸦文件
        sketch_files = []
        if os.path.exists(self.sketch_dir):
            for f in os.listdir(self.sketch_dir):
                if any(f.lower().endswith(ext) for ext in self.file_extensions):
                    sketch_files.append(os.path.join(self.sketch_dir, f))
        
        # 获取风景文件
        landscape_files = []
        if os.path.exists(self.landscape_dir):
            for f in os.listdir(self.landscape_dir):
                if any(f.lower().endswith(ext) for ext in self.file_extensions):
                    landscape_files.append(os.path.join(self.landscape_dir, f))
        
        # 排序以确保成对
        sketch_files.sort()
        landscape_files.sort()
        
        # 如果是成对数据，确保数量一致
        if self.paired and len(sketch_files) > 0 and len(landscape_files) > 0:
            min_len = min(len(sketch_files), len(landscape_files))
            sketch_files = sketch_files[:min_len]
            landscape_files = landscape_files[:min_len]
        
        return sketch_files, landscape_files
    
    def __len__(self) -> int:
        """返回数据集大小"""
        if self.paired:
            return len(self.sketch_files)
        else:
            # 非成对模式，返回较大的那个
            return max(len(self.sketch_files), len(self.landscape_files))
    
    def __getitem__(self, idx: int) -> dict:
        """
        获取数据项
        
        Args:
            idx: 索引
        
        Returns:
            包含涂鸦和风景图像的字典
        """
        # 获取涂鸦图像
        if len(self.sketch_files) > 0:
            sketch_idx = idx % len(self.sketch_files)
            sketch_path = self.sketch_files[sketch_idx]
            sketch_image = self._load_image(sketch_path)
            sketch_tensor = self.transform(sketch_image)
        else:
            # 如果没有涂鸦数据，使用空白图像
            sketch_tensor = torch.zeros(3, self.image_size, self.image_size)
            sketch_image = None
        
        # 获取风景图像
        if len(self.landscape_files) > 0:
            if self.paired:
                # 成对模式，使用相同索引
                landscape_idx = idx % len(self.landscape_files)
            else:
                # 非成对模式，随机选择
                landscape_idx = random.randint(0, len(self.landscape_files) - 1)
            
            landscape_path = self.landscape_files[landscape_idx]
            landscape_image = self._load_image(landscape_path)
            landscape_tensor = self.transform(landscape_image)
        else:
            # 如果没有风景数据，使用空白图像
            landscape_tensor = torch.zeros(3, self.image_size, self.image_size)
            landscape_image = None
        
        return {
            'sketch': sketch_tensor,
            'landscape': landscape_tensor,
            'sketch_path': sketch_path if len(self.sketch_files) > 0 else '',
            'landscape_path': landscape_path if len(self.landscape_files) > 0 else '',
        }
    
    def _load_image(self, path: str) -> Image.Image:
        """
        加载图像
        
        Args:
            path: 图像路径
        
        Returns:
            PIL图像对象
        """
        image = Image.open(path).convert('RGB')
        return image


class UnpairedSketchLandscapeDataset(Dataset):
    """
    非成对的涂鸦-风景数据集
    用于CycleGAN等非成对图像转换模型的训练
    """
    
    def __init__(self,
                 sketch_dir: str,
                 landscape_dir: str,
                 image_size: int = 256,
                 is_training: bool = True,
                 use_augmentation: bool = True):
        """
        初始化非成对数据集
        
        Args:
            sketch_dir: 涂鸦图像目录
            landscape_dir: 风景图像目录
            image_size: 图像大小
            is_training: 是否为训练模式
            use_augmentation: 是否使用数据增强
        """
        super().__init__()
        
        self.sketch_dir = sketch_dir
        self.landscape_dir = landscape_dir
        self.image_size = image_size
        self.is_training = is_training
        self.use_augmentation = use_augmentation
        
        # 文件扩展名
        self.file_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        # 创建图像变换
        self.transform = image_transform(
            image_size=image_size,
            is_training=is_training,
            use_augmentation=use_augmentation
        )
        
        # 加载文件列表
        self.sketch_files = self._load_files(sketch_dir)
        self.landscape_files = self._load_files(landscape_dir)
        
        print(f"非成对数据集加载完成:")
        print(f"  - 涂鸦图像: {len(self.sketch_files)} 张")
        print(f"  - 风景图像: {len(self.landscape_files)} 张")
    
    def _load_files(self, directory: str) -> List[str]:
        """加载目录中的图像文件"""
        files = []
        if os.path.exists(directory):
            for f in os.listdir(directory):
                if any(f.lower().endswith(ext) for ext in self.file_extensions):
                    files.append(os.path.join(directory, f))
        return sorted(files)
    
    def __len__(self) -> int:
        """返回数据集大小（使用较大的那个）"""
        return max(len(self.sketch_files), len(self.landscape_files))
    
    def __getitem__(self, idx: int) -> dict:
        """
        获取数据项
        
        Returns:
            包含涂鸦和风景图像的字典
        """
        # 涂鸦图像（顺序访问）
        sketch_idx = idx % len(self.sketch_files)
        sketch_path = self.sketch_files[sketch_idx]
        sketch_image = Image.open(sketch_path).convert('RGB')
        sketch_tensor = self.transform(sketch_image)
        
        # 风景图像（随机访问）
        landscape_idx = random.randint(0, len(self.landscape_files) - 1)
        landscape_path = self.landscape_files[landscape_idx]
        landscape_image = Image.open(landscape_path).convert('RGB')
        landscape_tensor = self.transform(landscape_image)
        
        return {
            'A': sketch_tensor,  # 域A: 涂鸦
            'B': landscape_tensor,  # 域B: 风景
            'A_path': sketch_path,
            'B_path': landscape_path,
        }


class SyntheticSketchGenerator:
    """
    合成涂鸦生成器
    用于从风景图像自动生成对应的涂鸦（当没有真实成对数据时）
    """
    
    def __init__(self,
                 edge_detection_method: str = 'canny',
                 line_thickness: int = 2,
                 blur_sigma: float = 1.0,
                 threshold1: int = 50,
                 threshold2: int = 150):
        """
        初始化合成涂鸦生成器
        
        Args:
            edge_detection_method: 边缘检测方法 ('canny' 或 'sobel')
            line_thickness: 线条粗细
            blur_sigma: 高斯模糊参数
            threshold1: Canny边缘检测低阈值
            threshold2: Canny边缘检测高阈值
        """
        self.edge_detection_method = edge_detection_method
        self.line_thickness = line_thickness
        self.blur_sigma = blur_sigma
        self.threshold1 = threshold1
        self.threshold2 = threshold2
    
    def generate_sketch(self, image: Image.Image) -> Image.Image:
        """
        从风景图像生成涂鸦
        
        Args:
            image: 输入的风景图像
        
        Returns:
            生成的涂鸦图像
        """
        try:
            import cv2
        except ImportError:
            # 如果没有OpenCV，使用简单的方法
            return self._simple_sketch(image)
        
        # 转换为numpy数组
        img_array = np.array(image)
        
        # 转换为灰度
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # 高斯模糊
        blurred = cv2.GaussianBlur(gray, (0, 0), self.blur_sigma)
        
        # 边缘检测
        if self.edge_detection_method == 'canny':
            edges = cv2.Canny(blurred, self.threshold1, self.threshold2)
        elif self.edge_detection_method == 'sobel':
            # Sobel边缘检测
            sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
            edges = cv2.magnitude(sobelx, sobely)
            edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
        else:
            raise ValueError(f'不支持的边缘检测方法: {self.edge_detection_method}')
        
        # 膨胀边缘以增加线条粗细
        if self.line_thickness > 1:
            kernel = np.ones((self.line_thickness, self.line_thickness), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)
        
        # 反转：黑色背景，白色线条 -> 白色背景，黑色线条
        sketch = 255 - edges
        
        # 转换为RGB
        sketch_rgb = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
        
        # 添加一些颜色提示（可选）
        # 使用原始图像的颜色信息创建更有意义的涂鸦
        
        return Image.fromarray(sketch_rgb)
    
    def _simple_sketch(self, image: Image.Image) -> Image.Image:
        """
        简单的涂鸦生成（不依赖OpenCV）
        
        Args:
            image: 输入图像
        
        Returns:
            生成的涂鸦图像
        """
        # 转换为灰度
        gray = image.convert('L')
        gray_array = np.array(gray)
        
        # 简单的边缘检测（使用梯度）
        dx = np.abs(np.diff(gray_array, axis=0))
        dy = np.abs(np.diff(gray_array, axis=1))
        
        # 填充边界
        dx_pad = np.pad(dx, ((0, 1), (0, 0)), mode='constant')
        dy_pad = np.pad(dy, ((0, 0), (0, 1)), mode='constant')
        
        # 合并边缘
        edges = dx_pad + dy_pad
        
        # 阈值化
        threshold = np.mean(edges) * 2
        edges = (edges > threshold).astype(np.uint8) * 255
        
        # 反转
        sketch = 255 - edges
        
        # 转换为RGB
        sketch_rgb = np.stack([sketch] * 3, axis=-1)
        
        return Image.fromarray(sketch_rgb)
    
    def generate_dataset(self,
                         input_dir: str,
                         output_dir: str,
                         file_extensions: List[str] = None):
        """
        批量生成涂鸦数据集
        
        Args:
            input_dir: 输入风景图像目录
            output_dir: 输出涂鸦图像目录
            file_extensions: 支持的文件扩展名
        """
        if file_extensions is None:
            file_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取输入文件
        input_files = []
        for f in os.listdir(input_dir):
            if any(f.lower().endswith(ext) for ext in file_extensions):
                input_files.append(os.path.join(input_dir, f))
        
        print(f"开始处理 {len(input_files)} 张图像...")
        
        for i, input_path in enumerate(input_files):
            try:
                # 加载图像
                image = Image.open(input_path).convert('RGB')
                
                # 生成涂鸦
                sketch = self.generate_sketch(image)
                
                # 保存
                filename = os.path.basename(input_path)
                output_path = os.path.join(output_dir, filename)
                sketch.save(output_path)
                
                if (i + 1) % 10 == 0:
                    print(f"  已处理 {i + 1}/{len(input_files)} 张图像")
            
            except Exception as e:
                print(f"  处理失败: {input_path}, 错误: {e}")
        
        print(f"处理完成！涂鸦图像已保存到: {output_dir}")


def get_data_loader(data_dir: str,
                    batch_size: int = 4,
                    image_size: int = 256,
                    is_training: bool = True,
                    use_augmentation: bool = True,
                    num_workers: int = 4,
                    pin_memory: bool = True,
                    paired: bool = True) -> DataLoader:
    """
    创建数据加载器
    
    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        image_size: 图像大小
        is_training: 是否为训练模式
        use_augmentation: 是否使用数据增强
        num_workers: 工作进程数
        pin_memory: 是否锁页内存
        paired: 是否为成对数据
    
    Returns:
        数据加载器
    """
    if paired:
        dataset = SketchLandscapeDataset(
            data_dir=data_dir,
            image_size=image_size,
            is_training=is_training,
            use_augmentation=use_augmentation,
            paired=paired
        )
    else:
        dataset = UnpairedSketchLandscapeDataset(
            sketch_dir=os.path.join(data_dir, 'sketches'),
            landscape_dir=os.path.join(data_dir, 'landscapes'),
            image_size=image_size,
            is_training=is_training,
            use_augmentation=use_augmentation
        )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_training
    )
    
    return dataloader


def tensor_to_image(tensor: torch.Tensor, 
                    normalize: bool = True) -> Image.Image:
    """
    将张量转换为PIL图像
    
    Args:
        tensor: 输入张量 (C, H, W) 或 (N, C, H, W)
        normalize: 是否从[-1, 1]反归一化到[0, 255]
    
    Returns:
        PIL图像对象
    """
    # 如果是批次，取第一张
    if tensor.dim() == 4:
        tensor = tensor[0]
    
    # 移到CPU并分离计算图
    tensor = tensor.cpu().detach()
    
    if normalize:
        # 从[-1, 1]反归一化到[0, 1]
        tensor = (tensor + 1.0) / 2.0
    
    # 限制范围
    tensor = torch.clamp(tensor, 0.0, 1.0)
    
    # 转换为numpy数组
    array = (tensor.numpy() * 255).astype(np.uint8)
    
    # 转换为PIL图像
    if array.shape[0] == 1:
        # 单通道
        image = Image.fromarray(array[0], mode='L')
    else:
        # 多通道（CHW -> HWC）
        array = np.transpose(array, (1, 2, 0))
        image = Image.fromarray(array, mode='RGB')
    
    return image


def image_to_tensor(image: Image.Image,
                    image_size: int = 256,
                    normalize: bool = True) -> torch.Tensor:
    """
    将PIL图像转换为张量
    
    Args:
        image: PIL图像
        image_size: 目标大小
        normalize: 是否归一化到[-1, 1]
    
    Returns:
        张量 (1, C, H, W)
    """
    # 调整大小
    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    
    # 转换为张量
    transform = transforms.ToTensor()
    tensor = transform(image)
    
    if normalize:
        # 归一化到[-1, 1]
        tensor = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(tensor)
    
    # 添加批次维度
    tensor = tensor.unsqueeze(0)
    
    return tensor
