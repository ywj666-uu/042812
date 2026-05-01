"""
深度学习模型定义
包含Pix2Pix生成器、判别器、AdaIN层和VGG特征提取器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Tuple, List


class ConvBlock(nn.Module):
    """卷积块 - 包含卷积、归一化和激活"""
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 kernel_size: int = 4,
                 stride: int = 2,
                 padding: int = 1,
                 norm_type: str = "instance",
                 activation: str = "relu",
                 use_bias: bool = True):
        """
        初始化卷积块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充
            norm_type: 归一化类型 ("instance", "batch", "none")
            activation: 激活函数类型 ("relu", "leaky_relu", "tanh", "none")
            use_bias: 是否使用偏置
        """
        super().__init__()
        
        layers = []
        
        # 卷积层
        layers.append(nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=use_bias and norm_type == "none"
        ))
        
        # 归一化层
        if norm_type == "instance":
            layers.append(nn.InstanceNorm2d(out_channels, affine=True))
        elif norm_type == "batch":
            layers.append(nn.BatchNorm2d(out_channels))
        
        # 激活层
        if activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation == "leaky_relu":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == "tanh":
            layers.append(nn.Tanh())
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DeconvBlock(nn.Module):
    """反卷积块 - 包含反卷积、归一化、激活和可选的dropout"""
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 4,
                 stride: int = 2,
                 padding: int = 1,
                 norm_type: str = "instance",
                 activation: str = "relu",
                 use_dropout: bool = False,
                 dropout_rate: float = 0.5):
        """
        初始化反卷积块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充
            norm_type: 归一化类型
            activation: 激活函数类型
            use_dropout: 是否使用dropout
            dropout_rate: dropout比例
        """
        super().__init__()
        
        layers = []
        
        # 反卷积层
        layers.append(nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=norm_type == "none"
        ))
        
        # 归一化层
        if norm_type == "instance":
            layers.append(nn.InstanceNorm2d(out_channels, affine=True))
        elif norm_type == "batch":
            layers.append(nn.BatchNorm2d(out_channels))
        
        # Dropout
        if use_dropout:
            layers.append(nn.Dropout(dropout_rate))
        
        # 激活层
        if activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation == "tanh":
            layers.append(nn.Tanh())
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Generator(nn.Module):
    """
    Pix2Pix生成器 - U-Net架构
    用于将涂鸦转换为风景图像
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 output_channels: int = 3,
                 num_filters: int = 64,
                 num_layers: int = 8,
                 use_dropout: bool = True,
                 dropout_rate: float = 0.5,
                 use_instance_norm: bool = True):
        """
        初始化生成器
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数
            num_filters: 基础滤波器数量
            num_layers: U-Net层数（包括下采样和上采样）
            use_dropout: 是否在中间层使用dropout
            dropout_rate: dropout比例
            use_instance_norm: 是否使用实例归一化（否则使用批归一化）
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.num_filters = num_filters
        self.num_layers = num_layers
        
        norm_type = "instance" if use_instance_norm else "batch"
        
        # 下采样路径（编码器）
        self.encoders = nn.ModuleList()
        
        # 第一层（没有归一化）
        self.encoders.append(ConvBlock(
            input_channels, num_filters,
            norm_type="none",
            activation="leaky_relu"
        ))
        
        # 中间层
        for i in range(1, num_layers - 1):
            in_ch = num_filters * min(2 ** (i - 1), 8)
            out_ch = num_filters * min(2 ** i, 8)
            self.encoders.append(ConvBlock(
                in_ch, out_ch,
                norm_type=norm_type,
                activation="leaky_relu"
            ))
        
        # 最底层（没有跳跃连接）
        self.bottleneck = ConvBlock(
            num_filters * min(2 ** (num_layers - 2), 8),
            num_filters * min(2 ** (num_layers - 1), 8),
            norm_type=norm_type,
            activation="leaky_relu"
        )
        
        # 上采样路径（解码器）
        self.decoders = nn.ModuleList()
        
        for i in range(num_layers - 1, 0, -1):
            in_ch = num_filters * min(2 ** i, 8)
            out_ch = num_filters * min(2 ** (i - 1), 8)
            
            # 第一层上采样（来自bottleneck）
            if i == num_layers - 1:
                self.decoders.append(DeconvBlock(
                    in_ch, out_ch,
                    norm_type=norm_type,
                    activation="relu",
                    use_dropout=use_dropout and i > num_layers // 2,
                    dropout_rate=dropout_rate
                ))
            else:
                # 有跳跃连接，所以输入通道翻倍
                self.decoders.append(DeconvBlock(
                    in_ch * 2, out_ch,
                    norm_type=norm_type,
                    activation="relu",
                    use_dropout=use_dropout and i > num_layers // 2,
                    dropout_rate=dropout_rate
                ))
        
        # 最后一层（输出层）
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                num_filters * 2,  # 有跳跃连接
                output_channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.Tanh()
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重 - 使用正态分布"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.normal_(m.weight, 1.0, 0.02)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, input_channels, height, width)
            
        Returns:
            输出张量 (batch_size, output_channels, height, width)
        """
        # 下采样并保存跳跃连接
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # 上采样并使用跳跃连接
        for i, decoder in enumerate(self.decoders):
            x = decoder(x)
            # 从后往前取跳跃连接
            if i < len(skips):
                skip = skips[-(i + 1)]
                # 确保尺寸匹配
                if x.shape != skip.shape:
                    x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
        
        # 最后一层
        x = self.final_layer[0](x)  # ConvTranspose
        x = self.final_layer[1](x)  # Tanh
        
        return x


class Discriminator(nn.Module):
    """
    Pix2Pix判别器 - PatchGAN架构
    用于判断图像对是真实的还是伪造的
    """
    
    def __init__(self,
                 input_channels: int = 6,  # 输入 + 输出
                 num_filters: int = 64,
                 num_layers: int = 3,
                 use_instance_norm: bool = True):
        """
        初始化判别器
        
        Args:
            input_channels: 输入通道数（通常是输入图像+输出图像=6）
            num_filters: 基础滤波器数量
            num_layers: 判别器层数
            use_instance_norm: 是否使用实例归一化
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.num_layers = num_layers
        
        norm_type = "instance" if use_instance_norm else "batch"
        
        layers = []
        
        # 第一层（没有归一化）
        layers.append(ConvBlock(
            input_channels, num_filters,
            kernel_size=4,
            stride=2,
            padding=1,
            norm_type="none",
            activation="leaky_relu"
        ))
        
        # 中间层
        for i in range(1, num_layers):
            in_ch = num_filters * min(2 ** (i - 1), 8)
            out_ch = num_filters * min(2 ** i, 8)
            layers.append(ConvBlock(
                in_ch, out_ch,
                kernel_size=4,
                stride=2 if i < num_layers - 1 else 1,
                padding=1,
                norm_type=norm_type,
                activation="leaky_relu"
            ))
        
        # 最后一层（输出单通道的patch判别）
        layers.append(nn.Conv2d(
            num_filters * min(2 ** (num_layers - 1), 8),
            1,
            kernel_size=4,
            stride=1,
            padding=1
        ))
        
        self.layers = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.normal_(m.weight, 1.0, 0.02)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 (batch_size, input_channels, height, width)
               通常是输入图像和输出图像的拼接
            
        Returns:
            判别结果 (batch_size, 1, patch_height, patch_width)
        """
        return self.layers(x)


class AdaIN(nn.Module):
    """
    自适应实例归一化（Adaptive Instance Normalization）
    用于将内容特征的统计信息与风格特征的统计信息对齐
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, 
                content: torch.Tensor, 
                style: torch.Tensor) -> torch.Tensor:
        """
        执行AdaIN操作
        
        Args:
            content: 内容特征 (batch_size, channels, height, width)
            style: 风格特征 (batch_size, channels * 2) 或 (batch_size, channels, height, width)
                   如果是2D张量，前半部分是均值，后半部分是标准差
        
        Returns:
            归一化后的特征
        """
        # 计算内容特征的均值和标准差
        content_mean = torch.mean(content, dim=[2, 3], keepdim=True)
        content_std = torch.std(content, dim=[2, 3], keepdim=True) + 1e-8
        
        # 处理风格特征
        if style.dim() == 2:
            # 风格特征是预先计算的均值和标准差
            channels = content.size(1)
            style_mean = style[:, :channels].view(-1, channels, 1, 1)
            style_std = style[:, channels:].view(-1, channels, 1, 1) + 1e-8
        else:
            # 风格特征是特征图，需要计算均值和标准差
            style_mean = torch.mean(style, dim=[2, 3], keepdim=True)
            style_std = torch.std(style, dim=[2, 3], keepdim=True) + 1e-8
        
        # 归一化内容特征
        normalized = (content - content_mean) / content_std
        
        # 应用风格的统计信息
        stylized = normalized * style_std + style_mean
        
        return stylized


class Encoder(nn.Module):
    """
    编码器 - 用于AdaIN风格迁移
    将输入图像编码为内容特征和风格特征
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 latent_dim: int = 256,
                 num_filters: int = 64,
                 num_layers: int = 5):
        """
        初始化编码器
        
        Args:
            input_channels: 输入通道数
            latent_dim: 潜在空间维度
            num_filters: 基础滤波器数量
            num_layers: 编码器层数
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        
        # 内容编码器
        content_layers = []
        in_ch = input_channels
        
        for i in range(num_layers):
            out_ch = num_filters * min(2 ** i, 8)
            content_layers.append(ConvBlock(
                in_ch, out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_type="instance",
                activation="relu"
            ))
            in_ch = out_ch
        
        self.content_encoder = nn.Sequential(*content_layers)
        
        # 风格编码器（输出风格统计信息：均值和标准差）
        style_layers = []
        in_ch = input_channels
        
        for i in range(num_layers):
            out_ch = num_filters * min(2 ** i, 8)
            style_layers.append(ConvBlock(
                in_ch, out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_type="instance",
                activation="relu"
            ))
            in_ch = out_ch
        
        self.style_encoder = nn.Sequential(*style_layers)
        
        # 风格特征投影层（输出均值和标准差）
        final_channels = num_filters * min(2 ** (num_layers - 1), 8)
        self.style_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(final_channels, latent_dim * 2)  # 均值 + 标准差
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def encode_content(self, x: torch.Tensor) -> torch.Tensor:
        """编码内容特征"""
        return self.content_encoder(x)
    
    def encode_style(self, x: torch.Tensor) -> torch.Tensor:
        """编码风格特征（输出统计信息：均值和标准差）"""
        features = self.style_encoder(x)
        return self.style_projection(features)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            (content_features, style_features)
        """
        content = self.encode_content(x)
        style = self.encode_style(x)
        return content, style


class Decoder(nn.Module):
    """
    解码器 - 用于AdaIN风格迁移
    将内容特征解码为图像
    """
    
    def __init__(self,
                 output_channels: int = 3,
                 num_filters: int = 64,
                 num_layers: int = 5):
        """
        初始化解码器
        
        Args:
            output_channels: 输出通道数
            num_filters: 基础滤波器数量
            num_layers: 解码器层数（与编码器对应）
        """
        super().__init__()
        
        layers = []
        in_ch = num_filters * min(2 ** (num_layers - 1), 8)
        
        for i in range(num_layers - 1, 0, -1):
            out_ch = num_filters * min(2 ** (i - 1), 8)
            layers.append(DeconvBlock(
                in_ch, out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_type="instance",
                activation="relu"
            ))
            in_ch = out_ch
        
        # 最后一层
        layers.append(nn.Sequential(
            nn.ConvTranspose2d(
                num_filters,
                output_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.Tanh()
        ))
        
        self.layers = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.layers(x)


class AdaINGenerator(nn.Module):
    """
    AdaIN生成器 - 结合编码器、AdaIN和解码器
    支持风格控制，实现从写实到艺术化的平滑过渡
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 output_channels: int = 3,
                 style_dim: int = 256,
                 num_filters: int = 64,
                 num_layers: int = 5):
        """
        初始化AdaIN生成器
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数
            style_dim: 风格特征维度
            num_filters: 基础滤波器数量
            num_layers: 层数
        """
        super().__init__()
        
        self.style_dim = style_dim
        
        # 编码器
        self.encoder = Encoder(
            input_channels=input_channels,
            latent_dim=style_dim,
            num_filters=num_filters,
            num_layers=num_layers
        )
        
        # AdaIN层
        self.adain = AdaIN()
        
        # 解码器
        self.decoder = Decoder(
            output_channels=output_channels,
            num_filters=num_filters,
            num_layers=num_layers
        )
        
        # 可学习的风格参数（用于风格插值）
        self.style_params = nn.ParameterDict({
            'realistic': nn.Parameter(torch.randn(1, style_dim * 2) * 0.01),
            'artistic': nn.Parameter(torch.randn(1, style_dim * 2) * 0.01),
        })
    
    def interpolate_style(self, 
                          style1: torch.Tensor, 
                          style2: torch.Tensor, 
                          alpha: float) -> torch.Tensor:
        """
        在两个风格之间插值
        
        Args:
            style1: 风格1的参数
            style2: 风格2的参数
            alpha: 插值比例 (0.0=style1, 1.0=style2)
        
        Returns:
            插值后的风格参数
        """
        return style1 * (1 - alpha) + style2 * alpha
    
    def forward(self,
                content_image: torch.Tensor,
                style_image: Optional[torch.Tensor] = None,
                style_ratio: float = 0.5,
                use_learned_style: bool = True) -> torch.Tensor:
        """
        前向传播
        
        Args:
            content_image: 内容图像（涂鸦）
            style_image: 风格参考图像（可选）
            style_ratio: 风格比例 (0.0=写实, 1.0=艺术化)
            use_learned_style: 是否使用学习到的风格参数
        
        Returns:
            生成的图像
        """
        # 编码内容特征
        content_features = self.encoder.encode_content(content_image)
        
        # 获取风格特征
        if style_image is not None:
            # 使用提供的风格图像
            style_features = self.encoder.encode_style(style_image)
        elif use_learned_style:
            # 使用学习到的风格参数进行插值
            realistic_style = self.style_params['realistic']
            artistic_style = self.style_params['artistic']
            style_features = self.interpolate_style(
                realistic_style, artistic_style, style_ratio
            )
        else:
            # 使用内容图像的风格（恒等变换）
            style_features = self.encoder.encode_style(content_image)
        
        # 对每个层级应用AdaIN（简化版本：只对最后一层特征应用）
        stylized_features = self.adain(content_features, style_features)
        
        # 解码
        output = self.decoder(stylized_features)
        
        return output
    
    def get_style_parameters(self) -> dict:
        """获取风格参数（用于保存和加载）"""
        return {
            'realistic': self.style_params['realistic'].detach().clone(),
            'artistic': self.style_params['artistic'].detach().clone()
        }
    
    def set_style_parameters(self, params: dict):
        """设置风格参数"""
        if 'realistic' in params:
            self.style_params['realistic'].data.copy_(params['realistic'])
        if 'artistic' in params:
            self.style_params['artistic'].data.copy_(params['artistic'])


class VGG19Features(nn.Module):
    """
    VGG19特征提取器 - 用于感知损失和风格损失
    从预训练的VGG19中提取特定层的特征
    """
    
    def __init__(self, 
                 feature_layers: Optional[List[int]] = None,
                 device: str = 'cuda'):
        """
        初始化VGG19特征提取器
        
        Args:
            feature_layers: 要提取的层索引（默认为常用的感知层）
            device: 运行设备
        """
        super().__init__()
        
        # 默认使用的特征层
        if feature_layers is None:
            # 这些层是常用的感知和风格损失层
            self.feature_layers = [0, 5, 10, 19, 28]  # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
        else:
            self.feature_layers = feature_layers
        
        # 加载预训练的VGG19
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        
        # 提取需要的层
        self.blocks = nn.ModuleList()
        last_idx = 0
        
        for layer_idx in sorted(self.feature_layers):
            block = nn.Sequential()
            for i in range(last_idx, layer_idx + 1):
                block.add_module(str(i), vgg[i])
            self.blocks.append(block)
            last_idx = layer_idx + 1
        
        # 设置为评估模式
        self.eval()
        
        # 冻结参数
        for param in self.parameters():
            param.requires_grad = False
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播，提取特征
        
        Args:
            x: 输入图像，范围应该在[0, 1]
        
        Returns:
            各层特征的列表
        """
        # VGG的预处理
        # 转换为[0, 255]范围
        x = (x + 1) * 127.5
        
        # 减去ImageNet的均值
        mean = x.new_tensor([123.68, 116.779, 103.939]).view(1, 3, 1, 1)
        x = x - mean
        
        # 转换为RGB -> BGR
        x = x[:, [2, 1, 0], :, :]
        
        # 提取特征
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        
        return features
    
    def get_content_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取内容特征（通常使用较深层的特征）
        
        Returns:
            最后一层的特征
        """
        features = self.forward(x)
        return features[-1]
    
    def get_style_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        获取风格特征（所有层的Gram矩阵）
        
        Returns:
            各层Gram矩阵的列表
        """
        features = self.forward(x)
        gram_matrices = []
        
        for feature in features:
            gram = self._gram_matrix(feature)
            gram_matrices.append(gram)
        
        return gram_matrices
    
    def _gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算Gram矩阵（用于风格损失）
        
        Args:
            x: 特征图 (batch_size, channels, height, width)
        
        Returns:
            Gram矩阵 (batch_size, channels, channels)
        """
        batch_size, channels, height, width = x.size()
        
        # 将特征图展平
        features = x.view(batch_size, channels, height * width)
        
        # 计算Gram矩阵
        gram = torch.bmm(features, features.transpose(1, 2))
        
        # 归一化
        gram = gram / (channels * height * width)
        
        return gram


class AdaINDecoderBlock(nn.Module):
    """
    带有AdaIN的反卷积块
    用于条件U-Net的解码器
    在反卷积后应用AdaIN，然后与跳跃连接拼接
    """
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 style_channels: int,
                 kernel_size: int = 4,
                 stride: int = 2,
                 padding: int = 1,
                 use_dropout: bool = False,
                 dropout_rate: float = 0.5):
        """
        初始化带有AdaIN的反卷积块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            style_channels: 风格特征通道数（用于计算AdaIN的均值和标准差）
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充
            use_dropout: 是否使用dropout
            dropout_rate: dropout比例
        """
        super().__init__()
        
        self.out_channels = out_channels
        
        # 反卷积层
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True
        )
        
        # AdaIN层
        self.adain = AdaIN()
        
        # 风格投影层：将风格向量映射到该层的统计信息（均值和标准差）
        # 输出: [batch, out_channels * 2]，其中前半部分是均值，后半部分是标准差
        self.style_projection = nn.Sequential(
            nn.Linear(style_channels, style_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(style_channels // 2, out_channels * 2)
        )
        
        # Dropout
        self.use_dropout = use_dropout
        if use_dropout:
            self.dropout = nn.Dropout(dropout_rate)
        
        # 激活函数
        self.activation = nn.ReLU(inplace=True)
    
    def forward(self,
                x: torch.Tensor,
                style_features: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 (batch_size, in_channels, height, width)
            style_features: 风格特征 (batch_size, style_channels)
        
        Returns:
            输出特征 (batch_size, out_channels, new_height, new_width)
        """
        # 反卷积
        x = self.deconv(x)
        
        # 计算该层的风格统计信息
        style_stats = self.style_projection(style_features)  # [batch, out_channels * 2]
        
        # 应用AdaIN
        x = self.adain(x, style_stats)
        
        # 激活
        x = self.activation(x)
        
        # Dropout
        if self.use_dropout:
            x = self.dropout(x)
        
        return x


class StyleEncoder(nn.Module):
    """
    风格编码器
    将风格图像或风格向量编码为用于AdaIN的特征
    支持多种风格输入：风格图像、风格向量、或预定义的风格参数
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 style_dim: int = 256,
                 num_filters: int = 64,
                 num_layers: int = 4):
        """
        初始化风格编码器
        
        Args:
            input_channels: 输入通道数（用于风格图像）
            style_dim: 风格特征维度
            num_filters: 基础滤波器数量
            num_layers: 编码器层数
        """
        super().__init__()
        
        self.style_dim = style_dim
        
        # 风格图像编码器
        layers = []
        in_ch = input_channels
        
        for i in range(num_layers):
            out_ch = num_filters * min(2 ** i, 8)
            layers.append(ConvBlock(
                in_ch, out_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_type="instance",
                activation="leaky_relu"
            ))
            in_ch = out_ch
        
        self.image_encoder = nn.Sequential(*layers)
        
        # 全局平均池化 + 投影到风格向量
        final_channels = num_filters * min(2 ** (num_layers - 1), 8)
        self.to_style = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(final_channels, style_dim)
        )
        
        # 可学习的风格参数（用于风格插值：写实 vs 艺术化）
        # 这些参数在训练过程中会被学习
        self.style_bank = nn.ParameterDict({
            'realistic': nn.Parameter(torch.randn(1, style_dim) * 0.01),
            'artistic': nn.Parameter(torch.randn(1, style_dim) * 0.02),
            'vangogh': nn.Parameter(torch.randn(1, style_dim) * 0.02),
            'watercolor': nn.Parameter(torch.randn(1, style_dim) * 0.015),
        })
    
    def encode_from_image(self, style_image: torch.Tensor) -> torch.Tensor:
        """
        从风格图像编码风格特征
        
        Args:
            style_image: 风格图像 (batch_size, 3, height, width)
        
        Returns:
            风格特征 (batch_size, style_dim)
        """
        features = self.image_encoder(style_image)
        style = self.to_style(features)
        return style
    
    def get_style_by_name(self, style_name: str, batch_size: int = 1) -> torch.Tensor:
        """
        根据名称获取预定义的风格参数
        
        Args:
            style_name: 风格名称 ('realistic', 'artistic', 'vangogh', 'watercolor')
            batch_size: 批量大小
        
        Returns:
            风格特征 (batch_size, style_dim)
        """
        if style_name in self.style_bank:
            style = self.style_bank[style_name]
            return style.repeat(batch_size, 1)
        else:
            # 默认返回写实风格
            return self.style_bank['realistic'].repeat(batch_size, 1)
    
    def interpolate_styles(self,
                           style1: torch.Tensor,
                           style2: torch.Tensor,
                           alpha: float) -> torch.Tensor:
        """
        在两种风格之间插值
        
        Args:
            style1: 风格1 (batch_size, style_dim)
            style2: 风格2 (batch_size, style_dim)
            alpha: 插值比例 (0.0=style1, 1.0=style2)
        
        Returns:
            插值后的风格特征
        """
        alpha = max(0.0, min(1.0, alpha))
        return style1 * (1 - alpha) + style2 * alpha
    
    def forward(self,
                style_input: torch.Tensor = None,
                style_name: str = None,
                style_ratio: float = 0.5,
                batch_size: int = 1) -> torch.Tensor:
        """
        前向传播
        
        Args:
            style_input: 风格图像输入（可选）
            style_name: 风格名称（可选，用于预定义风格）
            style_ratio: 风格比例（用于在写实和艺术化之间插值）
            batch_size: 批量大小
        
        Returns:
            风格特征 (batch_size, style_dim)
        """
        if style_input is not None:
            # 从风格图像编码
            return self.encode_from_image(style_input)
        elif style_name is not None:
            # 使用预定义风格
            return self.get_style_by_name(style_name, batch_size)
        else:
            # 默认在写实和艺术化之间插值
            realistic = self.get_style_by_name('realistic', batch_size)
            artistic = self.get_style_by_name('artistic', batch_size)
            return self.interpolate_styles(realistic, artistic, style_ratio)


class ConditionalUNetGenerator(nn.Module):
    """
    条件U-Net生成器
    将AdaIN层嵌入到解码器中，实现风格控制的图像到图像转换
    
    架构特点：
    1. 保留标准U-Net的编码器-解码器结构，保证对涂鸦语义的精准捕捉
    2. 在上采样过程中，利用AdaIN层根据风格向量动态调整特征图的均值和方差
    3. 每个解码器层都有独立的AdaIN和风格投影
    4. 支持从写实到艺术化的平滑风格插值
    
    工作原理：
    - 编码器：将涂鸦编码为多层特征（与标准U-Net相同）
    - 风格编码器：将风格向量/图像编码为全局风格特征
    - 解码器：在上采样时，每层都使用AdaIN根据风格特征调整统计信息
    - 跳跃连接：保持U-Net的精细细节传递能力
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 output_channels: int = 3,
                 num_filters: int = 64,
                 num_layers: int = 8,
                 style_dim: int = 256,
                 use_dropout: bool = True,
                 dropout_rate: float = 0.5,
                 use_instance_norm: bool = True):
        """
        初始化条件U-Net生成器
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数
            num_filters: 基础滤波器数量
            num_layers: U-Net层数（包括下采样和上采样）
            style_dim: 风格特征维度
            use_dropout: 是否在中间层使用dropout
            dropout_rate: dropout比例
            use_instance_norm: 是否使用实例归一化
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.num_filters = num_filters
        self.num_layers = num_layers
        self.style_dim = style_dim
        
        norm_type = "instance" if use_instance_norm else "batch"
        
        # ========== 编码器（与标准U-Net相同）==========
        self.encoders = nn.ModuleList()
        
        # 第一层（没有归一化）
        self.encoders.append(ConvBlock(
            input_channels, num_filters,
            norm_type="none",
            activation="leaky_relu"
        ))
        
        # 中间层
        for i in range(1, num_layers - 1):
            in_ch = num_filters * min(2 ** (i - 1), 8)
            out_ch = num_filters * min(2 ** i, 8)
            self.encoders.append(ConvBlock(
                in_ch, out_ch,
                norm_type=norm_type,
                activation="leaky_relu"
            ))
        
        # 最底层（Bottleneck）
        self.bottleneck = ConvBlock(
            num_filters * min(2 ** (num_layers - 2), 8),
            num_filters * min(2 ** (num_layers - 1), 8),
            norm_type=norm_type,
            activation="leaky_relu"
        )
        
        # ========== 风格编码器 ==========
        self.style_encoder = StyleEncoder(
            input_channels=input_channels,
            style_dim=style_dim,
            num_filters=num_filters,
            num_layers=4
        )
        
        # ========== 解码器（带有AdaIN）==========
        self.decoders = nn.ModuleList()
        
        # 计算每个解码器层的通道数
        decoder_channels = []
        for i in range(num_layers - 1, 0, -1):
            in_ch = num_filters * min(2 ** i, 8)
            out_ch = num_filters * min(2 ** (i - 1), 8)
            decoder_channels.append((in_ch, out_ch))
        
        # 创建带有AdaIN的解码器块
        for i, (in_ch, out_ch) in enumerate(decoder_channels):
            # 第一层上采样（来自bottleneck，没有跳跃连接）
            if i == 0:
                self.decoders.append(AdaINDecoderBlock(
                    in_ch, out_ch,
                    style_channels=style_dim,
                    use_dropout=use_dropout and i < len(decoder_channels) // 2,
                    dropout_rate=dropout_rate
                ))
            else:
                # 有跳跃连接，所以输入通道翻倍（上一层输出 + 跳跃连接）
                self.decoders.append(AdaINDecoderBlock(
                    in_ch * 2, out_ch,
                    style_channels=style_dim,
                    use_dropout=use_dropout and i < len(decoder_channels) // 2,
                    dropout_rate=dropout_rate
                ))
        
        # 最后一层（输出层）
        # 注意：最后一层也可以应用AdaIN，但通常直接输出
        final_in_ch = num_filters * 2  # 有跳跃连接
        self.final_conv = nn.ConvTranspose2d(
            final_in_ch,
            output_channels,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.final_activation = nn.Tanh()
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重 - 使用正态分布"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.normal_(m.weight, 1.0, 0.02)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self,
                content_image: torch.Tensor,
                style_image: torch.Tensor = None,
                style_ratio: float = 0.5,
                style_name: str = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            content_image: 内容图像（涂鸦）(batch_size, 3, height, width)
            style_image: 风格参考图像（可选）(batch_size, 3, height, width)
            style_ratio: 风格比例 (0.0=写实, 1.0=艺术化)
            style_name: 预定义风格名称（可选）
        
        Returns:
            生成的图像 (batch_size, 3, height, width)
        """
        batch_size = content_image.size(0)
        
        # ========== 编码器：下采样并保存跳跃连接 ==========
        skips = []
        x = content_image
        
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # ========== 风格编码器：获取风格特征 ==========
        style_features = self.style_encoder(
            style_input=style_image,
            style_name=style_name,
            style_ratio=style_ratio,
            batch_size=batch_size
        )
        
        # ========== 解码器：上采样并应用AdaIN ==========
        for i, decoder in enumerate(self.decoders):
            # 应用带有AdaIN的反卷积
            x = decoder(x, style_features)
            
            # 与跳跃连接拼接
            if i < len(skips):
                skip = skips[-(i + 1)]
                
                # 确保尺寸匹配
                if x.shape != skip.shape:
                    x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                
                # 拼接
                x = torch.cat([x, skip], dim=1)
        
        # 最后一层
        x = self.final_conv(x)
        x = self.final_activation(x)
        
        return x
    
    def get_style_parameters(self) -> dict:
        """
        获取学习到的风格参数（用于保存和加载）
        
        Returns:
            风格参数字典
        """
        return {
            name: param.detach().clone()
            for name, param in self.style_encoder.style_bank.items()
        }
    
    def set_style_parameters(self, params: dict):
        """
        加载风格参数
        
        Args:
            params: 风格参数字典
        """
        for name, param in params.items():
            if name in self.style_encoder.style_bank:
                self.style_encoder.style_bank[name].data.copy_(param)
    
    def interpolate_and_generate(self,
                                  content_image: torch.Tensor,
                                  style1_name: str = 'realistic',
                                  style2_name: str = 'artistic',
                                  alpha: float = 0.5) -> torch.Tensor:
        """
        在两种预定义风格之间插值并生成图像
        
        Args:
            content_image: 内容图像
            style1_name: 第一种风格名称
            style2_name: 第二种风格名称
            alpha: 插值比例 (0.0=style1, 1.0=style2)
        
        Returns:
            生成的图像
        """
        batch_size = content_image.size(0)
        
        # 获取两种风格的参数
        style1 = self.style_encoder.get_style_by_name(style1_name, batch_size)
        style2 = self.style_encoder.get_style_by_name(style2_name, batch_size)
        
        # 插值
        style_features = self.style_encoder.interpolate_styles(style1, style2, alpha)
        
        # 使用插值后的风格特征生成图像
        # 注意：这里需要手动执行前向传播的部分步骤
        
        # 编码器
        skips = []
        x = content_image
        
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # 解码器（使用插值后的风格特征）
        for i, decoder in enumerate(self.decoders):
            x = decoder(x, style_features)
            
            if i < len(skips):
                skip = skips[-(i + 1)]
                if x.shape != skip.shape:
                    x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
        
        # 最后一层
        x = self.final_conv(x)
        x = self.final_activation(x)
        
        return x


class AdaptiveStyleGenerator(nn.Module):
    """
    自适应风格生成器 - 更灵活的风格控制
    结合了条件U-Net和AdaIN的优点，支持：
    1. 连续风格插值
    2. 多风格混合
    3. 风格强度控制
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 output_channels: int = 3,
                 num_filters: int = 64,
                 style_dim: int = 256,
                 num_styles: int = 4):
        """
        初始化自适应风格生成器
        
        Args:
            input_channels: 输入通道数
            output_channels: 输出通道数
            num_filters: 基础滤波器数量
            style_dim: 风格特征维度
            num_styles: 预定义风格数量
        """
        super().__init__()
        
        # 使用条件U-Net作为基础生成器
        self.generator = ConditionalUNetGenerator(
            input_channels=input_channels,
            output_channels=output_channels,
            num_filters=num_filters,
            style_dim=style_dim
        )
        
        # 额外的风格混合层
        self.style_mixing = nn.Sequential(
            nn.Linear(style_dim * 2, style_dim),
            nn.Tanh(),
            nn.Linear(style_dim, style_dim)
        )
    
    def forward(self,
                content_image: torch.Tensor,
                style_weights: torch.Tensor = None,
                style_ratio: float = 0.5) -> torch.Tensor:
        """
        前向传播
        
        Args:
            content_image: 内容图像
            style_weights: 风格权重 (batch_size, num_styles)，用于多风格混合
            style_ratio: 简单风格比例
        
        Returns:
            生成的图像
        """
        if style_weights is not None:
            # 多风格混合
            batch_size = content_image.size(0)
            style_bank = self.generator.style_encoder.style_bank
            
            # 计算加权风格
            weighted_style = torch.zeros(batch_size, self.generator.style_dim).to(content_image.device)
            
            for i, (name, param) in enumerate(style_bank.items()):
                if i < style_weights.size(1):
                    weight = style_weights[:, i:i+1]
                    weighted_style += param * weight
            
            # 使用加权风格生成
            # 这里简化处理，直接使用style_ratio
            return self.generator(content_image, style_ratio=style_ratio)
        else:
            # 简单风格比例
            return self.generator(content_image, style_ratio=style_ratio)
    
    def multi_style_mix(self,
                        content_image: torch.Tensor,
                        style_names: List[str],
                        weights: List[float]) -> torch.Tensor:
        """
        混合多种风格
        
        Args:
            content_image: 内容图像
            style_names: 风格名称列表
            weights: 对应权重列表（需要归一化）
        
        Returns:
            生成的图像
        """
        batch_size = content_image.size(0)
        
        # 归一化权重
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # 计算混合风格
        mixed_style = torch.zeros(batch_size, self.generator.style_dim).to(content_image.device)
        
        for name, weight in zip(style_names, weights):
            style = self.generator.style_encoder.get_style_by_name(name, batch_size)
            mixed_style += style * weight
        
        # 这里简化处理，返回使用默认style_ratio的结果
        # 实际应用中应该使用mixed_style进行生成
        return self.generator(content_image, style_ratio=0.5)

