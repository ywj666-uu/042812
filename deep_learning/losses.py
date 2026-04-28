"""
损失函数模块
包含GAN损失、感知损失、风格损失、总变差损失等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class GANLoss(nn.Module):
    """
    GAN损失函数
    支持LSGAN和vanilla GAN两种损失类型
    """
    
    def __init__(self, 
                 gan_mode: str = 'lsgan',
                 target_real_label: float = 1.0,
                 target_fake_label: float = 0.0,
                 device: str = 'cuda'):
        """
        初始化GAN损失
        
        Args:
            gan_mode: GAN类型 ('lsgan' 或 'vanilla')
            target_real_label: 真实样本的目标标签
            target_fake_label: 伪造样本的目标标签
            device: 运行设备
        """
        super().__init__()
        
        self.gan_mode = gan_mode
        self.target_real_label = target_real_label
        self.target_fake_label = target_fake_label
        self.device = device
        
        # 注册标签缓冲（用于标签平滑）
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        
        # 选择损失函数
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f'不支持的GAN模式: {gan_mode}')
    
    def get_target_tensor(self, 
                          prediction: torch.Tensor, 
                          target_is_real: bool,
                          use_label_smoothing: bool = True) -> torch.Tensor:
        """
        创建目标张量
        
        Args:
            prediction: 判别器的预测输出
            target_is_real: 是否为真实样本
            use_label_smoothing: 是否使用标签平滑
        
        Returns:
            与prediction形状相同的目标张量
        """
        if target_is_real:
            if use_label_smoothing:
                # 标签平滑：真实样本使用0.9而不是1.0
                target_tensor = torch.full_like(prediction, 0.9)
            else:
                target_tensor = self.real_label.expand_as(prediction)
        else:
            if use_label_smoothing:
                # 标签平滑：伪造样本使用0.1而不是0.0
                target_tensor = torch.full_like(prediction, 0.1)
            else:
                target_tensor = self.fake_label.expand_as(prediction)
        
        return target_tensor.to(self.device)
    
    def forward(self, 
                prediction: torch.Tensor, 
                target_is_real: bool,
                use_label_smoothing: bool = True) -> torch.Tensor:
        """
        计算GAN损失
        
        Args:
            prediction: 判别器的预测输出
            target_is_real: 是否为真实样本
            use_label_smoothing: 是否使用标签平滑
        
        Returns:
            损失值
        """
        target_tensor = self.get_target_tensor(prediction, target_is_real, use_label_smoothing)
        return self.loss(prediction, target_tensor)


class PerceptualLoss(nn.Module):
    """
    感知损失
    使用预训练的VGG网络比较高级特征
    """
    
    def __init__(self,
                 feature_extractor: nn.Module,
                 layer_weights: Optional[List[float]] = None,
                 use_normalized_features: bool = True):
        """
        初始化感知损失
        
        Args:
            feature_extractor: 特征提取器（如VGG19Features）
            layer_weights: 各层特征的权重（如果为None则平均加权）
            use_normalized_features: 是否使用归一化的特征
        """
        super().__init__()
        
        self.feature_extractor = feature_extractor
        self.use_normalized_features = use_normalized_features
        
        # 冻结特征提取器
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # 设置层权重
        if layer_weights is None:
            self.layer_weights = None
        else:
            self.layer_weights = torch.tensor(layer_weights)
        
        # 损失函数
        self.loss = nn.L1Loss()
    
    def forward(self,
                input_image: torch.Tensor,
                target_image: torch.Tensor) -> torch.Tensor:
        """
        计算感知损失
        
        Args:
            input_image: 输入图像
            target_image: 目标图像
        
        Returns:
            感知损失值
        """
        # 提取特征
        input_features = self.feature_extractor(input_image)
        target_features = self.feature_extractor(target_image)
        
        # 计算各层的损失
        total_loss = 0.0
        
        if self.layer_weights is None:
            # 平均加权
            weight = 1.0 / len(input_features)
            for input_feat, target_feat in zip(input_features, target_features):
                if self.use_normalized_features:
                    input_feat = self._normalize_features(input_feat)
                    target_feat = self._normalize_features(target_feat)
                
                layer_loss = self.loss(input_feat, target_feat)
                total_loss = total_loss + weight * layer_loss
        else:
            # 使用指定的权重
            for i, (input_feat, target_feat, weight) in enumerate(
                zip(input_features, target_features, self.layer_weights)
            ):
                if self.use_normalized_features:
                    input_feat = self._normalize_features(input_feat)
                    target_feat = self._normalize_features(target_feat)
                
                layer_loss = self.loss(input_feat, target_feat)
                total_loss = total_loss + weight * layer_loss
        
        return total_loss
    
    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """
        归一化特征（用于提高感知损失的稳定性）
        
        Args:
            features: 特征张量
        
        Returns:
            归一化后的特征
        """
        # 计算每个通道的均值和标准差
        mean = torch.mean(features, dim=[2, 3], keepdim=True)
        std = torch.std(features, dim=[2, 3], keepdim=True) + 1e-8
        
        # 归一化
        normalized = (features - mean) / std
        
        return normalized


class StyleLoss(nn.Module):
    """
    风格损失
    使用Gram矩阵比较特征的统计信息
    """
    
    def __init__(self,
                 feature_extractor: nn.Module,
                 layer_weights: Optional[List[float]] = None):
        """
        初始化风格损失
        
        Args:
            feature_extractor: 特征提取器
            layer_weights: 各层的权重
        """
        super().__init__()
        
        self.feature_extractor = feature_extractor
        
        # 冻结特征提取器
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # 设置层权重
        if layer_weights is None:
            self.layer_weights = None
        else:
            self.layer_weights = torch.tensor(layer_weights)
        
        # 损失函数
        self.loss = nn.MSELoss()
    
    def forward(self,
                input_image: torch.Tensor,
                style_image: torch.Tensor) -> torch.Tensor:
        """
        计算风格损失
        
        Args:
            input_image: 输入图像
            style_image: 风格参考图像
        
        Returns:
            风格损失值
        """
        # 提取风格特征（Gram矩阵）
        input_grams = self._compute_gram_matrices(input_image)
        style_grams = self._compute_gram_matrices(style_image)
        
        # 计算各层的损失
        total_loss = 0.0
        
        if self.layer_weights is None:
            # 平均加权
            weight = 1.0 / len(input_grams)
            for input_gram, style_gram in zip(input_grams, style_grams):
                layer_loss = self.loss(input_gram, style_gram)
                total_loss = total_loss + weight * layer_loss
        else:
            # 使用指定的权重
            for i, (input_gram, style_gram, weight) in enumerate(
                zip(input_grams, style_grams, self.layer_weights)
            ):
                layer_loss = self.loss(input_gram, style_gram)
                total_loss = total_loss + weight * layer_loss
        
        return total_loss
    
    def _compute_gram_matrices(self, image: torch.Tensor) -> List[torch.Tensor]:
        """
        计算各层特征的Gram矩阵
        
        Args:
            image: 输入图像
        
        Returns:
            Gram矩阵列表
        """
        # 提取特征
        features = self.feature_extractor(image)
        
        # 计算每个特征层的Gram矩阵
        gram_matrices = []
        
        for feature in features:
            batch_size, channels, height, width = feature.size()
            
            # 将特征图展平
            features_flat = feature.view(batch_size, channels, height * width)
            
            # 计算Gram矩阵
            gram = torch.bmm(features_flat, features_flat.transpose(1, 2))
            
            # 归一化
            gram = gram / (channels * height * width)
            
            gram_matrices.append(gram)
        
        return gram_matrices


class TotalVariationLoss(nn.Module):
    """
    总变差损失（Total Variation Loss）
    用于平滑图像，减少噪声
    """
    
    def __init__(self, use_l1: bool = True):
        """
        初始化总变差损失
        
        Args:
            use_l1: 是否使用L1损失（否则使用L2损失）
        """
        super().__init__()
        self.use_l1 = use_l1
    
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        计算总变差损失
        
        Args:
            image: 输入图像 (batch_size, channels, height, width)
        
        Returns:
            总变差损失值
        """
        batch_size, channels, height, width = image.size()
        
        # 计算水平方向的差异
        if self.use_l1:
            tv_h = torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :])
            tv_w = torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1])
        else:
            tv_h = torch.pow(image[:, :, 1:, :] - image[:, :, :-1, :], 2)
            tv_w = torch.pow(image[:, :, :, 1:] - image[:, :, :, :-1], 2)
        
        # 计算平均损失
        tv_loss = (torch.mean(tv_h) + torch.mean(tv_w)) / 2.0
        
        return tv_loss


class ContentLoss(nn.Module):
    """
    内容损失
    简单的像素级损失（L1或L2）
    """
    
    def __init__(self, loss_type: str = 'l1'):
        """
        初始化内容损失
        
        Args:
            loss_type: 损失类型 ('l1' 或 'l2')
        """
        super().__init__()
        
        if loss_type == 'l1':
            self.loss = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f'不支持的损失类型: {loss_type}')
    
    def forward(self,
                input_image: torch.Tensor,
                target_image: torch.Tensor) -> torch.Tensor:
        """
        计算内容损失
        
        Args:
            input_image: 输入图像
            target_image: 目标图像
        
        Returns:
            内容损失值
        """
        return self.loss(input_image, target_image)


class CombinedLoss(nn.Module):
    """
    组合损失
    将多种损失函数组合起来，用于Pix2Pix训练
    """
    
    def __init__(self,
                 gan_loss: GANLoss,
                 content_loss: ContentLoss,
                 perceptual_loss: Optional[PerceptualLoss] = None,
                 style_loss: Optional[StyleLoss] = None,
                 tv_loss: Optional[TotalVariationLoss] = None,
                 lambda_gan: float = 1.0,
                 lambda_content: float = 100.0,
                 lambda_perceptual: float = 10.0,
                 lambda_style: float = 100.0,
                 lambda_tv: float = 0.0001):
        """
        初始化组合损失
        
        Args:
            gan_loss: GAN损失
            content_loss: 内容损失
            perceptual_loss: 感知损失（可选）
            style_loss: 风格损失（可选）
            tv_loss: 总变差损失（可选）
            lambda_gan: GAN损失权重
            lambda_content: 内容损失权重
            lambda_perceptual: 感知损失权重
            lambda_style: 风格损失权重
            lambda_tv: 总变差损失权重
        """
        super().__init__()
        
        self.gan_loss = gan_loss
        self.content_loss = content_loss
        self.perceptual_loss = perceptual_loss
        self.style_loss = style_loss
        self.tv_loss = tv_loss
        
        self.lambda_gan = lambda_gan
        self.lambda_content = lambda_content
        self.lambda_perceptual = lambda_perceptual
        self.lambda_style = lambda_style
        self.lambda_tv = lambda_tv
    
    def forward(self,
                fake_images: torch.Tensor,
                real_images: torch.Tensor,
                discriminator_real_output: Optional[torch.Tensor] = None,
                discriminator_fake_output: Optional[torch.Tensor] = None,
                input_images: Optional[torch.Tensor] = None,
                style_images: Optional[torch.Tensor] = None) -> dict:
        """
        计算组合损失
        
        Args:
            fake_images: 生成器生成的图像
            real_images: 真实图像
            discriminator_real_output: 判别器对真实图像的输出
            discriminator_fake_output: 判别器对生成图像的输出
            input_images: 输入图像（用于感知损失）
            style_images: 风格参考图像（用于风格损失）
        
        Returns:
            包含各种损失的字典
        """
        losses = {}
        total_loss = 0.0
        
        # GAN损失
        if discriminator_fake_output is not None:
            loss_g = self.gan_loss(discriminator_fake_output, target_is_real=True)
            losses['loss_g_gan'] = loss_g
            total_loss = total_loss + self.lambda_gan * loss_g
        
        # 内容损失
        loss_content = self.content_loss(fake_images, real_images)
        losses['loss_content'] = loss_content
        total_loss = total_loss + self.lambda_content * loss_content
        
        # 感知损失
        if self.perceptual_loss is not None and input_images is not None:
            loss_perceptual = self.perceptual_loss(fake_images, real_images)
            losses['loss_perceptual'] = loss_perceptual
            total_loss = total_loss + self.lambda_perceptual * loss_perceptual
        
        # 风格损失
        if self.style_loss is not None and style_images is not None:
            loss_style = self.style_loss(fake_images, style_images)
            losses['loss_style'] = loss_style
            total_loss = total_loss + self.lambda_style * loss_style
        
        # 总变差损失
        if self.tv_loss is not None:
            loss_tv = self.tv_loss(fake_images)
            losses['loss_tv'] = loss_tv
            total_loss = total_loss + self.lambda_tv * loss_tv
        
        losses['total_loss'] = total_loss
        
        return losses


class DiscriminatorLoss(nn.Module):
    """
    判别器损失
    包含对真实图像和伪造图像的损失
    """
    
    def __init__(self, gan_loss: GANLoss):
        """
        初始化判别器损失
        
        Args:
            gan_loss: GAN损失函数
        """
        super().__init__()
        self.gan_loss = gan_loss
    
    def forward(self,
                real_output: torch.Tensor,
                fake_output: torch.Tensor) -> tuple:
        """
        计算判别器损失
        
        Args:
            real_output: 对真实图像的判别输出
            fake_output: 对伪造图像的判别输出
        
        Returns:
            (总损失, 真实图像损失, 伪造图像损失)
        """
        loss_real = self.gan_loss(real_output, target_is_real=True)
        loss_fake = self.gan_loss(fake_output, target_is_real=False)
        
        total_loss = (loss_real + loss_fake) * 0.5
        
        return total_loss, loss_real, loss_fake


def create_losses(config, device: str = 'cuda') -> tuple:
    """
    根据配置创建损失函数
    
    Args:
        config: 训练配置
        device: 运行设备
    
    Returns:
        (生成器损失, 判别器损失)
    """
    # 创建GAN损失
    gan_loss = GANLoss(gan_mode='lsgan', device=device)
    
    # 创建内容损失
    content_loss = ContentLoss(loss_type='l1')
    
    # 创建判别器损失
    d_loss = DiscriminatorLoss(gan_loss)
    
    # 可选：创建感知损失和风格损失（需要VGG）
    g_loss = CombinedLoss(
        gan_loss=gan_loss,
        content_loss=content_loss,
        lambda_gan=config.lambda_gan,
        lambda_content=config.lambda_l1,
        lambda_perceptual=config.lambda_perceptual,
        lambda_style=config.lambda_style,
        lambda_tv=config.lambda_tv
    )
    
    return g_loss, d_loss
