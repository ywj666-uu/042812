"""
训练器模块
用于训练Pix2Pix和AdaIN模型
"""

import os
import time
from typing import Optional, Dict, Tuple
from datetime import datetime

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from PIL import Image

from deep_learning.models import Generator, Discriminator, AdaINGenerator
from deep_learning.losses import create_losses, GANLoss, DiscriminatorLoss
from deep_learning.dataset import get_data_loader, tensor_to_image
from deep_learning.config import TrainingConfig, ModelConfig, create_directories


class Trainer:
    """
    Pix2Pix训练器
    用于训练涂鸦到风景的图像转换模型
    """
    
    def __init__(self,
                 model_config: ModelConfig,
                 training_config: TrainingConfig,
                 data_dir: str,
                 experiment_name: Optional[str] = None,
                 resume_from: Optional[str] = None):
        """
        初始化训练器
        
        Args:
            model_config: 模型配置
            training_config: 训练配置
            data_dir: 数据目录
            experiment_name: 实验名称（用于日志和检查点）
            resume_from: 恢复训练的检查点路径
        """
        self.model_config = model_config
        self.training_config = training_config
        self.data_dir = data_dir
        
        # 设置实验名称
        if experiment_name is None:
            experiment_name = f"pix2pix_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name
        
        # 设置设备
        self.device = torch.device(training_config.device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 创建目录
        self.checkpoint_dir = os.path.join(training_config.checkpoint_dir, experiment_name)
        self.log_dir = os.path.join(training_config.log_dir, experiment_name)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.log_dir, 'samples'), exist_ok=True)
        
        # 初始化模型
        self.generator = Generator(
            input_channels=model_config.input_channels,
            output_channels=model_config.output_channels,
            num_filters=model_config.generator_filters,
            num_layers=model_config.generator_layers,
            use_dropout=model_config.use_dropout,
            dropout_rate=model_config.dropout_rate,
            use_instance_norm=model_config.use_instance_norm
        ).to(self.device)
        
        self.discriminator = Discriminator(
            input_channels=model_config.input_channels + model_config.output_channels,
            num_filters=model_config.discriminator_filters,
            num_layers=model_config.discriminator_layers,
            use_instance_norm=model_config.use_instance_norm
        ).to(self.device)
        
        # 损失函数
        self.g_loss, self.d_loss = create_losses(training_config, str(self.device))
        
        # 优化器
        self.optimizer_g = Adam(
            self.generator.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2)
        )
        
        self.optimizer_d = Adam(
            self.discriminator.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2)
        )
        
        # 学习率调度器
        def lr_lambda(epoch):
            if epoch < training_config.lr_decay_epoch:
                return 1.0
            else:
                decay_ratio = (epoch - training_config.lr_decay_epoch) / (training_config.epochs - training_config.lr_decay_epoch)
                return 1.0 - decay_ratio
        
        self.scheduler_g = LambdaLR(self.optimizer_g, lr_lambda=lr_lambda)
        self.scheduler_d = LambdaLR(self.optimizer_d, lr_lambda=lr_lambda)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # 训练状态
        self.start_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # 恢复训练
        if resume_from is not None:
            self._load_checkpoint(resume_from)
        
        # 数据加载器
        self.train_loader = get_data_loader(
            data_dir=data_dir,
            batch_size=training_config.batch_size,
            image_size=model_config.image_size,
            is_training=True,
            use_augmentation=training_config.use_augmentation,
            paired=True
        )
        
        # 验证数据加载器
        self.val_loader = None
        if training_config.val_split > 0:
            # 这里简化处理，使用相同的数据加载器
            # 实际项目中应该分割数据集
            self.val_loader = get_data_loader(
                data_dir=data_dir,
                batch_size=training_config.batch_size,
                image_size=model_config.image_size,
                is_training=False,
                use_augmentation=False,
                paired=True
            )
        
        # 自动混合精度
        self.use_amp = training_config.use_amp and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        print(f"训练器初始化完成:")
        print(f"  - 实验名称: {experiment_name}")
        print(f"  - 训练样本: {len(self.train_loader.dataset)}")
        print(f"  - 批次大小: {training_config.batch_size}")
        print(f"  - 总epoch数: {training_config.epochs}")
    
    def _load_checkpoint(self, checkpoint_path: str):
        """
        从检查点加载模型
        
        Args:
            checkpoint_path: 检查点路径
        """
        print(f"从检查点恢复: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
        self.scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
        
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
        if 'global_step' in checkpoint:
            self.global_step = checkpoint['global_step']
        if 'best_loss' in checkpoint:
            self.best_loss = checkpoint['best_loss']
        
        print(f"恢复成功，从 epoch {self.start_epoch} 继续训练")
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存检查点
        
        Args:
            epoch: 当前epoch
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'scheduler_g_state_dict': self.scheduler_g.state_dict(),
            'scheduler_d_state_dict': self.scheduler_d.state_dict(),
            'model_config': self.model_config.__dict__,
            'training_config': self.training_config.__dict__,
        }
        
        # 保存最新检查点
        latest_path = os.path.join(self.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 定期保存检查点
        if (epoch + 1) % self.training_config.save_freq == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f'epoch_{epoch + 1}.pth')
            torch.save(checkpoint, epoch_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)
        
        # 清理旧检查点
        self._cleanup_old_checkpoints()
    
    def _cleanup_old_checkpoints(self):
        """清理旧的检查点"""
        checkpoints = []
        for f in os.listdir(self.checkpoint_dir):
            if f.startswith('epoch_') and f.endswith('.pth'):
                checkpoints.append(f)
        
        if len(checkpoints) > self.training_config.keep_checkpoints:
            checkpoints.sort()
            for f in checkpoints[:-self.training_config.keep_checkpoints]:
                os.remove(os.path.join(self.checkpoint_dir, f))
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch
        
        Returns:
            损失字典
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {
            'loss_g': 0.0,
            'loss_d': 0.0,
            'loss_g_gan': 0.0,
            'loss_g_l1': 0.0,
        }
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.training_config.epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            # 获取数据
            sketch = batch['sketch'].to(self.device)
            landscape = batch['landscape'].to(self.device)
            
            # 训练判别器
            # 生成假图像
            fake_landscape = self.generator(sketch)
            
            # 判别器对真实图像的输出
            real_pair = torch.cat([sketch, landscape], dim=1)
            pred_real = self.discriminator(real_pair)
            
            # 判别器对假图像的输出
            fake_pair = torch.cat([sketch, fake_landscape.detach()], dim=1)
            pred_fake = self.discriminator(fake_pair)
            
            # 计算判别器损失
            loss_d, loss_d_real, loss_d_fake = self.d_loss(pred_real, pred_fake)
            
            # 反向传播
            self.optimizer_d.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss_d).backward()
                self.scaler.step(self.optimizer_d)
            else:
                loss_d.backward()
                self.optimizer_d.step()
            
            # 训练生成器
            # 重新计算判别器输出（不分离梯度）
            fake_pair = torch.cat([sketch, fake_landscape], dim=1)
            pred_fake = self.discriminator(fake_pair)
            
            # 计算生成器损失
            loss_g_dict = self.g_loss(
                fake_images=fake_landscape,
                real_images=landscape,
                discriminator_fake_output=pred_fake,
                input_images=sketch
            )
            loss_g = loss_g_dict['total_loss']
            
            # 反向传播
            self.optimizer_g.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss_g).backward()
                self.scaler.step(self.optimizer_g)
            else:
                loss_g.backward()
                self.optimizer_g.step()
            
            # 更新混合精度缩放器
            if self.use_amp:
                self.scaler.update()
            
            # 记录损失
            epoch_losses['loss_g'] += loss_g.item()
            epoch_losses['loss_d'] += loss_d.item()
            epoch_losses['loss_g_gan'] += loss_g_dict.get('loss_g_gan', 0.0)
            epoch_losses['loss_g_l1'] += loss_g_dict.get('loss_content', 0.0)
            
            # 更新进度条
            pbar.set_postfix({
                'loss_g': f"{loss_g.item():.4f}",
                'loss_d': f"{loss_d.item():.4f}"
            })
            
            # 保存样本
            self.global_step += 1
            if self.global_step % self.training_config.sample_freq == 0:
                self._save_samples(sketch, fake_landscape, landscape, self.global_step)
            
            # TensorBoard日志
            if self.global_step % self.training_config.print_freq == 0:
                self.writer.add_scalar('Train/loss_g', loss_g.item(), self.global_step)
                self.writer.add_scalar('Train/loss_d', loss_d.item(), self.global_step)
        
        # 计算平均损失
        num_batches = len(self.train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        验证模型
        
        Args:
            epoch: 当前epoch
        
        Returns:
            损失字典
        """
        if self.val_loader is None:
            return {}
        
        self.generator.eval()
        
        val_losses = {
            'val_loss_g': 0.0,
            'val_loss_d': 0.0,
        }
        
        with torch.no_grad():
            for batch in self.val_loader:
                sketch = batch['sketch'].to(self.device)
                landscape = batch['landscape'].to(self.device)
                
                # 生成假图像
                fake_landscape = self.generator(sketch)
                
                # 判别器损失
                real_pair = torch.cat([sketch, landscape], dim=1)
                fake_pair = torch.cat([sketch, fake_landscape], dim=1)
                
                pred_real = self.discriminator(real_pair)
                pred_fake = self.discriminator(fake_pair)
                
                loss_d, _, _ = self.d_loss(pred_real, pred_fake)
                
                # 生成器损失
                loss_g_dict = self.g_loss(
                    fake_images=fake_landscape,
                    real_images=landscape,
                    discriminator_fake_output=pred_fake
                )
                
                val_losses['val_loss_g'] += loss_g_dict['total_loss'].item()
                val_losses['val_loss_d'] += loss_d.item()
        
        # 计算平均损失
        num_batches = len(self.val_loader)
        for key in val_losses:
            val_losses[key] /= num_batches
        
        # TensorBoard日志
        for key, value in val_losses.items():
            self.writer.add_scalar(f'Validation/{key}', value, epoch)
        
        return val_losses
    
    def _save_samples(self, 
                       sketch: torch.Tensor,
                       fake_landscape: torch.Tensor,
                       real_landscape: torch.Tensor,
                       step: int):
        """
        保存训练样本
        
        Args:
            sketch: 输入涂鸦
            fake_landscape: 生成的风景
            real_landscape: 真实风景
            step: 当前步数
        """
        self.generator.eval()
        
        with torch.no_grad():
            # 转换为图像
            sketch_img = tensor_to_image(sketch[0])
            fake_img = tensor_to_image(fake_landscape[0])
            real_img = tensor_to_image(real_landscape[0])
            
            # 拼接图像
            width, height = sketch_img.size
            combined = Image.new('RGB', (width * 3, height))
            combined.paste(sketch_img, (0, 0))
            combined.paste(fake_img, (width, 0))
            combined.paste(real_img, (width * 2, 0))
            
            # 保存
            save_path = os.path.join(self.log_dir, 'samples', f'step_{step}.png')
            combined.save(save_path)
            
            # TensorBoard
            combined_array = np.array(combined).transpose(2, 0, 1)
            self.writer.add_image('Train/Samples', combined_array, step)
        
        self.generator.train()
    
    def train(self):
        """开始训练"""
        print("=" * 60)
        print(f"开始训练: {self.experiment_name}")
        print("=" * 60)
        
        for epoch in range(self.start_epoch, self.training_config.epochs):
            # 训练一个epoch
            train_losses = self.train_epoch(epoch)
            
            # 验证
            val_losses = self.validate(epoch)
            
            # 更新学习率
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            # 打印损失
            print(f"\nEpoch {epoch + 1}/{self.training_config.epochs} 完成:")
            print(f"  训练损失 - G: {train_losses['loss_g']:.4f}, D: {train_losses['loss_d']:.4f}")
            if val_losses:
                print(f"  验证损失 - G: {val_losses['val_loss_g']:.4f}, D: {val_losses['val_loss_d']:.4f}")
            print(f"  学习率: {self.scheduler_g.get_last_lr()[0]:.2e}")
            
            # 检查是否为最佳模型
            current_loss = train_losses['loss_g']
            is_best = current_loss < self.best_loss
            if is_best:
                self.best_loss = current_loss
                print(f"  新的最佳模型! 损失: {self.best_loss:.4f}")
            
            # 保存检查点
            self._save_checkpoint(epoch, is_best=is_best)
        
        print("=" * 60)
        print("训练完成!")
        print(f"  最佳损失: {self.best_loss:.4f}")
        print(f"  检查点保存于: {self.checkpoint_dir}")
        print("=" * 60)
        
        self.writer.close()


class AdaINTrainer:
    """
    AdaIN训练器
    用于训练支持风格控制的模型
    """
    
    def __init__(self,
                 model_config: ModelConfig,
                 training_config: TrainingConfig,
                 data_dir: str,
                 style_data_dir: Optional[str] = None,
                 experiment_name: Optional[str] = None):
        """
        初始化AdaIN训练器
        
        Args:
            model_config: 模型配置
            training_config: 训练配置
            data_dir: 内容数据目录
            style_data_dir: 风格数据目录（可选）
            experiment_name: 实验名称
        """
        self.model_config = model_config
        self.training_config = training_config
        self.data_dir = data_dir
        self.style_data_dir = style_data_dir
        
        # 设置实验名称
        if experiment_name is None:
            experiment_name = f"adain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name
        
        # 设置设备
        self.device = torch.device(training_config.device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 创建目录
        self.checkpoint_dir = os.path.join(training_config.checkpoint_dir, experiment_name)
        self.log_dir = os.path.join(training_config.log_dir, experiment_name)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 模型
        self.generator = AdaINGenerator(
            input_channels=model_config.input_channels,
            output_channels=model_config.output_channels,
            style_dim=model_config.adain_style_dim,
            num_filters=model_config.generator_filters,
            num_layers=model_config.adain_num_layers
        ).to(self.device)
        
        # 损失函数
        self.content_loss = nn.L1Loss()
        
        # 优化器
        self.optimizer = Adam(
            self.generator.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2)
        )
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # 训练状态
        self.start_epoch = 0
        self.global_step = 0
        
        # 数据加载器
        self.train_loader = get_data_loader(
            data_dir=data_dir,
            batch_size=training_config.batch_size,
            image_size=model_config.image_size,
            is_training=True,
            paired=True
        )
        
        print(f"AdaIN训练器初始化完成")
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.generator.train()
        
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            sketch = batch['sketch'].to(self.device)
            landscape = batch['landscape'].to(self.device)
            
            # 不同风格比例的训练
            style_ratios = [0.0, 0.5, 1.0]
            batch_loss = 0.0
            
            for ratio in style_ratios:
                # 生成图像
                fake_landscape = self.generator(
                    content_image=sketch,
                    style_ratio=ratio,
                    use_learned_style=True
                )
                
                # 内容损失
                loss = self.content_loss(fake_landscape, landscape)
                batch_loss = batch_loss + loss
            
            # 平均损失
            batch_loss = batch_loss / len(style_ratios)
            
            # 反向传播
            self.optimizer.zero_grad()
            batch_loss.backward()
            self.optimizer.step()
            
            total_loss += batch_loss.item()
            self.global_step += 1
            
            pbar.set_postfix({'loss': f"{batch_loss.item():.4f}"})
            
            # TensorBoard
            if self.global_step % 100 == 0:
                self.writer.add_scalar('AdaIN/loss', batch_loss.item(), self.global_step)
        
        return total_loss / len(self.train_loader)
    
    def train(self, epochs: int = 100):
        """开始训练"""
        print("开始AdaIN训练...")
        
        for epoch in range(self.start_epoch, epochs):
            loss = self.train_epoch(epoch)
            print(f"Epoch {epoch + 1}/{epochs}, 损失: {loss:.4f}")
            
            # 保存检查点
            if (epoch + 1) % 10 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'generator_state_dict': self.generator.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'style_params': self.generator.get_style_parameters()
                }
                torch.save(checkpoint, os.path.join(self.checkpoint_dir, f'adain_epoch_{epoch + 1}.pth'))
        
        self.writer.close()
        print("AdaIN训练完成!")


def train_pix2pix(data_dir: str,
                   epochs: int = 200,
                   batch_size: int = 4,
                   image_size: int = 256,
                   learning_rate: float = 0.0002,
                   device: str = 'cuda',
                   resume_from: Optional[str] = None):
    """
    便捷函数：训练Pix2Pix模型
    
    Args:
        data_dir: 数据目录
        epochs: 训练epoch数
        batch_size: 批次大小
        image_size: 图像大小
        learning_rate: 学习率
        device: 设备
        resume_from: 恢复检查点
    """
    model_config = ModelConfig(
        image_size=image_size
    )
    
    training_config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device
    )
    
    trainer = Trainer(
        model_config=model_config,
        training_config=training_config,
        data_dir=data_dir,
        resume_from=resume_from
    )
    
    trainer.train()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='训练Pix2Pix模型')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--epochs', type=int, default=200, help='训练epoch数')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--image_size', type=int, default=256, help='图像大小')
    parser.add_argument('--lr', type=float, default=0.0002, help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu')
    parser.add_argument('--resume', type=str, default=None, help='恢复检查点路径')
    
    args = parser.parse_args()
    
    train_pix2pix(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.lr,
        device=args.device,
        resume_from=args.resume
    )


class ConditionalUNetTrainer:
    """
    条件U-Net训练器
    用于训练带有AdaIN嵌入的条件U-Net模型
    支持风格控制的图像到图像转换
    
    关键特性：
    1. 在训练时使用随机风格比例进行数据增强
    2. 学习可训练的风格参数（写实、艺术化、梵高、水彩等）
    3. 支持风格一致性损失，确保相同风格比例产生一致的输出
    4. 每个解码器层的AdaIN参数独立学习
    """
    
    def __init__(self,
                 model_config,
                 training_config,
                 data_dir: str,
                 experiment_name: str = None,
                 resume_from: str = None):
        """
        初始化条件U-Net训练器
        
        Args:
            model_config: 模型配置
            training_config: 训练配置
            data_dir: 数据目录
            experiment_name: 实验名称
            resume_from: 恢复检查点路径
        """
        from deep_learning.models import ConditionalUNetGenerator, Discriminator
        from deep_learning.losses import create_losses
        from deep_learning.dataset import get_data_loader
        from deep_learning.config import TrainingConfig, ModelConfig
        
        self.model_config = model_config
        self.training_config = training_config
        self.data_dir = data_dir
        
        # 设置实验名称
        if experiment_name is None:
            experiment_name = f"conditional_unet_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name
        
        # 设置设备
        self.device = torch.device(training_config.device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 创建目录
        self.checkpoint_dir = os.path.join(training_config.checkpoint_dir, experiment_name)
        self.log_dir = os.path.join(training_config.log_dir, experiment_name)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.log_dir, 'samples'), exist_ok=True)
        
        # 初始化模型 - 条件U-Net
        self.generator = ConditionalUNetGenerator(
            input_channels=model_config.input_channels,
            output_channels=model_config.output_channels,
            num_filters=model_config.generator_filters,
            num_layers=model_config.generator_layers,
            style_dim=model_config.adain_style_dim,
            use_dropout=model_config.use_dropout,
            dropout_rate=model_config.dropout_rate,
            use_instance_norm=model_config.use_instance_norm
        ).to(self.device)
        
        # 判别器（与Pix2Pix相同）
        self.discriminator = Discriminator(
            input_channels=model_config.input_channels + model_config.output_channels,
            num_filters=model_config.discriminator_filters,
            num_layers=model_config.discriminator_layers,
            use_instance_norm=model_config.use_instance_norm
        ).to(self.device)
        
        # 损失函数
        self.g_loss, self.d_loss = create_losses(training_config, str(self.device))
        
        # 优化器
        self.optimizer_g = Adam(
            self.generator.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2)
        )
        
        self.optimizer_d = Adam(
            self.discriminator.parameters(),
            lr=training_config.learning_rate,
            betas=(training_config.beta1, training_config.beta2)
        )
        
        # 学习率调度器
        def lr_lambda(epoch):
            if epoch < training_config.lr_decay_epoch:
                return 1.0
            else:
                decay_ratio = (epoch - training_config.lr_decay_epoch) / (training_config.epochs - training_config.lr_decay_epoch)
                return 1.0 - decay_ratio
        
        self.scheduler_g = LambdaLR(self.optimizer_g, lr_lambda=lr_lambda)
        self.scheduler_d = LambdaLR(self.optimizer_d, lr_lambda=lr_lambda)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # 训练状态
        self.start_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # 风格训练配置
        self.style_ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
        self.style_names = ['realistic', 'artistic', 'vangogh', 'watercolor']
        
        # 恢复训练
        if resume_from is not None:
            self._load_checkpoint(resume_from)
        
        # 数据加载器
        self.train_loader = get_data_loader(
            data_dir=data_dir,
            batch_size=training_config.batch_size,
            image_size=model_config.image_size,
            is_training=True,
            use_augmentation=training_config.use_augmentation,
            paired=True
        )
        
        # 验证数据加载器
        self.val_loader = None
        if training_config.val_split > 0:
            self.val_loader = get_data_loader(
                data_dir=data_dir,
                batch_size=training_config.batch_size,
                image_size=model_config.image_size,
                is_training=False,
                use_augmentation=False,
                paired=True
            )
        
        # 自动混合精度
        self.use_amp = training_config.use_amp and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        print(f"条件U-Net训练器初始化完成:")
        print(f"  - 实验名称: {experiment_name}")
        print(f"  - 训练样本: {len(self.train_loader.dataset)}")
        print(f"  - 风格维度: {model_config.adain_style_dim}")
        print(f"  - 可用风格: {self.style_names}")
        print(f"  - 风格比例范围: {self.style_ratios}")
    
    def _load_checkpoint(self, checkpoint_path: str):
        """从检查点加载模型"""
        print(f"从检查点恢复: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
        self.scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
        
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
        if 'global_step' in checkpoint:
            self.global_step = checkpoint['global_step']
        if 'best_loss' in checkpoint:
            self.best_loss = checkpoint['best_loss']
        
        print(f"恢复成功，从 epoch {self.start_epoch} 继续训练")
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'scheduler_g_state_dict': self.scheduler_g.state_dict(),
            'scheduler_d_state_dict': self.scheduler_d.state_dict(),
            'style_parameters': self.generator.get_style_parameters(),
            'model_config': self.model_config.__dict__,
            'training_config': self.training_config.__dict__,
        }
        
        # 保存最新检查点
        latest_path = os.path.join(self.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 定期保存检查点
        if (epoch + 1) % self.training_config.save_freq == 0:
            epoch_path = os.path.join(self.checkpoint_dir, f'epoch_{epoch + 1}.pth')
            torch.save(checkpoint, epoch_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)
    
    def train_epoch(self, epoch: int) -> dict:
        """
        训练一个epoch
        
        训练策略：
        1. 对于每个批次，使用随机风格比例进行训练
        2. 同时训练判别器和生成器
        3. 可选：添加风格一致性损失
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {
            'loss_g': 0.0,
            'loss_d': 0.0,
            'loss_g_gan': 0.0,
            'loss_g_l1': 0.0,
        }
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.training_config.epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            # 获取数据
            sketch = batch['sketch'].to(self.device)
            landscape = batch['landscape'].to(self.device)
            
            batch_size = sketch.size(0)
            
            # 随机选择风格比例（用于训练时的风格多样化）
            style_ratio = np.random.choice(self.style_ratios)
            
            # 训练判别器
            # 生成假图像（使用随机风格比例）
            fake_landscape = self.generator(
                content_image=sketch,
                style_ratio=style_ratio
            )
            
            # 判别器对真实图像的输出
            real_pair = torch.cat([sketch, landscape], dim=1)
            pred_real = self.discriminator(real_pair)
            
            # 判别器对假图像的输出
            fake_pair = torch.cat([sketch, fake_landscape.detach()], dim=1)
            pred_fake = self.discriminator(fake_pair)
            
            # 计算判别器损失
            loss_d, loss_d_real, loss_d_fake = self.d_loss(pred_real, pred_fake)
            
            # 反向传播
            self.optimizer_d.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss_d).backward()
                self.scaler.step(self.optimizer_d)
            else:
                loss_d.backward()
                self.optimizer_d.step()
            
            # 训练生成器
            # 重新计算判别器输出（不分离梯度）
            fake_pair = torch.cat([sketch, fake_landscape], dim=1)
            pred_fake = self.discriminator(fake_pair)
            
            # 计算生成器损失
            loss_g_dict = self.g_loss(
                fake_images=fake_landscape,
                real_images=landscape,
                discriminator_fake_output=pred_fake,
                input_images=sketch
            )
            loss_g = loss_g_dict['total_loss']
            
            # 反向传播
            self.optimizer_g.zero_grad()
            if self.use_amp:
                self.scaler.scale(loss_g).backward()
                self.scaler.step(self.optimizer_g)
            else:
                loss_g.backward()
                self.optimizer_g.step()
            
            # 更新混合精度缩放器
            if self.use_amp:
                self.scaler.update()
            
            # 记录损失
            epoch_losses['loss_g'] += loss_g.item()
            epoch_losses['loss_d'] += loss_d.item()
            epoch_losses['loss_g_gan'] += loss_g_dict.get('loss_g_gan', 0.0)
            epoch_losses['loss_g_l1'] += loss_g_dict.get('loss_content', 0.0)
            
            # 更新进度条
            pbar.set_postfix({
                'loss_g': f"{loss_g.item():.4f}",
                'loss_d': f"{loss_d.item():.4f}",
                'style_ratio': f"{style_ratio:.2f}"
            })
            
            # 保存样本（每N步）
            self.global_step += 1
            if self.global_step % self.training_config.sample_freq == 0:
                self._save_style_samples(sketch, landscape, self.global_step)
            
            # TensorBoard日志
            if self.global_step % self.training_config.print_freq == 0:
                self.writer.add_scalar('Train/loss_g', loss_g.item(), self.global_step)
                self.writer.add_scalar('Train/loss_d', loss_d.item(), self.global_step)
                self.writer.add_scalar('Train/style_ratio', style_ratio, self.global_step)
        
        # 计算平均损失
        num_batches = len(self.train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def _save_style_samples(self, sketch, landscape, step):
        """
        保存不同风格比例的样本
        用于可视化训练过程中风格控制的效果
        """
        self.generator.eval()
        
        with torch.no_grad():
            # 为同一个输入生成不同风格比例的输出
            style_samples = []
            style_ratios_to_test = [0.0, 0.25, 0.5, 0.75, 1.0]
            
            for ratio in style_ratios_to_test:
                fake = self.generator(
                    content_image=sketch,
                    style_ratio=ratio
                )
                style_samples.append(fake)
            
            # 转换为图像
            from deep_learning.dataset import tensor_to_image
            
            sketch_img = tensor_to_image(sketch[0])
            real_img = tensor_to_image(landscape[0])
            
            # 拼接所有样本
            width, height = sketch_img.size
            num_samples = len(style_samples) + 2  # 输入 + 真实 + 各风格
            
            combined = Image.new('RGB', (width * num_samples, height))
            
            # 输入涂鸦
            combined.paste(sketch_img, (0, 0))
            
            # 真实风景
            combined.paste(real_img, (width, 0))
            
            # 各风格比例的生成结果
            for i, (ratio, sample) in enumerate(zip(style_ratios_to_test, style_samples)):
                sample_img = tensor_to_image(sample[0])
                combined.paste(sample_img, (width * (i + 2), 0))
            
            # 保存
            save_path = os.path.join(self.log_dir, 'samples', f'step_{step}.png')
            combined.save(save_path)
            
            # TensorBoard
            combined_array = np.array(combined).transpose(2, 0, 1)
            self.writer.add_image('Train/StyleSamples', combined_array, step)
        
        self.generator.train()
    
    def validate(self, epoch: int) -> dict:
        """验证模型"""
        if self.val_loader is None:
            return {}
        
        self.generator.eval()
        
        val_losses = {
            'val_loss_g': 0.0,
            'val_loss_d': 0.0,
        }
        
        with torch.no_grad():
            for batch in self.val_loader:
                sketch = batch['sketch'].to(self.device)
                landscape = batch['landscape'].to(self.device)
                
                # 使用中间风格比例进行验证
                fake_landscape = self.generator(
                    content_image=sketch,
                    style_ratio=0.5
                )
                
                # 判别器损失
                real_pair = torch.cat([sketch, landscape], dim=1)
                fake_pair = torch.cat([sketch, fake_landscape], dim=1)
                
                pred_real = self.discriminator(real_pair)
                pred_fake = self.discriminator(fake_pair)
                
                loss_d, _, _ = self.d_loss(pred_real, pred_fake)
                
                # 生成器损失
                loss_g_dict = self.g_loss(
                    fake_images=fake_landscape,
                    real_images=landscape,
                    discriminator_fake_output=pred_fake
                )
                
                val_losses['val_loss_g'] += loss_g_dict['total_loss'].item()
                val_losses['val_loss_d'] += loss_d.item()
        
        # 计算平均损失
        num_batches = len(self.val_loader)
        for key in val_losses:
            val_losses[key] /= num_batches
        
        # TensorBoard日志
        for key, value in val_losses.items():
            self.writer.add_scalar(f'Validation/{key}', value, epoch)
        
        return val_losses
    
    def train(self):
        """开始训练"""
        print("=" * 60)
        print(f"开始条件U-Net训练: {self.experiment_name}")
        print("=" * 60)
        print(f"训练说明:")
        print(f"  - 每个批次使用随机风格比例: {self.style_ratios}")
        print(f"  - 可用预定义风格: {self.style_names}")
        print(f"  - 模型学习同时学习内容生成和风格控制")
        print("=" * 60)
        
        for epoch in range(self.start_epoch, self.training_config.epochs):
            # 训练一个epoch
            train_losses = self.train_epoch(epoch)
            
            # 验证
            val_losses = self.validate(epoch)
            
            # 更新学习率
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            # 打印损失
            print(f"\nEpoch {epoch + 1}/{self.training_config.epochs} 完成:")
            print(f"  训练损失 - G: {train_losses['loss_g']:.4f}, D: {train_losses['loss_d']:.4f}")
            if val_losses:
                print(f"  验证损失 - G: {val_losses['val_loss_g']:.4f}, D: {val_losses['val_loss_d']:.4f}")
            print(f"  学习率: {self.scheduler_g.get_last_lr()[0]:.2e}")
            
            # 检查是否为最佳模型
            current_loss = train_losses['loss_g']
            is_best = current_loss < self.best_loss
            if is_best:
                self.best_loss = current_loss
                print(f"  新的最佳模型! 损失: {self.best_loss:.4f}")
            
            # 保存检查点
            self._save_checkpoint(epoch, is_best=is_best)
        
        print("=" * 60)
        print("条件U-Net训练完成!")
        print(f"  最佳损失: {self.best_loss:.4f}")
        print(f"  检查点保存于: {self.checkpoint_dir}")
        print("=" * 60)
        
        self.writer.close()


def train_conditional_unet(data_dir: str,
                           epochs: int = 200,
                           batch_size: int = 4,
                           image_size: int = 256,
                           style_dim: int = 256,
                           learning_rate: float = 0.0002,
                           device: str = 'cuda',
                           resume_from: str = None):
    """
    便捷函数：训练条件U-Net模型
    
    Args:
        data_dir: 数据目录
        epochs: 训练epoch数
        batch_size: 批次大小
        image_size: 图像大小
        style_dim: 风格特征维度
        learning_rate: 学习率
        device: 设备
        resume_from: 恢复检查点
    """
    from deep_learning.config import TrainingConfig, ModelConfig
    
    model_config = ModelConfig(
        image_size=image_size,
        adain_style_dim=style_dim
    )
    
    training_config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device
    )
    
    trainer = ConditionalUNetTrainer(
        model_config=model_config,
        training_config=training_config,
        data_dir=data_dir,
        resume_from=resume_from
    )
    
    trainer.train()
