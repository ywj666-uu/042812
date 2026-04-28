#!/usr/bin/env python3
"""
测试深度学习模块的集成
验证Pix2Pix、AdaIN、损失函数、数据处理等功能
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

# 检查PyTorch是否可用
try:
    import torch
    TORCH_AVAILABLE = True
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠ PyTorch未安装，将跳过深度学习相关测试")
    print("  提示: 可以运行 'pip install torch torchvision' 安装PyTorch")


def test_imports():
    """测试模块导入"""
    print("\n" + "=" * 60)
    print("测试1: 模块导入")
    print("=" * 60)
    
    try:
        # 测试后端模块导入（总是可用）
        from backend.model_inference import DreamReconstructor
        print("  ✓ 后端模型推理模块导入成功")
        
        # 测试深度学习模块导入（需要PyTorch）
        if TORCH_AVAILABLE:
            from deep_learning import (
                Generator, Discriminator, AdaINGenerator,
                Encoder, Decoder, VGG19Features,
                GANLoss, PerceptualLoss, StyleLoss,
                SketchLandscapeDataset, get_data_loader,
                Trainer, DeepLearningInferenceEngine,
                StyleInterpolator
            )
            print("  ✓ 深度学习模块导入成功")
        else:
            print("  ⚠  PyTorch未安装，跳过深度学习模块导入测试")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_architectures():
    """测试模型架构"""
    print("\n" + "=" * 60)
    print("测试2: 模型架构")
    print("=" * 60)
    
    if not TORCH_AVAILABLE:
        print("  ⚠  PyTorch未安装，跳过模型架构测试")
        return True
    
    from deep_learning import Generator, Discriminator, AdaINGenerator, AdaIN
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  使用设备: {device}")
    
    try:
        # 测试生成器 (Pix2Pix)
        print("\n  测试Pix2Pix生成器...")
        generator = Generator(
            input_channels=3,
            output_channels=3,
            num_filters=64,
            num_layers=8
        ).to(device)
        
        # 创建测试输入
        batch_size = 2
        test_input = torch.randn(batch_size, 3, 256, 256).to(device)
        
        # 测试前向传播
        with torch.no_grad():
            output = generator(test_input)
        
        print(f"    输入形状: {test_input.shape}")
        print(f"    输出形状: {output.shape}")
        
        assert output.shape == (batch_size, 3, 256, 256), "生成器输出形状不正确"
        print("  ✓ Pix2Pix生成器测试通过")
        
        # 测试判别器 (PatchGAN)
        print("\n  测试PatchGAN判别器...")
        discriminator = Discriminator(
            input_channels=6,  # 输入 + 输出
            num_filters=64,
            num_layers=3
        ).to(device)
        
        # 创建测试输入（输入和输出拼接）
        test_pair = torch.cat([test_input, test_input], dim=1).to(device)
        
        with torch.no_grad():
            output = discriminator(test_pair)
        
        print(f"    输入形状: {test_pair.shape}")
        print(f"    输出形状: {output.shape}")
        print("  ✓ PatchGAN判别器测试通过")
        
        # 测试AdaIN层
        print("\n  测试AdaIN层...")
        adain = AdaIN().to(device)
        
        # 创建内容和风格特征
        content = torch.randn(2, 64, 64, 64).to(device)
        style = torch.randn(2, 128).to(device)  # 前64是均值，后64是标准差
        
        with torch.no_grad():
            output = adain(content, style)
        
        print(f"    内容特征形状: {content.shape}")
        print(f"    风格参数形状: {style.shape}")
        print(f"    输出形状: {output.shape}")
        
        assert output.shape == content.shape, "AdaIN输出形状不正确"
        print("  ✓ AdaIN层测试通过")
        
        # 测试AdaINGenerator
        print("\n  测试AdaIN生成器...")
        adain_generator = AdaINGenerator(
            input_channels=3,
            output_channels=3,
            style_dim=256
        ).to(device)
        
        with torch.no_grad():
            output = adain_generator(
                content_image=test_input,
                style_ratio=0.5,
                use_learned_style=True
            )
        
        print(f"    输入形状: {test_input.shape}")
        print(f"    输出形状: {output.shape}")
        print("  ✓ AdaIN生成器测试通过")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 模型架构测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_loss_functions():
    """测试损失函数"""
    print("\n" + "=" * 60)
    print("测试3: 损失函数")
    print("=" * 60)
    
    if not TORCH_AVAILABLE:
        print("  ⚠  PyTorch未安装，跳过损失函数测试")
        return True
    
    from deep_learning import GANLoss, ContentLoss, TotalVariationLoss
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # 测试GAN损失
        print("\n  测试GAN损失 (LSGAN)...")
        gan_loss = GANLoss(gan_mode='lsgan', device=str(device))
        
        # 创建测试预测
        pred_real = torch.randn(4, 1, 30, 30).to(device)
        pred_fake = torch.randn(4, 1, 30, 30).to(device)
        
        loss_real = gan_loss(pred_real, target_is_real=True)
        loss_fake = gan_loss(pred_fake, target_is_real=False)
        
        print(f"    真实样本损失: {loss_real.item():.4f}")
        print(f"    伪造样本损失: {loss_fake.item():.4f}")
        print("  ✓ GAN损失测试通过")
        
        # 测试内容损失
        print("\n  测试内容损失 (L1)...")
        content_loss = ContentLoss(loss_type='l1')
        
        input1 = torch.randn(4, 3, 256, 256).to(device)
        input2 = torch.randn(4, 3, 256, 256).to(device)
        
        loss = content_loss(input1, input2)
        print(f"    L1损失: {loss.item():.4f}")
        
        # 相同输入损失应该为0
        loss_same = content_loss(input1, input1)
        print(f"    相同输入损失: {loss_same.item():.4f}")
        print("  ✓ 内容损失测试通过")
        
        # 测试总变差损失
        print("\n  测试总变差损失...")
        tv_loss = TotalVariationLoss(use_l1=True)
        
        # 测试平滑图像
        smooth_image = torch.ones(1, 3, 64, 64).to(device)
        loss_smooth = tv_loss(smooth_image)
        
        # 测试有噪声图像
        noisy_image = torch.randn(1, 3, 64, 64).to(device)
        loss_noisy = tv_loss(noisy_image)
        
        print(f"    平滑图像TV损失: {loss_smooth.item():.6f}")
        print(f"    噪声图像TV损失: {loss_noisy.item():.6f}")
        
        assert loss_noisy > loss_smooth, "噪声图像的TV损失应该更大"
        print("  ✓ 总变差损失测试通过")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 损失函数测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference_engine():
    """测试推理引擎"""
    print("\n" + "=" * 60)
    print("测试4: 推理引擎")
    print("=" * 60)
    
    try:
        # 测试风格插值器（总是可用）
        # StyleInterpolator 现在是独立的，不依赖PyTorch
        from deep_learning.style_interpolator import StyleInterpolator
        
        print("\n  测试风格插值器...")
        interpolator = StyleInterpolator()
        
        # 列出可用风格
        styles = interpolator.list_available_styles()
        print(f"    可用风格: {styles}")
        
        # 创建测试图像
        test_image = Image.new('RGB', (256, 256), color='white')
        
        # 测试风格插值
        styled_image = interpolator.interpolate(
            image=test_image,
            style_ratio=0.7,
            style1='realistic',
            style2='vangogh'
        )
        
        print(f"    插值后图像大小: {styled_image.size}")
        print("  ✓ 风格插值器测试通过")
        
        # 测试深度学习推理引擎（需要PyTorch）
        if TORCH_AVAILABLE:
            from deep_learning import DeepLearningInferenceEngine
            
            print("\n  初始化深度学习推理引擎...")
            engine = DeepLearningInferenceEngine(
                model_type='pix2pix',
                device='cpu'  # 测试时使用CPU
            )
            
            print(f"    模型类型: {engine.model_type}")
            print(f"    设备: {engine.device}")
            print(f"    模型已加载: {engine.is_loaded}")
            print("  ✓ 推理引擎初始化成功")
            
            # 创建测试图像
            print("\n  创建测试图像...")
            from PIL import ImageDraw
            draw = ImageDraw.Draw(test_image)
            draw.rectangle([50, 50, 200, 200], fill=(100, 150, 200))
            draw.line([(20, 200), (128, 100), (236, 200)], fill=(0, 0, 0), width=3)
            
            print("  ✓ 测试图像创建成功")
            
            # 测试推理
            print("\n  测试推理...")
            result = engine.infer(
                image=test_image,
                style_ratio=0.5,
                scene_type='mountain'
            )
            
            print(f"    风格比例: {result.style_ratio}")
            print(f"    处理时间: {result.processing_time:.4f}秒")
            print(f"    结果图像大小: {result.image.size}")
            
            # 验证输出
            assert result.image.size == test_image.size, "输出图像大小不正确"
            print("  ✓ 推理测试通过")
            
            # 测试不同风格比例
            print("\n  测试不同风格比例...")
            for ratio in [0.0, 0.3, 0.5, 0.7, 1.0]:
                result = engine.infer(
                    image=test_image,
                    style_ratio=ratio,
                    use_cache=False
                )
                print(f"    风格比例 {ratio*100:.0f}%: 处理时间 {result.processing_time:.4f}秒")
            
            print("  ✓ 风格比例测试通过")
        else:
            print("\n  ⚠  PyTorch未安装，跳过深度学习推理引擎测试")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 推理引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backend_integration():
    """测试后端集成"""
    print("\n" + "=" * 60)
    print("测试5: 后端集成")
    print("=" * 60)
    
    from backend.model_inference import DreamReconstructor
    
    try:
        # 测试梦境重构器初始化
        print("\n  初始化梦境重构器...")
        reconstructor = DreamReconstructor(
            use_deep_learning=TORCH_AVAILABLE
        )
        
        info = reconstructor.get_model_info()
        print(f"    模型名称: {info['model_name']}")
        print(f"    深度学习模式: {info['use_deep_learning']}")
        print("  ✓ 梦境重构器初始化成功")
        
        # 创建测试图像
        print("\n  创建测试涂鸦...")
        test_sketch = Image.new('RGB', (256, 256), color='white')
        from PIL import ImageDraw
        draw = ImageDraw.Draw(test_sketch)
        
        # 绘制蓝色天空和绿色草地（模拟涂鸦）
        draw.rectangle([0, 0, 256, 128], fill=(135, 206, 235))  # 天空蓝
        draw.rectangle([0, 128, 256, 256], fill=(34, 139, 34))  # 草地绿
        
        # 绘制山脉轮廓
        draw.line([(20, 128), (80, 80), (140, 128)], fill=(0, 0, 0), width=3)
        draw.line([(100, 128), (180, 60), (240, 128)], fill=(0, 0, 0), width=3)
        
        print("  ✓ 测试涂鸦创建成功")
        
        # 测试重构功能
        print("\n  测试重构功能...")
        
        # 测试不同风格比例
        style_ratios = [0.0, 0.3, 0.5, 0.7, 1.0]
        
        for ratio in style_ratios:
            print(f"\n    风格比例: {ratio*100:.0f}%")
            
            result = reconstructor.reconstruct(
                sketch_image=test_sketch,
                style_ratio=ratio,
                scene_type=None  # 自动检测
            )
            
            print(f"      结果图像大小: {result.size}")
        
        print("\n  ✓ 重构功能测试通过")
        
        # 测试场景类型指定
        print("\n  测试场景类型指定...")
        scene_types = ['mountain', 'ocean', 'forest', 'sunset', 'night']
        
        for scene in scene_types:
            result = reconstructor.reconstruct(
                sketch_image=test_sketch,
                style_ratio=0.5,
                scene_type=scene
            )
            print(f"    场景 '{scene}': 结果大小 {result.size}")
        
        print("  ✓ 场景类型指定测试通过")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 后端集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_processing():
    """测试数据处理"""
    print("\n" + "=" * 60)
    print("测试6: 数据处理")
    print("=" * 60)
    
    try:
        # 测试风格插值器（总是可用）
        from deep_learning.style_interpolator import StyleInterpolator
        
        print("\n  测试图像变换...")
        
        # 测试张量-图像转换（需要PyTorch）
        if TORCH_AVAILABLE:
            from deep_learning import image_transform
            from deep_learning.dataset import tensor_to_image, image_to_tensor
            
            # 训练模式
            train_transform = image_transform(
                image_size=256,
                is_training=True,
                use_augmentation=True
            )
            
            # 验证模式
            val_transform = image_transform(
                image_size=256,
                is_training=False,
                use_augmentation=False
            )
            
            print(f"    训练变换: {type(train_transform)}")
            print(f"    验证变换: {type(val_transform)}")
            
            # 创建测试图像
            test_image = Image.new('RGB', (256, 256), color=(128, 128, 128))
            
            # 转换为张量
            tensor = image_to_tensor(test_image, image_size=256, normalize=True)
            print(f"    图像转张量: {tensor.shape}")
            
            # 转换回图像
            recovered = tensor_to_image(tensor, normalize=True)
            print(f"    张量转图像: {recovered.size}")
            
            print("  ✓ 图像变换测试通过")
        else:
            print("  ⚠  PyTorch未安装，跳过图像变换测试")
        
        # 测试合成涂鸦生成器（需要PyTorch）
        if TORCH_AVAILABLE:
            print("\n  测试合成涂鸦生成器...")
            
            from deep_learning import SyntheticSketchGenerator
            
            if SyntheticSketchGenerator is not None:
                sketch_generator = SyntheticSketchGenerator(
                    edge_detection_method='canny',
                    line_thickness=2
                )
                
                # 创建测试风景图像
                landscape = Image.new('RGB', (256, 256), color='white')
                from PIL import ImageDraw
                draw = ImageDraw.Draw(landscape)
                
                # 绘制简单的风景
                draw.rectangle([0, 0, 256, 100], fill=(135, 206, 235))  # 天空
                draw.rectangle([0, 100, 256, 256], fill=(34, 139, 34))  # 草地
                draw.ellipse([180, 20, 230, 70], fill=(255, 200, 50))  # 太阳
                
                # 生成涂鸦
                try:
                    sketch = sketch_generator.generate_sketch(landscape)
                    print(f"    生成涂鸦大小: {sketch.size}")
                    print("  ✓ 合成涂鸦生成器测试通过")
                except ImportError:
                    print("  ⚠  OpenCV未安装，跳过合成涂鸦测试")
            else:
                print("  ⚠  SyntheticSketchGenerator不可用，跳过测试")
        else:
            print("\n  ⚠  PyTorch未安装，跳过合成涂鸦生成器测试")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 数据处理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("=" * 60)
    print("🌙 深度学习模块集成测试")
    print("=" * 60)
    
    # 运行所有测试
    tests = [
        ("模块导入", test_imports),
        ("模型架构", test_model_architectures),
        ("损失函数", test_loss_functions),
        ("推理引擎", test_inference_engine),
        ("后端集成", test_backend_integration),
        ("数据处理", test_data_processing),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n  ✗ 测试异常: {e}")
            results[test_name] = False
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ 所有测试通过！")
        print("\n系统状态:")
        if TORCH_AVAILABLE:
            print("  - PyTorch: 已安装")
            print("  - 深度学习模式: 可用")
            print("\n使用说明:")
            print("  1. 系统会自动尝试使用深度学习模型")
            print("  2. 如果没有预训练模型，将使用传统场景生成器作为回退")
            print("  3. 可以通过训练获得模型，或加载预训练模型")
        else:
            print("  - PyTorch: 未安装")
            print("  - 深度学习模式: 不可用（使用传统场景生成器）")
            print("\n安装PyTorch:")
            print("  pip install torch torchvision")
            print("\n注意: 安装PyTorch后，系统将自动启用深度学习模式")
    else:
        print("❌ 部分测试失败，请检查错误信息。")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
