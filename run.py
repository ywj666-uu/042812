#!/usr/bin/env python3
"""
梦境重构器 - Dream Reconstructor
基于生成对抗网络的智能图像转换系统

使用方法:
    python run.py          # 启动服务器
    python run.py --help   # 查看帮助
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.app import create_app, get_reconstructor
from backend.config import SERVER_CONFIG


def main():
    """主函数"""
    print("=" * 60)
    print("🌙 梦境重构器 - Dream Reconstructor")
    print("=" * 60)
    print()
    print("正在初始化系统...")
    
    try:
        print("  - 加载梦境重构器模型...")
        get_reconstructor()
        print("    ✓ 模型加载完成")
        
        print()
        print("=" * 60)
        print("系统初始化完成！")
        print()
        print(f"🌐 服务器地址: http://{SERVER_CONFIG['host']}:{SERVER_CONFIG['port']}")
        print()
        print("📖 使用说明:")
        print("  1. 在浏览器中打开上述地址")
        print("  2. 在左侧画布上绘制简单的涂鸦")
        print("  3. 使用风格滑块调整现实度/艺术化比例")
        print("  4. 点击'重构梦境'按钮查看效果")
        print("  5. 开启'实时转换'可在绘制后自动转换")
        print()
        print("💡 提示:")
        print("  - 绘制简单的线条或色块即可")
        print("  - 尝试使用不同颜色表达不同意图")
        print("  - 蓝色可能被解读为天空或海洋")
        print("  - 绿色可能被解读为森林或草地")
        print("  - 红色可能被解读为日落或温暖的场景")
        print()
        print("=" * 60)
        print("按 Ctrl+C 停止服务器")
        print()
        
        app = create_app()
        app.run(
            host=SERVER_CONFIG["host"],
            port=SERVER_CONFIG["port"],
            debug=SERVER_CONFIG["debug"],
            threaded=True
        )
        
    except KeyboardInterrupt:
        print()
        print("=" * 60)
        print("👋 服务器已停止，感谢使用梦境重构器！")
        print("=" * 60)
        sys.exit(0)
        
    except Exception as e:
        print()
        print("❌ 启动失败:", str(e))
        print()
        print("请检查:")
        print("  1. 是否已安装所有依赖: pip install -r requirements.txt")
        print("  2. Python版本是否为3.8+")
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()
