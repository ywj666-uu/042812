import os

# 基础路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

# 模型配置
MODEL_CONFIG = {
    "models_dir": os.path.join(ROOT_DIR, "models"),
    "default_model": "pix2pix_landscape",
    "image_size": 256,
    "input_channels": 3,
    "output_channels": 3,
}

# 风格配置
STYLE_CONFIG = {
    "min_style": 0.0,
    "max_style": 1.0,
    "default_style": 0.5,
}

# 服务器配置
SERVER_CONFIG = {
    "host": "127.0.0.1",
    "port": 5000,
    "debug": False,
}
