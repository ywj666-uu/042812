import io
import base64
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np

from backend.config import SERVER_CONFIG
from backend.model_inference import DreamReconstructor


app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局初始化梦境重构器
reconstructor = None


def get_reconstructor():
    """获取或初始化梦境重构器"""
    global reconstructor
    if reconstructor is None:
        reconstructor = DreamReconstructor()
    return reconstructor


def base64_to_image(base64_string: str) -> Image.Image:
    """将Base64字符串转换为PIL图像"""
    # 移除data:image/png;base64,前缀
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
    
    # 解码并转换为图像
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image


def image_to_base64(image: Image.Image) -> str:
    """将PIL图像转换为Base64字符串"""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    base64_string = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{base64_string}"


@app.route("/")
def index():
    """根路由 - 返回前端页面"""
    return send_from_directory("../frontend", "index.html")


@app.route("/<path:path>")
def serve_static(path):
    """提供静态文件服务"""
    return send_from_directory("../frontend", path)


@app.route("/api/health", methods=["GET"])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "ok",
        "message": "梦境重构器服务运行中"
    })


@app.route("/api/reconstruct", methods=["POST"])
def reconstruct():
    """
    重构梦境接口
    
    接收涂鸦图像，返回重构后的风景图像
    
    请求参数：
    - sketch: Base64编码的涂鸦图像
    - style_ratio: 风格比例 (0.0-1.0，0.0=现实，1.0=艺术化)
    - scene_type: 可选的场景类型 (mountain, ocean, forest, sunset, night)
    
    返回：
    - result: Base64编码的结果图像
    - style_ratio: 使用的风格比例
    - scene_type: 检测到的场景类型
    """
    try:
        # 获取请求数据
        data = request.json
        
        # 解析涂鸦图像
        sketch_base64 = data.get("sketch")
        if not sketch_base64:
            return jsonify({
                "error": "缺少涂鸦图像参数"
            }), 400
        
        sketch_image = base64_to_image(sketch_base64)
        
        # 解析风格比例
        style_ratio = data.get("style_ratio", 0.5)
        style_ratio = max(0.0, min(1.0, float(style_ratio)))
        
        # 解析场景类型
        scene_type = data.get("scene_type")
        
        # 获取重构器并执行转换
        recon = get_reconstructor()
        result_image = recon.reconstruct(
            sketch_image=sketch_image,
            style_ratio=style_ratio,
            scene_type=scene_type
        )
        
        # 转换结果为Base64
        result_base64 = image_to_base64(result_image)
        
        # 分析涂鸦特征（用于前端显示）
        preprocessed = recon.preprocess_image(sketch_image)
        features = recon._analyze_sketch(preprocessed)
        detected_scene = scene_type or recon._determine_scene_type(features)
        
        return jsonify({
            "status": "success",
            "result": result_base64,
            "style_ratio": style_ratio,
            "scene_type": detected_scene,
            "features": {
                "dominant_color": features["colors"]["dominant"],
                "line_density": float(features["line_density"]["density"]),
                "overall_brightness": float(features["overall_brightness"])
            }
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500


@app.route("/api/scene-types", methods=["GET"])
def get_scene_types():
    """
    获取可用的场景类型列表
    """
    scene_types = [
        {"id": "mountain", "name": "山脉", "description": "壮丽的山脉风景"},
        {"id": "ocean", "name": "海洋", "description": "宁静的海洋日落"},
        {"id": "forest", "name": "森林", "description": "神秘的森林深处"},
        {"id": "sunset", "name": "日落", "description": "绚烂的日落景象"},
        {"id": "night", "name": "夜景", "description": "星光璀璨的夜晚"},
        {"id": "auto", "name": "自动检测", "description": "根据涂鸦自动判断场景"}
    ]
    
    return jsonify({
        "status": "success",
        "scene_types": scene_types
    })


@app.route("/api/style-info", methods=["GET"])
def get_style_info():
    """
    获取风格滑块的信息
    """
    from backend.config import STYLE_CONFIG
    
    return jsonify({
        "status": "success",
        "style_config": {
            "min": STYLE_CONFIG["min_style"],
            "max": STYLE_CONFIG["max_style"],
            "default": STYLE_CONFIG["default_style"],
            "labels": {
                "left": "现实风格",
                "right": "艺术风格",
                "description": "调整生成图像的风格倾向，从真实感到艺术化"
            }
        }
    })


def create_app():
    """创建Flask应用工厂"""
    return app


if __name__ == "__main__":
    print("=" * 50)
    print("梦境重构器 - Dream Reconstructor")
    print("=" * 50)
    print(f"服务器地址: http://{SERVER_CONFIG['host']}:{SERVER_CONFIG['port']}")
    print("正在初始化模型...")
    
    # 预初始化重构器
    get_reconstructor()
    
    print("模型初始化完成！")
    print("=" * 50)
    
    # 启动服务器
    app.run(
        host=SERVER_CONFIG["host"],
        port=SERVER_CONFIG["port"],
        debug=SERVER_CONFIG["debug"],
        threaded=True
    )
