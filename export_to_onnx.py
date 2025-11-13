"""
将训练好的 YOLOv10 模型导出为 ONNX 格式
用于 Web 浏览器部署
"""
from ultralytics import YOLO
import os

def main():
    print("="*70)
    print("🔄 YOLOv10 模型导出为 ONNX 格式")
    print("="*70)
    
    # 模型路径
    model_path = 'runs/detect/fruit_yolov10/weights/best.pt'
    
    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"\n❌ 错误: 找不到模型文件: {model_path}")
        print("\n请先训练模型,或者修改 model_path 变量指向正确的模型文件")
        return
    
    print(f"\n📂 源模型: {model_path}")
    print(f"📊 模型大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    
    # 加载模型
    print("\n⏳ 正在加载模型...")
    model = YOLO(model_path)
    print("✓ 模型加载成功")
    
    # 导出为 ONNX 格式
    print("\n⏳ 正在导出为 ONNX 格式...")
    print("   输入尺寸: 640x640")
    print("   格式: ONNX")
    print("   这可能需要几分钟...")
    
    try:
        # 导出模型
        export_path = model.export(
            format='onnx',      # 导出格式
            imgsz=640,          # 输入图像尺寸
            half=False,         # 不使用FP16(浏览器兼容性更好)
            dynamic=False,      # 固定输入尺寸(提高性能)
            simplify=True,      # 简化ONNX图(减小文件大小)
            opset=12,           # ONNX opset版本(浏览器兼容性)
        )
        
        print("\n" + "="*70)
        print("✅ 导出成功!")
        print("="*70)
        
        # 输出文件信息
        onnx_size = os.path.getsize(export_path) / 1024 / 1024
        print(f"\n📁 ONNX 模型保存位置:")
        print(f"   {export_path}")
        print(f"\n📊 ONNX 模型大小: {onnx_size:.2f} MB")
        
        # 大小对比
        pt_size = os.path.getsize(model_path) / 1024 / 1024
        print(f"   原始 .pt 模型: {pt_size:.2f} MB")
        print(f"   压缩率: {(1 - onnx_size/pt_size) * 100:.1f}%")
        
        # 使用说明
        print("\n" + "="*70)
        print("📖 下一步操作:")
        print("="*70)
        print("\n1️⃣  验证 ONNX 模型:")
        print("   python -c \"import onnx; model=onnx.load('runs/detect/fruit_yolov10/weights/best.onnx'); onnx.checker.check_model(model); print('✓ 模型有效')\"")
        
        print("\n2️⃣  在 Python 中使用 ONNX 模型:")
        print("""   import onnxruntime as ort
   session = ort.InferenceSession('runs/detect/fruit_yolov10/weights/best.onnx')
   # 进行推理...
""")
        
        print("3️⃣  部署到 Web:")
        print("   • 将 best.onnx 文件复制到你的 Web 项目中")
        print("   • 使用 ONNX Runtime Web 或 TensorFlow.js 加载模型")
        print("   • 示例: https://github.com/microsoft/onnxruntime-inference-examples")
        
        print("\n4️⃣  其他导出格式:")
        print("   • TensorFlow: format='saved_model' 或 'pb'")
        print("   • TensorFlow Lite: format='tflite'")
        print("   • TensorFlow.js: format='tfjs'")
        print("   • CoreML (iOS): format='coreml'")
        print("")
        
    except Exception as e:
        print(f"\n❌ 导出失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
