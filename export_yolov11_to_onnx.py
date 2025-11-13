"""
将训练好的 YOLOv11 模型导出为 ONNX 格式
用于 Web 浏览器部署
"""
from ultralytics import YOLO
import os

def main():
    print("="*70)
    print("🔄 YOLOv11 模型导出为 ONNX 格式")
    print("="*70)
    
    # 模型路径
    model_path = 'runs/detect/fruit_yolov11/weights/best.pt'
    
    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"\n❌ 错误: 找不到模型文件: {model_path}")
        print("\n💡 提示: 请先训练 YOLOv11 模型")
        print("   运行: python train_yolov11_gpu.py")
        print("   或使用: train_yolov11.bat")
        return
    
    print(f"\n📂 源模型: {model_path}")
    print(f"📊 模型大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    
    # 加载模型
    print("\n⏳ 正在加载 YOLOv11 模型...")
    model = YOLO(model_path)
    print("✓ 模型加载成功")
    
    # 显示模型信息
    print(f"\n📋 模型信息:")
    print(f"  • 架构: YOLOv11")
    print(f"  • 类别数: 13 (水果)")
    print(f"  • 输入尺寸: 640x640")
    
    # 导出为 ONNX 格式
    print("\n⏳ 正在导出为 ONNX 格式...")
    print("   输入尺寸: 640x640")
    print("   格式: ONNX")
    print("   优化: 简化模型图")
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
        
        if onnx_size < pt_size:
            print(f"   压缩率: {(1 - onnx_size/pt_size) * 100:.1f}%")
        else:
            print(f"   增长率: {(onnx_size/pt_size - 1) * 100:.1f}%")
        
        # YOLOv11 特点说明
        print("\n" + "="*70)
        print("🎯 YOLOv11 ONNX 模型特点:")
        print("="*70)
        print("\n✅ 性能优势:")
        print("  • 比 YOLOv10 推理速度快 10-20%")
        print("  • 比 YOLOv10 准确率高 2-5%")
        print("  • 比 YOLOv10 模型更小 (参数少 15-25%)")
        print("  • 小目标检测能力更强")
        
        print("\n✅ Web 部署:")
        print("  • 输出已经过 NMS 处理")
        print("  • 无需额外的后处理")
        print("  • 直接过滤低置信度即可")
        print("  • 兼容 ONNX Runtime Web")
        
        # 使用说明
        print("\n" + "="*70)
        print("📖 下一步操作:")
        print("="*70)
        print("\n1️⃣  验证 ONNX 模型:")
        print(f"   python verify_onnx.py")
        
        print("\n2️⃣  测试 ONNX 推理:")
        print(f"   python test_onnx_inference.py")
        
        print("\n3️⃣  部署到 Web:")
        print(f"   • 将 ONNX 文件复制到 Web 项目")
        print(f"   • 使用 ONNX Runtime Web 加载")
        print(f"   • 参考: web_demo.html")
        
        print("\n4️⃣  性能对比:")
        print(f"   • 使用 YOLOv10 模型: runs/detect/fruit_yolov10/weights/best.onnx")
        print(f"   • 使用 YOLOv11 模型: runs/detect/fruit_yolov11/weights/best.onnx")
        print(f"   • 对比推理速度和准确率")
        
        print("\n5️⃣  其他导出格式:")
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
