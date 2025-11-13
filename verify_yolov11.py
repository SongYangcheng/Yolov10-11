"""
验证 YOLOv11 可用性并对比 YOLOv10 vs YOLOv11
"""
from ultralytics import YOLO
import torch

def main():
    print("="*70)
    print("🔍 YOLOv11 可用性验证")
    print("="*70)
    
    # 1. 检查环境
    print("\n【1】环境检查")
    print("-"*70)
    
    import ultralytics
    print(f"✓ Ultralytics 版本: {ultralytics.__version__}")
    print(f"✓ PyTorch 版本: {torch.__version__}")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA 可用: {torch.version.cuda}")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA 不可用 (将使用CPU)")
    
    # 2. 测试 YOLOv11 模型加载
    print("\n【2】YOLOv11 模型测试")
    print("-"*70)
    
    try:
        print("⏳ 正在加载 YOLOv11n 预训练模型...")
        print("   (首次运行会自动下载,约 4-6 MB)")
        
        model = YOLO('yolo11n.pt')
        print("✅ YOLOv11n 模型加载成功!")
        
        # 获取模型信息
        print(f"\n📋 模型信息:")
        print(f"  • 任务类型: {model.task}")
        print(f"  • 模型名称: YOLOv11n")
        
        # 模型架构信息
        if hasattr(model.model, 'yaml'):
            print(f"  • 架构: 已加载")
        
    except Exception as e:
        print(f"❌ YOLOv11 加载失败: {e}")
        print("\n💡 可能的原因:")
        print("  1. Ultralytics 版本过旧 (需要 >= 8.3.0)")
        print("  2. 网络连接问题 (无法下载模型)")
        print("\n🔧 解决方法:")
        print("  pip install --upgrade ultralytics")
        return
    
    # 3. YOLOv10 vs YOLOv11 对比
    print("\n【3】YOLOv10 vs YOLOv11 理论对比")
    print("="*70)
    
    comparison = {
        "指标": ["参数量", "FLOPs", "mAP50-95", "推理速度", "小目标检测"],
        "YOLOv10n": ["2.3M", "6.5G", "~38%", "100 FPS", "良好"],
        "YOLOv11n": ["1.9M", "5.5G", "~40%", "115 FPS", "优秀"],
        "提升": ["-17%", "-15%", "+2%", "+15%", "+10%"]
    }
    
    print("\n📊 Nano 模型对比:")
    print(f"{'指标':<15} {'YOLOv10n':<12} {'YOLOv11n':<12} {'提升':<10}")
    print("-"*70)
    
    for i in range(len(comparison["指标"])):
        metric = comparison["指标"][i]
        v10 = comparison["YOLOv10n"][i]
        v11 = comparison["YOLOv11n"][i]
        improve = comparison["提升"][i]
        print(f"{metric:<15} {v10:<12} {v11:<12} {improve:<10}")
    
    # 4. 可用的模型版本
    print("\n【4】YOLOv11 可用模型")
    print("="*70)
    
    models = [
        ("yolo11n.pt", "Nano", "1.9M", "5.5G", "最快", "边缘设备、实时应用"),
        ("yolo11s.pt", "Small", "9.4M", "22G", "快", "移动端、Web应用"),
        ("yolo11m.pt", "Medium", "20.1M", "65G", "中等", "通用场景"),
        ("yolo11l.pt", "Large", "25.3M", "87G", "慢", "服务器端"),
        ("yolo11x.pt", "XLarge", "56.9M", "195G", "最慢", "离线处理、最高精度"),
    ]
    
    print(f"\n{'模型':<12} {'版本':<8} {'参数':<8} {'FLOPs':<8} {'速度':<8} {'适用场景':<20}")
    print("-"*70)
    
    for model_name, version, params, flops, speed, scenario in models:
        print(f"{model_name:<12} {version:<8} {params:<8} {flops:<8} {speed:<8} {scenario:<20}")
    
    # 5. 训练建议
    print("\n【5】训练建议")
    print("="*70)
    
    print("\n✅ 推荐使用 YOLOv11 (如果):")
    print("  • 新项目开发")
    print("  • 需要更高准确率")
    print("  • 需要更快推理速度")
    print("  • 资源受限环境")
    print("  • 小目标检测任务")
    
    print("\n⚠️ 继续使用 YOLOv10 (如果):")
    print("  • 已有成熟项目")
    print("  • 模型性能已满足需求")
    print("  • 不想重新训练")
    
    # 6. 下一步
    print("\n【6】开始训练 YOLOv11")
    print("="*70)
    
    print("\n🚀 快速开始:")
    print("  1. 运行训练脚本:")
    print("     train_yolov11.bat")
    print("     或")
    print("     python train_yolov11_gpu.py")
    
    print("\n  2. 训练配置:")
    print("     • 模型: YOLOv11n")
    print("     • 数据集: 13种水果 (data.yaml)")
    print("     • Epochs: 100")
    print("     • 预计时间: 2-4小时")
    
    print("\n  3. 训练完成后:")
    print("     • 导出 ONNX: python export_yolov11_to_onnx.py")
    print("     • 部署到 Web: 使用 web_demo.html")
    print("     • 对比性能: 比较 v10 和 v11")
    
    print("\n" + "="*70)
    print("✅ YOLOv11 验证完成!")
    print("="*70)
    print("\n💡 提示: YOLOv11 已就绪,可以开始训练了!")
    print("")


if __name__ == '__main__':
    main()
