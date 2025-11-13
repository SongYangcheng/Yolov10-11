"""
验证 ONNX 模型
"""
import onnx
import os

def main():
    print("="*70)
    print("🔍 验证 ONNX 模型")
    print("="*70)
    
    onnx_path = 'runs/detect/fruit_yolov11/weights/best.onnx'
    
    if not os.path.exists(onnx_path):
        print(f"\n❌ 找不到 ONNX 文件: {onnx_path}")
        return
    
    # 文件信息
    size_mb = os.path.getsize(onnx_path) / 1024 / 1024
    print(f"\n📁 ONNX 文件: {onnx_path}")
    print(f"📊 文件大小: {size_mb:.2f} MB")
    
    # 加载并验证模型
    print("\n⏳ 正在加载 ONNX 模型...")
    try:
        model = onnx.load(onnx_path)
        print("✓ ONNX 模型加载成功")
        
        # 检查模型
        print("\n⏳ 正在验证模型结构...")
        onnx.checker.check_model(model)
        print("✓ 模型结构验证通过")
        
        # 输出模型信息
        print("\n" + "="*70)
        print("📋 模型信息:")
        print("="*70)
        
        # 输入信息
        print("\n输入:")
        for input_tensor in model.graph.input:
            print(f"  • 名称: {input_tensor.name}")
            shape = [dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]
            print(f"    形状: {shape}")
            print(f"    说明: [batch_size, channels, height, width]")
        
        # 输出信息
        print("\n输出:")
        for output_tensor in model.graph.output:
            print(f"  • 名称: {output_tensor.name}")
            shape = [dim.dim_value for dim in output_tensor.type.tensor_type.shape.dim]
            print(f"    形状: {shape}")
            print(f"    说明: [batch_size, num_detections, 6]")
            print(f"           (每个检测: x, y, w, h, confidence, class)")
        
        # 操作统计
        print(f"\n模型层数: {len(model.graph.node)} 个操作节点")
        
        print("\n" + "="*70)
        print("✅ ONNX 模型验证完成!")
        print("="*70)
        
        print("\n📖 下一步:")
        print("1️⃣  测试 ONNX 推理:")
        print("   python test_onnx_inference.py")
        print("\n2️⃣  部署到 Web:")
        print("   • 复制 best.onnx 到你的 Web 项目")
        print("   • 使用 ONNX Runtime Web 加载模型")
        print("   • 参考: https://onnxruntime.ai/docs/tutorials/web/")
        print("")
        
    except Exception as e:
        print(f"\n❌ 验证失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
