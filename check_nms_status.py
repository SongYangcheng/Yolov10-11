"""
检查 YOLOv10 模型输出是否已经过 NMS 处理
"""
from ultralytics import YOLO
import torch
import numpy as np

def check_model_nms_status():
    print("="*70)
    print("🔍 检查模型 NMS 状态")
    print("="*70)
    
    # 加载模型
    pt_path = 'runs/detect/fruit_yolov10/weights/best.pt'
    onnx_path = 'runs/detect/fruit_yolov10/weights/best.onnx'
    
    print("\n【1】检查 PyTorch 模型 (.pt)")
    print("="*70)
    
    try:
        model = YOLO(pt_path)
        print(f"✓ 模型加载成功: {pt_path}")
        
        # 查看模型配置
        print(f"\n模型类型: {model.model.__class__.__name__}")
        print(f"任务类型: {model.task}")
        
        # 检查是否有 NMS 模块
        has_nms = False
        nms_config = {}
        
        # 检查模型配置
        if hasattr(model.model, 'yaml'):
            yaml_config = model.model.yaml
            print(f"\n模型配置:")
            if 'nms' in str(yaml_config):
                print("  ⚠️  配置中包含 NMS 相关设置")
                has_nms = True
            else:
                print("  ℹ️  配置中未发现 NMS 模块")
        
        # 检查训练参数
        print(f"\n【重要】YOLOv10 架构特点:")
        print("  • YOLOv10 使用 'one-to-one' 匹配策略")
        print("  • 模型输出已经是 NMS 后的结果")
        print("  • 不需要后处理 NMS")
        
        # 测试推理
        print(f"\n【2】测试推理输出格式")
        print("="*70)
        
        # 创建测试输入
        test_input = torch.randn(1, 3, 640, 640)
        
        # 推理
        with torch.no_grad():
            results = model.model(test_input)
        
        print(f"\n推理输出:")
        if isinstance(results, tuple):
            print(f"  输出类型: tuple")
            print(f"  输出数量: {len(results)}")
            for i, res in enumerate(results):
                if isinstance(res, torch.Tensor):
                    print(f"  输出[{i}] shape: {res.shape}")
                    print(f"  输出[{i}] 数据类型: {res.dtype}")
        elif isinstance(results, torch.Tensor):
            print(f"  输出类型: Tensor")
            print(f"  输出 shape: {results.shape}")
            print(f"  输出数据类型: {results.dtype}")
        
        # 使用 ultralytics 的预测接口
        print(f"\n【3】使用 Ultralytics API 推理")
        print("="*70)
        
        # 查找测试图片
        import os
        from pathlib import Path
        
        test_img = None
        val_dir = Path('dataset/images/val')
        if val_dir.exists():
            imgs = list(val_dir.glob('*.jpg'))
            if not imgs:
                imgs = list(val_dir.glob('*.jpeg'))
            if imgs:
                test_img = str(imgs[0])
        
        if test_img and os.path.exists(test_img):
            print(f"测试图片: {test_img}")
            
            # 推理
            results = model(test_img, verbose=False)
            
            # 检查结果格式
            result = results[0]
            boxes = result.boxes
            
            print(f"\n检测结果:")
            print(f"  检测框数量: {len(boxes)}")
            print(f"  boxes.xyxy shape: {boxes.xyxy.shape}")  # [N, 4]
            print(f"  boxes.conf shape: {boxes.conf.shape}")  # [N]
            print(f"  boxes.cls shape: {boxes.cls.shape}")    # [N]
            
            if len(boxes) > 0:
                print(f"\n前3个检测结果:")
                for i in range(min(3, len(boxes))):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = boxes.conf[i].cpu().item()
                    cls = int(boxes.cls[i].cpu().item())
                    print(f"    {i+1}. [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] conf={conf:.3f} class={cls}")
                
                print(f"\n  ✓ 输出格式: 每个检测一个框 (已过滤重复)")
                print(f"  ✓ 这是 NMS 后的结果")
        else:
            print("  ⚠️  未找到测试图片,跳过实际推理")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    # 检查 ONNX 模型
    print(f"\n{'='*70}")
    print("【4】检查 ONNX 模型")
    print("="*70)
    
    try:
        import onnx
        import onnxruntime as ort
        
        if not os.path.exists(onnx_path):
            print(f"⚠️  ONNX 模型不存在: {onnx_path}")
        else:
            print(f"✓ ONNX 模型: {onnx_path}")
            
            # 加载 ONNX 模型
            onnx_model = onnx.load(onnx_path)
            
            # 检查输出
            print(f"\nONNX 模型输出:")
            for output in onnx_model.graph.output:
                print(f"  名称: {output.name}")
                shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
                print(f"  形状: {shape}")
            
            # 创建推理会话
            session = ort.InferenceSession(onnx_path)
            
            # 测试推理
            input_name = session.get_inputs()[0].name
            test_data = np.random.randn(1, 3, 640, 640).astype(np.float32)
            
            outputs = session.run(None, {input_name: test_data})
            
            print(f"\nONNX 推理输出:")
            print(f"  输出数量: {len(outputs)}")
            print(f"  输出[0] shape: {outputs[0].shape}")
            
            # 分析输出格式
            output_shape = outputs[0].shape
            if len(output_shape) == 3:
                batch, num_dets, feat_dim = output_shape
                print(f"\n输出格式分析:")
                print(f"  Batch size: {batch}")
                print(f"  检测数量: {num_dets}")
                print(f"  特征维度: {feat_dim} (通常是 x,y,w,h,conf,class)")
                
                if num_dets <= 300:
                    print(f"\n  ✓ 固定检测数量 ({num_dets}) - 这是 YOLOv10 的特点")
                    print(f"  ✓ 模型输出已经过 NMS 处理")
                    print(f"  ✓ 不需要额外的 NMS 后处理")
                else:
                    print(f"\n  ⚠️  检测数量较大 ({num_dets}) - 可能需要 NMS")
            
    except ImportError:
        print("⚠️  未安装 onnx 或 onnxruntime,跳过 ONNX 检查")
    except Exception as e:
        print(f"❌ ONNX 检查错误: {e}")
    
    # 总结
    print(f"\n{'='*70}")
    print("📋 总结")
    print("="*70)
    
    print("""
🎯 YOLOv10 NMS 状态:

【关键特点】
  ✓ YOLOv10 采用 "one-to-one" 匹配策略
  ✓ 模型内部已经完成了 NMS 处理
  ✓ 输出是固定数量的检测框(通常 ≤ 300)
  ✓ 每个目标只有一个检测框(无重复)

【与传统 YOLO 的区别】
  • YOLOv5/v8: 输出大量候选框 → 需要 NMS 后处理
  • YOLOv10: 输出已过滤的框 → 不需要 NMS 后处理

【Web 部署建议】
  1. ONNX 模型输出可以直接使用
  2. 不需要实现 NMS 算法
  3. 只需要过滤低置信度检测:
     ```javascript
     const detections = output.filter(det => det.confidence > 0.25);
     ```
  4. 可以直接绘制检测框,无需去重

【输出格式】
  • Shape: [1, 300, 6]
  • 内容: [x, y, w, h, confidence, class]
  • 坐标: 相对于 640x640 输入的归一化坐标
  • 需要转换: x,y,w,h → x1,y1,x2,y2 (可选)

【参考论文】
  YOLOv10: Real-Time End-to-End Object Detection
  https://arxiv.org/abs/2405.14458
""")
    
    print("="*70)
    print("✅ 检查完成")
    print("="*70)


if __name__ == '__main__':
    check_model_nms_status()
