"""
测试 ONNX 模型推理
使用 ONNX Runtime 进行推理测试
"""
import onnxruntime as ort
import numpy as np
import cv2
import os
from pathlib import Path

def preprocess_image(image_path, input_size=640):
    """预处理图像"""
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    original_shape = img.shape[:2]
    
    # Resize到模型输入尺寸
    img = cv2.resize(img, (input_size, input_size))
    
    # BGR转RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 归一化到 [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # 转换为 CHW 格式
    img = np.transpose(img, (2, 0, 1))
    
    # 添加 batch 维度
    img = np.expand_dims(img, axis=0)
    
    return img, original_shape


def postprocess_output(output, conf_threshold=0.25, iou_threshold=0.45):
    """后处理模型输出"""
    # 打印原始输出形状用于调试
    print(f"    [DEBUG] 原始输出形状: {output.shape}")
    
    # YOLOv11 输出格式可能是:
    # - [1, 84, 8400] -> [batch, num_classes+4, num_boxes]
    # - [1, 8400, 84] -> [batch, num_boxes, num_classes+4]
    # - [8400, 84] -> [num_boxes, num_classes+4]
    
    # 确保是numpy数组
    if not isinstance(output, np.ndarray):
        output = np.array(output)
    
    # 处理不同的输出维度
    if len(output.shape) == 1:
        # 如果是1D数组，可能需要reshape
        print(f"    [DEBUG] 检测到1D输出，尝试重塑...")
        # 无法处理1D输出，返回空
        return []
    
    if len(output.shape) == 2:
        # [num_boxes, num_classes+4]
        detections = output
    elif len(output.shape) == 3:
        # [1, ?, ?] - 移除batch维度
        detections = output[0]
        
        # 检查是否需要转置
        # 如果第二维是84/35+4，第三维是8400，需要转置
        if detections.shape[0] < detections.shape[1]:
            # [84, 8400] -> [8400, 84]
            detections = detections.T
    else:
        print(f"    [DEBUG] 不支持的输出维度: {output.shape}")
        return []
    
    print(f"    [DEBUG] 处理后形状: {detections.shape}")
    
    # 现在 detections 应该是 [num_boxes, num_classes+4]
    # 前4列是边界框坐标 [x, y, w, h]
    # 后面是类别置信度
    
    if detections.shape[1] < 5:
        print(f"    [DEBUG] 数据列数不足: {detections.shape[1]}")
        return []
    
    boxes_xywh = detections[:, :4]
    class_scores = detections[:, 4:]
    
    # 获取每个检测的最大类别和置信度
    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)
    
    print(f"    [DEBUG] 检测框数: {len(boxes_xywh)}, 最大置信度: {confidences.max():.3f}")
    
    # 过滤低置信度检测
    mask = confidences > conf_threshold
    boxes_xywh = boxes_xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]
    
    if len(boxes_xywh) == 0:
        return []
    
    # 转换为 [x1, y1, x2, y2, confidence, class]
    boxes = []
    for i in range(len(boxes_xywh)):
        x, y, w, h = boxes_xywh[i]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        boxes.append([x1, y1, x2, y2, float(confidences[i]), int(class_ids[i])])
    
    return boxes


def main():
    print("="*70)
    print("🧪 ONNX 模型推理测试")
    print("="*70)
    
    # ONNX模型路径
    onnx_path = 'runs/detect/fruit_yolov11/weights/best.onnx'
    
    if not os.path.exists(onnx_path):
        print(f"\n❌ 找不到 ONNX 文件: {onnx_path}")
        return
    
    print(f"\n📂 加载模型: {onnx_path}")
    
    # 创建推理会话
    print("⏳ 创建 ONNX Runtime 推理会话...")
    session = ort.InferenceSession(
        onnx_path,
        providers=['CPUExecutionProvider']  # 使用CPU推理
    )
    print("✓ 推理会话创建成功")
    
    # 获取输入输出信息
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    print(f"\n📋 模型信息:")
    print(f"  输入名称: {input_name}")
    print(f"  输入形状: {input_shape}")
    print(f"  输出名称: {output_name}")
    print(f"  输出形状: {output_shape}")
    
    # 查找测试图像
    test_images = []
    val_dir = Path('dataset/images/val')
    if val_dir.exists():
        test_images = list(val_dir.glob('*.jpg'))[:5]  # 取前5张
        if not test_images:
            test_images = list(val_dir.glob('*.jpeg'))[:5]
    
    if not test_images:
        print("\n⚠️  未找到测试图像")
        print("请将测试图像放在 dataset/images/val/ 目录下")
        return
    
    print(f"\n🖼️  找到 {len(test_images)} 张测试图像")
    
    # 类别名称 (从 data.yaml - 35类)
    class_names = [
        'Apricots', 'Cherries', 'Durian', 'Mulberries', 'Raspberry',
        'Ripe dragon fruit', 'Unripe dragon fruit', 'apple', 'banana', 'cantaloupe',
        'coconut', 'figfruit', 'grape', 'guava', 'jackfruit',
        'jambu', 'jujube', 'kiwi', 'longan', 'lychee',
        'mango', 'mangoteen', 'orange', 'papaya', 'peach',
        'pear', 'persimmon', 'pomegranate', 'rambutan', 'ripeBlueberries',
        'ripeStrawberry', 'sugarcane', 'unripeBlueberries', 'unripeStrawberry', 'water melon'
    ]
    
    # 测试推理
    print("\n" + "="*70)
    print("🚀 开始推理测试")
    print("="*70)
    
    for i, img_path in enumerate(test_images, 1):
        print(f"\n[{i}/{len(test_images)}] 处理: {img_path.name}")
        
        try:
            # 预处理
            input_data, original_shape = preprocess_image(str(img_path))
            
            # 推理
            outputs = session.run([output_name], {input_name: input_data})
            
            # 打印输出信息用于调试
            print(f"    [DEBUG] 推理输出数量: {len(outputs)}")
            print(f"    [DEBUG] 第一个输出类型: {type(outputs[0])}")
            
            # 后处理 - 直接传递第一个输出
            boxes = postprocess_output(outputs[0])
            
            print(f"  ✓ 推理完成: 检测到 {len(boxes)} 个目标")
            
            # 显示检测结果
            if boxes:
                for j, box in enumerate(boxes[:5], 1):  # 只显示前5个
                    x1, y1, x2, y2, conf, cls = box
                    cls_name = class_names[cls] if cls < len(class_names) else f'class_{cls}'
                    print(f"    {j}. {cls_name}: {conf:.2f} - [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
                if len(boxes) > 5:
                    print(f"    ... 还有 {len(boxes) - 5} 个检测结果")
            
        except Exception as e:
            import traceback
            print(f"  ❌ 推理失败: {e}")
            print(f"    [DEBUG] 详细错误:")
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("✅ 推理测试完成!")
    print("="*70)
    
    print("\n📖 总结:")
    print(f"  • 模型: YOLOv11n (35类水果)")
    print(f"  • 格式: ONNX")
    print(f"  • 输入: 640x640 RGB图像")
    print(f"  • 输出: [1, 84, 8400] (35类 + 4坐标)")
    print(f"  • 推理引擎: ONNX Runtime (CPU)")
    
    print("\n🌐 Web部署建议:")
    print("  1. 使用 ONNX Runtime Web (JavaScript)")
    print("  2. 或使用 TensorFlow.js 转换后部署")
    print("  3. 参考: https://github.com/microsoft/onnxruntime-inference-examples/tree/main/js")
    print("")


if __name__ == '__main__':
    main()
