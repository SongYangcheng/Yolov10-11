"""
YOLOv11 摄像头实时检测
使用ONNX模型进行实时水果识别
按 'q' 退出，按 's' 截图保存
"""
import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path

# 类别名称 (35类水果)
CLASS_NAMES = [
    'Apricots', 'Cherries', 'Durian', 'Mulberries', 'Raspberry',
    'Ripe dragon fruit', 'Unripe dragon fruit', 'apple', 'banana', 'cantaloupe',
    'coconut', 'figfruit', 'grape', 'guava', 'jackfruit',
    'jambu', 'jujube', 'kiwi', 'longan', 'lychee',
    'mango', 'mangoteen', 'orange', 'papaya', 'peach',
    'pear', 'persimmon', 'pomegranate', 'rambutan', 'ripeBlueberries',
    'ripeStrawberry', 'sugarcane', 'unripeBlueberries', 'unripeStrawberry', 'water melon'
]

# 颜色列表 (BGR格式)
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
    (0, 255, 128), (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
    (128, 128, 255), (255, 255, 128), (255, 128, 255), (128, 255, 255), (200, 100, 50),
    (50, 200, 100), (100, 50, 200), (200, 200, 50), (200, 50, 200), (50, 200, 200),
    (150, 150, 150), (100, 100, 255), (255, 100, 100), (100, 255, 100), (200, 150, 100)
]


class YOLOv11Detector:
    """YOLOv11 ONNX检测器"""
    
    def __init__(self, model_path, conf_threshold=0.25, iou_threshold=0.45, input_size=640):
        """
        初始化检测器
        
        Args:
            model_path: ONNX模型路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS的IoU阈值
            input_size: 模型输入尺寸
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        
        # 加载ONNX模型
        print(f"📂 加载模型: {model_path}")
        self.session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        # 获取输入输出名称
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        print(f"✓ 模型加载成功")
        print(f"  输入: {self.input_name}")
        print(f"  输出: {self.output_name}")
    
    def preprocess(self, image):
        """预处理图像"""
        # 保存原始尺寸
        self.orig_height, self.orig_width = image.shape[:2]
        
        # Resize
        img = cv2.resize(image, (self.input_size, self.input_size))
        
        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 归一化
        img = img.astype(np.float32) / 255.0
        
        # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))
        
        # 添加batch维度
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def postprocess(self, output):
        """后处理模型输出"""
        # 处理不同的输出格式
        if len(output.shape) == 3:
            predictions = output[0]  # 移除batch维度
            
            # 如果是 [84, 8400] 格式，转置为 [8400, 84]
            if predictions.shape[0] < predictions.shape[1]:
                predictions = predictions.T
        else:
            predictions = output
        
        # predictions: [num_boxes, num_classes+4]
        # 前4列: [x, y, w, h]
        # 后面: 类别置信度
        
        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]
        
        # 获取最大类别和置信度
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)
        
        # 过滤低置信度
        mask = confidences > self.conf_threshold
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        
        if len(boxes_xywh) == 0:
            return []
        
        # 转换为 [x1, y1, x2, y2] 并缩放到原始图像尺寸
        boxes = []
        scale_x = self.orig_width / self.input_size
        scale_y = self.orig_height / self.input_size
        
        for i in range(len(boxes_xywh)):
            x, y, w, h = boxes_xywh[i]
            
            # 中心坐标转角点坐标
            x1 = (x - w / 2) * scale_x
            y1 = (y - h / 2) * scale_y
            x2 = (x + w / 2) * scale_x
            y2 = (y + h / 2) * scale_y
            
            # 限制在图像范围内
            x1 = max(0, min(x1, self.orig_width))
            y1 = max(0, min(y1, self.orig_height))
            x2 = max(0, min(x2, self.orig_width))
            y2 = max(0, min(y2, self.orig_height))
            
            boxes.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(confidences[i]),
                'class_id': int(class_ids[i]),
                'class_name': CLASS_NAMES[int(class_ids[i])] if int(class_ids[i]) < len(CLASS_NAMES) else f'class_{int(class_ids[i])}'
            })
        
        # NMS (非极大值抑制)
        boxes = self.nms(boxes)
        
        return boxes
    
    def nms(self, boxes):
        """非极大值抑制"""
        if len(boxes) == 0:
            return []
        
        # 按置信度排序
        boxes = sorted(boxes, key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        while len(boxes) > 0:
            keep.append(boxes[0])
            boxes = boxes[1:]
            
            # 计算IoU并过滤
            boxes = [box for box in boxes if self.iou(keep[-1]['bbox'], box['bbox']) < self.iou_threshold]
        
        return keep
    
    def iou(self, box1, box2):
        """计算IoU"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        inter_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 并集
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def detect(self, image):
        """检测图像中的目标"""
        # 预处理
        input_data = self.preprocess(image)
        
        # 推理
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        
        # 后处理
        detections = self.postprocess(outputs[0])
        
        return detections


def draw_detections(image, detections, show_fps=True, fps=0):
    """在图像上绘制检测结果"""
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        class_id = det['class_id']
        class_name = det['class_name']
        
        # 选择颜色
        color = COLORS[class_id % len(COLORS)]
        
        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签背景
        label = f'{class_name}: {conf:.2f}'
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(image, (x1, y1 - label_height - 10), (x1 + label_width, y1), color, -1)
        
        # 绘制标签文字
        cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # 显示FPS和检测数量
    if show_fps:
        info_text = f'FPS: {fps:.1f} | Detections: {len(detections)}'
        cv2.putText(image, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # 显示操作提示
    cv2.putText(image, 'Press Q to quit | S to save', (10, image.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return image


def main():
    print("="*70)
    print("📹 YOLOv11 摄像头实时检测")
    print("="*70)
    
    # ONNX模型路径
    model_path = 'runs/detect/fruit_yolov11/weights/best.onnx'
    
    if not Path(model_path).exists():
        print(f"\n❌ 找不到模型文件: {model_path}")
        print("💡 请先训练模型并导出ONNX格式")
        return
    
    # 初始化检测器
    detector = YOLOv11Detector(
        model_path=model_path,
        conf_threshold=0.25,  # 置信度阈值
        iou_threshold=0.45,   # NMS阈值
        input_size=640
    )
    
    # 打开摄像头
    print("\n📷 打开摄像头...")
    cap = cv2.VideoCapture(0)  # 0表示默认摄像头
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        print("💡 请检查:")
        print("  1. 摄像头是否连接")
        print("  2. 摄像头权限是否开启")
        print("  3. 是否被其他程序占用")
        return
    
    # 设置摄像头参数
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("✓ 摄像头已开启")
    print("\n" + "="*70)
    print("🚀 开始实时检测")
    print("="*70)
    print("\n操作说明:")
    print("  • 按 'q' 或 'ESC' 退出")
    print("  • 按 's' 保存当前帧")
    print("  • 按 'c' 调整置信度阈值")
    print("")
    
    # FPS计算
    fps = 0
    frame_count = 0
    start_time = time.time()
    
    # 截图计数
    screenshot_count = 0
    
    try:
        while True:
            # 读取帧
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break
            
            # 检测
            detections = detector.detect(frame)
            
            # 绘制结果
            frame = draw_detections(frame, detections, show_fps=True, fps=fps)
            
            # 显示
            cv2.imshow('YOLOv11 Fruit Detection', frame)
            
            # 计算FPS
            frame_count += 1
            if frame_count % 10 == 0:
                end_time = time.time()
                fps = 10 / (end_time - start_time)
                start_time = time.time()
            
            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' 或 ESC
                print("\n👋 退出检测")
                break
            
            elif key == ord('s'):  # 's' 保存截图
                screenshot_count += 1
                filename = f'screenshot_{screenshot_count}.jpg'
                cv2.imwrite(filename, frame)
                print(f"📸 截图已保存: {filename}")
            
            elif key == ord('c'):  # 'c' 调整置信度
                print("\n当前置信度阈值:", detector.conf_threshold)
                try:
                    new_conf = float(input("输入新的置信度阈值 (0.0-1.0): "))
                    if 0.0 <= new_conf <= 1.0:
                        detector.conf_threshold = new_conf
                        print(f"✓ 置信度阈值已更新为: {new_conf}")
                    else:
                        print("❌ 无效值，请输入 0.0-1.0 之间的数字")
                except:
                    print("❌ 输入无效")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ 检测被用户中断")
    
    finally:
        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ 摄像头已关闭")
        print(f"✓ 总共处理帧数: {frame_count}")


if __name__ == '__main__':
    main()
