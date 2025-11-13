"""
训练结果可视化脚本
查看和分析YOLOv10训练结果
"""
import os
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib
matplotlib.use('TkAgg')  # 使用交互式后端

def show_training_results(exp_dir='runs/detect/fruit_yolov10'):
    """显示训练结果"""
    exp_path = Path(exp_dir)
    
    if not exp_path.exists():
        print(f"❌ 找不到训练结果目录: {exp_dir}")
        print("   请先完成训练")
        return
    
    print("="*70)
    print("📊 YOLOv10 训练结果可视化")
    print("="*70)
    
    # 1. 显示训练曲线
    results_img = exp_path / 'results.png'
    if results_img.exists():
        print("\n✓ 训练曲线图")
        img = Image.open(results_img)
        plt.figure(figsize=(15, 10))
        plt.imshow(img)
        plt.axis('off')
        plt.title('训练曲线 (损失和指标)', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到训练曲线图")
    
    # 2. 显示混淆矩阵
    confusion_matrix = exp_path / 'confusion_matrix.png'
    if confusion_matrix.exists():
        print("\n✓ 混淆矩阵")
        img = Image.open(confusion_matrix)
        plt.figure(figsize=(12, 10))
        plt.imshow(img)
        plt.axis('off')
        plt.title('混淆矩阵', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到混淆矩阵")
    
    # 3. 显示PR曲线
    pr_curve = exp_path / 'PR_curve.png'
    if pr_curve.exists():
        print("\n✓ PR曲线")
        img = Image.open(pr_curve)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title('Precision-Recall曲线', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到PR曲线")
    
    # 4. 显示F1曲线
    f1_curve = exp_path / 'F1_curve.png'
    if f1_curve.exists():
        print("\n✓ F1曲线")
        img = Image.open(f1_curve)
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title('F1-Confidence曲线', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到F1曲线")
    
    # 5. 显示验证批次样本
    val_batch_labels = list(exp_path.glob('val_batch*_labels.jpg'))
    val_batch_pred = list(exp_path.glob('val_batch*_pred.jpg'))
    
    if val_batch_labels and val_batch_pred:
        print(f"\n✓ 验证批次样本 (找到{len(val_batch_labels)}个)")
        # 显示第一个批次
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        
        img_labels = Image.open(val_batch_labels[0])
        axes[0].imshow(img_labels)
        axes[0].axis('off')
        axes[0].set_title('真实标注', fontsize=14)
        
        img_pred = Image.open(val_batch_pred[0])
        axes[1].imshow(img_pred)
        axes[1].axis('off')
        axes[1].set_title('模型预测', fontsize=14)
        
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到验证批次样本")
    
    # 6. 显示训练批次样本
    train_batch = list(exp_path.glob('train_batch*.jpg'))
    if train_batch:
        print(f"\n✓ 训练批次样本")
        img = Image.open(train_batch[0])
        plt.figure(figsize=(12, 12))
        plt.imshow(img)
        plt.axis('off')
        plt.title('训练数据样本', fontsize=16)
        plt.tight_layout()
        plt.show()
    else:
        print("\n⚠️ 未找到训练批次样本")
    
    # 7. 列出权重文件
    weights_dir = exp_path / 'weights'
    if weights_dir.exists():
        print(f"\n✓ 模型权重:")
        for weight_file in weights_dir.glob('*.pt'):
            size_mb = weight_file.stat().st_size / 1024 / 1024
            print(f"  • {weight_file.name}: {size_mb:.2f} MB")
    
    print("\n" + "="*70)
    print("📖 使用指南:")
    print("="*70)
    print("\n启动TensorBoard查看更多详情:")
    print(f"  tensorboard --logdir {exp_dir}")
    print("  然后在浏览器打开: http://localhost:6006")
    print("")

def test_model(model_path='runs/detect/fruit_yolov10/weights/best.pt', 
               test_image=None):
    """测试训练好的模型"""
    from ultralytics import YOLO
    
    if not Path(model_path).exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print("\n" + "="*70)
    print("🔍 模型测试")
    print("="*70)
    
    # 加载模型
    print(f"\n加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 如果有测试图片
    if test_image and Path(test_image).exists():
        print(f"正在检测: {test_image}")
        results = model(test_image)
        
        # 显示结果
        for r in results:
            img_with_boxes = r.plot()  # 绘制检测框
            plt.figure(figsize=(12, 8))
            plt.imshow(img_with_boxes[..., ::-1])  # BGR转RGB
            plt.axis('off')
            plt.title('检测结果', fontsize=16)
            plt.tight_layout()
            plt.show()
            
            # 打印检测信息
            boxes = r.boxes
            print(f"\n检测到 {len(boxes)} 个目标:")
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = r.names[cls_id]
                print(f"  {i+1}. {cls_name}: {conf:.2%}")
    else:
        print("\n💡 使用示例:")
        print("   test_model(test_image='path/to/your/image.jpg')")

if __name__ == "__main__":
    # 显示训练结果
    show_training_results()
    
    # 如果需要测试模型,取消下面的注释
    # test_model(test_image='dataset/images/val/apple_10.jpeg')
