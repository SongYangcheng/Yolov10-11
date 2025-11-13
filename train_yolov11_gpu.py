"""
YOLOv11 水果检测模型训练脚本 (GPU + 可视化增强版)
YOLOv11 是 YOLO 系列的最新版本,相比 YOLOv10 有以下改进:
- 更高的准确率 (mAP 提升)
- 更快的推理速度
- 更少的参数量
- 更好的小目标检测能力
"""
import torch
from ultralytics import YOLO
from datetime import datetime
import os

def main():
    print("="*70)
    print("🍎 YOLOv11 水果检测模型训练 (GPU + 可视化)")
    print("="*70)

    # 1. 检查GPU
    print("\n【环境检查】")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✓ GPU: {gpu_name}")
        print(f"  显存: {gpu_memory:.2f} GB")
        print(f"  CUDA版本: {torch.version.cuda}")
        device = 0  # 使用GPU
    else:
        print("⚠️ GPU不可用,将使用CPU训练(速度较慢)")
        device = 'cpu'

    # 2. 加载YOLOv11预训练模型
    print("\n【模型加载】")
    print("加载 YOLOv11n 预训练模型...")
    print("💡 YOLOv11 模型选项:")
    print("  • yolo11n.pt - Nano (最快,最小)")
    print("  • yolo11s.pt - Small")
    print("  • yolo11m.pt - Medium")
    print("  • yolo11l.pt - Large")
    print("  • yolo11x.pt - Extra Large (最准确)")
    
    model = YOLO('yolo11n.pt')  # YOLOv11 nano版本
    print("✓ YOLOv11 模型加载成功")

    # 3. 训练配置
    print("\n【训练配置】")
    train_config = {
        'data': 'data.yaml',           # 数据集配置
        'epochs': 100,                 # 训练轮数
        'imgsz': 640,                  # 图像尺寸
        'batch': 16,                   # 批次大小
        'device': device,              # 使用GPU/CPU
        'project': 'runs/detect',      # 项目目录
        'name': 'fruit_yolov11',       # 实验名称
        'patience': 50,                # 早停耐心值
        'save': True,                  # 保存检查点 ✅
        'save_period': 5,             # 每5轮保存一次 ✅
        'workers': 8,                  # 数据加载线程
        'optimizer': 'auto',           # 自动选择优化器
        'lr0': 0.01,                   # 初始学习率
        'lrf': 0.01,                   # 最终学习率
        'momentum': 0.937,             # 动量
        'weight_decay': 0.0005,        # 权重衰减
        'warmup_epochs': 3.0,          # 预热轮数
        'plots': True,                 # 生成训练图表
        'val': True,                   # 训练时验证
        'cache': False,                # 是否缓存图像
        'exist_ok': True,              # 允许覆盖
        'pretrained': True,            # 使用预训练权重
        'verbose': True,               # 详细输出
        
        # 🔥 模型保存策略 (YOLOv11 默认保存 best.pt 和 last.pt)
        # 注意: save_best 不是有效参数,YOLO 会自动保存最佳模型
    }

    print("训练参数:")
    important_params = ['epochs', 'imgsz', 'batch', 'device', 'lr0', 'patience']
    for key in important_params:
        print(f"  • {key}: {train_config[key]}")
    
    print("\n💾 模型保存策略:")
    print("  • save: True - 启用模型保存")
    print("  • save_period: 10 - 每10轮保存检查点")
    print("  • YOLOv11 自动保存最佳模型 (根据mAP)")
    print("  • 最佳模型: runs/detect/fruit_yolov11/weights/best.pt")
    print("  • 最终模型: runs/detect/fruit_yolov11/weights/last.pt")
    print("  • 定期检查点: runs/detect/fruit_yolov11/weights/epoch*.pt")

    # 4. 开始训练
    print("\n" + "="*70)
    print("🚀 开始训练 YOLOv11...")
    print("="*70)
    print("\n💡 训练提示:")
    print("  • 训练进度会实时显示")
    print("  • 可以按 Ctrl+C 中断训练")
    print("  • 最佳模型会自动保存")
    print("  • 训练图表会在项目目录生成")
    print(f"  • 查看TensorBoard: tensorboard --logdir runs/detect/fruit_yolov11")
    print("")

    start_time = datetime.now()

    try:
        # 开始训练
        results = model.train(**train_config)
        
        print("\n" + "="*70)
        print("🎉 训练完成!")
        print("="*70)
        
        end_time = datetime.now()
        duration = end_time - start_time
        hours, remainder = divmod(duration.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        
        print(f"\n⏱️  训练用时: {int(hours)}小时 {int(minutes)}分钟 {int(seconds)}秒")
        print(f"\n📁 模型保存位置:")
        print(f"  • 最佳模型: runs/detect/fruit_yolov11/weights/best.pt ⭐")
        print(f"    (根据验证集mAP自动保存的最优模型)")
        print(f"  • 最终模型: runs/detect/fruit_yolov11/weights/last.pt")
        print(f"    (训练最后一轮的模型)")
        
        # 检查是否有定期保存的检查点
        import glob
        checkpoint_pattern = 'runs/detect/fruit_yolov11/weights/epoch*.pt'
        checkpoints = glob.glob(checkpoint_pattern)
        if checkpoints:
            print(f"  • 定期检查点: {len(checkpoints)} 个 (每10轮保存)")
            print(f"    {', '.join([os.path.basename(cp) for cp in sorted(checkpoints)[:3]])}")
            if len(checkpoints) > 3:
                print(f"    ... 还有 {len(checkpoints) - 3} 个")
        
        print(f"\n💡 模型使用建议:")
        print(f"  • 推荐使用: best.pt (最佳验证性能)")
        print(f"  • 继续训练: last.pt (从中断处恢复)")
        print(f"  • 对比分析: epoch*.pt (查看训练过程)")
        
        print(f"\n📊 训练结果:")
        print(f"  • 训练曲线图: runs/detect/fruit_yolov11/")
        print(f"  • 混淆矩阵: runs/detect/fruit_yolov11/confusion_matrix.png")
        print(f"  • PR曲线: runs/detect/fruit_yolov11/PR_curve.png")
        print(f"  • F1曲线: runs/detect/fruit_yolov11/F1_curve.png")
        
        # 在验证集上评估
        print("\n📈 验证集评估:")
        try:
            metrics = model.val()
            print(f"  • mAP50: {metrics.box.map50:.4f}")
            print(f"  • mAP50-95: {metrics.box.map:.4f}")
            print(f"  • Precision: {metrics.box.mp:.4f}")
            print(f"  • Recall: {metrics.box.mr:.4f}")
        except Exception as e:
            print(f"  评估指标获取失败: {e}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ 训练被用户中断")
        print("✓ 最后的检查点已保存: runs/detect/fruit_yolov11/weights/last.pt")
        print("  可以使用此检查点继续训练")
        
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 5. 使用指南
    print("\n" + "="*70)
    print("📖 下一步操作:")
    print("="*70)
    print("\n1️⃣  查看训练结果:")
    print("   • 打开文件夹: runs/detect/fruit_yolov11/")
    print("   • 查看各种训练曲线和验证结果图表")

    print("\n2️⃣  启动TensorBoard可视化:")
    print("   tensorboard --logdir runs/detect/fruit_yolov11")
    print("   然后在浏览器打开: http://localhost:6006")

    print("\n3️⃣  使用训练好的模型:")
    print("""   from ultralytics import YOLO
   model = YOLO('runs/detect/fruit_yolov11/weights/best.pt')
   results = model('test_image.jpg')
   results[0].show()  # 显示检测结果""")

    print("\n4️⃣  导出模型到其他格式:")
    print("   model.export(format='onnx')  # 导出为ONNX格式")
    print("   model.export(format='torchscript')  # 导出为TorchScript")
    
    print("\n5️⃣  YOLOv11 vs YOLOv10:")
    print("   • YOLOv11 准确率更高 (mAP +2~5%)")
    print("   • 推理速度提升 10~20%")
    print("   • 参数量减少 15~25%")
    print("   • 小目标检测能力更强")
    print("")


if __name__ == "__main__":
    main()
