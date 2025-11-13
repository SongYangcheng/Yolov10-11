"""
YOLOv10 水果检测模型训练脚本
使用 ultralytics 库训练 YOLOv10 模型
"""

from ultralytics import YOLO

def main():
    # 加载 YOLOv10 预训练模型
    # 可选模型: yolov10n.pt (nano), yolov10s.pt (small), yolov10m.pt (medium), 
    #          yolov10l.pt (large), yolov10x.pt (xlarge)
    model = YOLO('yolov10n.pt')  # 使用 nano 版本,速度最快
    
    # 开始训练
    results = model.train(
        data='data.yaml',           # 数据集配置文件
        epochs=100,                 # 训练轮数
        imgsz=640,                  # 输入图片尺寸
        batch=16,                   # 批次大小 (根据你的 GPU 内存调整)
        device=0,                   # 使用 GPU 0 (如果有多个 GPU,可以用 [0,1])
        workers=8,                  # 数据加载线程数
        project='runs/detect',      # 保存路径
        name='fruit_yolov10',       # 实验名称
        exist_ok=True,              # 允许覆盖已存在的实验
        pretrained=True,            # 使用预训练权重
        optimizer='auto',           # 优化器 (auto/SGD/Adam/AdamW)
        verbose=True,               # 详细输出
        seed=42,                    # 随机种子
        patience=50,                # 早停轮数
        save=True,                  # 保存训练检查点
        save_period=10,             # 每 N 个 epoch 保存一次检查点
        cache=False,                # 是否缓存图片到内存 (需要足够的 RAM)
        plots=True,                 # 保存训练图表
        val=True,                   # 训练期间进行验证
        resume=False,               # 是否从上次训练恢复
    )
    
    # 训练完成后的信息
    print("\n" + "="*50)
    print("训练完成!")
    print(f"最佳模型保存在: runs/detect/fruit_yolov10/weights/best.pt")
    print(f"最后模型保存在: runs/detect/fruit_yolov10/weights/last.pt")
    print("="*50)
    
    # 在验证集上评估模型
    metrics = model.val()
    print(f"\n验证集指标:")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

if __name__ == '__main__':
    main()
