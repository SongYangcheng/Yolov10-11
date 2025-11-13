# YOLOv10 水果检测训练指南

## 📋 前置准备

### 1. 安装依赖
```bash
pip install ultralytics
```

### 2. 准备数据集
确保你的数据集结构如下:
```
dataset/
├── images/
│   ├── train/        # 训练集图片
│   ├── val/          # 验证集图片
│   └── test/         # 测试集图片 (可选)
└── labels/
    ├── train/        # 训练集标注 (.txt 文件)
    ├── val/          # 验证集标注
    └── test/         # 测试集标注 (可选)
```

**标注格式** (每行一个目标):
```
class_id x_center y_center width height
```
所有坐标值都归一化到 0-1 之间。

### 3. 修改配置文件
编辑 `data.yaml`:
- 修改 `path` 为你的数据集路径
- 修改 `nc` 为你的水果类别数量
- 修改 `names` 为你的水果类别名称

## 🚀 开始训练

### 方法 1: 使用 Python 脚本 (推荐)
```bash
python train_yolov10.py
```

### 方法 2: 使用批处理文件
```bash
train.bat
```

### 方法 3: 使用命令行
```bash
yolo train model=yolov10n.pt data=data.yaml epochs=100 imgsz=640 batch=16 device=0
```

## 🎯 模型选择

YOLOv10 提供了多个版本,按速度和精度排序:

| 模型        | 参数量 | 速度 | 精度 | 适用场景           |
| ----------- | ------ | ---- | ---- | ------------------ |
| yolov10n.pt | 2.3M   | 最快 | 较低 | 边缘设备、实时检测 |
| yolov10s.pt | 7.2M   | 快   | 中等 | 平衡速度和精度     |
| yolov10m.pt | 15.4M  | 中等 | 较高 | 一般应用           |
| yolov10l.pt | 24.4M  | 较慢 | 高   | 高精度需求         |
| yolov10x.pt | 29.5M  | 慢   | 最高 | 最高精度需求       |

**修改模型**: 在 `train_yolov10.py` 中修改 `model = YOLO('yolov10n.pt')` 的模型名称。

## ⚙️ 训练参数调整

### 批次大小 (batch)
根据你的 GPU 显存调整:
- 4GB 显存: batch=4-8
- 6GB 显存: batch=8-16
- 8GB 显存: batch=16-32
- 12GB+ 显存: batch=32-64

### 训练轮数 (epochs)
- 小数据集 (< 1000 张): 100-200 epochs
- 中等数据集 (1000-5000 张): 50-100 epochs
- 大数据集 (> 5000 张): 30-50 epochs

### 图片尺寸 (imgsz)
- 640: 标准尺寸,平衡速度和精度
- 320: 更快,精度稍低
- 1280: 更慢,精度更高

## 📊 训练结果

训练完成后,结果保存在 `runs/detect/fruit_yolov10/`:
```
runs/detect/fruit_yolov10/
├── weights/
│   ├── best.pt       # 最佳模型 (验证集上表现最好)
│   └── last.pt       # 最后一轮的模型
├── results.png       # 训练曲线图
├── confusion_matrix.png  # 混淆矩阵
├── val_batch0_labels.jpg # 验证集标注可视化
└── val_batch0_pred.jpg   # 验证集预测可视化
```

## 🔍 使用训练好的模型

### 推理单张图片
```python
from ultralytics import YOLO

model = YOLO('runs/detect/fruit_yolov10/weights/best.pt')
results = model('path/to/image.jpg')
results[0].show()  # 显示结果
```

### 推理视频
```python
model = YOLO('runs/detect/fruit_yolov10/weights/best.pt')
results = model('path/to/video.mp4')
```

### 推理文件夹
```bash
yolo predict model=runs/detect/fruit_yolov10/weights/best.pt source=path/to/images/
```

## 💡 常见问题

### Q: 如何恢复中断的训练?
A: 设置 `resume=True`:
```python
model = YOLO('runs/detect/fruit_yolov10/weights/last.pt')
model.train(resume=True)
```

### Q: 如何使用多GPU训练?
A: 设置 `device=[0,1,2,3]`:
```python
model.train(data='data.yaml', device=[0,1])
```

### Q: 显存不足怎么办?
A: 
1. 减小 batch size
2. 减小图片尺寸 (imgsz=416)
3. 使用更小的模型 (yolov10n)
4. 设置 `cache=False`

### Q: 训练速度太慢?
A:
1. 增加 workers 数量
2. 设置 `cache=True` (需要足够内存)
3. 使用更小的图片尺寸
4. 使用 AMP (自动混合精度,默认已开启)

## 📚 参考资源

- [Ultralytics 官方文档](https://docs.ultralytics.com/)
- [YOLOv10 论文](https://arxiv.org/abs/2405.14458)
- [训练技巧](https://docs.ultralytics.com/guides/hyperparameter-tuning/)
