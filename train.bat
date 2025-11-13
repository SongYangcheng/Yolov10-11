@echo off
REM YOLOv10 水果检测训练脚本
REM 确保已安装 ultralytics: pip install ultralytics

echo ========================================
echo 开始训练 YOLOv10 水果检测模型
echo ========================================

REM 使用 yolo 命令行工具训练
REM 参数说明:
REM   model=yolov10n.pt  - 使用 YOLOv10 Nano 模型 (最快)
REM   data=data.yaml     - 数据集配置文件
REM   epochs=100         - 训练 100 轮
REM   imgsz=640          - 图片尺寸 640x640
REM   batch=16           - 批次大小 16
REM   device=0           - 使用第一块 GPU

yolo train model=yolov10n.pt data=data.yaml epochs=100 imgsz=640 batch=16 device=0 project=runs/detect name=fruit_yolov10

echo ========================================
echo 训练完成!
echo 模型保存位置: runs\detect\fruit_yolov10\weights\best.pt
echo ========================================
pause
