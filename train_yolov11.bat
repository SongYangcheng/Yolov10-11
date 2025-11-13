@echo off
chcp 65001 > nul
echo ============================================================
echo YOLOv11 水果检测模型训练
echo ============================================================
echo.
echo 🚀 YOLOv11 新特性:
echo   • 更高的准确率 (相比YOLOv10 提升 2-5%%)
echo   • 更快的推理速度 (提升 10-20%%)
echo   • 更少的参数量 (减少 15-25%%)
echo   • 更强的小目标检测能力
echo.
echo 训练配置:
echo   • 模型: YOLOv11n (nano版本)
echo   • 数据集: 13种水果
echo   • Epochs: 100
echo   • 图像尺寸: 640x640
echo   • 批次大小: 16
echo   • GPU加速: 已启用
echo.
echo 预计训练时间: 2-4 小时 (RTX 4060 Laptop)
echo.
pause

E:\Code\Yolov10\.venv\Scripts\python.exe train_yolov11_gpu.py

echo.
echo ============================================================
echo 训练完成或已中断
echo ============================================================
echo.
echo 查看训练结果:
echo   - 打开文件夹: runs\detect\fruit_yolov11\
echo.
echo 启动TensorBoard可视化:
echo   tensorboard --logdir runs\detect\fruit_yolov11
echo.
pause
