@echo off
chcp 65001 >nul
echo ============================================================
echo YOLOv10 水果检测训练 (GPU加速 + 可视化)
echo ============================================================
echo.
echo 📋 训练信息:
echo   - 模型: YOLOv10n (nano版本)
echo   - 数据集: 13类水果 (7,642训练 + 974验证)
echo   - 训练轮数: 100 epochs
echo   - GPU: RTX 4060 Laptop
echo.
echo 💡 提示:
echo   - 训练可能需要2-4小时
echo   - 可以按 Ctrl+C 随时中断
echo   - 结果会自动保存
echo.
pause

E:\Code\Yolov10\.venv\Scripts\python.exe train_yolov10_gpu.py

echo.
echo ============================================================
echo 训练完成或已中断
echo ============================================================
echo.
echo 查看训练结果:
echo   - 打开文件夹: runs\detect\fruit_yolov10\
echo.
echo 启动TensorBoard可视化:
echo   tensorboard --logdir runs\detect\fruit_yolov10
echo.
pause
