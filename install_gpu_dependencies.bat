@echo off
chcp 65001 >nul
echo ============================================================
echo YOLOv10 GPU训练环境安装脚本
echo ============================================================
echo.
echo 检测到的GPU: RTX 4060 Laptop
echo CUDA版本: 13.0
echo.
echo 即将安装以下依赖:
echo   1. PyTorch 2.x (GPU版本 - CUDA 12.1兼容)
echo   2. Ultralytics (YOLOv10)
echo   3. 可视化工具 (TensorBoard, pandas, seaborn)
echo   4. 其他必要依赖
echo.
pause

echo.
echo [1/4] 卸载CPU版本的PyTorch...
E:\Code\Yolov10\.venv\Scripts\python.exe -m pip uninstall -y torch torchvision torchaudio

echo.
echo [2/4] 安装GPU版本的PyTorch (CUDA 12.1)...
echo 这可能需要几分钟时间,请耐心等待...
E:\Code\Yolov10\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo [3/4] 安装可视化工具...
E:\Code\Yolov10\.venv\Scripts\python.exe -m pip install tensorboard pandas seaborn

echo.
echo [4/4] 检查并安装其他必要依赖...
E:\Code\Yolov10\.venv\Scripts\python.exe -m pip install opencv-python pillow pyyaml tqdm

echo.
echo ============================================================
echo 安装完成! 运行环境检查...
echo ============================================================
E:\Code\Yolov10\.venv\Scripts\python.exe check_env.py

echo.
echo ============================================================
echo 安装完成!
echo ============================================================
pause
