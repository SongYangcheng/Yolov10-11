@echo off
REM YOLOv11 摄像头实时检测启动脚本

echo ======================================================================
echo    YOLOv11 摄像头实时检测
echo ======================================================================
echo.

REM 激活虚拟环境
call .venv\Scripts\activate.bat

REM 运行摄像头检测
python camera_detection.py

echo.
echo 按任意键退出...
pause > nul
