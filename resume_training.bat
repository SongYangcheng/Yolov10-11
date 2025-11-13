@echo off
REM YOLOv11 恢复训练脚本
REM 自动从中断处继续训练

echo ======================================================================
echo    YOLOv11 训练恢复工具
echo ======================================================================
echo.

REM 激活虚拟环境
call .venv\Scripts\activate.bat

REM 运行恢复脚本
python resume_training.py

echo.
echo 按任意键退出...
pause > nul
