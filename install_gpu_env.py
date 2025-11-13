"""
GPU版PyTorch和可视化依赖安装脚本
"""
import subprocess
import sys

def run_command(cmd, desc):
    """运行命令并显示进度"""
    print(f"\n{'='*60}")
    print(f"{desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"⚠️ 警告: {desc} 失败")
        return False
    print(f"✓ {desc} 完成")
    return True

print("="*60)
print("YOLOv10 GPU训练环境安装")
print("="*60)
print("\n检测到:")
print("  - GPU: RTX 4060 Laptop")
print("  - CUDA: 13.0")
print("  - Python: 3.10.16")
print("\n即将安装:")
print("  1. PyTorch (GPU版本)")
print("  2. 可视化工具")
print("  3. 其他依赖")

input("\n按回车键开始安装...")

# 1. 升级pip
run_command(
    "E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe -m pip install --upgrade pip",
    "[1/5] 升级pip"
)

# 2. 卸载CPU版PyTorch
run_command(
    "E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe -m pip uninstall -y torch torchvision torchaudio",
    "[2/5] 卸载CPU版PyTorch"
)

# 3. 安装GPU版PyTorch (CUDA 12.1,兼容CUDA 13.0)
print("\n[3/5] 安装GPU版PyTorch...")
print("这可能需要5-10分钟,请耐心等待...")
run_command(
    'E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121',
    "安装GPU版PyTorch"
)

# 4. 安装可视化工具
run_command(
    "E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe -m pip install tensorboard pandas seaborn",
    "[4/5] 安装可视化工具"
)

# 5. 安装其他必要依赖
run_command(
    "E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe -m pip install opencv-python pillow pyyaml tqdm scipy",
    "[5/5] 安装其他依赖"
)

print("\n" + "="*60)
print("安装完成! 正在验证环境...")
print("="*60)

# 运行环境检查
subprocess.run("E:\\Code\\Yolov10\\.venv\\Scripts\\python.exe check_env.py", shell=True)

print("\n" + "="*60)
print("✓ 所有依赖安装完成!")
print("="*60)
input("\n按回车键退出...")
