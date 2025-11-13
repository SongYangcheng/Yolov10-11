"""
环境检查脚本 - 检查GPU和依赖
"""
import sys

print("=" * 60)
print("YOLOv10 训练环境检查")
print("=" * 60)

# 1. Python版本
print(f"\n✓ Python版本: {sys.version}")

# 2. PyTorch和CUDA
try:
    import torch
    print(f"\n✓ PyTorch版本: {torch.__version__}")
    print(f"  - CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - CUDA版本: {torch.version.cuda}")
        print(f"  - cuDNN版本: {torch.backends.cudnn.version()}")
        print(f"  - GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"    内存: {props.total_memory / 1024**3:.2f} GB")
    else:
        print("  ⚠️  警告: CUDA不可用,将使用CPU训练(速度较慢)")
except ImportError:
    print("\n✗ PyTorch未安装")

# 3. Ultralytics (YOLOv10)
try:
    import ultralytics
    print(f"\n✓ Ultralytics版本: {ultralytics.__version__}")
    from ultralytics import YOLO
    print("  - YOLO类导入成功")
except ImportError:
    print("\n✗ Ultralytics未安装 - 需要安装: pip install ultralytics")

# 4. 可视化依赖
visualization_libs = {
    'matplotlib': '绘图库',
    'tensorboard': 'TensorBoard可视化',
    'pandas': '数据处理',
    'seaborn': '高级可视化'
}

print("\n可视化依赖:")
for lib, desc in visualization_libs.items():
    try:
        module = __import__(lib)
        version = getattr(module, '__version__', '未知版本')
        print(f"✓ {lib} ({desc}): {version}")
    except ImportError:
        print(f"✗ {lib} ({desc}): 未安装")

# 5. 其他重要依赖
other_libs = ['numpy', 'opencv-python', 'pillow', 'pyyaml', 'tqdm']
print("\n其他依赖:")
for lib in other_libs:
    try:
        module = __import__(lib.replace('-', '_').split('_')[0])
        version = getattr(module, '__version__', '未知版本')
        print(f"✓ {lib}: {version}")
    except ImportError:
        print(f"✗ {lib}: 未安装")

print("\n" + "=" * 60)
print("检查完成!")
print("=" * 60)
