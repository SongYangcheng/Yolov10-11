"""
恢复YOLOv11训练 - 从中断处继续
适用于训练意外中断的情况
"""
import torch
from ultralytics import YOLO
import os
from pathlib import Path

def find_last_checkpoint():
    """查找最新的检查点"""
    weights_dir = Path('runs/detect/fruit_yolov11/weights')
    
    if not weights_dir.exists():
        return None, "训练目录不存在"
    
    # 查找 last.pt (最后一轮的模型)
    last_pt = weights_dir / 'last.pt'
    if last_pt.exists():
        return str(last_pt), "last.pt (最后一轮)"
    
    # 查找最新的 epoch*.pt
    epoch_files = list(weights_dir.glob('epoch*.pt'))
    if epoch_files:
        # 按修改时间排序,取最新的
        latest_epoch = max(epoch_files, key=lambda p: p.stat().st_mtime)
        return str(latest_epoch), f"检查点: {latest_epoch.name}"
    
    return None, "未找到检查点文件"


def main():
    print("="*70)
    print("🔄 恢复YOLOv11训练")
    print("="*70)
    
    # 1. 查找检查点
    print("\n【查找检查点】")
    checkpoint_path, checkpoint_info = find_last_checkpoint()
    
    if checkpoint_path is None:
        print(f"❌ {checkpoint_info}")
        print("\n💡 如果是首次训练,请运行: python train_yolov11_gpu.py")
        return
    
    print(f"✓ 找到检查点: {checkpoint_info}")
    print(f"  路径: {checkpoint_path}")
    
    # 2. 检查GPU
    print("\n【环境检查】")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✓ GPU: {gpu_name}")
        print(f"  显存: {gpu_memory:.2f} GB")
        device = 0
    else:
        print("⚠️ GPU不可用,使用CPU")
        device = 'cpu'
    
    # 3. 加载模型
    print("\n【加载模型】")
    print(f"从检查点加载: {checkpoint_path}")
    model = YOLO(checkpoint_path)
    print("✓ 模型加载成功")
    
    # 4. 恢复训练配置
    print("\n【恢复训练】")
    print("使用原训练配置继续训练...")
    
    resume_config = {
        'resume': True,              # 🔥 关键: 启用恢复模式
        'data': 'data.yaml',         # 数据集配置
        'device': device,            # GPU/CPU
        'batch': 8,                  # 批次大小 (降低以避免内存错误)
        'workers': 2,                # 数据加载线程 (降低以避免内存错误)
        'cache': False,              # 不缓存图像
        'plots': True,               # 生成图表
        'val': True,                 # 验证
        'verbose': True,             # 详细输出
    }
    
    print("恢复参数:")
    print(f"  • resume: True (从检查点继续)")
    print(f"  • batch: {resume_config['batch']}")
    print(f"  • workers: {resume_config['workers']}")
    print(f"  • device: {device}")
    
    print("\n" + "="*70)
    print("🚀 恢复训练...")
    print("="*70)
    print("\n💡 提示:")
    print("  • 训练会从上次中断处继续")
    print("  • 如遇内存错误,请进一步降低 batch 或 workers")
    print("  • 按 Ctrl+C 可随时中断")
    print("")
    
    try:
        # 开始恢复训练
        results = model.train(**resume_config)
        
        print("\n" + "="*70)
        print("✅ 训练完成!")
        print("="*70)
        
        # 显示结果
        print("\n📊 训练结果:")
        print(f"  • 最佳模型: runs/detect/fruit_yolov11/weights/best.pt")
        print(f"  • 最终模型: runs/detect/fruit_yolov11/weights/last.pt")
        print(f"  • 训练图表: runs/detect/fruit_yolov11/results.png")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ 训练被用户中断")
        print("💡 可以再次运行此脚本继续训练")
    except Exception as e:
        print(f"\n\n❌ 训练出错: {e}")
        print("\n💡 常见解决办法:")
        print("  1. 降低 batch size (改为 4 或 2)")
        print("  2. 降低 workers (改为 1)")
        print("  3. 关闭其他占用内存的程序")
        print("  4. 重启电脑释放内存")


if __name__ == '__main__':
    main()
