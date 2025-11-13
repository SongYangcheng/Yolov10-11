"""
YOLOv11 模型管理工具
用于管理、备份和对比训练的模型
"""
import os
import shutil
from datetime import datetime
from pathlib import Path
import json

def list_models():
    """列出所有训练的模型"""
    print("="*70)
    print("📦 YOLOv11 模型列表")
    print("="*70)
    
    runs_dir = Path('runs/detect')
    
    if not runs_dir.exists():
        print("\n⚠️  未找到训练结果目录")
        return
    
    # 查找所有YOLOv11训练结果
    yolo11_runs = [d for d in runs_dir.iterdir() 
                   if d.is_dir() and 'yolov11' in d.name.lower()]
    
    if not yolo11_runs:
        print("\n⚠️  未找到YOLOv11训练结果")
        return
    
    print(f"\n找到 {len(yolo11_runs)} 个训练结果:\n")
    
    for i, run_dir in enumerate(sorted(yolo11_runs), 1):
        weights_dir = run_dir / 'weights'
        
        print(f"{i}. {run_dir.name}")
        print(f"   路径: {run_dir}")
        
        if weights_dir.exists():
            # 检查best.pt
            best_pt = weights_dir / 'best.pt'
            if best_pt.exists():
                size_mb = best_pt.stat().st_size / 1024 / 1024
                mtime = datetime.fromtimestamp(best_pt.stat().st_mtime)
                print(f"   ✓ best.pt - {size_mb:.2f} MB (修改: {mtime.strftime('%Y-%m-%d %H:%M')})")
            else:
                print(f"   ✗ best.pt - 不存在")
            
            # 检查last.pt
            last_pt = weights_dir / 'last.pt'
            if last_pt.exists():
                size_mb = last_pt.stat().st_size / 1024 / 1024
                mtime = datetime.fromtimestamp(last_pt.stat().st_mtime)
                print(f"   ✓ last.pt - {size_mb:.2f} MB (修改: {mtime.strftime('%Y-%m-%d %H:%M')})")
            
            # 检查ONNX
            best_onnx = weights_dir / 'best.onnx'
            if best_onnx.exists():
                size_mb = best_onnx.stat().st_size / 1024 / 1024
                print(f"   ✓ best.onnx - {size_mb:.2f} MB")
            
            # 统计检查点数量
            checkpoints = list(weights_dir.glob('epoch*.pt'))
            if checkpoints:
                print(f"   ✓ {len(checkpoints)} 个检查点 (epoch*.pt)")
        else:
            print(f"   ✗ weights 目录不存在")
        
        print()


def backup_best_model():
    """备份最佳模型"""
    print("="*70)
    print("💾 备份最佳模型")
    print("="*70)
    
    # 源模型路径
    source_dir = Path('runs/detect/fruit_yolov11/weights')
    best_pt = source_dir / 'best.pt'
    best_onnx = source_dir / 'best.onnx'
    
    if not best_pt.exists():
        print("\n❌ 未找到最佳模型: runs/detect/fruit_yolov11/weights/best.pt")
        print("   请先训练模型")
        return
    
    # 创建备份目录
    backup_dir = Path('model_backups')
    backup_dir.mkdir(exist_ok=True)
    
    # 生成备份文件名 (带时间戳)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_name = f'yolov11_best_{timestamp}'
    backup_subdir = backup_dir / backup_name
    backup_subdir.mkdir(exist_ok=True)
    
    print(f"\n📂 备份目录: {backup_subdir}")
    
    # 备份best.pt
    print(f"\n⏳ 正在备份 best.pt...")
    shutil.copy2(best_pt, backup_subdir / 'best.pt')
    print(f"✓ best.pt 已备份")
    
    # 备份best.onnx (如果存在)
    if best_onnx.exists():
        print(f"⏳ 正在备份 best.onnx...")
        shutil.copy2(best_onnx, backup_subdir / 'best.onnx')
        print(f"✓ best.onnx 已备份")
    
    # 备份训练结果图表
    results_files = [
        'results.png',
        'confusion_matrix.png',
        'PR_curve.png',
        'F1_curve.png',
        'results.csv'
    ]
    
    results_dir = source_dir.parent
    for file_name in results_files:
        src_file = results_dir / file_name
        if src_file.exists():
            shutil.copy2(src_file, backup_subdir / file_name)
            print(f"✓ {file_name} 已备份")
    
    # 保存备份信息
    backup_info = {
        'timestamp': timestamp,
        'source': str(source_dir),
        'backup_path': str(backup_subdir),
        'files': {
            'best_pt': str(backup_subdir / 'best.pt'),
            'best_onnx': str(backup_subdir / 'best.onnx') if best_onnx.exists() else None,
        },
        'created_at': datetime.now().isoformat()
    }
    
    info_file = backup_subdir / 'backup_info.json'
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(backup_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 备份信息已保存: {info_file}")
    
    print("\n" + "="*70)
    print("✅ 备份完成!")
    print("="*70)
    print(f"\n📁 备份位置: {backup_subdir}")
    print(f"\n📊 备份内容:")
    for item in backup_subdir.iterdir():
        if item.is_file():
            size_mb = item.stat().st_size / 1024 / 1024
            print(f"  • {item.name} ({size_mb:.2f} MB)")


def compare_models():
    """对比不同训练的模型"""
    print("="*70)
    print("📊 模型性能对比")
    print("="*70)
    
    runs_dir = Path('runs/detect')
    
    # 查找YOLOv10和YOLOv11的结果
    v10_dir = runs_dir / 'fruit_yolov10'
    v11_dir = runs_dir / 'fruit_yolov11'
    
    models = []
    
    if v10_dir.exists() and (v10_dir / 'weights' / 'best.pt').exists():
        models.append(('YOLOv10', v10_dir))
    
    if v11_dir.exists() and (v11_dir / 'weights' / 'best.pt').exists():
        models.append(('YOLOv11', v11_dir))
    
    if not models:
        print("\n⚠️  未找到可对比的模型")
        print("   需要至少一个训练完成的模型")
        return
    
    print(f"\n找到 {len(models)} 个模型:\n")
    
    try:
        from ultralytics import YOLO
        
        results = []
        
        for name, model_dir in models:
            print(f"⏳ 评估 {name}...")
            
            model_path = model_dir / 'weights' / 'best.pt'
            model = YOLO(str(model_path))
            
            # 在验证集上评估
            metrics = model.val(verbose=False)
            
            results.append({
                'name': name,
                'mAP50': metrics.box.map50,
                'mAP50-95': metrics.box.map,
                'precision': metrics.box.mp,
                'recall': metrics.box.mr,
                'model_path': model_path,
                'size_mb': model_path.stat().st_size / 1024 / 1024
            })
            
            print(f"✓ {name} 评估完成")
        
        # 打印对比表格
        print("\n" + "="*70)
        print("对比结果:")
        print("="*70)
        
        header = f"{'模型':<12} {'mAP50':<10} {'mAP50-95':<10} {'Precision':<10} {'Recall':<10} {'大小':<10}"
        print(f"\n{header}")
        print("-"*70)
        
        for r in results:
            row = f"{r['name']:<12} {r['mAP50']:<10.4f} {r['mAP50-95']:<10.4f} {r['precision']:<10.4f} {r['recall']:<10.4f} {r['size_mb']:<10.2f}"
            print(row)
        
        # 显示提升
        if len(results) == 2:
            v10_res = results[0]
            v11_res = results[1]
            
            print("\n提升分析:")
            print("-"*70)
            
            improvements = {
                'mAP50': (v11_res['mAP50'] - v10_res['mAP50']) / v10_res['mAP50'] * 100,
                'mAP50-95': (v11_res['mAP50-95'] - v10_res['mAP50-95']) / v10_res['mAP50-95'] * 100,
                'Precision': (v11_res['precision'] - v10_res['precision']) / v10_res['precision'] * 100,
                'Recall': (v11_res['recall'] - v10_res['recall']) / v10_res['recall'] * 100,
            }
            
            for metric, improve in improvements.items():
                symbol = "📈" if improve > 0 else "📉"
                print(f"  {symbol} {metric}: {improve:+.2f}%")
        
    except ImportError:
        print("\n❌ 需要安装 ultralytics 库")
        print("   pip install ultralytics")
    except Exception as e:
        print(f"\n❌ 对比失败: {e}")


def restore_backup():
    """恢复备份的模型"""
    print("="*70)
    print("📥 恢复备份模型")
    print("="*70)
    
    backup_dir = Path('model_backups')
    
    if not backup_dir.exists():
        print("\n⚠️  备份目录不存在")
        return
    
    # 列出所有备份
    backups = [d for d in backup_dir.iterdir() if d.is_dir()]
    
    if not backups:
        print("\n⚠️  未找到备份")
        return
    
    print(f"\n找到 {len(backups)} 个备份:\n")
    
    for i, backup in enumerate(sorted(backups, reverse=True), 1):
        info_file = backup / 'backup_info.json'
        if info_file.exists():
            with open(info_file, 'r', encoding='utf-8') as f:
                info = json.load(f)
            print(f"{i}. {backup.name}")
            print(f"   创建时间: {info['created_at']}")
        else:
            print(f"{i}. {backup.name}")
        print()
    
    print("💡 提示: 手动复制需要的备份文件到训练目录")


def main():
    print("="*70)
    print("🛠️  YOLOv11 模型管理工具")
    print("="*70)
    
    print("\n选择操作:")
    print("1. 列出所有模型")
    print("2. 备份最佳模型")
    print("3. 对比模型性能")
    print("4. 查看备份")
    print("5. 退出")
    
    while True:
        try:
            choice = input("\n请选择 (1-5): ").strip()
            
            if choice == '1':
                list_models()
            elif choice == '2':
                backup_best_model()
            elif choice == '3':
                compare_models()
            elif choice == '4':
                restore_backup()
            elif choice == '5':
                print("\n👋 再见!")
                break
            else:
                print("❌ 无效选择,请输入 1-5")
        
        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")


if __name__ == '__main__':
    main()
