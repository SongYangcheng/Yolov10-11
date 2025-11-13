"""
YOLOv11 视频文件检测
支持MP4, AVI等视频格式
"""
import cv2
import sys
from camera_detection import YOLOv11Detector, draw_detections
import time
from pathlib import Path


def process_video(video_path, model_path, output_path=None):
    """
    处理视频文件
    
    Args:
        video_path: 输入视频路径
        model_path: ONNX模型路径
        output_path: 输出视频路径 (可选)
    """
    print("="*70)
    print("🎬 YOLOv11 视频检测")
    print("="*70)
    
    # 检查文件
    if not Path(video_path).exists():
        print(f"\n❌ 找不到视频文件: {video_path}")
        return
    
    if not Path(model_path).exists():
        print(f"\n❌ 找不到模型文件: {model_path}")
        return
    
    # 初始化检测器
    print(f"\n📂 加载模型...")
    detector = YOLOv11Detector(
        model_path=model_path,
        conf_threshold=0.25,
        iou_threshold=0.45,
        input_size=640
    )
    
    # 打开视频
    print(f"📹 打开视频: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ 无法打开视频文件")
        return
    
    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps} FPS")
    print(f"  总帧数: {total_frames}")
    
    # 创建视频写入器 (如果需要保存)
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"💾 输出视频: {output_path}")
    
    print("\n" + "="*70)
    print("🚀 开始处理")
    print("="*70)
    print("\n操作说明:")
    print("  • 按 'q' 或 'ESC' 退出")
    print("  • 按 'SPACE' 暂停/继续")
    print("")
    
    frame_count = 0
    start_time = time.time()
    paused = False
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("\n✓ 视频处理完成")
                    break
                
                # 检测
                detections = detector.detect(frame)
                
                # 绘制结果
                processed_fps = frame_count / (time.time() - start_time) if frame_count > 0 else 0
                frame = draw_detections(frame, detections, show_fps=True, fps=processed_fps)
                
                # 显示进度
                progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                cv2.putText(frame, f'Progress: {progress:.1f}%', (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # 保存帧 (如果需要)
                if writer:
                    writer.write(frame)
                
                frame_count += 1
                
                # 每10帧打印一次进度
                if frame_count % 10 == 0:
                    print(f"处理进度: {frame_count}/{total_frames} ({progress:.1f}%) | FPS: {processed_fps:.1f}", end='\r')
            
            # 显示
            cv2.imshow('Video Detection', frame)
            
            # 键盘控制
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' 或 ESC
                print("\n\n👋 退出处理")
                break
            elif key == ord(' '):  # SPACE
                paused = not paused
                print("\n⏸️  已暂停" if paused else "\n▶️  继续播放")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ 处理被用户中断")
    
    finally:
        # 释放资源
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # 统计信息
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print("\n" + "="*70)
        print("📊 处理统计")
        print("="*70)
        print(f"  处理帧数: {frame_count}/{total_frames}")
        print(f"  总耗时: {total_time:.2f} 秒")
        print(f"  平均FPS: {avg_fps:.2f}")
        if output_path and Path(output_path).exists():
            print(f"  输出文件: {output_path}")


def main():
    # 使用示例
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python video_detection.py <视频文件路径> [输出路径]")
        print("\n示例:")
        print("  python video_detection.py test.mp4")
        print("  python video_detection.py test.mp4 output.mp4")
        return
    
    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    model_path = 'runs/detect/fruit_yolov11/weights/best.onnx'
    
    process_video(video_path, model_path, output_path)


if __name__ == '__main__':
    main()
