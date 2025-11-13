from ultralytics import YOLO
model = YOLO('runs/detect/fruit_yolov11/weights/epoch15.pt')
results = model('test.jpg')
results[0].show()  # 显示检测结果