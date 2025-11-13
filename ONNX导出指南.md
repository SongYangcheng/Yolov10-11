# YOLOv10 水果检测模型 - ONNX 导出指南

## 📦 已完成的工作

### ✅ 模型导出成功
- **源模型**: `runs/detect/fruit_yolov10/weights/best.pt`
- **ONNX模型**: `runs/detect/fruit_yolov10/weights/best.onnx`
- **模型大小**: 8.91 MB
- **模型验证**: ✅ 通过

### 📋 模型规格

| 属性     | 值                                    |
| -------- | ------------------------------------- |
| 输入名称 | images                                |
| 输入形状 | [1, 3, 640, 640]                      |
| 输入格式 | [batch_size, channels, height, width] |
| 输出名称 | output0                               |
| 输出形状 | [1, 300, 6]                           |
| 输出格式 | [batch_size, num_detections, 6]       |
| 检测格式 | [x, y, w, h, confidence, class]       |
| 操作节点 | 309 层                                |

### 🍎 支持的水果类别 (13种)

```python
class_names = [
    'apple',        # 0 - 苹果
    'avocado',      # 1 - 牛油果
    'banana',       # 2 - 香蕉
    'grape',        # 3 - 葡萄
    'guava',        # 4 - 番石榴
    'kiwi',         # 5 - 猕猴桃
    'mango',        # 6 - 芒果
    'orange',       # 7 - 橙子
    'peach',        # 8 - 桃子
    'pineapple',    # 9 - 菠萝
    'watermelon',   # 10 - 西瓜
    'dragon fruit', # 11 - 火龙果
    'snake fruit',  # 12 - 蛇皮果
]
```

## 🛠️ 导出命令

### 方法1: 使用导出脚本 (推荐)
```bash
python export_to_onnx.py
```

### 方法2: 使用 Ultralytics 命令行
```bash
# 注意: 需要使用 ultralytics 库,不是 yolo 命令
python -c "from ultralytics import YOLO; model = YOLO('runs/detect/fruit_yolov10/weights/best.pt'); model.export(format='onnx', imgsz=640)"
```

### 方法3: Python 代码
```python
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/fruit_yolov10/weights/best.pt')

# 导出为 ONNX
model.export(
    format='onnx',      # 导出格式
    imgsz=640,          # 输入尺寸
    half=False,         # 不使用FP16
    dynamic=False,      # 固定输入尺寸
    simplify=True,      # 简化模型
    opset=12,           # ONNX opset版本
)
```

## ✅ 验证模型

```bash
python verify_onnx.py
```

**验证内容:**
- ✅ 模型加载
- ✅ 结构检查
- ✅ 输入/输出验证
- ✅ 层数统计

## 🧪 测试推理

```bash
python test_onnx_inference.py
```

**测试功能:**
- 使用 ONNX Runtime 进行推理
- 处理验证集图像
- 输出检测结果
- 性能统计

## 🌐 Web 部署指南

### 1️⃣ 准备模型文件
将 `best.onnx` 复制到你的 Web 项目中:
```
your-web-project/
├── public/
│   └── models/
│       └── best.onnx  ← 放这里
├── src/
└── index.html
```

### 2️⃣ 使用 ONNX Runtime Web

**安装依赖:**
```bash
npm install onnxruntime-web
```

**JavaScript 代码示例:**
```javascript
// 导入 ONNX Runtime
import * as ort from 'onnxruntime-web';

// 加载模型
const session = await ort.InferenceSession.create('./models/best.onnx');

// 预处理图像
function preprocessImage(imageElement) {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 640;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imageElement, 0, 0, 640, 640);
    
    const imageData = ctx.getImageData(0, 0, 640, 640);
    const data = imageData.data;
    
    // 转换为 CHW 格式并归一化
    const input = new Float32Array(1 * 3 * 640 * 640);
    for (let i = 0; i < 640; i++) {
        for (let j = 0; j < 640; j++) {
            const idx = (i * 640 + j) * 4;
            input[i * 640 + j] = data[idx] / 255.0;           // R
            input[640 * 640 + i * 640 + j] = data[idx + 1] / 255.0;  // G
            input[2 * 640 * 640 + i * 640 + j] = data[idx + 2] / 255.0;  // B
        }
    }
    
    return input;
}

// 推理
async function detect(imageElement) {
    // 预处理
    const inputData = preprocessImage(imageElement);
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 640, 640]);
    
    // 运行推理
    const feeds = { images: tensor };
    const results = await session.run(feeds);
    
    // 获取输出 [1, 300, 6]
    const output = results.output0.data;
    
    // 后处理
    const detections = [];
    for (let i = 0; i < 300; i++) {
        const conf = output[i * 6 + 4];
        if (conf > 0.25) {  // 置信度阈值
            detections.push({
                x: output[i * 6],
                y: output[i * 6 + 1],
                w: output[i * 6 + 2],
                h: output[i * 6 + 3],
                confidence: conf,
                class: output[i * 6 + 5]
            });
        }
    }
    
    return detections;
}

// 类别名称
const classNames = [
    'apple', 'avocado', 'banana', 'grape', 'guava', 'kiwi',
    'mango', 'orange', 'peach', 'pineapple', 'watermelon',
    'dragon fruit', 'snake fruit'
];

// 绘制检测框
function drawDetections(canvas, detections) {
    const ctx = canvas.getContext('2d');
    
    detections.forEach(det => {
        const x1 = det.x - det.w / 2;
        const y1 = det.y - det.h / 2;
        
        // 绘制框
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, det.w, det.h);
        
        // 绘制标签
        const label = `${classNames[det.class]}: ${(det.confidence * 100).toFixed(1)}%`;
        ctx.fillStyle = '#00ff00';
        ctx.font = '16px Arial';
        ctx.fillText(label, x1, y1 - 5);
    });
}
```

### 3️⃣ HTML 示例
```html
<!DOCTYPE html>
<html>
<head>
    <title>YOLOv10 水果检测</title>
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
</head>
<body>
    <h1>🍎 YOLOv10 水果检测</h1>
    
    <input type="file" id="imageInput" accept="image/*">
    <canvas id="canvas" width="640" height="640"></canvas>
    
    <script type="module">
        // 你的检测代码
    </script>
</body>
</html>
```

## 📊 性能优化建议

### 1. 使用 WebGL 后端
```javascript
ort.env.wasm.numThreads = 4;
ort.env.wasm.simd = true;
```

### 2. 量化模型
```python
# 导出时使用 FP16
model.export(format='onnx', half=True)
```

### 3. 动态批处理
```python
# 支持可变batch size
model.export(format='onnx', dynamic=True)
```

## 🔗 参考资源

- **ONNX Runtime Web**: https://onnxruntime.ai/docs/tutorials/web/
- **示例代码**: https://github.com/microsoft/onnxruntime-inference-examples
- **Ultralytics导出**: https://docs.ultralytics.com/modes/export/
- **YOLOv10论文**: https://arxiv.org/abs/2405.14458

## 📝 文件清单

```
runs/detect/fruit_yolov10/weights/
├── best.pt          # PyTorch 模型 (5.50 MB)
├── best.onnx        # ONNX 模型 (8.91 MB) ← 用于Web部署
└── last.pt          # 最后一轮训练模型

脚本文件:
├── export_to_onnx.py         # 导出脚本
├── verify_onnx.py            # 验证脚本
└── test_onnx_inference.py    # 推理测试脚本
```

## 🎯 快速开始

1. **验证模型**:
   ```bash
   python verify_onnx.py
   ```

2. **测试推理**:
   ```bash
   python test_onnx_inference.py
   ```

3. **复制模型到Web项目**:
   ```bash
   cp runs/detect/fruit_yolov10/weights/best.onnx /path/to/your/web/project/
   ```

4. **开始Web开发**! 🚀

---

**生成时间**: 2025-11-02  
**模型版本**: YOLOv10n  
**训练数据**: 13类水果  
**状态**: ✅ 准备就绪
