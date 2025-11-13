// YOLOv10 水果检测 - 简化版 Web 部署代码
// 注意: YOLOv10 输出已经过 NMS 处理,无需额外的 NMS 算法

import * as ort from 'onnxruntime-web';

// 水果类别名称
const classNames = [
    'apple',        // 0 - 苹果
    'avocado',      // 1 - 牛油果
    'banana',       // 2 - 香蕉
    'grape',        // 3 - 葡萄
    'guava',        // 4 - 番石榴
    'kiwi',         // 5 - 猕猴桃
    'mango',        // 6 - 芒果
    'orange',       // 7 - 橙子
    'peach',        // 8 - 桃子
    'pineapple',    // 9 - 菠萝
    'watermelon',   // 10 - 西瓜
    'dragon fruit', // 11 - 火龙果
    'snake fruit',  // 12 - 蛇皮果
];

// 全局模型会话
let session = null;

/**
 * 初始化模型
 */
async function initModel() {
    console.log('正在加载模型...');

    try {
        session = await ort.InferenceSession.create('./models/best.onnx', {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all'
        });

        console.log('✓ 模型加载成功');
        console.log('输入:', session.inputNames);
        console.log('输出:', session.outputNames);

        return true;
    } catch (error) {
        console.error('❌ 模型加载失败:', error);
        return false;
    }
}

/**
 * 预处理图像
 * @param {HTMLImageElement} imageElement - 图像元素
 * @returns {Float32Array} 预处理后的数据
 */
function preprocessImage(imageElement) {
    const canvas = document.createElement('canvas');
    const size = 640;
    canvas.width = size;
    canvas.height = size;

    const ctx = canvas.getContext('2d');

    // 绘制并调整大小
    ctx.drawImage(imageElement, 0, 0, size, size);

    // 获取像素数据
    const imageData = ctx.getImageData(0, 0, size, size);
    const pixels = imageData.data; // RGBA 格式

    // 转换为 CHW 格式并归一化到 [0, 1]
    const input = new Float32Array(3 * size * size);

    for (let i = 0; i < size * size; i++) {
        const pixelIndex = i * 4;

        // RGB 通道分离并归一化
        input[i] = pixels[pixelIndex] / 255.0;                    // R
        input[size * size + i] = pixels[pixelIndex + 1] / 255.0;  // G
        input[2 * size * size + i] = pixels[pixelIndex + 2] / 255.0; // B
    }

    return input;
}

/**
 * 后处理模型输出
 * @param {Float32Array} output - 模型输出 [1, 300, 6]
 * @param {number} confThreshold - 置信度阈值
 * @returns {Array} 检测结果数组
 * 
 * 重要: YOLOv10 输出已经过 NMS 处理!
 *       不需要额外的 NMS 算法
 *       只需要过滤低置信度的检测
 */
function postprocessOutput(output, confThreshold = 0.25) {
    const detections = [];

    // 输出格式: [1, 300, 6] -> 遍历 300 个检测
    // 每个检测: [x, y, w, h, confidence, class]
    for (let i = 0; i < 300; i++) {
        const offset = i * 6;

        const x = output[offset];
        const y = output[offset + 1];
        const w = output[offset + 2];
        const h = output[offset + 3];
        const confidence = output[offset + 4];
        const classId = Math.round(output[offset + 5]);

        // 只保留高置信度的检测
        // 注意: 不需要 NMS,YOLOv10 已经处理了重复检测
        if (confidence > confThreshold) {
            // 转换为 x1, y1, x2, y2 格式 (可选)
            const x1 = x - w / 2;
            const y1 = y - h / 2;
            const x2 = x + w / 2;
            const y2 = y + h / 2;

            detections.push({
                bbox: { x1, y1, x2, y2 },  // 边界框
                center: { x, y },           // 中心点
                size: { w, h },             // 宽高
                confidence: confidence,     // 置信度
                classId: classId,           // 类别ID
                className: classNames[classId] || `class_${classId}` // 类别名称
            });
        }
    }

    // 按置信度排序
    detections.sort((a, b) => b.confidence - a.confidence);

    return detections;
}

/**
 * 运行检测
 * @param {HTMLImageElement} imageElement - 图像元素
 * @param {number} confThreshold - 置信度阈值
 * @returns {Promise<Array>} 检测结果
 */
async function detect(imageElement, confThreshold = 0.25) {
    if (!session) {
        throw new Error('模型未初始化,请先调用 initModel()');
    }

    console.time('检测总耗时');

    // 1. 预处理
    console.time('预处理');
    const inputData = preprocessImage(imageElement);
    const tensor = new ort.Tensor('float32', inputData, [1, 3, 640, 640]);
    console.timeEnd('预处理');

    // 2. 推理
    console.time('推理');
    const feeds = { images: tensor };
    const results = await session.run(feeds);
    console.timeEnd('推理');

    // 3. 后处理 (只需要过滤置信度,不需要 NMS!)
    console.time('后处理');
    const output = results.output0.data;
    const detections = postprocessOutput(output, confThreshold);
    console.timeEnd('后处理');

    console.timeEnd('检测总耗时');
    console.log(`✓ 检测到 ${detections.length} 个目标`);

    return detections;
}

/**
 * 绘制检测结果
 * @param {HTMLCanvasElement} canvas - 画布元素
 * @param {Array} detections - 检测结果
 */
function drawDetections(canvas, detections) {
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    detections.forEach((det, index) => {
        const { bbox, confidence, className } = det;

        // 坐标缩放到画布尺寸
        const x1 = bbox.x1 * width / 640;
        const y1 = bbox.y1 * height / 640;
        const x2 = bbox.x2 * width / 640;
        const y2 = bbox.y2 * height / 640;

        // 随机颜色 (根据类别ID)
        const hue = (det.classId * 137) % 360;
        const color = `hsl(${hue}, 70%, 50%)`;

        // 绘制边界框
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        // 绘制标签背景
        const label = `${className} ${(confidence * 100).toFixed(1)}%`;
        ctx.font = 'bold 16px Arial';
        const textWidth = ctx.measureText(label).width;

        ctx.fillStyle = color;
        ctx.fillRect(x1, y1 - 25, textWidth + 10, 25);

        // 绘制标签文字
        ctx.fillStyle = 'white';
        ctx.fillText(label, x1 + 5, y1 - 7);
    });

    // 显示统计信息
    ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
    ctx.fillRect(10, 10, 200, 30);
    ctx.fillStyle = 'white';
    ctx.font = 'bold 14px Arial';
    ctx.fillText(`检测到 ${detections.length} 个水果`, 20, 30);
}

/**
 * 完整的检测和显示流程
 */
async function detectAndDraw(imageElement, canvasElement, confThreshold = 0.25) {
    try {
        // 设置画布尺寸
        canvasElement.width = imageElement.width;
        canvasElement.height = imageElement.height;

        // 绘制原图
        const ctx = canvasElement.getContext('2d');
        ctx.drawImage(imageElement, 0, 0);

        // 运行检测
        const detections = await detect(imageElement, confThreshold);

        // 绘制结果
        drawDetections(canvasElement, detections);

        return detections;
    } catch (error) {
        console.error('检测失败:', error);
        throw error;
    }
}

// ============================================================
// 使用示例
// ============================================================

/*
// HTML 结构:
<input type="file" id="imageInput" accept="image/*">
<canvas id="canvas"></canvas>
<div id="results"></div>

// 初始化
await initModel();

// 处理图片上传
document.getElementById('imageInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    // 加载图片
    const img = new Image();
    img.src = URL.createObjectURL(file);
    
    await img.decode();
    
    // 运行检测
    const canvas = document.getElementById('canvas');
    const detections = await detectAndDraw(img, canvas, 0.25);
    
    // 显示结果
    const resultsDiv = document.getElementById('results');
    resultsDiv.innerHTML = `
        <h3>检测结果 (${detections.length}个)</h3>
        ${detections.map(det => `
            <div>
                ${det.className}: ${(det.confidence * 100).toFixed(1)}%
            </div>
        `).join('')}
    `;
});
*/

// 导出函数
export {
    initModel,
    detect,
    drawDetections,
    detectAndDraw,
    preprocessImage,
    postprocessOutput,
    classNames
};
