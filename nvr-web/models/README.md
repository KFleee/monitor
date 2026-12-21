# 模型文件(不入库)

本目录存放 YOLO26 模型权重与导出产物, 体积达数百 MB, **不纳入 Git**。
`Dockerfile` 构建时会执行 `COPY models ./models`, 因此**构建镜像前请先准备好模型文件**。

## 容器端(必需)

- `yolo26n_416.onnx` — 人体检测模型(ONNX, CPU 推理), 由 `.env` 的 `DETECT_MODEL` 指定

获取方式(ultralytics 导出):

```bash
pip install ultralytics
yolo export model=yolo26n.pt format=onnx imgsz=416
```

## Mac 原生加速(可选, 配合 native_detector.py)

- `yolo26n.mlpackage` — CoreML 检测模型(Apple Silicon ANE)
- `yolo26n-pose_416.onnx` — 姿态估计模型(ONNX, CPU, 与 ANE 真并行)

```bash
yolo export model=yolo26n.pt format=coreml imgsz=416      # 生成 yolo26n.mlpackage
yolo export model=yolo26n-pose.pt format=onnx imgsz=416   # 生成 yolo26n-pose.onnx
```
