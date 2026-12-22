# 俯视人体检测模型部署

仓库包含 [第一轮微调](../training/README.md) 第二阶段第 24 轮最佳权重的发布副本及推理导出。检测类别为 `0 = person`。PyTorch 发布副本可用于推理或新一轮微调。恢复首轮训练需使用本地含优化器状态的周期断点。

| 用途 | 文件 | 输入与输出 |
| --- | --- | --- |
| PyTorch 推理与后续微调 | `yolo26s_person_r1_640.pt` | 640 × 640，单类人体检测 |
| Mac 主检测 | `yolo26s_person_r1_640.mlpackage` | 640 × 640，FP16，端到端输出 `[1,300,6]`，每行是像素坐标 xyxy、分数和类别 |
| 容器 CPU 回退 | `yolo26s_person_r1_640.onnx` | 640 × 640，输出 `[1,5,8400]`，由 [detector.py](../detector.py) 解码中心点、宽高和分数并执行 NMS |
| Mac 姿态估计 | `yolo26n-pose_416.onnx`（另行导出） | 维持 416 × 416，独立于人体检测 |

在 183 张留出图上使用服务解码函数回放，IoU 和置信度门槛分别为 0.50 和 0.40。两种导出均命中 146 个框、漏检 12 个、误检 7 个，精确率 95.4%，召回率 92.4%。96 张空标图中 CoreML 有 2 张误报，ONNX 有 1 张误报。上线后 30 秒抽查覆盖 11 路，合计收到约 87.9 条检测结果/秒和 31.2 条姿态结果/秒。详见 [CoreML 回放](../training-output/round1/export/coreml_final.json)、[ONNX 回放](../training-output/round1/export/onnx.json)及[在线抽查](../training-output/round1/export/live_check.json)。

## 在 Mac 上复现导出和回放

从 `nvr-web` 目录执行。使用项目虚拟环境中的 Ultralytics 8.4.253、coremltools 9.0、onnx、onnxslim 和 onnxruntime。该版本中 `nms=False` 选择 YOLO26 端到端检测头，`nms=None` 输出供外部 NMS 使用的原始预测。分别创建模型实例，避免两次导出共享状态。

```bash
RUN=training-output/round1
mkdir -p "$RUN"
OUT=$(mktemp -d "$RUN/reexport.XXXXXX")
NAME=yolo26s_person_r1_640
cp "models/$NAME.pt" "$OUT/$NAME.pt"
YOLO_OFFLINE=true ../venv/bin/python - "$OUT/$NAME.pt" <<'PY'
import sys
from ultralytics import YOLO

options = dict(imgsz=640, batch=1, dynamic=False, device="cpu")
YOLO(sys.argv[1]).export(format="coreml", quantize=16, nms=False, max_det=300, **options)
YOLO(sys.argv[1]).export(format="onnx", nms=None, opset=17, simplify=True, **options)
PY
../venv/bin/python training/check_export.py --model "$OUT/$NAME.mlpackage" --output "$OUT/coreml.json"
../venv/bin/python training/check_export.py --model "$OUT/$NAME.onnx" --output "$OUT/onnx.json"
```

回放直接调用服务解码函数，不占用监听端口。部署前检查输出形状、精度和耗时，确认后将完整的 `.mlpackage` 目录及 `.onnx` 文件复制到 `models/`。换版本时使用新文件名以保留回滚能力。此次部署的 CoreML 源包在 `training-output/round1/export/fp16/`，ONNX 在其上级目录。

首次搭建环境可按 [.env.example](../.env.example) 使用已发布的 640 检测模型。需要姿态估计或 416 对照模型时，可在独立目录中另行导出。

```bash
python - <<'PY'
from ultralytics import YOLO
for name in ("yolo26n", "yolo26n-pose"):
    YOLO(name + ".pt").export(format="onnx", imgsz=416, nms=None, opset=17)
PY
mv -n yolo26n.onnx yolo26n_416.onnx
mv -n yolo26n-pose.onnx yolo26n-pose_416.onnx
```

## 服务切换与检查

- Mac 由 `~/Library/LaunchAgents/com.nvr.detector.plist` 托管 [run_native_detector.sh](../run_native_detector.sh)。脚本默认加载上表的 CoreML 包，保留 `DETECT_INPUT=640`、`POSE_INPUT=416`、`DETECT_CONF=0.10`。同一时间仅允许一个进程监听 17321。已有 launchd 服务时不要另行手动启动脚本。
- 容器在 `.env` 中设置 `DETECT_MODEL=/app/models/yolo26s_person_r1_640.onnx`、`DETECT_INPUT=640`、`DETECT_CONF=0.10`、`DETECT_NATIVE_HOST=host.docker.internal` 和 `DETECT_NATIVE_PORT=17321`。原生连接断开时由 ONNX 接管。容器启动时也需要能读取 ONNX。[Dockerfile](../Dockerfile) 将模型复制进镜像，更新 ONNX 后需重新构建镜像并创建容器。
- [native_detector.py](../native_detector.py) 同时支持新端到端输出和旧 Apple NMS 的归一化中心点与宽高输出。回滚时保留已修复的坐标转换与空框处理。

```bash
docker compose up -d --build --no-deps nvr-web
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
lsof -nP -iTCP:17321 -sTCP:LISTEN
tail -n 15 native_detector.log
docker compose logs --since 3m nvr-web | grep -E 'ONNX 就绪|已连接原生检测进程'
docker inspect --format '{{.State.Health.Status}}' nvr-web
```

待服务重连后检查两个模型文件名、唯一监听进程、容器健康状态和各通道实时框。单看容器健康状态无法判断是否已接入原生检测。

## 回滚到 YOLO26n 640

保留现行 LaunchAgent 和脚本，旧 plist 会重启 416 模型并争用同一端口。将脚本中 `DETECT_MODEL_COREML` 的默认文件名改为 `yolo26n_640.mlpackage`，同时把 `.env` 的 `DETECT_MODEL` 改为 `/app/models/yolo26n_640.onnx`。使用保留的本地镜像回滚，再重复上面的监听、日志和健康检查。

```bash
docker image tag nvr-web-nvr-web:before-person-r1 nvr-web-nvr-web:latest
docker compose up -d --no-build --no-deps --force-recreate nvr-web
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
```

恢复微调版时将两个文件名改回上表值，使用 `nvr-web-nvr-web:person-r1` 替代回滚命令中的旧镜像标签。
