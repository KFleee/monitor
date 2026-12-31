# 俯视人体检测模型部署

以[版本登记表](../training/versions.json)为准。原始 YOLO26s 为 `base`，保留的旧文件名中 `r1` 代表 `v1`。以后每次微调按[双路线训练标准](../training/README.md)选定一份 PT，发布名使用 `yolo26s_person_vN_640`。导出和回放时将示例中的运行目录、权重名及 `--version` 替换为对应版本。回放脚本按登记表读取[对应版本的测试集](../training/README.md#每版独立数据集)，省略版本时默认使用已部署版本。训练登记与线上发布分开，完成切换、验证及回滚检查后再更新 `deployed`。

当前部署 [v3-A](../training/README.md#v3-推理降采样与三组微调)。使用原始 YOLO26s 在合并后的 2,539 张训练图上全量微调，取第 15 轮最佳权重。保留 [v3-C 第 17 轮权重](yolo26s_person_v3c_640.pt)和原始训练断点。两份 PT 分别与训练原件核对了全部 708 项参数和缓冲区。v2-E 可直接回滚。

| 用途 | 文件 | 输入与输出 |
| --- | --- | --- |
| PyTorch 推理与后续微调 | `yolo26s_person_v3_640.pt` | 640 × 640，单类人体检测 |
| Mac 主检测 | `yolo26s_person_v3_640.mlpackage` | 640 × 640，FP16，端到端输出 `[1,300,6]`，每行是像素坐标 xyxy、分数和类别 |
| 容器 CPU 回退 | `yolo26s_person_v3_640.onnx` | 640 × 640，输出 `[1,5,8400]`，由 [detector.py](../detector.py) 解码中心点、宽高和分数并执行 NMS |
| Mac 姿态估计 | `yolo26n-pose_416.onnx`（另行导出） | 维持 416 × 416，独立于人体检测 |

在 v3 的 208 张测试图上回放，按 IoU ≥ 0.50、置信度 0.36 统计。保留候选阈值 0.10、新建轨迹阈值 0.36 和原有姿态、追踪配置。下表为单帧指标，测试集仅含 8 张空景。

| 后端 | 精确率 | 召回率 | 空景误报 | 单帧中位耗时 |
| --- | ---: | ---: | ---: | ---: |
| [CoreML](../training-output/v3/export/mlpackage.json) | 94.23% | 90.19% | 3/8 | 4.57 ms |
| [ONNX](../training-output/v3/export/onnx.json) | 94.69% | 92.08% | 2/8 | 54.96 ms |

[上线后 30 秒抽查](../training-output/v3/export/live_final.json)覆盖 15 路有视频的通道，合计每秒收到 29.96 条检测消息、29.02 条姿态消息，检测消息延迟中位数 27 ms、P95 为 69 ms。CH08 在[切换前](../training-output/v3/export/before.json)和切换后均无视频。详见[发布记录](../training-output/v3/export/deployment.json)。

### v2-E 历史回放

在 v2 的 287 张测试图上使用服务解码函数回放，匹配 IoU 为 0.50，置信度为 0.36。线上通过 `DETECT_HIGH=0.36` 设置新建轨迹门槛，保留 `DETECT_CONF=0.10` 接收低分候选。单帧指标未包含追踪及姿态融合。

| 后端 | 精确率 | 召回率 | 空景误报 | 单帧中位耗时 |
| --- | ---: | ---: | ---: | ---: |
| [CoreML](../training-output/v2-base/export/mlpackage.json) | 95.42% | 91.25% | 0/114 | 4.64 ms |
| [ONNX](../training-output/v2-base/export/onnx.json) | 96.15% | 93.65% | 0/114 | 56.72 ms |

[上线后稳定运行抽查](../training-output/v2-base/export/live_steady.json)持续 30 秒，15 路有视频的通道均收到检测和姿态消息，合计每秒 29.93 条检测消息、29.83 条姿态消息。CH08 在[切换前](../training-output/v2-base/export/before.json)和切换后均无视频数据。详见[部署记录](../training-output/v2-base/export/deployment.json)。

### v2-C 历史回放

同一批测试图在 0.40 下的 [CoreML](../training-output/v2/export/mlpackage.json) 精确率为 94.62%，召回率为 91.56%，空景误报 3/114。[ONNX](../training-output/v2/export/onnx.json) 精确率为 95.73%，召回率为 93.44%，空景误报 2/114。

### v1 历史回放

在 183 张留出图上使用服务解码函数回放，IoU 和置信度门槛分别为 0.50 和 0.40。两种导出均命中 146 个框、漏检 12 个、误检 7 个，精确率 95.4%，召回率 92.4%。96 张空标图中 CoreML 有 2 张误报，ONNX 有 1 张误报。上线后 30 秒抽查覆盖 11 路，合计收到约 87.9 条检测结果/秒和 31.2 条姿态结果/秒。详见 [CoreML 回放](../training-output/round1/export/coreml_final.json)、[ONNX 回放](../training-output/round1/export/onnx.json)及[在线抽查](../training-output/round1/export/live_check.json)。

## 在 Mac 上复现导出和回放

从 `nvr-web` 目录执行。使用项目虚拟环境中的 Ultralytics 8.4.253、coremltools 9.0、onnx、onnxslim 和 onnxruntime。该版本中 `nms=False` 选择 YOLO26 端到端检测头，`nms=None` 输出供外部 NMS 使用的原始预测。分别创建模型实例，避免两次导出共享状态。

```bash
RUN=training-output/v3
mkdir -p "$RUN"
OUT=$(mktemp -d "$RUN/reexport.XXXXXX")
NAME=yolo26s_person_v3_640
cp "models/$NAME.pt" "$OUT/$NAME.pt"
YOLO_OFFLINE=true ../venv/bin/python - "$OUT/$NAME.pt" <<'PY'
import sys
from ultralytics import YOLO

options = dict(imgsz=640, batch=1, dynamic=False, device="cpu")
YOLO(sys.argv[1]).export(format="coreml", quantize=16, nms=False, max_det=300, **options)
YOLO(sys.argv[1]).export(format="onnx", nms=None, opset=17, simplify=True, **options)
PY
../venv/bin/python training/check_export.py --version v3 --model "$OUT/$NAME.mlpackage" --output "$OUT/coreml.json"
../venv/bin/python training/check_export.py --version v3 --model "$OUT/$NAME.onnx" --output "$OUT/onnx.json"
```

回放直接调用服务解码函数，不占用监听端口。部署前检查输出形状、精度和耗时，确认后将完整的 `.mlpackage` 目录及 `.onnx` 文件复制到 `models/`。换版本时使用新文件名以保留回滚能力。本版两种导出和回放报告均在 `training-output/v3/export/`。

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

高清 640 与按需 E2 的切换顺序、名单配置和回退方式见[部署说明](../HD_E2.md)。

- Mac 由 `~/Library/LaunchAgents/com.nvr.detector.plist` 托管 [run_native_detector.sh](../run_native_detector.sh)。脚本默认加载上表的 CoreML 包，保留 `DETECT_INPUT=640`、`POSE_INPUT=416`、`DETECT_CONF=0.10`。同一时间仅允许一个进程监听 17321。已有 launchd 服务时不要另行手动启动脚本。
- 容器在 `.env` 中设置 `DETECT_MODEL=/app/models/yolo26s_person_v3_640.onnx`、`DETECT_INPUT=640`、`DETECT_CONF=0.10`、`DETECT_HIGH=0.36`、`DETECT_NATIVE_HOST=host.docker.internal` 和 `DETECT_NATIVE_PORT=17321`。原生连接断开时由 ONNX 接管。容器启动时也需要能读取 ONNX。[Dockerfile](../Dockerfile) 将模型复制进镜像，更新 ONNX 后需重新构建镜像并创建容器。
- [native_detector.py](../native_detector.py) 同时支持新端到端输出和旧 Apple NMS 的归一化中心点与宽高输出。回滚时保留已修复的坐标转换与空框处理。

```bash
sh build_hd_reader.sh
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
docker compose up -d --build --no-deps nvr-web
lsof -nP -iTCP:17321 -sTCP:LISTEN
tail -n 15 native_detector.log
docker compose logs --since 3m nvr-web | grep -E 'ONNX 就绪|已连接原生检测进程'
docker inspect --format '{{.State.Health.Status}}' nvr-web
```

待服务重连后检查两个模型文件名、唯一监听进程、容器健康状态和各通道实时框。单看容器健康状态无法判断是否已接入原生检测。

## 回滚到 v2-E

将 `run_native_detector.sh` 和 `native_detector.py` 的默认模型改为 `yolo26s_person_v2e_640.mlpackage`，将 `.env` 中的 `DETECT_MODEL` 改为 `/app/models/yolo26s_person_v2e_640.onnx`。检测阈值不变。

```bash
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
docker compose up -d --build --no-deps --force-recreate nvr-web
```

核对两个后端的模型名、健康状态和各通道消息后，将登记表中的 `deployed` 改为 `v2`。恢复 v3-A 时使用上表文件并按[部署说明](../HD_E2.md)重新构建，验证后将 `deployed` 改回 `v3`。

## 回滚到 v2-C

将 `run_native_detector.sh` 和 `native_detector.py` 的默认模型恢复为 `yolo26s_person_v2_640.mlpackage`。在 `.env` 中设置 `DETECT_MODEL=/app/models/yolo26s_person_v2_640.onnx` 和 `DETECT_HIGH=0.40`。重新构建镜像以保留当前追踪算法。

```bash
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
docker compose up -d --build --no-deps --force-recreate nvr-web
```

核验后将登记表中 v2 的 `deployment` 移至历史记录，并将 `deployed_onnx_sha256` 恢复成 v2-C 的 ONNX 摘要。恢复 v3-A 时使用上表模型和 0.36 新建门槛，按[部署说明](../HD_E2.md)重新构建。

## 回滚到 v1

将 `run_native_detector.sh` 默认模型改为 `yolo26s_person_r1_640.mlpackage`，将 `.env` 中的 `DETECT_MODEL` 改为 `/app/models/yolo26s_person_r1_640.onnx`。使用发布前保留的本地镜像。

```bash
docker image tag nvr-web-nvr-web:before-person-v2 nvr-web-nvr-web:latest
docker compose up -d --no-build --no-deps --force-recreate nvr-web
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
```

核对服务健康及实时检测后再将登记表中的 `deployed` 指回 `v1`。恢复 v3-A 时使用上表文件，按[部署说明](../HD_E2.md)重新构建。

## 回滚到 YOLO26n 640

保留现行 LaunchAgent 和脚本，旧 plist 会重启 416 模型并争用同一端口。将脚本中 `DETECT_MODEL_COREML` 的默认文件名改为 `yolo26n_640.mlpackage`，同时把 `.env` 的 `DETECT_MODEL` 改为 `/app/models/yolo26n_640.onnx`。使用保留的本地镜像回滚，再重复上面的监听、日志和健康检查。

```bash
docker image tag nvr-web-nvr-web:before-person-r1 nvr-web-nvr-web:latest
docker compose up -d --no-build --no-deps --force-recreate nvr-web
launchctl kickstart -k "gui/$(id -u)/com.nvr.detector"
```

恢复 v3-A 时将两个文件名改回上表值，按[部署说明](../HD_E2.md)重新构建。
