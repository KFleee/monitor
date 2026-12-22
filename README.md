# NVR 实时监控墙(monitor)

基于录像机(NVR) RTSP 子码流的 Web 实时监控墙:浏览器 MSE 硬解直通 H.264,叠加
YOLO26 人体检测/追踪与姿态估计,支持 Docker 一键部署、无人观看自动停流、健康检查与自动自愈。

## 功能特性

- **低延迟直通**:ffmpeg 转封装 fMP4 分片,WebSocket 推送,浏览器 MediaSource 硬解,全帧率、零转码
- **多通道监控墙**:16 路磁贴布局,点击放大;子码流为 HEVC 的通道自动回退 JPEG 逐帧模式
- **人体检测追踪**:YOLO26 + ByteTrack-lite(两阶段 IoU 关联 + 速度滑行),框与画面按缓冲延迟对齐
- **姿态估计叠加**(可选):指定通道叠加人体关键点
- **Mac 原生加速**(可选):容器把检测帧转发到宿主机 `native_detector.py`,CoreML/ANE + ONNX 双后端真并行,断开自动回退容器 CPU
- **自动自愈**:容器不健康(拉流卡死等)时由看护容器自动重启
- **凭据零硬编码**:IP/密码等全部来自环境变量(`.env` 不入库)

## 目录结构

```
├── nvr-web/            # 主服务(FastAPI + WebSocket + ffmpeg)
│   ├── app.py          #   流转发核心(RTSP→fMP4→WS)与 Web 接口
│   ├── detector.py     #   YOLO26+ByteTrack 人体检测追踪
│   ├── native_detector.py  # Mac 原生检测进程(CoreML/ANE + ONNX 姿态)
│   ├── autoheal.py     #   不健康容器自动重启看护
│   ├── sampler.py      #   训练数据三源采样(pos/motion/neg)
│   ├── static/         #   前端单页(监控墙)
│   ├── models/         #   模型文件(不入库, 见 models/README.md)
│   └── docker-compose.yml
├── nvr_processor.py    # 独立工具: 多线程拉流 + 自定义算法框架(无需 Web)
└── probe_channels.py   # 独立工具: 探测 16 路通道哪些有画面
```

## 快速开始

```bash
cd nvr-web
cp .env.example .env      # 填写 NVR_HOST / NVR_PASS
# 按 models/README.md 准备模型文件(构建镜像需要)
docker compose up -d --build
```

浏览器打开 `http://<宿主机IP>:8000`。

### 不用 Docker 直接运行

```bash
cd nvr-web
pip install -r requirements.txt   # 另需系统安装 ffmpeg
export NVR_HOST='录像机IP' NVR_PASS='设备密码'
python app.py
```

## 主要环境变量(`nvr-web/.env`)

| 变量 | 说明 | 默认 |
|---|---|---|
| `NVR_HOST` | 录像机 IP 地址(**必填**) | - |
| `NVR_USER` / `NVR_PASS` | 录像机用户名 / 密码(**密码必填**) | admin / - |
| `NVR_SUBTYPE` | 0=主码流 1=子码流 | 1 |
| `STREAM_MODE` | h264=MSE直通,jpeg=逐帧回退 | h264 |
| `WEB_PORT` | 宿主机端口 | 8000 |
| `CHANNELS` | 只跑部分通道,如 `1,2,3` | 1..16 |
| `CHANNEL_NAMES` | 通道标签,如 `1:大门口,2:车间` | 通道 N |
| `IDLE_STOP` | 无人观看 N 秒后停流 | 300 |
| `ALWAYS_ON` | 1=常显模式, 内部常驻订阅全部通道(无人观看也拉流/检测/采样) | 0 |
| `DETECT_ENABLE` / `DETECT_FPS` | 人体检测开关 / 每通道检测帧率 | 1 / 2 |
| `DETECT_MODEL` | ONNX 模型路径 | ./models/yolo26n.onnx |
| `DETECT_CHANNELS_HIGH` / `DETECT_FPS_HIGH` | 高帧率检测通道(突变动作场景) | - / 15 |
| `DETECT_NATIVE_HOST` / `DETECT_NATIVE_PORT` | Mac 原生检测进程地址,留空=纯容器 CPU | - / 17321 |
| `POSE_CHANNELS` / `POSE_EVERY` | 姿态叠加通道 / 抽帧间隔 | - / 2 |
| `HEALTH_CHECK_NVR` / `HEALTH_STALE_SEC` | 健康检查探测 NVR / 流卡死判定秒数 | 1 / 45 |

完整变量与说明见 `nvr-web/.env.example`。

## 模型准备

模型权重体积大不入库,构建镜像前按 [`nvr-web/models/README.md`](nvr-web/models/README.md)
用 ultralytics 导出 ONNX / CoreML。

## Mac 原生加速(可选)

本机已由 `com.nvr.detector` 管理原生进程，登录后自动启动。查看[部署与回滚说明](nvr-web/models/README.md)可检查运行状态。其他 Mac 未配置该服务时，在安装了 `coremltools`、`onnxruntime`、`opencv-python` 和 Pillow 的环境中手动启动。

```bash
python nvr-web/native_detector.py     # 监听 17321,接收容器转发的帧
```

容器内设置 `DETECT_NATIVE_HOST=host.docker.internal` 即接入;进程断开自动回退容器 CPU 推理。

## 训练数据采集(可选)

俯视视角下通用 YOLO 检出率有限, 内置三源采样器持续积累微调样本(`SAMPLE_ENABLE=1`):

| 源 | 触发 | 说明 |
|---|---|---|
| `pos/` | 有确认轨迹时按间隔抽帧 | 附 YOLO 格式预标注 `.txt`, 人工校验即可 |
| `motion/` | 帧差有运动但轨迹未覆盖 | **漏检候选**(模型没看见但有动静), 无预标注, 必须人工补标 |
| `neg/` | 无轨迹无运动时低频抽帧 | 背景负样本, 人工确认为空后使用 |

样本落在宿主机 `nvr-web/dataset/`(已 gitignore, 不入镜像)。**采集依赖通道在拉流**:
无人值守采集请配合 `ALWAYS_ON=1`(否则无人观看时拉流自动停止, 采样随之暂停)。
缩略图差异去重 +
每通道 300 张(pos+motion 合计, `SAMPLE_MAX_PER_CHANNEL`)封顶, neg 每通道 30 张,
另有每日及全局总量限额，通道采满自动停止。

## 俯视人体检测微调

[两阶段训练方案](nvr-web/training/README.md)记录了 X-AnyLabeling 标注转换、逐通道随机划分、Mac MPS 训练、断点恢复与测试损失曲线。第一轮 YOLO26s 已用于 Mac CoreML 检测和容器 ONNX 回退。参见[模型部署](nvr-web/models/README.md)与[待标图片预打标](nvr-web/training/README.md#待标图片预打标)。

## 工具脚本

- `nvr_processor.py` — 16 路多线程拉流 + 算法框架(每路独立抓帧线程,不互相拖累)
- `probe_channels.py` — 探测各通道是否有真实画面并存图
- `nvr-web/ws_test.py` / `diag.py` — WebSocket 端到端验证 / 收帧诊断

## 安全说明

- 所有地址、凭据均通过环境变量加载,**代码仓库不含任何真实 IP / 密码 / Key**
- 真实配置放在 `nvr-web/.env`(已被 `.gitignore` 忽略),模板见 `.env.example`
- 模型权重不入库;`.dockerignore` 同时排除了 `.env` 等敏感文件,不会进入镜像
