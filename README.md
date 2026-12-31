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
│   ├── adaptive_tracker.py  # 按通道可选的自适应卡尔曼追踪和局部复检合并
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
| `TRACK_ADAPTIVE_CHANNELS` | 自适应追踪通道，`all` 跟随 `CHANNELS`，也可用逗号分隔 | 留空关闭 |
| `TRACK_CONTINUITY_CHANNELS` | 对指定自适应通道启用固定机位的边界、纹理、局部框和交叠检查 | 留空关闭 |
| `TRACK_WINDOW_CHANNELS` | 在已开启连续性检查的通道上启用 5 次可信命中和 3 帧候选窗口 | 留空关闭 |
| `TRACK_NMS_CHANNELS` | 启用人体框和轨迹级自适应 NMS 的通道，逗号分隔，显式留空关闭 | 6 |
| `TRACK_NMS_FRAMES` | 每路独立保存的过去检测帧数，范围 3 至 30 | 5 |
| `TRACK_DETAIL_ROI` | 在一个自适应通道复检局部区域，格式为 通道,x1,y1,x2,y2，坐标范围 0 到 1 | 留空关闭 |
| `DETECT_NATIVE_HOST` / `DETECT_NATIVE_PORT` | Mac 原生检测进程地址,留空=纯容器 CPU | - / 17321 |
| `POSE_CHANNELS` / `POSE_EVERY` | 姿态通道（`all` 跟随 `CHANNELS`）/ 抽帧间隔 | - / 2 |
| `HEALTH_CHECK_NVR` / `HEALTH_STALE_SEC` | 健康检查探测 NVR / 流卡死判定秒数 | 1 / 45 |

完整变量与说明见 `nvr-web/.env.example`。

### 俯视场景的自适应追踪

CH06 的坐姿错框复现、多人闪断分析、实时延时测量和下一轮验收条件见 [CH06 实时人体追踪优化方案](nvr-web/CH06_TRACKING_PLAN.md)。

当前部署和 `.env.example` 按 CH02 的方式配置全通道追踪。留空 `DETECT_CHANNELS` 和 `DETECT_CHANNELS_HIGH`，统一用 `DETECT_FPS=2`。设置 `TRACK_ADAPTIVE_CHANNELS=all`、`POSE_CHANNELS=all` 和 `POSE_EVERY=1`，各通道独立维护轨迹，有原生推理连接时每个检测帧都提交同帧姿态。姿态超时仍发布主检测结果。采样范围由 `SAMPLE_CHANNELS` 单独控制。

CH02 未启用下文的固定机位连续性检查、候选窗口、局部复检和轨迹级自适应 NMS。统一配置时保持 `TRACK_CONTINUITY_CHANNELS`、`TRACK_WINDOW_CHANNELS`、`TRACK_DETAIL_ROI` 为空，并显式设置 `TRACK_NMS_CHANNELS=`，避免使用未设置时的 CH06 默认值。

浏览器按 H.264 实际播放时间或 JPEG 已显示帧的采集时间选取检测框和姿态。「框同步」默认 0 毫秒。更新后需刷新已经打开的监控页。

浏览器追帧时同时检查视频和最新检测时间，给检测插值预留约 350 毫秒。短时积压会降低播放速度，目标缓冲在滑杆设置的基础上最多增加 1.25 秒。超过 1.2 秒没有新检测消息时，恢复普通播放策略。若播放进度仍超过检测结果的有效期，页面清除过期框，直到新结果追上。空检测消息同样推进时间轴。

追踪器按媒体时间预测中心位置，宽高单独平滑。入画时降低初始速度的不确定性，浏览器只在最初几帧使用已经缓存的同 ID 前后框减轻抖动，不增加播放等待时间。全身框和半身框交替时优先参考同帧的完整检测或姿态。缺少完整观测时最多保留原高度 400 毫秒，持续弯腰时仍可收缩。

新建 ID 前，先用主检测关联旧轨迹，再检查最近 340 毫秒内未匹配的已确认轨迹。仅当新旧框有重叠、尺寸相近、中心位移有限且双方都只有一个候选时，才放宽位置限制，沿用原 ID 并重置旧速度。放宽的位置限制不会用于合并同帧两个实测框。若漏检目标的预测框与实测框冲突，立即隐藏预测框，从最后命中起最多保留 ID 900 毫秒，主检测重新证实后才恢复显示。

姿态用于确认主检测、补全边缘半身框、续轨和显示关键点。仅当附近没有冲突的检测或已确认轨迹时，才允许纯姿态候选独立建轨。连续 3 帧都需满足姿态分数 ≥ 0.55、至少 6 个关键点分数 > 0.30。普通通道同样在建轨前检查最近一帧漏检的旧 ID，若启用姿态，仅用同帧可靠姿态确认主检测或续轨。

仅命中过一次的轨迹漏检后最多续显 80 毫秒。移动目标通常续显 280 毫秒，内部保留 ID 600 毫秒。画面边缘关键点不足时，若弱姿态框与成熟轨迹的 IoU ≥ 0.60，且有多个关键点支持，可将续显时间延长至最后一次有效命中后 800 毫秒。弱信号不能单独建轨或重置倒计时。

中心稳定至少半秒且近期有可靠观测的目标可续显 500 毫秒。如果原位置灰度块有足够纹理且画面持续相似，最长续显 1.5 秒，期间不移动框，也不重置倒计时。画面明显变化时取消灰度续显。灰度块只在内存使用，采样 TXT 只写当前帧命中的轨迹。长时间遮挡和离场仍可能丢失 ID。

固定机位可另外设置 `TRACK_CONTINUITY_CHANNELS=6`。以最后一次实测框到全图四边的距离和向外速度判断离场，边界带为画面宽高的 3%。已经确认的目标贴边向外移动时最多续显 150 毫秒。近期连续命中、纹理仍匹配时，沿边移动一般续显 400 毫秒，内区或向内移动一般续显 500 毫秒。小范围模板匹配只修正当帧显示，不刷新命中时间。弱姿态或持续局部检测与纹理同时支持时，仍可按证据延长。贴边的三点头肩姿态只参与既有成熟轨迹的关联。局部框和预测框不写入该通道的训练样本。

固定机位遇到前后两人交叠时，若较小框顶部明显高于大框，且双方能匹配不同的近期成熟轨迹，则保留两人。两人身形相近且轻微交叠时，双方均须累计命中至少 10 次，最近 600 毫秒内至少两次同帧命中，且仍有独立位置和纹理支持，才允许缺测的一方继续显示，最长 280 毫秒。已确认坐姿人体有完整头肩骨架佐证时，抑制另起的腿部框。单侧尺寸突变的弱观测按尺寸变化比例修正对应轴，正常平移仍直接跟随。

设置 `TRACK_WINDOW_CHANNELS=6` 后，CH06 每个 ID 另存最近 5 次可靠命中，按媒体时间淘汰超过 800 毫秒的记录。至少有 3 次记录才检查尺寸中位数、框顶和运动方向。下移且明显缩小的可疑框先进入最近 3 帧的候选记录，不直接改写原轨迹或新建 ID。持续重复的腿凳小框需要额外证据才放行。普通无佐证的漏检最多预测 3 帧，之前的时间上限仍有效。仍有纹理、局部观测或独立头肩佐证时可短时续显，静止且持续匹配时仍以 1.5 秒为限。正常移动不等待后续帧。清空 `TRACK_WINDOW_CHANNELS` 并重新创建服务容器可单独关闭滑窗。

### 同一人的重复框

[单帧自适应 NMS](nvr-web/frame_nms.py) 只使用当帧的原始人体框和置信度。图片预标注和启用该功能的视频流共用这一阶段。它结合交并比、横纵向覆盖率、尺寸和中心距离去重。通常保留分数较高的框。如果两框已经判为重复，较小框被包含且头顶或脚底对齐，全身框分数不低于 0.30、分差不超过 0.40 时可优先保留全身框。保留框的原始分数不变。两个高分、大小相近但中心不同的框可能来自相互遮挡的两人，先保留。CPU 回退仅对分数至少 0.55 的强候选放宽预筛。

视频流随后才进行[轨迹去重](nvr-web/track_nms.py)，只处理第一阶段留下的框，不能恢复第一阶段删除的框。普通和自适应追踪通道都可启用，默认对 CH06 启用。两阶段均不需要 Pose，也不等待未来帧。

每路保存最近 `TRACK_NMS_FRAMES` 个已处理检测帧的 ID 和主检测实测框，默认 5 帧。历史不足两帧时跳过轨迹去重。若两个候选此前分别对应两人并逐渐靠近，允许短时高重叠。若两个局部框合起来对应同一个近期完整人体且缺少第二人的证据，可抑制偏弱的局部框。输出时按实际关联的 ID 复核，同步移动、相对位移稳定且有弱框的高度重叠轨迹优先保留稳定的一条。空帧占一个位置，姿态独立观测和预测框不写入窗口。超过 1.5 秒未更新时清空窗口。长时间遮挡、同向紧贴移动和互不相交的局部框仍可能误判。

在 Mac 的 `nvr-web` 目录下运行 `../venv/bin/python -B prelabel.py dataset-pending --refresh-coreml <新归档目录> --previous <上轮归档目录>` 逐图刷新预标注。`--previous` 可重复指定，只有相对路径、图片摘要、旧预测摘要都匹配且未复核的 JSON 才会被替换。新归档保留原标注、原始候选、预测和变更清单。不要把独立图片按文件名拼成轨迹。

使用 `../venv/bin/python -B training/evaluate_nms.py --dataset <数据集目录> --model <模型.mlpackage> --output <评估目录>` 对比原始候选、旧规则和单帧 NMS。脚本用 IoU ≥ 0.50 做一对一匹配。连续运动另外用录像回放及 `tests/test_track_nms.py` 验证。

### 检测输入与回归验证

H.264 模式下，FFmpeg 通过本机套接字对传送检测旁路的原始帧，减少每帧的分段读取次数。浏览器仍接收原来的 fMP4 视频流。

接入 Mac 原生推理后，可将该通道加入 `POSE_CHANNELS`，用 `POSE_EVERY=1` 逐帧做姿态。每次主检测最多等待同帧辅助结果 55 毫秒，下一次主检已到时提前结束等待。局部复检每 5 帧执行一次。容器端和原生端的待处理队列按连接、通道和任务保留最新一帧，原生端优先全图主检。各端独立按本机排队时间丢弃过期任务，主检上限 250 毫秒，辅助任务上限 55 毫秒。原生进程断开后，容器继续执行全图检测与追踪。清空 `TRACK_CONTINUITY_CHANNELS` 并重新创建服务容器，可单独关闭固定机位规则。清空 `TRACK_ADAPTIVE_CHANNELS` 则退回普通追踪。

在 `nvr-web` 目录执行 `python -m unittest discover -s tests` 可离线验证追踪和结果合并。执行 `node tests/test_overlay.js` 可验证网页在入画、匀速移动、丢帧和换人时的绘制坐标。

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

样本保存在宿主机 `nvr-web/dataset-capture/`。**`dataset-pending/` 只放待打标、待复核的样本**，包括还未确认的空场图。每批完成复核后移出，已纳入版本的原件按[版本归档规则](nvr-web/training/README.md#每版独立数据集)保存。采集来源只表示触发条件，尤其要检查 `neg/` 中是否有静止或被货架遮挡的人。

当前 CH02、CH06 在北京时间 09:00–17:00 采集，CH05、CH09 在 03:00–09:00 采集，这四路优先使用高清帧。低人流的 CH01、CH03、CH04、CH07、CH14 全天用子码流采集，保留空场、运动和有轨迹的画面。

**采集依赖通道在拉流**
无人值守采集请配合 `ALWAYS_ON=1`(否则无人观看时拉流自动停止, 采样随之暂停)。
缩略图差异去重 +
每通道 300 张(pos+motion 合计, `SAMPLE_MAX_PER_CHANNEL`)封顶, neg 每通道 30 张,
另有每日及全局总量限额，通道采满自动停止。

## 俯视人体检测微调

[训练标准](nvr-web/training/README.md)与[模型版本登记表](nvr-web/training/versions.json)记录 YOLO26s 基座及历次微调。当前部署 v3-A（基座全量微调），保留 v3-C 的权重和 v2-E 的回滚权重。实时流采用[高清 640 与按需 E2 复检](nvr-web/HD_E2.md)，详见[分批上线与实测结果](nvr-web/training/reports/hd-e2-demand-20261231/README.md)。v3 的[三组对照](nvr-web/training/README.md#v3-推理降采样与三组微调)合并历史训练集和本批已标注的 pending，高清图按原生推理流程降采样。从原始 YOLO26s 分别执行全量与两阶段微调，另从 v2-E 执行全量微调。每版在 `training-output/vN/dataset/` 独立归档[图片、原始 JSON、YOLO 标签及划分清单](nvr-web/training/README.md#每版独立数据集)，同版候选共享划分，在验证集上选版。执行 `venv/bin/python nvr-web/training/train.py plan` 可只读查看下一轮配置。另见[模型部署](nvr-web/models/README.md)和[待标图片预打标](nvr-web/training/README.md#待标图片预打标)。

## 帽子佩戴识别（方案设计）

[方案 C · 单人图像分类](nvr-web/training/hat-classification.md)复用人体框和追踪 ID，只需给每个人标注佩戴状态。首轮计划对比完整人体和头肩两种裁剪方式。看不清时输出“未知”，不触发未戴帽告警。尚未接入实时监控。

## 工具脚本

- `nvr_processor.py` — 16 路多线程拉流 + 算法框架(每路独立抓帧线程,不互相拖累)
- `probe_channels.py` — 探测各通道是否有真实画面并存图
- `nvr-web/ws_test.py` / `diag.py` — WebSocket 端到端验证 / 收帧诊断

## 安全说明

- 所有地址、凭据均通过环境变量加载,**代码仓库不含任何真实 IP / 密码 / Key**
- 真实配置放在 `nvr-web/.env`(已被 `.gitignore` 忽略),模板见 `.env.example`
- 模型权重不入库;`.dockerignore` 同时排除了 `.env` 等敏感文件,不会进入镜像
