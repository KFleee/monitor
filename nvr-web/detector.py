#!/usr/bin/env python3
"""
YOLO26 + ByteTrack-lite 人体检测追踪模块
- ONNX 推理(onnxruntime CPU, 容器内无需 torch)
- 帧来源: app.py 的 ffmpeg 旁路输出(rawvideo, DETECT_FPS 帧/秒), 不增加 RTSP 连接
- 追踪: 两阶段关联的 ByteTrack 简化实现(IoU 关联 + 速度滑行)
- TRACK_ADAPTIVE_CHANNELS 可选按媒体时间自适应卡尔曼滤波 + 同帧多源关联
- 结果经 Hub 以 JSON 控制帧(type=det)广播, 坐标为相对原画面的归一化 xywh
"""
import json
import math
import os
import queue
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from adaptive_tracker import AdaptiveTracker, iou as _iou, merge_detail
from sampler import Sampler   # 训练数据采样(三源: pos/motion/neg)

# ---------------- 配置(环境变量) ----------------
DETECT_ENABLE = os.environ.get("DETECT_ENABLE", "1") in ("1", "true", "yes")
DETECT_FPS = float(os.environ.get("DETECT_FPS", "2"))
DETECT_CONF = float(os.environ.get("DETECT_CONF", "0.35"))
DETECT_HIGH = float(os.environ.get("DETECT_HIGH", "0.4"))    # ByteTrack 高/低置信分界(新建轨迹门槛)
DETECT_IOU = float(os.environ.get("DETECT_IOU", "0.45"))     # NMS 阈值
DETECT_WORKERS = int(os.environ.get("DETECT_WORKERS", "2"))
DETECT_INPUT = int(os.environ.get("DETECT_INPUT", "480"))
# 采集帧宽(仅影响采样器存图分辨率, 推理画布仍为 DETECT_INPUT);
# 0/未设置 = 跟随 DETECT_INPUT(旧行为). 设为子码流原生宽(如640)可免缩放保留细节
CAPTURE_WIDTH = int(os.environ.get("CAPTURE_WIDTH", "0") or 0) or DETECT_INPUT
DETECT_ORT_THREADS = int(os.environ.get("DETECT_ORT_THREADS", "1"))
PERSON_CLS = 0                                              # COCO class 0 = person
MAX_COAST = 5                                               # 丢失后滑行帧数(12fps下≈0.42秒)
MIN_HITS = 1                                                # 轨迹确认最小命中数(新目标立即出框)
VEL_CLAMP = 0.12                                            # 单帧速度钳制(归一化), 防外推漂移
MODEL_PATH = os.environ.get(
    "DETECT_MODEL",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolo26n.onnx"))

_raw_ch = os.environ.get("DETECT_CHANNELS", "").strip()
DETECT_CHANNELS = ({int(c) for c in _raw_ch.split(",") if c.strip()}
                   if _raw_ch else None)                    # None = 全部通道
NATIVE_HOST = os.environ.get("DETECT_NATIVE_HOST", "").strip()   # 空=纯容器CPU推理
NATIVE_PORT = int(os.environ.get("DETECT_NATIVE_PORT", "17321"))
# 高帧率检测通道(突变动作场景): 这些通道用 DETECT_FPS_HIGH 采样, 其余用 DETECT_FPS
_raw_hi = os.environ.get("DETECT_CHANNELS_HIGH", "").strip()
DETECT_CHANNELS_HIGH = ({int(c) for c in _raw_hi.split(",") if c.strip()}
                        if _raw_hi else set())
DETECT_FPS_HIGH = float(os.environ.get("DETECT_FPS_HIGH", "15"))
_raw_pose = os.environ.get("POSE_CHANNELS", "").strip()
POSE_CHANNELS = ({int(c) for c in _raw_pose.split(",") if c.strip()}
                 if _raw_pose else set())                        # 叠加姿态识别的通道
POSE_EVERY = int(os.environ.get("POSE_EVERY", "2"))              # 每N个检测帧抽1帧做姿态
POSE_FUSE = os.environ.get("POSE_FUSE", "1") in ("1", "true")    # 姿态融合开关
FUSE_WINDOW = 600            # 姿态结果可作为交叉验证的时间窗(ms)
FUSE_IOU = 0.40              # 判定"姿态证实"的IoU阈值
FUSE_INJECT = 0.55           # 姿态独有目标的注入门槛(其自身分数)
POSE_HISTORY_SIZE = 128      # 15fps 下约 8 秒，覆盖检测与姿态异步返回的时差


TRACK_ADAPTIVE_CHANNELS = {int(c) for c in os.getenv("TRACK_ADAPTIVE_CHANNELS", "").split(",")
                           if c.strip()}
# 可选单通道局部放大复检 ch,x1,y1,x2,y2，坐标为全图比例。
_detail = os.getenv("TRACK_DETAIL_ROI", "").strip()
DETAIL_ROIS = {}
if _detail:
    _ch, _x, _y, _r, _b = _detail.split(",")
    _roi = tuple(map(float, (_x, _y, _r, _b)))
    if not (0 <= _roi[0] < _roi[2] <= 1 and 0 <= _roi[1] < _roi[3] <= 1):
        raise ValueError("TRACK_DETAIL_ROI 需要 0..1 范围内的 xyxy")
    if int(_ch) in TRACK_ADAPTIVE_CHANNELS:
        DETAIL_ROIS[int(_ch)] = _roi


# ---------------- ByteTrack-lite ----------------
class _Track:
    __slots__ = ("tid", "box", "vel", "score", "hits", "misses")

    def __init__(self, tid, box, score):
        self.tid, self.box, self.score = tid, box, score
        self.vel = np.zeros(4, np.float32)
        self.hits, self.misses = 1, 0


def _near(a, b):
    """中心距离/体型 归一化(以两者较大边长为单位). ≤0.7 视为同一目标的容差范围."""
    s = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1e-6)
    cd = (((a[0] + a[2]) - (b[0] + b[2])) ** 2 +
          ((a[1] + a[3]) - (b[1] + b[3])) ** 2) ** 0.5 / 2   # 注意中心=和的一半
    return cd / s


class IoUTracker:
    """两阶段 IoU 关联 + 匀速滑行的 ByteTrack 简化实现."""

    def __init__(self):
        self.tracks: list[_Track] = []
        self._next_id = 1
        self.lock = threading.Lock()
        self._display_at = 0.0
        self._display_boxes: dict[int, tuple[float, float, float, float]] = {}

    def _match(self, dets, taken_t, taken_d, iou_min):
        """贪心关联: dets 为 (N,5) xyxy+score.
        活跃轨迹(misses==0)额外允许中心距容差 —— 6fps 下正常步速的位移
        会使 IoU 低于阈值, 纯 IoU 关联会碎成"幽灵旧轨+新轨"双框."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            if ti in taken_t:
                continue
            for di in range(len(dets)):
                if di in taken_d:
                    continue
                v = _iou(t.box, dets[di, :4])
                # 滑行中的轨迹要求更高 IoU(只允许"原地回归", 不允许远距离吸附)
                need = iou_min if t.misses == 0 else max(iou_min, 0.4)
                if v < need and t.misses == 0 and _near(t.box, dets[di, :4]) <= 0.7:
                    v = iou_min          # 中心距在容差内, 视为可匹配
                if v >= need:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)
        for v, ti, di in pairs:
            if ti in taken_t or di in taken_d:
                continue
            taken_t.add(ti)
            taken_d.add(di)
            t, newbox = self.tracks[ti], dets[di, :4].astype(np.float32)
            delta = newbox - t.box
            delta[np.abs(delta) < 0.003] = 0    # 死区: 检测抖动不累积成速度
            t.vel = 0.3 * t.vel + 0.7 * delta   # 速度快速跟上位移
            t.box = 0.85 * newbox + 0.15 * t.box
            t.score = float(dets[di, 4])
            t.hits += 1
            t.misses = 0

    def update(self, dets: np.ndarray):
        """dets: (N,5) 归一化 xyxy+score; 返回确认轨迹 [(id, x,y,w,h, score)]."""
        if dets is None or not len(dets):
            dets = np.zeros((0, 5), np.float32)
        # 1) 匀速外推: 仅刚丢失的轨迹外推且速度逐帧衰减, 防止幽灵盒
        #    带着残速滑行到新出现的人身上造成 ID 错误继承
        for t in self.tracks:
            if t.misses <= 1:
                t.box = np.clip(t.box + np.clip(t.vel, -VEL_CLAMP, VEL_CLAMP), 0.0, 1.0)
                t.vel *= 0.5
        high = dets[dets[:, 4] >= DETECT_HIGH]
        low = dets[(dets[:, 4] < DETECT_HIGH) & (dets[:, 4] >= 0.10)]
        # 注意: 高/低两个阶段的检测索引空间必须分开, 否则低分匹配会
        # 错误阻断同索引高分检测的新轨迹创建(多人只标一个的根因)
        taken_t, taken_high, taken_low = set(), set(), set()
        self._match(high, taken_t, taken_high, 0.30)   # 阶段1: 高置信度
        self._match(low, taken_t, taken_low, 0.20)     # 阶段2: 低置信度仅关联
        # 2) 轨迹老化/滑行
        alive = []
        for ti, t in enumerate(self.tracks):
            if ti in taken_t:
                alive.append(t)
            else:
                t.misses += 1
                if t.hits >= MIN_HITS and t.misses <= MAX_COAST:
                    alive.append(t)                 # 成熟轨迹滑行等待重关联
        # 3) 高置信度未关联检测 → 新轨迹
        for di in range(len(high)):
            if di not in taken_high:
                alive.append(_Track(self._next_id, high[di, :4].astype(np.float32),
                                    float(high[di, 4])))
                self._next_id += 1
        self.tracks = alive
        # 同人多轨去重(仅隐藏输出, 不删除轨迹):
        # 姿态注入轨与检测轨对同一人的框有偏移, IoU 可能落在 0.4~0.55 盲区,
        # 补充中心距判据 —— 真重复(同时刻同人)中心距<0.25身位, 贴站真人≈0.4+
        mature = sorted([t for t in alive
                         if t.hits >= MIN_HITS and t.misses < 2],
                        key=lambda t: -t.hits)
        hidden, kept_geo = set(), []
        for t in mature:
            if any(_iou(t.box, kb) > 0.55 or _near(t.box, kb) < 0.25
                   for kb in kept_geo):
                hidden.add(id(t))
            else:
                kept_geo.append(t.box)
        # 丢失≥2帧的滑行轨迹不输出(消灭幽灵框), 但内部保留等待重关联
        return [(t.tid, float(t.box[0]), float(t.box[1]),
                 float(t.box[2] - t.box[0]), float(t.box[3] - t.box[1]), t.score)
                for t in self.tracks
                if t.hits >= MIN_HITS and t.misses < 2
                and id(t) not in hidden]

    def display_boxes(self, ts_ms: float, tracks):
        """平滑绘制坐标，保持关联和采样使用的轨迹坐标。"""
        dt = ts_ms - self._display_at
        previous = self._display_boxes if 0 < dt <= 350 else {}
        center_memory = math.exp(-max(0, dt) / 100)
        size_memory = math.exp(-max(0, dt) / 65)
        displayed = {}
        boxes = []
        for tid, x, y, w, h, score in tracks:
            if min(w, h) < 0.0001 or not all(map(math.isfinite, (x, y, w, h, score))):
                continue
            cx, cy = x + w / 2, y + h / 2
            prior = previous.get(tid)
            if prior:
                px, py, pw, ph = prior
                dx, dy = cx - px, cy - py
                motion = max(abs(dx) / w, abs(dy) / h)
                # 静止时平滑微小跳动，位移超过体型的 22% 时立即跟随。
                memory = center_memory * max(0.0, 1.0 - (motion / 0.22) ** 2)
                cx -= max(-0.08 * w, min(0.08 * w, dx * memory))
                cy -= max(-0.08 * h, min(0.08 * h, dy * memory))
                w += max(-0.12 * w, min(0.12 * w, (pw - w) * size_memory))
                h += max(-0.12 * h, min(0.12 * h, (ph - h) * size_memory))
            displayed[tid] = (cx, cy, w, h)
            boxes.append((tid, cx - w / 2, cy - h / 2, w, h, score))
        if dt > 0:
            self._display_boxes = displayed
            self._display_at = ts_ms
        return boxes


# ---------------- 原生加速链路(Mac CoreML/ANE) ----------------
class NativeLink:
    """把旁路帧转发给宿主机原生检测进程, 收回推理结果.
    断线时 send 返回 False, 上层自动回退容器内 CPU 推理."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.sock: socket.socket | None = None
        self.q: queue.Queue = queue.Queue(maxsize=48)
        self.on_dets = None            # callback(ch, ts_ms, dets ndarray)
        self.on_pose = None            # callback(ch, ts_ms, persons ndarray n×56)
        threading.Thread(target=self._writer, daemon=True,
                         name="native-tx").start()

    # ---- 供上层调用(任意线程) ----
    def send(self, ch: int, ts_ms: float, w: int, h: int, data,
             task: int = 0) -> bool:
        if self.sock is None:
            return False
        longest_side = max(w, h)
        if longest_side > DETECT_INPUT:
            # 原生模型会缩到 DETECT_INPUT，传输无需使用采集宽度。
            frame = np.asarray(data)
            h = max(1, round(h * DETECT_INPUT / longest_side))
            w = max(1, round(w * DETECT_INPUT / longest_side))
            data = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA).data
        try:
            self.q.put_nowait((ch, int(ts_ms), w, h, data, task))
            return True
        except queue.Full:
            return False

    # ---- 内部 ----
    def _connect(self) -> bool:
        try:
            s = socket.create_connection((self.host, self.port), timeout=2)
            # 30s 无数据(双方)视为链路死亡: 稳态下回包持续流动, 不会误杀;
            # 同时防止 sendall 在对端僵死时永久阻塞
            s.settimeout(30)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._dbg = False
            self.sock = s
            threading.Thread(target=self._reader, args=(s,), daemon=True,
                             name="native-rx").start()
            print(f"[native] 已连接原生检测进程 {self.host}:{self.port}",
                  flush=True)
            return True
        except OSError:
            self.sock = None
            return False

    def _drop(self, s=None):
        # 只清理"自己对应"的socket: 旧reader的EOF回调不得误杀已重连的新连接.
        # 必须关闭socket: 半写状态的流会让对端解析器永久错位
        if s is None or self.sock is s:
            self.sock = None
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    def _writer(self):
        while True:
            # 线程体必须整体防异常: writer 死亡 = 重连逻辑死亡 = 永久CPU回退
            try:
                if self.sock is None:
                    self._connect()
                    if self.sock is None:
                        time.sleep(3)
                        continue
                try:
                    item = self.q.get(timeout=3)
                except queue.Empty:
                    continue          # 空转一圈再检查连接状态
                ch, ts, w, h, data, task = item
                sock = self.sock      # 本地快照: 等待期间 reader 可能已置空
                if sock is None:
                    continue          # 该帧丢弃, 循环顶部重连
                # 关键: len(memoryview)返回第一维长度(如312), 必须用 nbytes!
                nbytes = data.nbytes if hasattr(data, "nbytes") else len(data)
                sock.sendall(struct.pack("!HQHHIB", ch, ts, w, h, nbytes, task))
                sock.sendall(data)    # memoryview 零拷贝直发
            except OSError:
                self._drop(sock)
            except Exception as e:
                print(f"[native] writer 异常(已忽略): {e}", flush=True)
                time.sleep(1)

    def _reader(self, s: socket.socket):
        buf = b""
        try:
            while True:
                while len(buf) >= 13:
                    ch, ts, task, n = struct.unpack("!HQBH", buf[:13])
                    if task == 1:
                        need, w = 13 + n * 224, 56
                    else:
                        need, w = 13 + n * 20, 5
                    if len(buf) < need:
                        break
                    arr = (np.frombuffer(buf[13:need], np.float32)
                           .reshape(n, w) if n
                           else np.zeros((0, w), np.float32))
                    buf = buf[need:]
                    if task == 1:
                        if self.on_pose:
                            self.on_pose(ch, ts, arr)
                    elif self.on_dets:
                        self.on_dets(ch, ts, arr)
                chunk = s.recv(1 << 16)
                if not chunk:
                    break
                buf += chunk
        except Exception:
            pass                      # 任何异常都不能让reader僵死
        finally:
            self._drop(s)
            print("[native] 原生检测进程断开, 回退容器 CPU 推理", flush=True)


@dataclass
class _Frame:
    media_ms: int | None
    wait_pose: bool
    roi: tuple | None
    sample: tuple | None
    dets: np.ndarray | None = None
    poses: np.ndarray | None = None
    detail: np.ndarray | None = None
    deadline: float = 0.


class TrackingStream:
    """在独立线程中限时等待同帧结果，不能阻塞负责所有通道的 socket reader。"""
    def __init__(self, channel, publish):
        self.channel = channel
        self.publish = publish
        self.pending = {}
        self.cv = threading.Condition()
        self.reset()

    def reset(self):
        with self.cv:
            self.pending.clear()
            self.tracker = AdaptiveTracker(DETECT_HIGH)
            self.cv.notify()

    def register(self, ts, media_ms, wait_pose, roi, sample=None):
        with self.cv:
            # 覆盖 CPU 回退队列和正在推理的帧，拥塞时不保留过期的采样图。
            if len(self.pending) >= 96:
                self.pending.pop(next(iter(self.pending)))
            if len(self.pending) >= 8:
                self.pending[list(self.pending)[-8]].sample = None
            self.pending[ts] = _Frame(media_ms, wait_pose, roi, sample)

    def discard(self, ts):
        with self.cv:
            self.pending.pop(ts, None)
            self.cv.notify()

    def receive(self, ts, kind, rows):
        with self.cv:
            frame = self.pending.get(ts)
            if frame is None:  # 已经发布、已丢弃或者上一轮拉流的回包
                return
            if kind == "dets":
                # 原生断开时 CPU 多线程可能乱序。更新的结果已到则跳过缺失的旧帧。
                for old in list(self.pending):
                    if old == ts:
                        break
                    if self.pending[old].dets is None:
                        del self.pending[old]
                frame.deadline = time.monotonic() + .055
            setattr(frame, kind, rows)
            self.cv.notify()

    def _ready(self):
        while True:
            ts = next(iter(self.pending), None)
            if ts is None or self.pending[ts].dets is None:
                self.cv.wait()
                continue
            frame = self.pending[ts]
            remaining = frame.deadline - time.monotonic()
            if remaining > 0 and ((frame.wait_pose and frame.poses is None)
                                  or (frame.roi is not None and frame.detail is None)):
                self.cv.wait(remaining)
                continue
            return ts, self.pending.pop(ts)

    def run(self):
        while True:
            try:
                with self.cv:
                    ts, frame = self._ready()
                    tracker = self.tracker
                dets = merge_detail(frame.dets, frame.detail, frame.roi)
                clock = ts if frame.media_ms is None else frame.media_ms
                tracks = tracker.update(dets, clock, frame.poses if POSE_FUSE else None)
                with self.cv:
                    if tracks is not None and tracker is self.tracker:
                        self.publish(self.channel, ts, tracks, media_ms=frame.media_ms,
                                     poses=frame.poses, sample=frame.sample)
            except Exception as e:
                print(f"[detector] ch{self.channel} 追踪异常: {e}", flush=True)


# ---------------- 检测器 ----------------
class Detector:
    def __init__(self):
        self.enabled = DETECT_ENABLE and os.path.exists(MODEL_PATH)
        self.hub = None                      # app.py 启动时注入
        self.q: queue.Queue = queue.Queue(maxsize=64)
        self.trackers: dict[int, IoUTracker] = {}
        self._prev_gray: dict[int, np.ndarray] = {}   # 帧差运动检测的上一帧
        self._last: dict[int, tuple] = {}   # ch -> (ts_ms, frame, motion) 供采样与结果对齐
        self.sampler = Sampler()
        self._pose_hist: dict[int, deque[tuple[float, np.ndarray]]] = {}
        self.streams = {ch: TrackingStream(ch, self._publish) for ch in TRACK_ADAPTIVE_CHANNELS}
        self.native = self.detail = None
        if NATIVE_HOST and self.enabled:
            self.native = NativeLink(NATIVE_HOST, NATIVE_PORT)
            self.native.on_dets = self.process_dets
            self.native.on_pose = self.process_pose
            if DETAIL_ROIS:
                # 复用原生检测协议，独立连接区分全图和局部返回的同一时间戳。
                self.detail = NativeLink(NATIVE_HOST, NATIVE_PORT)
                self.detail.on_dets = lambda ch, ts, rows: self.streams[ch].receive(ts, "detail", rows)
        self._stat_n: dict[int, int] = {}
        self._stat_lock = threading.Lock()
        self._stat_t = time.time()
        self.fps: dict[int, float] = {}
        self._frame = None
        if self.enabled:
            import onnxruntime as ort
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = DETECT_ORT_THREADS
            opt.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(MODEL_PATH, sess_options=opt,
                                             providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0]
            print(f"[detector] YOLO26 ONNX 就绪: {MODEL_PATH} "
                  f"输入={self.inp.shape} 目标=person 检测={DETECT_FPS}fps", flush=True)
        elif DETECT_ENABLE:
            print(f"[detector] 模型不存在, 检测关闭: {MODEL_PATH}", flush=True)

    # ---- app.py 调用 ----
    def start(self):
        if not self.enabled:
            return
        for ch, stream in self.streams.items():
            threading.Thread(target=stream.run, daemon=True, name=f"track{ch}").start()
        for i in range(DETECT_WORKERS):
            threading.Thread(target=self._worker, daemon=True,
                             name=f"det{i}").start()

    def accepts(self, channel: int) -> bool:
        return self.enabled and (DETECT_CHANNELS is None or channel in DETECT_CHANNELS)

    def submit(self, channel: int, frame: np.ndarray, ts_ms: float | None = None,
               *, media_ms=None, pose_due=False, detail_due=False):
        """frame: BGR ndarray(原始分辨率); ts_ms=帧提取时刻(毫秒).
        时间戳必须在提交时打点, 不能在推理后打点, 否则排队+推理耗时会
        变成随负载变化的框滞后."""
        if not self.accepts(channel):
            return
        # JPEG 入口可能给出浮点毫秒，登记键须和原生协议 uint64 一致。
        ts_ms = int(time.time() * 1000 if ts_ms is None else ts_ms)
        # 运动区域每帧统一算一次: CPU 路径供零检出复检, 采样器供漏检候选判定.
        # 纯原生链路(容器不跑推理)且未开采样时跳过, 省下容器 CPU
        motion = (self._motion_rois(channel, frame)
                  if (self.sampler.enabled or self.native is None) else None)
        self._last[channel] = (ts_ms, frame, motion)
        stream = self.streams.get(channel)
        roi = DETAIL_ROIS.get(channel) if detail_due and self.detail and self.detail.sock else None
        if stream:
            connected = self.native is not None and self.native.sock is not None
            if not connected:
                roi = None
            if roi:
                h, w = frame.shape[:2]
                x, y, r, b = np.rint(np.array(roi) * (w, h, w, h)).astype(int)
                roi = (x/w, y/h, r/w, b/h) if r-x >= 32 and b-y >= 32 else None
            sample = (ts_ms, frame, motion) if self.sampler.enabled else None
            stream.register(ts_ms, media_ms, pose_due and connected, roi, sample)
        # 优先原生加速(CoreML/ANE); 不可用则容器内 CPU 推理
        if self.native is not None:
            h, w = frame.shape[:2]
            if self.native.send(channel, ts_ms, w, h, frame.data):
                if roi:
                    crop = np.ascontiguousarray(frame[y:b, x:r])
                    self.detail.send(channel, ts_ms, r-x, b-y, crop.data)
                return
        try:
            self.q.put_nowait((channel, frame, ts_ms, motion))
        except queue.Full:
            if stream:
                stream.discard(ts_ms)

    def _run_model(self, img) -> np.ndarray:
        """对图像推理, 返回该图像像素坐标 xyxy+score (N,5), person+NMS 后."""
        h0, w0 = img.shape[:2]
        r = DETECT_INPUT / max(h0, w0)
        nw, nh = max(1, round(w0 * r)), max(1, round(h0 * r))
        pad_x, pad_y = (DETECT_INPUT - nw) // 2, (DETECT_INPUT - nh) // 2
        canvas = np.full((DETECT_INPUT, DETECT_INPUT, 3), 114, np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.sess.run(None, {self.inp.name: blob})[0]     # (1,84,A)
        d = raw[0].T                                            # (A,84)
        boxes, cls_scores = d[:, :4], d[:, 4:]
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores.max(1)
        keep = (scores > DETECT_CONF) & (cls_ids == PERSON_CLS)
        boxes, scores = boxes[keep], scores[keep]
        if not len(scores):
            return np.zeros((0, 5), np.float32)
        cx, cy, w, h = boxes.T
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        order = scores.argsort()[::-1]
        keep_idx = []
        while order.size:
            i = order[0]
            keep_idx.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
            yy1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
            xx2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
            yy2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            ua = ((xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
                  + (xyxy[rest, 2] - xyxy[rest, 0]) * (xyxy[rest, 3] - xyxy[rest, 1])
                  - inter)
            iou = inter / np.maximum(ua, 1e-9)
            order = rest[iou < DETECT_IOU]
        xyxy, scores = xyxy[keep_idx], scores[keep_idx]
        out = np.zeros((len(scores), 5), np.float32)
        out[:, 0] = np.clip((xyxy[:, 0] - pad_x) / r, 0, w0)
        out[:, 1] = np.clip((xyxy[:, 1] - pad_y) / r, 0, h0)
        out[:, 2] = np.clip((xyxy[:, 2] - pad_x) / r, 0, w0)
        out[:, 3] = np.clip((xyxy[:, 3] - pad_y) / r, 0, h0)
        out[:, 4] = scores
        return out

    def _motion_rois(self, ch: int, frame) -> list:
        """帧差运动检测 → 聚类后人形 ROI(全帧坐标). 用于全帧零检出时的放大复检."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        prev = self._prev_gray.get(ch)
        self._prev_gray[ch] = gray
        if prev is None or prev.shape != gray.shape:
            return []
        diff = cv2.absdiff(prev, gray)
        _, th = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, np.ones((9, 9), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h0, w0 = frame.shape[:2]
        boxes = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if h0 * 0.05 < h < h0 * 0.9 and w > w0 * 0.02:
                boxes.append([x, y, x + w, y + h])
        if not boxes:
            return []
        # 近邻聚类(碎片合并)
        boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        merged = []
        for b in boxes:
            hit = False
            for m in merged:
                mx = (max(m[0], b[0]) - min(m[2], b[2])) < 60
                my = (max(m[1], b[1]) - min(m[3], b[3])) < 60
                if mx and my:
                    m[0], m[1] = min(m[0], b[0]), min(m[1], b[1])
                    m[2], m[3] = max(m[2], b[2]), max(m[3], b[3])
                    hit = True
                    break
            if not hit:
                merged.append(list(b))
        return merged[:2]

    def _infer_persons(self, ch: int, frame, motion: list | None = None) -> np.ndarray:
        """两级级联: 全帧推理; 零检出时对运动 ROI 裁剪放大复检(小/远景人).
        motion: submit 时统一算好的运动区域(像素 xyxy); None 时现场补算
        (原生链路中断回退 CPU 的首帧会走到这里)."""
        h0, w0 = frame.shape[:2]
        dets = [self._run_model(frame)]
        if not len(dets[0]):
            if motion is None:
                motion = self._motion_rois(ch, frame)
            for rx1, ry1, rx2, ry2 in motion:
                rw, rh = rx2 - rx1, ry2 - ry1
                mx1, my1 = max(0, rx1 - rw // 2), max(0, ry1 - rh // 4)
                mx2, my2 = min(w0, rx2 + rw // 2), min(h0, ry2 + rh)
                crop = frame[my1:my2, mx1:mx2]
                if crop.shape[0] < 40 or crop.shape[1] < 40:
                    continue
                cd = self._run_model(crop)
                if len(cd):
                    cd[:, 0] += mx1
                    cd[:, 1] += my1
                    cd[:, 2] += mx1
                    cd[:, 3] += my1
                    dets.append(cd)
        all_d = np.vstack(dets) if len(dets) > 1 else dets[0]
        if not len(all_d):
            return np.zeros((0, 5), np.float32)
        # 归一化 + 跨来源去重(IoU>0.6 保留高分)
        all_d = all_d.copy()
        all_d[:, 0] /= w0
        all_d[:, 1] /= h0
        all_d[:, 2] /= w0
        all_d[:, 3] /= h0
        order = all_d[:, 4].argsort()[::-1]
        kept = []
        for i in order:
            ok = True
            for j in kept:
                if _iou(all_d[i, :4], all_d[j, :4]) > 0.6:
                    ok = False
                    break
            if ok:
                kept.append(i)
        return all_d[kept]

    def submit_pose(self, channel: int, frame: np.ndarray, ts_ms: float):
        """姿态识别帧(仅原生链路; 原生不可用时姿态静默缺失, 不影响检测)."""
        if not self.enabled or self.native is None:
            return
        if channel not in POSE_CHANNELS:
            return
        h, w = frame.shape[:2]
        self.native.send(channel, ts_ms, w, h, frame.data, task=1)

    def process_pose(self, channel: int, ts_ms: float, persons: np.ndarray):
        """姿态结果 → 记录历史(供融合) + 广播 (框4+分数1+关键点17×3)."""
        if channel in self.streams:
            self.streams[channel].receive(ts_ms, "poses", persons)
            return
        hist = self._pose_hist.get(channel)
        if hist is None:
            hist = self._pose_hist[channel] = deque(maxlen=POSE_HISTORY_SIZE)
        hist.append((ts_ms, persons))
        self._publish_pose(channel, ts_ms, persons)

    def _publish_pose(self, channel, ts_ms, persons, media_ms=None):
        rows = []
        for p in persons:
            rows.append([round(float(v), 4) for v in p])
        payload = json.dumps({"type": "pose", "ch": channel,
                              "ts": int(ts_ms), "mediaMs": media_ms, "persons": rows}).encode()
        if self.hub is not None:
            self.hub.broadcast(channel, _frame_hdr(channel, payload))

    def _fuse_pose(self, channel: int, ts_ms: float, dets: np.ndarray) -> np.ndarray:
        """姿态融合(增强式, 不做删除):
        1) 用同帧或较早的姿态结果验证检测框，只调整置信度。
        2) 仅用同帧姿态结果补充漏检人员的位置。"""
        if not POSE_FUSE or channel not in POSE_CHANNELS:
            return dets
        hist = self._pose_hist.get(channel)
        if not hist:
            return dets
        # 两路异步返回；即使姿态结果先到达，也可能来自较新的画面。
        pose_ts, ref = max(
            ((pts, persons) for pts, persons in hist.copy() if 0 <= ts_ms - pts <= FUSE_WINDOW),
            key=lambda entry: entry[0],
            default=(None, None),
        )
        if ref is None or not len(ref):
            return dets
        pose_boxes = ref[:, :4]
        # 1) 证实提分
        dets = dets.copy() if len(dets) else dets
        for i in range(len(dets)):
            s = dets[i, 4]
            if 0.10 <= s < 0.45:
                iou = max(_iou(dets[i, :4], pb) for pb in pose_boxes)
                if iou >= FUSE_IOU:
                    dets[i, 4] = min(0.50, s + 0.25)
        if pose_ts != ts_ms:
            return dets
        # 2) 姿态独有目标注入(需同时对照当帧检测 AND 已有轨迹,
        #    否则会给滑行中的既有轨迹注入平行新轨 → 重叠框)
        trk = self.trackers.get(channel)
        track_boxes = []
        if trk is not None:
            with trk.lock:
                track_boxes = [t.box for t in trk.tracks]
        injections = []
        for j, pb in enumerate(pose_boxes):
            if ref[j, 4] < FUSE_INJECT:
                continue
            if len(dets) and max(_iou(pb, dets[i, :4])
                                 for i in range(len(dets))) >= 0.2:
                continue                      # 检测已覆盖
            if track_boxes and max(_iou(pb, tb)
                                   for tb in track_boxes) >= 0.25:
                continue                      # 已有轨迹覆盖(含滑行)
            injections.append((pb, 0.5))
        if injections:
            rows = np.zeros((len(dets) + len(injections), 5), np.float32)
            rows[:len(dets)] = dets
            for k, (pb, sc) in enumerate(injections):
                rows[len(dets) + k, :4] = pb
                rows[len(dets) + k, 4] = sc
            dets = rows
        return dets

    def process_dets(self, channel: int, ts_ms: float, dets: np.ndarray):
        """推理结果汇合点: 原生推理与容器CPU推理殊途同归 → 姿态融合 → 追踪 → 广播."""
        if channel in self.streams:
            self.streams[channel].receive(ts_ms, "dets", dets)
            return
        dets = self._fuse_pose(channel, ts_ms, dets)
        trk = self.trackers.get(channel)
        if trk is None:
            trk = self.trackers[channel] = IoUTracker()
        with trk.lock:
            tracks = trk.update(dets)
            boxes = trk.display_boxes(ts_ms, tracks)
        self._publish(channel, ts_ms, boxes, sample=self._last.get(channel), sample_tracks=tracks)

    def _publish(self, channel, ts_ms, boxes, *, media_ms=None, poses=None,
                 sample=None, sample_tracks=None):
        if poses is not None:
            self._publish_pose(channel, ts_ms, poses, media_ms)
        payload = json.dumps({
            "type": "det", "ch": channel,
            "ts": int(ts_ms), "mediaMs": media_ms,
            "boxes": [[i, round(x, 4), round(y, 4), round(w, 4),
                       round(hh, 4), round(s, 2)] for i, x, y, w, hh, s in boxes],
        }).encode()
        if self.hub is not None:
            self.hub.broadcast(channel, _frame_hdr(channel, payload))
        if self.sampler.enabled and sample is not None:
            self.sampler.observe(channel, sample[1], boxes if sample_tracks is None else sample_tracks,
                                 sample[2] or [])
        with self._stat_lock:
            self._stat_n[channel] = self._stat_n.get(channel, 0) + 1
            now = time.time()
            if now - self._stat_t >= 2.0:
                for ch, n in self._stat_n.items():
                    self.fps[ch] = round(n / (now - self._stat_t), 2)
                self._stat_n.clear()
                self._stat_t = now

    def _worker(self):
        while True:
            channel, frame, ts_ms, motion = self.q.get()
            try:
                dets = self._infer_persons(channel, frame, motion)
                self.process_dets(channel, ts_ms, dets)
            except Exception as e:
                print(f"[detector] ch{channel} 处理异常: {e}", flush=True)


def _frame_hdr(channel: int, json_payload: bytes) -> bytes:
    import struct
    return struct.pack("!HB", channel, 3) + json_payload   # kind 3 = JSON 控制


DET = Detector()
