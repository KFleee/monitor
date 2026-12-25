#!/usr/bin/env python3
"""
NVR 实时监控 Web 服务
- STREAM_MODE=h264(默认): RTSP(H.264) --ffmpeg 转封装--> fMP4 分片 --WebSocket--> 浏览器 MSE 硬解播放
    浏览器直接解码原始 H.264: 全帧率(子码流15fps), 带宽约为 JPEG 模式 1/3, 延迟由浏览器端缓冲控制
- STREAM_MODE=jpeg(回退):  RTSP --OpenCV 解码--> JPEG 逐帧推送, canvas 渲染(旧模式)
- 子码流若为 HEVC(浏览器 MSE 不支持)自动按通道回退 JPEG
- 通道标签 CHANNEL_NAMES 自定义; 无人观看自动停流; 凭据全部来自环境变量

WebSocket 二进制分帧: 2字节通道号(大端) + 1字节类型 + 载荷
  类型 0 = fMP4 init 段(ftyp+moov)
  类型 1 = fMP4 媒体分片(moof+mdat)
  类型 2 = JPEG 帧 (载荷新 8 字节毫秒时间戳 + JPEG)
  类型 3 = JSON 控制消息(如 mime 通告)

环境变量:
  NVR_HOST / NVR_USER / NVR_PASS / NVR_SUBTYPE / CHANNELS / CHANNEL_NAMES
  STREAM_MODE  h264|jpeg (默认 h264)      FFMPEG_BIN  ffmpeg 路径(默认 ffmpeg)
  STREAM_FPS   jpeg 模式推帧率(默认 6)     JPEG_QUALITY (默认 70)
  IDLE_STOP    无人观看 N 秒后停流(默认 300)
  START_STAGGER 通道错峰启动间隔(默认 0.35)  PORT (默认 8000)
"""
import asyncio
import json
import os
import selectors
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from urllib.parse import quote

import cv2  # noqa: E402  (jpeg 回退模式使用)
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from pathlib import Path  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from detector import (CHANNELS, DET, DETECT_FPS, CAPTURE_WIDTH,  # noqa: E402
                      DETECT_CHANNELS_HIGH, DETECT_FPS_HIGH,
                      POSE_CHANNELS, POSE_EVERY)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# ---------------- 配置(全部来自环境变量) ----------------
NVR_HOST = os.environ.get("NVR_HOST", "")
NVR_USER = os.environ.get("NVR_USER", "admin")
NVR_PASS = os.environ.get("NVR_PASS", "")
NVR_SUBTYPE = int(os.environ.get("NVR_SUBTYPE", "1"))
STREAM_MODE = os.environ.get("STREAM_MODE", "h264").lower()
FFMPEG_BIN = os.environ.get("FFMPEG_BIN", "ffmpeg")


STREAM_FPS = float(os.environ.get("STREAM_FPS", "6"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "70"))
IDLE_STOP = int(os.environ.get("IDLE_STOP", "300"))
ALWAYS_ON = os.environ.get("ALWAYS_ON", "0") in ("1", "true", "yes")
START_STAGGER = float(os.environ.get("START_STAGGER", "0.35"))
PORT = int(os.environ.get("PORT", "8000"))
HEALTH_CHECK_NVR = os.environ.get("HEALTH_CHECK_NVR", "1").lower() in ("1", "true", "yes")
HEALTH_STALE_SEC = float(os.environ.get("HEALTH_STALE_SEC", "45"))

# 二进制帧类型
KIND_INIT, KIND_MEDIA, KIND_JPEG, KIND_JSON = 0, 1, 2, 3


def _parse_names():
    names = {}
    for part in os.environ.get("CHANNEL_NAMES", "").split(","):
        part = part.strip()
        if not part:
            continue
        for sep in (":", "=", "："):
            if sep in part:
                k, v = part.split(sep, 1)
                try:
                    names[int(k.strip())] = v.strip()
                except ValueError:
                    pass
                break
    return names


CHANNEL_NAMES = _parse_names()


def rtsp_url(channel: int) -> str:
    return (f"rtsp://{quote(NVR_USER, safe='')}:{quote(NVR_PASS, safe='')}"
            f"@{NVR_HOST}:554/cam/realmonitor?channel={channel}&subtype={NVR_SUBTYPE}")


def _frame(channel: int, kind: int, payload: bytes = b"") -> bytes:
    return struct.pack("!HB", channel, kind) + payload


def _extract_init(data: bytes):
    """从流头部提取 init 段(ftyp+moov). 返回 (init, 剩余) 或 (None, data)."""
    pos = 0
    last_end = 0
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        if size < 8 or pos + size > len(data):
            break  # 盒子不完整, 等更多数据
        pos += size
        if typ == b"moov":  # empty_moov: moov 即 init 结束
            return data[:pos], data[pos:]
    return None, data


def _parse_dims(init: bytes):
    """从 init 段解析视频宽高(用于 rawvideo 帧切分)."""
    i = init.find(b"avc1")
    if i < 0:
        i = init.find(b"hvc1")
    if i < 0:
        return None
    w = int.from_bytes(init[i + 28:i + 30], "big")
    h = int.from_bytes(init[i + 30:i + 32], "big")
    if 0 < w < 8192 and 0 < h < 8192:
        return w, h
    return None


def _parse_codec(init: bytes):
    i = init.find(b"avcC")
    if i >= 0:
        p, c, l = init[i + 5], init[i + 6], init[i + 7]
        return f'video/mp4; codecs="avc1.{p:02X}{c:02X}{l:02X}"'
    if init.find(b"hvcC") >= 0:
        return "hevc"
    return None


# ---------------- 流转发核心 ----------------
class ChannelWorker(threading.Thread):
    """单通道后台线程: 按 STREAM_MODE 拉流转推."""

    def __init__(self, channel: int):
        super().__init__(daemon=True, name=f"ch{channel:02d}")
        self.channel = channel
        self.url = rtsp_url(channel)
        self.online = False
        self.stream_fps = 0.0
        self.mime = None
        self.last_init = None
        self.last_data = 0.0
        self.proc = None
        self._halt = threading.Event()
        self._interval = 1.0 / max(STREAM_FPS, 0.1)
        self._n, self._t = 0, time.time()
        self._fail_logged = False
        self._last_det_ts = 0
        self._fcnt = 0
        self._det_fps = DETECT_FPS_HIGH if channel in DETECT_CHANNELS_HIGH else DETECT_FPS

    def stop(self):
        self._halt.set()
        self._kill_proc()

    def _kill_proc(self):
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _tick(self, now):
        self._n += 1
        if now - self._t >= 2.0:
            self.stream_fps = self._n / (now - self._t)
            self._n, self._t = 0, now

    def run(self):
        # 错峰启动, 避免同时建立全部 RTSP 连接
        time.sleep(START_STAGGER * (self.channel % 32))
        if STREAM_MODE == "h264":
            self._run_h264()
        else:
            self._run_jpeg()

    # ---------- h264 模式: ffmpeg 转封装 fMP4 (+检测旁路) ----------
    def _ffmpeg_cmd(self, det_fd=None):
        # 检测旁路避免帧级并行编解码积压。主视频仍是 H.264 码流直通。
        threads = ["-threads:v", "1"] if self.channel in DET.streams else []
        cmd = [FFMPEG_BIN, "-hide_banner", "-loglevel", "error", "-y",
               "-rtsp_transport", "tcp", *threads, "-i", self.url,
               "-map", "0:v:0", "-c:v", "copy", "-an",
               "-f", "mp4",
               "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
               "-frag_duration", "1000000",
               "pipe:1"]
        if det_fd is not None:   # 第二输出: 抽帧+缩放到采集宽度(省一半以上传输)
            # 高帧率通道(突变动作场景)用 DETECT_FPS_HIGH 全采样
            # 固定抽帧时间原点，媒体时钟和 fMP4 共用同一输入时间轴。
            fps = f"fps={self._det_fps}"
            if self.channel in DET.streams:
                fps += ":start_time=0"
            cmd += ["-map", "0:v:0",
                    "-vf", f"{fps},scale={CAPTURE_WIDTH}:-2",
                    "-c:v", "rawvideo", *threads, "-pix_fmt", "bgr24",
                    "-f", "rawvideo", f"pipe:{det_fd}"]
        return cmd

    def _reset_tracking(self):
        self._fcnt = 0
        if self.channel in DET.streams:
            DET.streams[self.channel].reset()

    def _submit_frame(self, frame, ts_ms, media_ms):
        # 两种视频入口共用抽帧计数和时间戳，确保同一帧的检测、姿态能配对。
        ts_ms = max(ts_ms, self._last_det_ts + 1)
        self._last_det_ts = ts_ms
        pose_due = self.channel in POSE_CHANNELS and (self._fcnt + 1) % POSE_EVERY == 0
        DET.submit(self.channel, frame, ts_ms, media_ms=media_ms, pose_due=pose_due,
                   detail_due=self._fcnt % 5 == 0)
        self._fcnt += 1
        if pose_due:
            DET.submit_pose(self.channel, frame, ts_ms)

    def _feed_detector(self, chunk: bytes):
        """切分 rawvideo 字节流为帧并送检测(必须用 bytearray, bytes拼接是O(n²)拷贝)."""
        self._raw_buf += chunk          # bytearray 均摊追加
        if self._frame_stride is None:
            if len(self._raw_buf) > 4_000_000:
                del self._raw_buf[:-2_000_000]
            return
        s = self._frame_stride
        off = 0
        while len(self._raw_buf) - off >= s:
            # 同一管道批次可包含多帧，每帧的检测和姿态共用一个唯一时间戳。
            ts_ms = time.time_ns() // 1_000_000
            frame = np.frombuffer(
                self._raw_buf[off:off + s], np.uint8).reshape(
                self._frame_h, self._frame_w, 3)
            # 同批出管的帧可能只差 1 ms，播放和运动估计使用 fps 滤镜输出时间。
            media_ms = round(self._fcnt * 1000 / self._det_fps)
            self._submit_frame(frame, ts_ms, media_ms)
            off += s
        if off:
            del self._raw_buf[:off]     # 原地丢弃已消费部分

    def _run_h264(self):
        while not self._halt.is_set():
            det_r = det_w = None
            if DET.accepts(self.channel) or (DET.enabled and self.channel in POSE_CHANNELS):
                # 容器的匿名管道只有 8 KiB，640×480 BGR 每帧需唤醒上百次。
                # 使用本地字节流减少唤醒。仍按原始帧步长切分，不额外缓存整帧。
                reader, writer = socket.socketpair()
                with reader, writer:
                    writer.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
                    det_r, det_w = reader.detach(), writer.detach()
            try:
                self.proc = subprocess.Popen(
                    self._ffmpeg_cmd(det_w),
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                    pass_fds=() if det_w is None else (det_w,))
            except FileNotFoundError:
                if det_r is not None:
                    os.close(det_r)
                print(f"[ch{self.channel:02d}] 未找到 ffmpeg({FFMPEG_BIN}), 回退 JPEG 模式",
                      flush=True)
                return self._run_jpeg()
            finally:
                if det_w is not None:
                    os.close(det_w)          # 父进程只保留读端
            self._raw_buf = bytearray()
            self._reset_tracking()
            self._frame_stride = None
            sel = selectors.DefaultSelector()
            sel.register(self.proc.stdout, selectors.EVENT_READ, "fmp4")
            if det_r is not None:
                sel.register(det_r, selectors.EVENT_READ, "raw")
            got_init = False
            pending = b""
            last_data = time.time()
            self.online = True
            try:
                while not self._halt.is_set():
                    events = sel.select(timeout=5)
                    if not events:
                        if time.time() - last_data > 25:   # RTSP 卡死看门狗
                            print(f"[ch{self.channel:02d}] ffmpeg 25s 无数据, 重启拉流",
                                  flush=True)
                            break
                        continue
                    for key, _ in events:
                        if key.data == "fmp4":
                            chunk = self.proc.stdout.read(65536)
                            if not chunk:
                                raise StopIteration
                            last_data = time.time()
                            self.last_data = last_data
                            if not got_init:
                                pending += chunk
                                init, rest = _extract_init(pending)
                                if init is None:
                                    continue
                                got_init = True
                                codec = _parse_codec(init)
                                if codec is None or codec == "hevc":
                                    print(f"[ch{self.channel:02d}] 码流非H.264"
                                          f"({codec or '未知'}), 回退 JPEG 模式", flush=True)
                                    sel.close()
                                    if det_r is not None:
                                        os.close(det_r)
                                    self._kill_proc()
                                    self.online = False
                                    return self._run_jpeg()
                                self.mime = codec
                                self.last_init = init
                                dims = _parse_dims(init)
                                if dims and det_r is not None:
                                    # 旁路已缩放为 CAPTURE_WIDTH 宽(高按AR取偶),
                                    # 帧步长必须按缩放后尺寸算, 不是原始流尺寸
                                    sw, sh = dims
                                    tw = CAPTURE_WIDTH
                                    th = max(2, round(sh * CAPTURE_WIDTH / sw / 2) * 2)
                                    self._frame_w, self._frame_h = tw, th
                                    self._frame_stride = tw * th * 3
                                HUB.broadcast(self.channel, _frame(
                                    self.channel, KIND_JSON,
                                    json.dumps({"type": "mime", "ch": self.channel,
                                                "mime": codec}).encode()))
                                HUB.broadcast(self.channel,
                                              _frame(self.channel, KIND_INIT, init))
                                if rest:
                                    HUB.broadcast(self.channel,
                                                  _frame(self.channel, KIND_MEDIA, rest))
                            else:
                                HUB.broadcast(self.channel,
                                              _frame(self.channel, KIND_MEDIA, chunk))
                                self._tick(time.time())
                        else:   # rawvideo 检测旁路
                            chunk = os.read(det_r, 1 << 20)
                            if not chunk:
                                raise StopIteration
                            last_data = time.time()
                            self.last_data = last_data
                            self._feed_detector(chunk)
            except StopIteration:
                pass
            sel.close()
            if det_r is not None:
                os.close(det_r)
            self._kill_proc()
            self.proc = None
            self.online = False
            if not self._fail_logged:
                print(f"[ch{self.channel:02d}] ffmpeg 流结束, 3s 后重连", flush=True)
                self._fail_logged = True
            self._halt.wait(3)
            self._fail_logged = False

    # ---------- jpeg 模式: OpenCV 解码逐帧推送 ----------
    def _run_jpeg(self):
        while not self._halt.is_set():
            cap = cv2.VideoCapture(self.url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            if not cap.isOpened():
                self.online = False
                if not self._fail_logged:
                    print(f"[ch{self.channel:02d}] RTSP 打开失败, 将持续重试", flush=True)
                    self._fail_logged = True
                self._halt.wait(3)
                continue
            self._fail_logged = False
            self.online = True
            last_encode = 0.0
            self._reset_tracking()
            next_submit = 0.0
            detect = DET.accepts(self.channel) or (DET.enabled and self.channel in POSE_CHANNELS)
            while not self._halt.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                now = time.time()
                self.last_data = now
                # 检测采样(HEVC 回退通道同样有人体追踪)
                if detect and now >= next_submit:
                    interval = 1.0 / self._det_fps
                    next_submit = (now if now - next_submit >= interval else next_submit) + interval
                    # JPEG 的播放时间就是帧头中的采集时间。只缩放推理副本。
                    ts_ms = int(now * 1000)
                    h, w = frame.shape[:2]
                    sample = frame if w == CAPTURE_WIDTH else cv2.resize(
                        frame, (CAPTURE_WIDTH, max(2, round(h * CAPTURE_WIDTH / w / 2) * 2)))
                    self._submit_frame(sample, ts_ms, ts_ms)
                if now - last_encode < self._interval:
                    continue
                last_encode = now
                ok, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if not ok:
                    continue
                self._tick(now)
                payload = struct.pack("!Q", int(now * 1000)) + buf.tobytes()
                HUB.broadcast(self.channel, _frame(self.channel, KIND_JPEG, payload))
            cap.release()
            self.online = False
            if not self._halt.is_set():
                self._halt.wait(3)


class Hub:
    """订阅管理与跨线程广播."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.lock = threading.Lock()
        self.workers: dict[int, ChannelWorker] = {}
        self.subs: dict[int, set] = {}
        self._stop_tasks: dict[int, asyncio.Task] = {}
        self.active_since = 0.0

    def set_loop(self, loop):
        self.loop = loop

    # ---- 事件循环线程调用 ----
    def subscribe(self, channel: int, q: asyncio.Queue):
        with self.lock:
            self.subs.setdefault(channel, set()).add(q)
            if self.active_since == 0.0:
                self.active_since = time.time()
        self._cancel_stop(channel)
        w = self.workers.get(channel)
        if w is None or not w.is_alive():
            w = ChannelWorker(channel)
            self.workers[channel] = w
            w.start()
        else:
            # worker 已在推流: 立即向新订阅者补发 mime+init(MSE 初始化必需)
            self.resync(channel, q)

    def unsubscribe(self, channel: int, q: asyncio.Queue):
        with self.lock:
            s = self.subs.get(channel)
            if s:
                s.discard(q)
            empty = not s
            if empty and not any(self.subs.values()):
                self.active_since = 0.0
        if empty:
            self._arm_stop(channel)

    def resync(self, channel: int, q: asyncio.Queue):
        """向单个客户端重发 init 段(客户端解码出错后自愈)."""
        w = self.workers.get(channel)
        if w and w.is_alive() and w.last_init:
            self.send_to(q, _frame(channel, KIND_JSON,
                                   json.dumps({"type": "mime", "ch": channel,
                                               "mime": w.mime}).encode()))
            self.send_to(q, _frame(channel, KIND_INIT, w.last_init))

    def _cancel_stop(self, channel: int):
        t = self._stop_tasks.pop(channel, None)
        if t:
            t.cancel()

    def _arm_stop(self, channel: int):
        if self.loop is None:
            return
        self._cancel_stop(channel)

        async def _stopper():
            await asyncio.sleep(IDLE_STOP)
            with self.lock:
                empty = not self.subs.get(channel)
            if empty:
                w = self.workers.get(channel)
                if w:
                    w.stop()
                    print(f"[ch{channel:02d}] 无人观看, 已停止拉流", flush=True)

        self._stop_tasks[channel] = self.loop.create_task(_stopper())

    # ---- 工作线程调用 ----
    def _put(self, q: asyncio.Queue, payload: bytes):
        try:
            if q.full():
                q.get_nowait()
            q.put_nowait(payload)
        except Exception:
            pass

    def broadcast(self, channel: int, payload: bytes):
        with self.lock:
            queues = list(self.subs.get(channel, ()))
        for q in queues:
            self.loop.call_soon_threadsafe(self._put, q, payload)

    def send_to(self, q: asyncio.Queue, payload: bytes):
        self.loop.call_soon_threadsafe(self._put, q, payload)


HUB = Hub()
DET.hub = HUB

# ---------------- Web 应用 ----------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    HUB.set_loop(asyncio.get_running_loop())
    DET.start()
    if ALWAYS_ON:
        # 常显模式: 内部虚拟订阅者保持全部通道持续拉流(无人观看也不断流),
        # 检测/训练数据采样 24 小时运行; 队列积压时 Hub 自动丢旧帧
        for ch in CHANNELS:
            HUB.subscribe(ch, asyncio.Queue(maxsize=8))
        print(f"[app] ALWAYS_ON: 已内部订阅 {len(CHANNELS)} 路, "
              f"持续拉流/检测/采样", flush=True)
    yield


app = FastAPI(title="NVR 监控墙", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


async def _probe_nvr(timeout: float = 2.5) -> tuple[bool, str]:
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(NVR_HOST, 554), timeout=timeout)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


@app.get("/api/health")
async def health():
    now = time.time()
    nvr_ok, nvr_err = (await _probe_nvr()) if HEALTH_CHECK_NVR else (True, "")
    with HUB.lock:
        active_chs = [c for c, s in HUB.subs.items() if s]
        active_since = HUB.active_since
    fresh_chs = 0
    for c in active_chs:
        w = HUB.workers.get(c)
        if w and w.is_alive() and w.last_data > 0 and (now - w.last_data) < HEALTH_STALE_SEC:
            fresh_chs += 1
    stalled = bool(active_chs and active_since > 0
                   and (now - active_since) > HEALTH_STALE_SEC and fresh_chs == 0)
    ok = nvr_ok and not stalled
    reason = "ok"
    if not nvr_ok:
        reason = "nvr_unreachable"
    elif stalled:
        reason = "streams_stalled"
    payload = {
        "ok": ok,
        "reason": reason,
        "nvr": NVR_HOST,
        "nvrOk": nvr_ok,
        "channels": len(CHANNELS),
        "active": len(active_chs),
        "fresh": fresh_chs,
        "mode": STREAM_MODE,
    }
    if nvr_err:
        payload["nvrError"] = nvr_err
    return JSONResponse(payload, status_code=200 if ok else 503)


@app.get("/api/channels")
async def channels():
    out = []
    for c in CHANNELS:
        w = HUB.workers.get(c)
        with HUB.lock:
            viewers = len(HUB.subs.get(c, ()))
        out.append({
            "ch": c,
            "name": CHANNEL_NAMES.get(c, f"通道 {c}"),
            "online": bool(w and w.online),
            "streaming": bool(w and w.is_alive()),
            "transport": "h264" if (w and w.mime) else ("jpeg" if w else "-"),
            "detFps": DET.fps.get(c, 0.0) if DET.enabled else None,
            "fps": round(w.stream_fps, 1) if w else 0.0,
            "viewers": viewers,
        })
    return {"nvr": NVR_HOST, "mode": STREAM_MODE, "channels": out}


@app.get("/api/hd/{ch}.jpg")
def hd_snapshot(ch: int):
    """主码流关键帧(.hd/chXX.jpg, 宿主机 run_hd_capture.sh 持续刷新, 1920×1080).
    供 HD 效果测试页轮询; 文件不存在/过期返回 404, 前端保持上一帧.
    先整体读入内存再返回: ffmpeg -update 1 在并发覆盖写, FileResponse 的
    stat 先行会导致 Content-Length 与实际字节数不符(ASGI 报错)."""
    root = getattr(DET.sampler, "root", "") if DET.enabled else ""
    path = os.path.join(root, ".hd", f"ch{ch:02d}.jpg")
    try:
        data = Path(path).read_bytes()
    except OSError:
        return JSONResponse({"error": "暂无关键帧"}, status_code=404)
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/hd")
async def hd_page():
    return FileResponse(os.path.join(STATIC_DIR, "hd.html"))


async def _sender(ws: WebSocket, q: asyncio.Queue):
    while True:
        payload = await q.get()
        await ws.send_bytes(payload)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    await ws.send_json({
        "type": "hello",
        "mode": STREAM_MODE,
        "serverTime": int(time.time() * 1000),
        "channels": [{"ch": c, "name": CHANNEL_NAMES.get(c, f"通道 {c}")}
                     for c in CHANNELS],
    })
    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    sender = asyncio.create_task(_sender(ws, q))
    subscribed: set[int] = set()
    try:
        while True:
            msg = await ws.receive_text()
            try:
                data = json.loads(msg)
            except ValueError:
                continue
            op, ch = data.get("op"), data.get("ch")
            if op == "sub" and ch in CHANNELS and ch not in subscribed:
                subscribed.add(ch)
                HUB.subscribe(ch, q)
            elif op == "unsub" and ch in subscribed:
                subscribed.discard(ch)
                HUB.unsubscribe(ch, q)
            elif op == "resync" and ch in CHANNELS:
                HUB.resync(ch, q)
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        for ch in subscribed:
            HUB.unsubscribe(ch, q)


if __name__ == "__main__":
    if not NVR_HOST:
        sys.exit("错误: 未设置 NVR_HOST 环境变量(录像机IP地址).\n"
                 "本地运行:   export NVR_HOST='录像机IP地址'\n"
                 "Docker 运行: 在 .env 文件中填写 NVR_HOST=录像机IP地址")
    if not NVR_PASS:
        sys.exit("错误: 未设置 NVR_PASS 环境变量(录像机设备密码).\n"
                 "本地运行:   export NVR_PASS='设备密码'\n"
                 "Docker 运行: 在 .env 文件中填写 NVR_PASS=设备密码")
    print(f"NVR {NVR_HOST} | 模式 {STREAM_MODE} | 通道 {len(CHANNELS)} 路 | "
          f"标签: {CHANNEL_NAMES or '(默认: 通道 N)'}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
