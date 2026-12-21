#!/usr/bin/env python3
"""
NVR 多路视频流算法处理框架
- 多线程拉取 16 路 RTSP 子码流(不影响录像机原有录像/国标/乐橙云)
- 每路独立的"抓最新帧"线程 + 主循环算法处理(避免慢算法拖垮拉流)
- 可选: 边拉边录,自建录像库(弥补该机型 RTSP 不支持历史回放的限制)

用法: ./venv/bin/python nvr_processor.py [通道号...]  # 不传则跑全部16路
"""
import cv2
import numpy as np
import threading
import time
import os
import queue
import sys
from datetime import datetime
from urllib.parse import quote

# ============ 配置(全部来自环境变量, 不写入脚本) ============
# export NVR_HOST='录像机IP地址'  NVR_USER=admin  NVR_PASS='设备密码'
HOST = os.environ.get("NVR_HOST")
USER = os.environ.get("NVR_USER", "admin")
PASS = os.environ.get("NVR_PASS")
if not HOST:
    sys.exit("错误: 请先设置环境变量 NVR_HOST(录像机IP地址), 例如: export NVR_HOST='192.168.1.100'")
if not PASS:
    sys.exit("错误: 请先设置环境变量 NVR_PASS(录像机设备密码), 例如: export NVR_PASS='xxx'")
AUTH = f"{quote(USER)}:{quote(PASS)}"
SUBTYPE = 1                        # 0=主码流(HEVC 2560x1440) 1=子码流(H264 640x480@15fps)
PROCESS_EVERY_N = 3                # 每 N 帧处理 1 帧(子码流15fps → 算法5fps,按需调整)
RECONNECT_DELAY = 3                # 断流重连等待秒数
RECORD_ENABLE = False              # True=同时把流录成mp4分段(自建录像库)
RECORD_DIR = "/tmp/nvr_record"
RECORD_SEGMENT = 600               # 每段录像时长(秒)
# ========================================


class StreamGrabber(threading.Thread):
    """后台线程:持续拉流,始终保留最新一帧(丢弃积压帧,保证低延迟)."""

    def __init__(self, channel: int):
        super().__init__(daemon=True)
        self.channel = channel
        self.url = (f"rtsp://{AUTH}@{HOST}:554/cam/realmonitor"
                    f"?channel={channel}&subtype={SUBTYPE}")
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.last_frame_id = -1
        self.running = True
        self.recorder: queue.Queue | None = None

    def run(self):
        while self.running:
            cap = cv2.VideoCapture(self.url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                print(f"[ch{self.channel:02d}] 打开失败,{RECONNECT_DELAY}s后重连", flush=True)
                time.sleep(RECONNECT_DELAY)
                continue
            print(f"[ch{self.channel:02d}] 拉流中", flush=True)
            while self.running:
                ok, f = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame = f
                    self.frame_id += 1
                if self.recorder is not None:  # 录像队列满则丢帧,不阻塞拉流
                    try:
                        self.recorder.put_nowait(f)
                    except queue.Full:
                        pass
            cap.release()
            if self.running:
                print(f"[ch{self.channel:02d}] 断流,{RECONNECT_DELAY}s后重连", flush=True)
                time.sleep(RECONNECT_DELAY)

    def latest(self):
        """返回 (frame_id, frame);无新帧返回上次的 frame_id."""
        with self.lock:
            return self.frame_id, self.frame

    def stop(self):
        self.running = False


class SegmentRecorder(threading.Thread):
    """后台线程:把帧按时间分段写成 mp4(自建录像库)."""

    def __init__(self, channel: int):
        super().__init__(daemon=True)
        self.channel = channel
        self.q: queue.Queue = queue.Queue(maxsize=900)
        self.running = True
        self.grabber_ref: StreamGrabber | None = None

    def run(self):
        os.makedirs(RECORD_DIR, exist_ok=True)
        w = h = None
        while self.running or not self.q.empty():
            try:
                frame = self.q.get(timeout=1)
            except queue.Empty:
                continue
            if w is None:
                h, w = frame.shape[:2]
            if self._seg_start is None or time.time() - self._seg_start > RECORD_SEGMENT:
                if self._writer is not None:
                    self._writer.release()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = f"{RECORD_DIR}/ch{self.channel:02d}_{ts}.mp4"
                self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), 15, (w, h))
                self._seg_start = time.time()
            self._writer.write(frame)
        if self._writer is not None:
            self._writer.release()

    _writer = None
    _seg_start: float | None = None

    def stop(self):
        self.running = False


# ============================================================
#                ↓↓↓ 你的自定义算法 ↓↓↓
# ============================================================
def process_frame(channel: int, frame: np.ndarray, ts: datetime) -> dict | None:
    """
    对单帧执行自定义算法,返回结果(dict,会打印/可入库).
    示例:运动检测。替换为你的模型推理(yolo / 人脸 / 区域入侵 ...)。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    if not hasattr(process_frame, "_prev"):
        process_frame._prev = {}
    prev = process_frame._prev.get(channel)
    result = None
    if prev is not None:
        diff = cv2.absdiff(prev, blur)
        motion_score = float((diff > 25).mean())
        if motion_score > 0.01:  # 1% 像素变化视为有运动
            result = {"channel": channel, "event": "motion", "score": round(motion_score, 4), "time": ts.isoformat()}
    process_frame._prev[channel] = blur
    return result
# ============================================================
#                ↑↑↑ 你的自定义算法 ↑↑↑
# ============================================================


def main():
    channels = [int(c) for c in sys.argv[1:]] or list(range(1, 17))
    grabbers, recorders = [], []
    for ch in channels:
        g = StreamGrabber(ch)
        if RECORD_ENABLE:
            r = SegmentRecorder(ch)
            g.recorder = r.q
            r.start()
            recorders.append(r)
        g.start()
        grabbers.append(g)

    print(f"启动 {len(grabbers)} 路处理,算法每 {PROCESS_EVERY_N} 帧执行1次,Ctrl+C 退出")
    counters = {g.channel: 0 for g in grabbers}
    try:
        while True:
            for g in grabbers:
                fid, frame = g.latest()
                if frame is None or fid == g.last_frame_id:
                    continue  # 无新帧
                g.last_frame_id = fid
                counters[g.channel] += 1
                if counters[g.channel] % PROCESS_EVERY_N:
                    continue  # 跳帧:降低算法负载
                ts = datetime.now()
                result = process_frame(g.channel, frame, ts)
                if result:
                    print(f"⚡ {result}", flush=True)
                    # TODO: 告警推送 / 写数据库 / 截图存证 ...
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        for g in grabbers:
            g.stop()
        for r in recorders:
            r.stop()
        print("已退出")


if __name__ == "__main__":
    main()
