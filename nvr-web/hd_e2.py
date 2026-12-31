"""主机端高清采集及 E2 选窗。仅任务 3、4 可触发，普通检测和姿态仍走原路径。"""
from collections import deque
import os
import mmap
import secrets
import _posixshmem
from pathlib import Path
import struct
import subprocess
import threading
import time
from urllib.parse import quote

import cv2
import numpy as np

from e2_policy import decide

BASE = Path(__file__).resolve().parent
HEADER = struct.Struct('=IIdQ')
FIXED = {2: (320, 0), 5: (320, 0), 6: (40, 0), 9: (0, 0)}
GRID = np.array([(x, y) for x in range(0, 321, 20) for y in (0, 20, 40)])


def window(rows, ch, high):
    """与离线 E2 相同，在 640×360 坐标系中选一个 320×320 窗。"""
    if not len(rows):
        return FIXED.get(ch, (160, 20))
    x, y, r, b, score = np.asarray(rows, dtype=float).T
    centers = np.stack([(x+r)*320, (y+b)*180], axis=1)
    weight = 1 + 2*(score < high) + ((b-y)*360 < 64)
    dist = np.abs(centers[None] - GRID[:, None] - 160).max(axis=2)
    votes = (weight * np.clip((160-dist)/64, 0, 1)).sum(axis=1)
    return GRID[votes.argmax()]


def detect_pair(nv12, ch, infer, high, *, hints=None, elapsed=0.):
    full = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    h, w = full.shape[:2]
    main = infer(cv2.resize(full, (640, 360), interpolation=cv2.INTER_AREA))
    reason, targets = ('fixed', main) if hints is None else decide(main, hints, high, elapsed)
    if reason == 'skip':
        return main, (0., 0., 0., 0.), main[:0], reason
    x, y = window(targets, ch, high)
    l, t, r, b = round(x*w/640), round(y*h/360), round((x+320)*w/640), round((y+320)*h/360)
    crop = cv2.resize(full[t:b, l:r], (640, 640), interpolation=cv2.INTER_AREA)
    return main, (l/w, t/h, r/w, b/h), infer(crop), reason


def thumb(gray):
    a = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(a, (3, 3), 0)[10:-8]


class Slot:
    """按序号验证，跨进程只复制选中帧。读到被覆盖的帧时回退。"""
    def __init__(self, ring, seq, w, h):
        self.ring = ring
        self.seq = seq
        self.offset = (seq % 3) * (w*h*3//2 + 8)
        self.pixels = np.ndarray((h*3//2, w), dtype=np.uint8, buffer=ring, offset=self.offset+8)

    def valid(self):
        return struct.unpack_from('=Q', self.ring, self.offset)[0] == self.seq

    def snapshot(self):
        if self.valid():
            data = self.pixels.copy()
            if self.valid():
                return data
        return None


class Reader:
    def __init__(self):
        self.frames = deque(maxlen=3)
        self.lock = threading.Lock()
        self.last = 0.
        self.request = time.monotonic()

    def choose(self, sub, at):
        with self.lock:
            choices = [f for f in self.frames if f[0] > self.last and -.06 <= at-f[0] <= .32]
        if not choices:
            return None
        ref = thumb(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY))
        # 比较归一化视野，忽略时间戳和底部水印。错位、过期均退回子帧。
        def error(item):
            return cv2.mean(cv2.absdiff(ref, item[1]))[0] + 2*abs(at-item[0])
        f = min(choices, key=error)
        if error(f) > 18 or time.monotonic()-f[0] > .4:
            return None
        pixels = f[2].snapshot()
        if pixels is None:
            return None
        self.last = f[0]
        return pixels, round((at-f[0])*1000)

    def capture(self, ch, url):
        # 独立匿名 POSIX 共享内存，无图像文件，进程退出后由系统释放。
        name = '/nvr-'+secrets.token_hex(8)
        fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            _posixshmem.shm_unlink(name)
            self._stream(ch, url, fd)
        finally:
            os.close(fd)

    def _stream(self, ch, url, fd):
        ring = None
        proc = subprocess.Popen([str(BASE/'.hd_reader'), str(fd)], pass_fds=(fd,),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            proc.stdin.write((url+'\n').encode())
            proc.stdin.close()
            anchor = float('inf')
            first = None
            while time.monotonic()-self.request < 8:
                buf = proc.stdout.read(HEADER.size)
                if len(buf) != HEADER.size:
                    break
                w, h, pts, seq = HEADER.unpack(buf)
                if not (1280 <= w <= 4096 and 720 <= h <= 2304 and w*9 == h*16 and not (w%2 or h%2)):
                    raise ValueError(f'unsupported {w}x{h}')
                if ring is None:
                    ring = mmap.mmap(fd, 3*(w*h*3//2 + 8), access=mmap.ACCESS_READ)
                slot = Slot(ring, seq, w, h)
                now = time.monotonic()
                if first is None:
                    first = pts
                    print(f'[E2] ch{ch:02d} {w}x{h}', flush=True)
                # 排除 RTSP 启动缓存。以最小接收偏移估计主码流在本机的时间，避免堆积后拿旧帧。
                anchor = min(anchor, now-pts)
                if now-(pts+anchor) > 1.5:
                    break
                if pts-first >= 2.5:
                    item = pts+anchor, thumb(slot.pixels[:h]), slot
                    with self.lock:
                        self.frames.append(item)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stdin.close()
            with self.lock:
                self.frames.clear()


class MainStreams:
    """仅为有检测请求且在宿主机名单内的通道开流，名单热更新。"""
    def __init__(self):
        self.readers = {}
        self.channels = set()
        self.demand = set()
        self.last_crop = {}
        self.high = .36
        self.url = ''
        self.refresh = 0.

    def reload(self):
        cfg = {}
        for line in (BASE/'.env').read_text().splitlines():
            k, _, v = line.partition('=')
            cfg[k.strip()] = v.strip().strip('"').strip("'")
        channels = {int(ch) for ch in cfg.get('HD_E2_CHANNELS', '').split(',') if ch.strip()}
        if channels:
            host = os.getenv('NVR_RELAY_UPSTREAM') or (BASE/'.rtsp-upstream').read_text().strip()
            user, pw = (quote(cfg[key], safe='') for key in ('NVR_USER', 'NVR_PASS'))
            self.url = f'rtsp://{user}:{pw}@{host}:554/cam/realmonitor?channel='
            self.high = float(cfg.get('DETECT_HIGH', '.36'))
        self.demand = {int(ch) for ch in cfg.get('HD_E2_DEMAND_CHANNELS', '').split(',') if ch.strip()}
        self.channels = channels

    def run(self, ch, reader):
        while ch in self.channels and time.monotonic()-reader.request < 8:
            try:
                reader.capture(ch, self.url+str(ch)+'&subtype=0')
            except Exception as exc:
                print(f'[E2] ch{ch:02d} reader {type(exc).__name__}', flush=True)
            if time.monotonic()-reader.request < 8:
                time.sleep(5)

    def choose(self, ch, sub, at):
        now = time.monotonic()
        if now >= self.refresh:
            self.refresh = now+2
            self.channels = set()
            self.reload()
        if ch not in self.channels:
            return None
        reader = self.readers.get(ch)
        if reader is None or not reader.thread.is_alive():
            reader = self.readers[ch] = Reader()
            reader.thread = threading.Thread(target=self.run, args=(ch, reader), daemon=True)
            reader.thread.start()
        reader.request = now
        return reader.choose(sub, at)
