"""原生推理调度。每个模型只有一个消费线程，视频源并发提交。"""
import threading
import time
from collections import OrderedDict


class NativeFrameQueue:
    """每个连接、通道、任务类别只排一张待推理帧。"""

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self.skipped = 0
        self._cv = threading.Condition()
        self._main = OrderedDict()
        self._aux = OrderedDict()

    def put(self, conn, ch, ts, frame, *, auxiliary=False):
        pending = self._aux if auxiliary else self._main
        key = (conn, ch)
        with self._cv:
            if key in pending:
                self.skipped += 1
                if pending[key][0] >= ts:
                    return
                # 替换画面时保留原排位，繁忙通道不能挤掉低帧率通道的轮次。
            elif len(self._main) + len(self._aux) >= self.maxsize:
                self.skipped += 1
                if not self._aux:
                    return
                self._aux.popitem(last=False)
            # 仅计本机排队时间，容器的 ts 用于同帧匹配，不跨机器比较时钟。
            # 辅助结果的融合窗口为 55ms。主检超过约四个 15fps 帧间隔也跳过。
            deadline = time.monotonic() + (.055 if auxiliary else .250)
            pending[key] = (ts, frame, deadline)
            self._cv.notify()

    def get(self):
        with self._cv:
            while True:
                while not self._main and not self._aux:
                    self._cv.wait()
                (conn, ch), (ts, frame, deadline) = (self._main or self._aux).popitem(last=False)
                if time.monotonic() <= deadline:
                    return conn, ch, ts, frame
                self.skipped += 1

    def disconnect(self, conn):
        with self._cv:
            for pending in (self._main, self._aux):
                for key in list(pending):
                    if key[0] is conn:
                        del pending[key]
