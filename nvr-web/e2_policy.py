"""高清 E2 按需复检。容器提供近期确认轨迹，主机用本次高清全图判断。"""
import struct

import numpy as np

from frame_nms import iou, same_box

REASONS = ('skip', 'weak', 'small', 'lost', 'timer')
MAX_HINTS = 64
HINT = struct.Struct('!4f')
GAP = 4.0


class RecentTracks:
    """只保存实际命中的已确认轨迹。保留一次中间子帧漏检，断流重置。"""
    def __init__(self):
        self.latest = {}

    def update(self, tracks, clock_ms):
        self.latest = {key: item for key, item in self.latest.items()
                       if 0 <= clock_ms-item[0] <= 1200}
        for t in tracks:
            if t.confirmed and t.last_hit == clock_ms/1000:
                self.latest[t.tid] = (clock_ms, tuple(t.box))

    def boxes(self, clock_ms):
        recent = sorted(self.latest.values(), reverse=True)
        return [box for hit, box in recent if 0 < clock_ms-hit <= 1200][:MAX_HINTS]


def decide(main, hints, high, elapsed):
    """返回主触发原因和参与选窗的目标。提示只定位窗口，不能新增检测框。"""
    # 每个全图候选最多解释一条历史轨迹，避免两人交叠时漏掉丢失的那位。
    pairs = []
    for i, box in enumerate(hints):
        for j, row in enumerate(main):
            overlap = iou(box, row)
            if overlap >= .25 or same_box(box, row):
                pairs.append((overlap, i, j))
    missing, used = set(range(len(hints))), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i in missing and j not in used:
            missing.remove(i)
            used.add(j)
    weak = (main[:, 4] >= .10) & (main[:, 4] < high)
    small = (main[:, 3]-main[:, 1])*360 < 64
    targets = main[weak | small]
    if missing:
        lost = np.array([(*hints[i], 0.) for i in sorted(missing)], np.float32)
        return 'lost', np.concatenate((targets, lost))
    if len(targets):
        return ('weak' if weak.any() else 'small'), targets
    # 给 1 Hz 的高清请求留出 100 ms 抖动余量。
    return ('timer' if elapsed >= GAP-.1 else 'skip'), main
