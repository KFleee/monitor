"""视频流专用的轨迹去重，只能从单帧 NMS 的结果中进一步筛选。"""
from collections import deque
import math

from frame_nms import _distance, _offset, _perspective_pair, frame_nms_indices, iou, same_box


def stream_indices(rows, history):
    """先执行与图片预标注相同的纯单帧算法，再让历史只处理留下的候选。"""
    indices = frame_nms_indices(rows)
    if len(indices) < 2 or len(history.frames) < 2:
        return indices
    return history.filter_candidates(rows, indices)


class TrackNMS:
    """N 个已处理检测帧，每帧仅保存主检实际命中的 ID → xyxy+score。

    候选阶段在关联前寻找各自的历史 ID，输出阶段直接使用关联得到的 ID。
    空帧占窗口，预测和姿态都不能给两个人独立存在的证据续期。
    """
    def __init__(self, size=5):
        if not 3 <= size <= 30:
            raise ValueError("TRACK_NMS_FRAMES 需在 3 到 30 之间")
        self.frames = deque(maxlen=size)
        self.last_ms = None

    def begin(self, ts_ms):
        if ts_ms is not None and self.last_ms is not None:
            if ts_ms <= self.last_ms:
                return False
            if ts_ms - self.last_ms > 1500:
                self.frames.clear()
        self.last_ms = ts_ms
        return True

    def record(self, measured):
        # 存副本，避免追踪器外推、姿态补全或调用方复用缓冲区修改历史。
        self.frames.append({tid: tuple(map(float, row[:5])) for tid, row in measured.items()})

    def _owners(self, a, b):
        """按最大总 IoU 一对一匹配。追上静止行人时两个框的单独最近邻可能相同。"""
        frame = self.frames[-1]
        if len(frame) < 2:
            return None, None
        # 每个候选只需前两名，避免在密集画面枚举全部 ID 对。
        def top_two(box):
            scores = [(iou(prior, box), tid) for tid, prior in frame.items()]
            return sorted(scores, reverse=True)[:2]

        left, right = top_two(a), top_two(b)
        _, i, j = max(((x+y, i, j) for x, i in left for y, j in right
                       if i != j and min(x, y) >= .30), default=(0, None, None))
        return i, j

    def _split_body(self, a, b):
        """最近完整的人体突然被模型拆成两块。要求合并范围与同一旧 ID 多次吻合。"""
        if min(a[4], b[4]) > .50 or max(a[4], b[4]) < .60 or abs(a[4]-b[4]) < .15:
            return False
        union = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        owner, count = None, 0
        for frame in reversed(self.frames):
            for tid, prior in frame.items():
                if iou(prior, union) >= .78 and prior[4] >= .40:
                    if owner is not None and owner != tid:
                        return False
                    owner = tid
                    count += 1
        if (count < 2 or owner not in self.frames[-1]
                or iou(self.frames[-1][owner], union) < .50):
            return False
        return not any(tid != owner and max(iou(prior, a), iou(prior, b)) > .40
                       for frame in self.frames for tid, prior in frame.items())

    def duplicate(self, a, b, *, ids=None, geometric=None):
        """True 时抑制低优先级框。ids 仅提供给当前帧双实测的轨迹对。"""
        if len(self.frames) < 2 or not self.frames[-1]:
            return False
        conflict = same_box(a, b) if geometric is None else geometric
        if not conflict and (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]):
            return False
        overlap = iou(a, b)
        # 补全后才产生的冲突不能用两个原始碎片的透视差豁免。
        if conflict and same_box(a, b) and _perspective_pair(a, b):
            return False
        # 候选阶段不放宽对预测框的限制；只为两个独立的实测候选寻找证据。
        if ids is None:
            if not conflict:
                return overlap >= .18 and self._split_body(a, b)
            ids = self._owners(a, b)
        elif not conflict and overlap < .35:
            return False
        i, j = ids
        if i is None or j is None or i == j:
            return conflict
        frames = [f for f in self.frames if i in f and j in f]
        if len(frames) < 2:
            return conflict
        history = [_offset(f[i], f[j]) for f in frames]
        dx, dy = _offset(a, b)
        distances = [math.hypot(x, y) for x, y in history]
        # 分开 → 逐渐靠近，或刚交叉。单次跳变、同一人持续双框不能自行获得豁免。
        peak = max(distances[:-1])
        if (peak >= .52 and distances[-1] < peak - .07
                and min(distances[-1], math.hypot(dx, dy)) < peak - .16):
            return False
        # 轨迹级：连续同位置、相对偏移很小且同向移动的两个 ID，只显示优先轨。
        # 长期并排、静止与前后站立不能仅凭速度相似合并。
        if not conflict and len(history) >= 3 and max(distances) <= .43:
            if (min(a[4], b[4]) <= .55
                    and all(math.hypot(x-dx, y-dy) < .09 for x, y in history)
                    and all(_distance(box, frames[0][tid]) > .18 for box, tid in ((a, i), (b, j)))):
                return True
        return conflict

    def filter_candidates(self, rows, indices):
        """仅遍历单帧输出的行号，绝不从历史补回已删除的框。"""
        kept = []
        for idx in sorted(indices, key=lambda i: -rows[i][4]):
            if not any(self.duplicate(rows[idx], rows[k]) for k in kept):
                kept.append(idx)
        return sorted(kept)
