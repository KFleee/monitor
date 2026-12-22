"""按视频时间更新的人体追踪。输入为归一化 xyxy，输出为左上角 xywh。"""
from dataclasses import dataclass
import math

import numpy as np


def iou(a, b):
    x = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - x*y)
    return x*y / union if union > 1e-9 else 0.


def _distance(a, b):
    """横、纵位移分别用框宽、框高归一化，避免并排站立时串轨。"""
    dx = (a[0] + a[2] - b[0] - b[2]) / max(1e-6, a[2]-a[0] + b[2]-b[0])
    dy = (a[1] + a[3] - b[1] - b[3]) / max(1e-6, a[3]-a[1] + b[3]-b[1])
    return math.hypot(dx, dy)


def _same(a, b):
    return iou(a, b) > .55 or _distance(a, b) < .22


@dataclass
class _Observation:
    box: np.ndarray
    score: float
    # 0 只续轨，1 可立即建轨，2/3 要求连续多帧支持
    required: int
    pose_only: bool = False


def _observations(dets, poses, high):
    """检测框优先，姿态只添补未覆盖的人。弱姿态须有关键点和连续帧佐证。"""
    obs = []
    for row in sorted(dets, key=lambda r: -r[4]):
        b = np.clip(row[:4], 0, 1).astype(float)
        score = float(row[4])
        if score < .10 or min(b[2:] - b[:2]) <= 0 or any(_same(b, o.box) for o in obs):
            continue
        required = (1 if score >= max(high, .55) else 2) if score >= high else 0
        obs.append(_Observation(b, score, required))
    if poses is None:
        return obs
    for p in sorted(poses, key=lambda r: -r[4]):
        b = np.clip(p[:4], 0, 1).astype(float)
        score = float(p[4])
        if min(b[2:] - b[:2]) <= 0 or score < .15:
            continue
        joints = np.count_nonzero(p[7::3] > .30)
        if score < .55 and joints < 4:
            continue
        closest = max(obs, key=lambda o: iou(o.box, b), default=None)
        if closest and iou(closest.box, b) >= .25:
            # 同一人两路都有观测，沿用主模型几何位置，不另起一条轨迹。
            if not closest.pose_only and iou(closest.box, b) >= .40:
                if score >= .55 or (score >= .25 and closest.score >= .20):
                    closest.required = 1
                elif not closest.required:
                    closest.required = 2
            continue
        if score >= .55:
            required = 2
        elif score >= .32 or (score >= .20 and joints >= 8):
            required = 3
        else:
            required = 0
        obs.append(_Observation(b, score, required, True))
    return obs


class _Track:
    def __init__(self, tid, obs, now):
        self.tid = tid
        self.size = obs.box[2:] - obs.box[:2]
        self.state = np.r_[obs.box[:2] + .5*self.size, 0., 0.]
        self.cov = np.diag(np.r_[.06*self.size, 1.5*self.size] ** 2)
        self.last_hit = now
        self.last_det = -math.inf if obs.pose_only else now
        self.hits = 1
        self.confirmed = obs.required == 1
        self.score = obs.score

    @property
    def box(self):
        center = self.state[:2]
        return np.concatenate((center - .5*self.size, center + .5*self.size))

    def predict(self, dt, now):
        # 中心位置、速度的匀速先验。漏检时逐步制动，避免用旧速度持续漂移。
        decay = math.exp(-max(0, now - self.last_hit - dt) / .14)
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt * decay
        f[2, 2] = f[3, 3] = decay
        g = np.vstack((np.eye(2) * (.5 * dt**2), np.eye(2) * dt))
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + (g * (1.4*self.size)**2) @ g.T

    def correct(self, obs, now):
        size = obs.box[2:] - obs.box[:2]
        innovation = obs.box[:2] + .5*size - self.state[:2]
        if not obs.pose_only:
            self.last_det = now
        elif obs.score < .55 and now - self.last_det < .5:
            # 遮挡时骨架可能只框住上半身。若仍在最近人体框内，只用于续轨；
            # 移出边缘后再带动对应轴，避免全身框和半身框交替跳动。
            partial = size < .80*self.size
            margin = .5 * (self.size - size)
            innovation[partial] -= np.clip(innovation[partial], -margin[partial], margin[partial])
            size[partial] = self.size[partial]
        # 急转或突然起步时增大相应轴的过程噪声，静止时更信任先验。
        sigma = self.size * (.035 + .04 * (1-obs.score) + .025 * obs.pose_only)
        extra = np.maximum(np.abs(innovation) - 2*sigma, 0)
        self.cov += np.diag(np.r_[extra, 5*extra]**2)
        noise = np.diag(sigma**2)
        gain = np.linalg.solve(self.cov[:2, :2] + noise, self.cov[:2]).T
        self.state += gain @ innovation
        self.cov -= gain @ self.cov[:2]
        # 尺寸单独平滑，弯腰引起的宽高变化不作为速度外推。
        alpha = 1 - math.exp(-(now-self.last_hit) / (.20 if obs.pose_only else .105))
        self.size += alpha * (size - self.size)
        self.score = obs.score
        self.last_hit = now
        self.hits += 1
        self.confirmed |= bool(obs.required and self.hits >= obs.required)


class AdaptiveTracker:
    """两阶段关联，自适应卡尔曼滤波；时间单位为毫秒，帧间隔可变。"""
    def __init__(self, high=.40):
        self.high = high
        self.tracks = []
        self._next_id = 1
        self._time = None

    def update(self, dets, ts_ms, poses=None):
        now = ts_ms / 1000
        if self._time is not None and now <= self._time:
            return None  # 乱序/重复结果不能推进或回退滤波器
        dt = now - self._time if self._time is not None else 0.
        self._time = now
        self.tracks = [t for t in self.tracks if now-t.last_hit <= (.60 if t.confirmed else .38)]
        for t in self.tracks:
            t.predict(dt, now)

        observations = _observations(dets, poses, self.high)
        used = set()
        # 强观测优先，弱观测可延续遮挡中的成熟轨迹；只允许一对一匹配。
        for strong in (True, False):
            pairs = []
            for t in self.tracks:
                if t.last_hit == now:
                    continue
                box = t.box
                for i, o in enumerate(observations):
                    if i in used or (o.score >= self.high and not o.pose_only) != strong:
                        continue
                    overlap = iou(box, o.box)
                    distance = _distance(box, o.box)
                    if overlap < .20 and distance > (.55 if strong else .38):
                        continue
                    quality = overlap - .25*distance - .20*(now-t.last_hit)
                    pairs.append((quality, t, i))
            for _, t, i in sorted(pairs, key=lambda x: -x[0]):
                if t.last_hit != now and i not in used:
                    t.correct(observations[i], now)
                    used.add(i)

        # 局部复检每五帧才有一次，检测候选等待下一次佐证。纯姿态候选须连续。
        self.tracks = [t for t in self.tracks if t.confirmed or t.last_hit == now
                       or now-t.last_det <= .38]
        for i, o in enumerate(observations):
            if i not in used and o.required:
                self.tracks.append(_Track(self._next_id, o, now))
                self._next_id += 1

        kept, result = [], []
        for t in sorted(self.tracks, key=lambda t: (-t.last_hit, -t.hits)):
            # 短暂遮挡只展示成熟轨迹，超出显示期仍短时保留 ID 等待重关联。
            gap = now - t.last_hit
            if not t.confirmed or gap > (.28 if t.hits >= 2 or t.score >= .55 else .08):
                continue
            box = np.clip(t.box, 0, 1)
            x, y, r, b = box
            if x >= r or y >= b or any(_same(box, other) for other in kept):
                continue
            kept.append(box)
            result.append((t.tid, float(x), float(y), float(r-x), float(b-y), t.score))
        return result


def merge_detail(dets, detail, roi):
    """局部复检框还原至全图；剔除被裁剪边缘切断的框和跨来源重复。"""
    if detail is None or not len(detail):
        return dets
    x, y, r, b = roi
    rows = list(dets.copy())
    for sub in detail:
        if sub[4] < .25 or min(sub[:2]) <= .012 or max(sub[2:4]) >= .988:
            continue
        mapped = sub.copy()
        mapped[:4] = sub[:4] * (r-x, b-y, r-x, b-y) + (x, y, x, y)
        match = max(rows, key=lambda row: iou(row, mapped), default=None)
        if match is not None and iou(match, mapped) > .25:
            if match[4] < .35 and mapped[4] >= .55:
                match[4] = mapped[4]
        else:
            rows.append(mapped)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)
