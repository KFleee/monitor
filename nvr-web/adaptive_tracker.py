"""按视频时间更新的人体追踪。输入为归一化 xyxy，输出为左上角 xywh。"""
from collections import Counter, deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np

from frame_nms import _contained, _distance, iou, same_box
from track_nms import TrackNMS, stream_indices


COAST = .28          # 普通轨迹短时漏检，秒
STILL_COAST = 1.5    # 只在原位置的画面仍与最后命中时一致时延长
OCCLUDED_TTL = .90   # 与实测框冲突的预测框立即隐藏，短时保留 ID
RELINK_WINDOW = .34  # 只在最近几帧允许放宽位置门限
EDGE_MARGIN = .03   # 各边分别按整幅画面的宽、高归一化
BODY_COAST = .50    # 近期多次命中且局部画面仍有支持
EXIT_COAST = .15    # 贴边并向外移动
HISTORY_AGE = .80   # 不跨长时间断流使用历史框
HISTORY_SIZE = 5
SHORT_WINDOW = 3
GATE_SOFT = 5.     # 马氏距离软门限，超出的观测限幅后仍参与更新
GATE_HARD = 6.5    # 马氏距离硬门限，弱观测强偏离按漏检滑行，画面显示预测框
GATED_SNAP = 2     # 硬拒绝连续次数，达到后按重关联吸附实测位置，防止饿死轨迹
GATE_FLOOR = .04   # 门控噪声下限(按体型比例)，避免收敛轨迹把真实位移误判为抖动
SIZE_WINDOW = 4       # 宽高和离群事件各保留最近 4 次，2 FPS 连续采样时首尾相距 1.5 秒
SIZE_GATE = 8.        # 宽高马氏距离门限：对窗口中位数、按测量噪声归一
SIZE_SNAP = 3         # 离群事件数，彼此一致且持续则按尺寸重关联接受
SIZE_EVENT_TTL = 2.0  # 离群事件有效期(秒)，过期不再累计
SIZE_MIN_SPAN = .30   # 离群事件最小持续时长(秒)，短暂碎片不触发尺寸重关联


def prediction_conflict(a, b):
    """仅用于缺少独立实测支持的框。不能据此合并同帧的两个人体检测。"""
    return same_box(a, b) or (iou(a, b) >= .08 and _distance(a, b) <= .85)


def _separate_people(a, b, tracks, now):
    """透视下，远处小框的顶部明显高于前景大框，两者还要分别匹配独立旧轨。"""
    if not tracks:
        return False
    h, k = a[3] - a[1], b[3] - b[1]
    if h > k:
        a, b, h, k = b, a, k, h
    if h >= .65 * k or b[1] - a[1] <= .08 * h:
        return False
    candidates = [t for t in tracks if t.confirmed and not t.occluded
                  and t.hits >= 4 and now - t.last_hit <= .55 and math.isfinite(t.last_det)]
    return any(iou(a, t.box) > .50 and any(v is not t and iou(b, v.box) > .50
                                           for v in candidates)
               for t in candidates)


def _lower_fragment(box, tracks, poses, now):
    """局部框覆盖坐姿人员下肢时，交给独立的全身姿态续轨，不能另建 ID。"""
    for t in tracks:
        if not t.confirmed or t.occluded or t.hits < 5:
            continue
        w, h = t.size
        if (box[3]-box[1] > .72*h or box[2]-box[0] > .95*w
                or not 0 < box[1]-t.state[1] < .48*h
                or abs((box[0]+box[2])*.5-t.state[0]) > .60*w):
            continue
        if any(v is not t and v.confirmed and iou(v.box, box) > .5 for v in tracks):
            continue
        if poses is not None and any(p[4] >= .40 and p[7] > .50 and iou(p, box) > .50
                                     for p in poses):
            continue  # 新人有自己的头部观测
        # 即使下半身与旧框重叠很小，也可以由同帧有头肩支撑的完整骨架确认。
        if poses is not None and any(
                p[4] >= .15 and min(p[7], p[22], p[25]) > .40
                and p[6] < box[1] and iou(t.box, p) > .50 and iou(box, p) > .10
                for p in poses):
            t.lower = box.copy()
        elif (t.lower is None or now - t.last_part > .20 or t.reference is None
              or iou(t.lower, box) < .65):
            continue
        t.last_part = now
        return True
    return False


def _stacked_fragment(box, other):
    """两个框上下相接、宽度方向对齐，不能单凭背景纹理给局部框额外续期。"""
    w, h = box[2]-box[0], box[3]-box[1]
    ow, oh = other[2]-other[0], other[3]-other[1]
    return (.60*h <= oh <= 1.7*h
            and -.25*min(h, oh) < max(box[1], other[1])-min(box[3], other[3]) < .40*min(h, oh)
            and abs(box[0]+box[2]-other[0]-other[2]) < 1.25*max(w, ow))


def relink_pairs(tracks, detections):
    """从未配对的 ID → xyxy 和检测序号 → xyxy 中取双方都唯一的近邻。"""
    candidates = []
    for tid, old in tracks.items():
        for i, box in detections.items():
            if not prediction_conflict(old, box):
                continue
            ratio = (box[2:] - box[:2]) / np.maximum(old[2:] - old[:2], 1e-6)
            if np.any((ratio < .55) | (ratio > 1.8)):
                continue
            candidates.append((tid, i))
    # 一条旧轨旁若同时出现两个候选，也不能靠输入顺序决定谁继承 ID。
    by_track = Counter(tid for tid, _ in candidates)
    by_det = Counter(i for _, i in candidates)
    for tid, i in candidates:
        if by_track[tid] == by_det[i] == 1:
            yield tid, i


@dataclass
class _Observation:
    box: np.ndarray
    score: float
    # 0 只续轨，1 可立即建轨，2/3 要求连续多帧支持
    required: int
    pose_only: bool = False
    partial: bool = False
    upper: bool = False
    detection: np.ndarray | None = None  # NMS 专用，补全/姿态融合前的主检测
    raw: np.ndarray | None = None  # 补全/姿态处理前的原始宽高，供尺寸模块判异常


@dataclass(frozen=True)
class _Hit:
    at: float
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    score: float
    upper: bool


class _BoxWindow:
    """每条轨迹只记可信实测。中位数用于检查新框，不替代当帧坐标。"""
    def __init__(self):
        self.history = deque(maxlen=HISTORY_SIZE)
        self.misses = 0
        self.image = None
        self.matched = False

    def advance(self, now):
        self.misses += 1
        self.matched = False
        while self.history and now - self.history[0].at > HISTORY_AGE:
            self.history.popleft()

    def record(self, track, obs, now):
        self.misses = 0
        if (not track.confirmed or obs.partial or obs.score < .15
                or (obs.pose_only and not obs.upper)):
            return
        x, y, vx, vy = track.state
        w, h = track.size
        self.history.append(_Hit(now, x, y, w, h, vx, vy, obs.score, obs.upper))

    def verify_patch(self, track, gray, gap):
        """普通漏检只预测三帧。原有短时限内再显示，须在当帧重新找到纹理。"""
        if not gap:
            # 同一帧由各轨迹共用，后续帧只读。
            self.image = gray
            return
        if (self.misses <= SHORT_WINDOW or gap > COAST
                or self.image is None or gray is None or self.image.shape != gray.shape
                or track.coast == EXIT_COAST or track.reference is not None):
            return
        # 局部命中只能作为短时图像比较的起点，不能加入长期几何统计。
        h, w = gray.shape
        cx, cy = track.last_center
        dx, dy = .5*track.size
        x, y = max(0, round((cx-dx)*w)), max(0, round((cy-dy)*h))
        r, b = max(0, round((cx+dx)*w)), max(0, round((cy+dy)*h))
        patch = self.image[y:b, x:r]
        if min(patch.shape) < 6 or patch.std() < 8:
            return
        x, y, r, b = np.rint(np.clip(track.box, 0, 1) * (w, h, w, h)).astype(int)
        area = gray[max(0, y-4):b+4, max(0, x-4):r+4]
        if area.shape[0] >= patch.shape[0] and area.shape[1] >= patch.shape[1]:
            self.matched = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max() >= .50
        if not self.matched:
            self.image = None  # 匹配失败后不再通过同一模板重新点亮

    def lower_candidate(self, track, box, now):
        """同步下移、缩小且偏离运动趋势。沿原方向的正常平移直接放行。"""
        past = self.history
        if len(past) < 3 or track.occluded or not track.confirmed:
            return False
        x, y, r, b = box
        cx, cy = (x+r)*.5, (y+b)*.5
        # 在遍历邻近轨迹时先做廉价筛选，再对最多五帧做稳健估计。
        if (b-y > .85*track.size[1] or cy <= track.state[1]
                or abs(cx-track.state[0]) > .85*track.size[0]):
            return False
        h = median(p.h for p in past)
        w = median(p.w for p in past)
        if b-y >= .70*h or r-x > .95*w:
            return False
        px = median(p.x + p.vx*(now-p.at) for p in past)
        py = median(p.y + p.vy*(now-p.at) for p in past)
        # 脚底未动、左右位置稳定的半身框由 _complete_fragment 补全。
        if abs(b-(py+.5*h)) < .12*h and abs(cx-px) <= .26*w:
            return False
        return (abs(cx-px) <= .65*w and .35*h < y-(py-.5*h) < h
                and cy-max(py, track.state[1]) > .20*h)


class _Candidates:
    """按帧隔离可疑框。重复的小框不能投票证明自己是人。"""
    def __init__(self):
        self.frames = deque(maxlen=SHORT_WINDOW)

    def advance(self, now):
        while self.frames and now-self.frames[0][0] > HISTORY_AGE:
            self.frames.popleft()
        self.frames.append((now, []))

    def reject(self, box, tracks, poses, now):
        # 相邻帧仍在同一区域的局部误检可能比原轨活得久。只保留新近的小框，
        # 不引用已经过期的历史人体坐标，也不能让这类框刷新原轨命中时间。
        repeated = any(iou(box, old) >= .65 for ts, frame in self.frames
                       if ts < now for old in frame)
        owner = next((t for t in tracks if t.window.lower_candidate(t, box, now)), None)
        if owner is None and not repeated:
            return False
        if any(t is not owner and t.confirmed and iou(t.box, box) > .35 for t in tracks):
            return False
        if poses is not None and any(p[4] >= .40 and p[7] > .50 and iou(p, box) > .50
                                     for p in poses):
            return False
        # 弯腰时脚底位置基本不变，连续两次独立观测后允许恢复。
        # 腿凳误框的底边越过原脚底，仅凭重复不能恢复。
        if repeated and owner is not None:
            foot = owner.state[1] + .5*owner.size[1]
            if (abs(box[3]-foot) < .12*owner.size[1]
                    and box[2]-box[0] >= .75*owner.size[0]):
                return False
        self.frames[-1][1].append(box.copy())
        return True


def _complete_fragment(box, tracks, dets, poses, now):
    """半身框突然胜过全身框时，优先采用同帧仍支持原范围的观测。"""
    for track in tracks:
        if not track.confirmed or track.occluded:
            continue
        # 帧率下降时，最近完整实测仍在 400 ms 以内且顶部稳定，允许补全一次截断。
        recent_body = (track.window and len(track.window.history) >= 3
                       and now <= track.last_full + .4 + 1e-9
                       and abs(box[1] - (track.state[1] - .5*track.size[1])) < .10*track.size[1])
        if now - track.last_hit > COAST and not recent_body:
            continue
        w, h = track.size
        if box[3]-box[1] >= .74*h or abs((box[0]+box[2])/2 - track.state[0]) > .26*w:
            continue
        prior = track.box
        if box[1] < prior[1]-.08*h or box[3] > prior[3]+.08*h or iou(box, prior) < .20:
            continue
        # 同一片区域另有独立轨迹时，不能把较矮的人扩到邻人的框里。
        if any(t is not track and iou(t.box, box) > .40 for t in tracks):
            continue
        for rows in (dets, poses):
            if rows is None:
                continue
            for row in rows:
                if row[4] >= .15 and .82*h <= row[3]-row[1] <= 1.25*h and iou(prior, row) >= .50:
                    if rows is dets:
                        return np.clip(row[:4], 0, 1).astype(float), False
                    # 姿态框通常偏窄，只取它能证实的纵向范围。
                    box[1::2] = np.clip(row[1:4:2], 0, 1)
                    return box, False
        # 没有完整观测时仅暂时保留高度。持续弯腰或离场后允许框正常收缩。
        if now - track.last_full <= .4 or recent_body:
            box[1::2] = prior[1::2]
            return box, True
    return box, False


def _observations(dets, poses, high, tracks, now, continuity, candidates=None, nms=None):
    """检测框优先，姿态只添补未覆盖的人。弱姿态须有关键点和连续帧佐证。"""
    obs = []
    context = tracks if continuity else ()
    if nms is not None:
        dets = dets[stream_indices(dets, nms)]
    for row in sorted(dets, key=lambda r: -r[4]):
        b = np.clip(row[:4], 0, 1).astype(float)
        score = float(row[4])
        if score < .10 or min(b[2:] - b[:2]) <= 0:
            continue
        if context and _lower_fragment(b, context, poses, now):
            continue
        if candidates is not None and candidates.reject(b, tracks, poses, now):
            continue
        raw = b[2:] - b[:2]
        b, partial = _complete_fragment(b, tracks, dets, poses, now)
        if nms is None and any(same_box(b, o.box) and
                               not _separate_people(b, o.box, context, now) for o in obs):
            continue
        required = (1 if score >= max(high, .55) else 2) if score >= high else 0
        obs.append(_Observation(b, score, required, partial=partial,
                                detection=row if nms else None, raw=raw))
    if poses is None:
        return obs
    for p in sorted(poses, key=lambda r: -r[4]):
        b = np.clip(p[:4], 0, 1).astype(float)
        score = float(p[4])
        if min(b[2:] - b[:2]) <= 0 or score < .15:
            continue
        joints = np.count_nonzero(p[7::3] > .30)
        if joints < 4:
            # 近景贴边时常只剩头肩。三点姿态只允许续上旧轨，不建轨或补全半身。
            if (context and joints == 3 and score >= .55 and max(p[7:20:3]) > .50
                    and max(p[22], p[25]) > .30 and min(b[0], b[1], 1-b[2], 1-b[3]) < EDGE_MARGIN
                    and not any(prediction_conflict(b, o.box) for o in obs)):
                obs.append(_Observation(b, score, 0, pose_only=True, partial=True,
                                        raw=b[2:] - b[:2]))
            continue
        closest = max(obs, key=lambda o: iou(o.box, b), default=None)
        if closest and (iou(closest.box, b) >= .25 or same_box(b, closest.box)):
            # 同一人两路都有观测，沿用主模型几何位置，不另起一条轨迹。
            if closest.pose_only:
                continue
            overlap = iou(closest.box, b)
            # 画面边缘可能仅检出半身。两路同时贴同一条边且局部落在骨架内，
            # 可用骨架补全，但低分主检仍需跨帧确认。
            border = np.array([0., 0., 1., 1.])
            same_edge = np.any((abs(b-border) < .015) & (abs(closest.box-border) < .015))
            # 新入画的人仍可用姿态补全。已有轨迹优先信任稳定主检，排除异常长的骨架。
            keep_main = overlap < .45 and any(
                t.confirmed and t.hits >= 4 and now-t.last_hit <= COAST
                and ((b[3]-b[1] > 1.55*t.size[1] and iou(t.box, closest.box) > .30)
                     or (closest.score >= .55 and iou(t.box, closest.box) > .60))
                for t in context)
            if not keep_main and overlap < .45 and _contained(closest.box, b) and (
                    score >= .60 or (same_edge and overlap >= .30 and score >= .35 and joints >= 6)):
                closest.box = b
            if iou(closest.box, b) >= .40:
                closest.upper = min(p[7], p[22], p[25]) > .40
                if score >= .55 or (score >= .25 and closest.score >= .20):
                    closest.required = 1
                elif not closest.required:
                    closest.required = 2
            continue
        # 有偏移的同人骨架不能在主检测旁开新轨，也不能重新激活旧的预测框。
        if any(prediction_conflict(b, o.box) and not _separate_people(b, o.box, context, now)
               for o in obs):
            continue
        required = 3 if score >= .55 and joints >= 6 else 0
        obs.append(_Observation(b, score, required, True, upper=min(p[7], p[22], p[25]) > .40,
                                raw=b[2:] - b[:2]))
    return obs


class _Track:
    def __init__(self, tid, obs, now, continuity, window=False):
        self.tid = tid
        self.continuity = continuity
        self.size = obs.box[2:] - obs.box[:2]
        self.state = np.r_[obs.box[:2] + .5*self.size, 0., 0.]
        # 刚入画时没有可靠速度，避免前两次框中心的噪声被放大成位移。
        self.cov = np.diag(np.r_[.04*self.size, 1.15*self.size] ** 2)
        self.last_hit = self.last_full = now
        self.last_hint = -math.inf
        self.last_det = -math.inf if obs.pose_only else now
        self.detection = obs.detection
        self.hits = 1
        self.gated = 0
        self.confirmed = obs.required == 1
        self.score = obs.score
        self.anchor = self.state[:2].copy()
        self.last_center = self.anchor
        self.still_since = now
        self.last_strong = now if obs.score >= .40 else -math.inf
        self.still = False
        self.occluded = False
        self.reference = None
        self.recent = deque([now], maxlen=5)
        self.coast = COAST
        self.lower = None
        self.sizes = deque(maxlen=SIZE_WINDOW)
        self.size_events = deque(maxlen=SIZE_WINDOW)
        self.size_consistent_since = None
        self.last_part = -math.inf
        self.partial = obs.partial
        self.window = _BoxWindow() if window else None
        if self.window:
            self.window.record(self, obs, now)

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

    def correct(self, obs, now, *, relink=False):
        """模块化更新：检测框输入 → 中心马氏门控 → 卡尔曼更新 → 尺寸窗口滤波。
        异常观测不执行本帧更新，画面显示卡尔曼预测框；宽高异常由滑动窗口剔除。"""
        size = obs.box[2:] - obs.box[:2]
        innovation = obs.box[:2] + .5*size - self.state[:2]
        sigma = self.size * (.035 + .04 * (1-obs.score) + .025 * obs.pose_only)
        innovation, reject, relink = self._gate_center(
            innovation, size, sigma, obs.score, relink)
        if reject:
            return False
        self.gated = 0
        self.detection = obs.detection
        if relink:
            # 跳变前的速度不再可靠，直接跟到实测位置，避免把跳变外推到下一帧。
            self.state[:2] = obs.box[:2] + .5*size
            self.state[2:] = 0.
            self.cov = np.diag(np.r_[.04*self.size, 1.15*self.size] ** 2)
            innovation = obs.box[:2] + .5*size - self.state[:2]
            # 位置重关联后历史尺寸不再可信（目标或姿态可能已改变），重建窗口。
            self.sizes.clear()
            self.size_events.clear()
            self.size_consistent_since = None
        self.occluded = False
        self.partial = obs.partial
        if not obs.pose_only:
            self.last_det = now
            if not obs.partial:
                self.last_full = now
        elif obs.score < .55 and now - self.last_det < .5:
            # 遮挡时骨架可能只框住上半身。若仍在最近人体框内，只用于续轨；
            # 移出边缘后再带动对应轴，避免全身框和半身框交替跳动。
            partial = size < .80*self.size
            margin = .5 * (self.size - size)
            innovation[partial] -= np.clip(innovation[partial], -margin[partial], margin[partial])
            size[partial] = self.size[partial]
        tau = .20 if obs.pose_only else (.16 if self.hits < 4 else .105)
        alpha = 1 - math.exp(-(now-self.last_hit) / tau)
        if (self.continuity and not relink and self.hits >= 4
                and obs.score < (.55 if obs.pose_only else .30)):
            # 弱观测只有一侧边缘伸缩时，中心与尺寸采用同一更新比例。
            # 两侧同向平移仍由滤波器直接跟随，避免给正常运动增加滞后。
            change = np.abs(size-self.size)
            anchored = np.abs(np.abs(innovation) - change*.5) < .15*np.maximum(size, self.size)
            innovation[anchored & (change > .25*self.size)] *= alpha
        # 急转或突然起步时增大相应轴的过程噪声，静止时更信任先验。
        extra = np.maximum(np.abs(innovation) - 2*sigma, 0)
        # 从静止起步时快速释放已收敛的低速先验。
        if self.still:
            extra = np.maximum(extra, 1.4*np.abs(innovation) - 1.6*sigma)
        self.cov += np.diag(np.r_[extra, 5*extra]**2)
        noise = np.diag(sigma**2)
        gain = np.linalg.solve(self.cov[:2, :2] + noise, self.cov[:2]).T
        self.state += gain @ innovation
        self.cov -= gain @ self.cov[:2]
        # 尺寸滤波模块：滑动窗口剔除异常后平滑，历史只保存融合输出。
        self._update_size(size, obs.raw if obs.raw is not None else size,
                          sigma, alpha, now)
        if obs.score >= .40 and not obs.partial:
            self.last_strong = now
        center = self.state[:2]
        self.last_center = center.copy()
        if now-self.last_hit > COAST or np.max(np.abs(center-self.anchor) / self.size) > .12:
            self.still_since = now
            self.anchor = center.copy()
        self.still = (self.hits >= 5 and now-self.still_since >= .50
                      and now-self.last_strong <= .6)
        self.score = obs.score
        self.last_hit = now
        self.hits += 1
        self.recent.append(now)
        self.confirmed |= bool(obs.required and self.hits >= obs.required)
        if self.window:
            self.window.record(self, obs, now)
        return True

    def _gate_center(self, innovation, size, sigma, score, relink):
        """门控模块：卡尔曼预测框与检测框按马氏距离判断异常。
        异常弱观测直接拒绝，本帧不执行update、画面显示预测框；单边伸缩
        (起身/弯腰)属边缘延伸而非平移跳变，豁免并交给尺寸模块处理。"""
        if relink or self.hits < 4:
            return innovation, False, relink
        gate = self.cov[:2, :2] + np.diag(
            np.maximum(sigma, GATE_FLOOR*self.size)**2)
        d2 = float(innovation @ np.linalg.solve(gate, innovation))
        if d2 <= GATE_SOFT**2:
            return innovation, False, relink
        change = np.abs(size - self.size)
        edge = np.abs(np.abs(innovation) - change*.5) < .15*np.maximum(size, self.size)
        if np.any(edge & (change > .25*self.size)):
            return innovation, False, relink
        if d2 > GATE_HARD**2 and score < .55:
            if self.gated < GATED_SNAP:
                self.gated += 1
                return innovation, True, relink
            # 连续强偏离仍未回归：目标真的移动了，按重关联吸附实测位置。
            return innovation, False, True
        # 限幅跟随：方向保留、幅度封顶，平滑追赶而不过冲。
        return innovation * math.sqrt(GATE_SOFT**2 / d2), False, relink

    def _update_size(self, size, raw, sigma, alpha, now):
        """尺寸滤波模块：以历史N帧融合输出的中位数为预测宽高，补全前的
        原始宽高残差按测量噪声归一成马氏距离判异常抖动。异常帧宽高保持
        不变(不向测量收敛)；离群事件彼此一致且持续超过SIZE_MIN_SPAN时，
        判定为真实尺寸变化(走近/起身/转身)，按尺寸重关联接受并重建窗口。
        窗口每帧追加最新融合输出，递归保证历史宽高都是卡尔曼预测+归一化
        处理的洁净数据。"""
        if len(self.sizes) >= 3:
            med = np.median(np.asarray(self.sizes), axis=0)
            scale = np.maximum(sigma, GATE_FLOOR*self.size)
            if float(np.sum(((raw - med)/scale)**2)) > SIZE_GATE**2:
                # 先让有界队列淘汰最早的观测，避免把第 5 次也计入一致性判断。
                events = self.size_events
                while events and now - events[0][0] > SIZE_EVENT_TTL:
                    events.popleft()
                events.append((now, raw.copy()))
                values = np.asarray([e[1] for e in events])
                if len(events) < SIZE_SNAP or np.max(np.ptp(values, axis=0)/med) >= .15:
                    self.size_consistent_since = None
                    return
                # 15 FPS 下 4 帧只覆盖 0.2 秒。窗口只判断一致性，连续满足
                # 条件的起点独立计时，避免旧观测出队后永远达不到 0.3 秒。
                if self.size_consistent_since is None:
                    self.size_consistent_since = events[0][0]
                if now - self.size_consistent_since >= SIZE_MIN_SPAN:
                    self.size = size.copy()   # 尺寸重关联：接受真实变化
                    self.sizes.clear()
                    self.sizes.append(self.size.copy())
                    self.size_consistent_since = None
                return                      # 异常帧：保持当前滤波宽高稳定
        self.size_consistent_since = None
        self.size += alpha * (size - self.size)
        self.sizes.append(self.size.copy())

    def _motion_limit(self):
        """按最后实测时的运动方向判断离场，不能用漏检后已衰减的速度。"""
        x, y, r, b = self.box
        vx, vy = self.state[2:] / self.size
        borders = ((x, -vx), (y, -vy), (1-r, vx), (1-b, vy))
        if any(d < EDGE_MARGIN and v > .45 for d, v in borders):
            return EXIT_COAST
        if len(self.recent) < 5 or (self.last_hit-self.recent[0] > 1.
                                    and self.last_part < self.last_hit):
            return COAST
        if max(abs(vx), abs(vy)) > 1.5:
            return COAST  # 高速运动时仅靠原地纹理无法可靠预测
        if any(d < EDGE_MARGIN and v > -.15 for d, v in borders):
            return .40
        return BODY_COAST

    def _nearby_patch(self, gray):
        """小幅横移时核验原模板。只修正当前显示位置，不反馈给滤波器或更新模板。"""
        x, y, r, b = self.patch_roi
        h, w = gray.shape
        radius = min(4, (r-x)//4, (b-y)//4, x, y, w-r, h-b)
        if radius < 1:
            return None
        area = gray[y-radius:b+radius, x-radius:r+radius]
        scores = cv2.matchTemplate(area, self.reference, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        if peak < .70 or peak - scores[radius, radius] < .05:
            return None
        shift = np.array([(u-radius)/w, (v-radius)/h])
        center = self.last_center + shift
        return np.concatenate((center - .5*self.size, center + .5*self.size))

    def check_still(self, gray, now, poses):
        """只比较最后命中位置的灰度块。漏检期间不更新参考图或延长命中时间。"""
        if self.last_hit == now and self.continuity:
            self.coast = self._motion_limit()
            if self.coast == EXIT_COAST:
                self.still = False
            elif (self.coast == BODY_COAST and not self.still and poses is not None
                  and gray is not None and now-self.still_since >= .50
                  and now-self.last_strong < 1.5
                  and any(p[4] >= .20 and min(p[7], p[22], p[25]) > .5
                          and iou(self.box, p) >= .65 for p in poses)):
                # 静止且头肩可见，主检置信度下降也可用当前纹理作为参考。
                self.still = True
        if self.still and now > self.last_hit:
            self.state[:2] = self.last_center
            self.state[2:] = 0.
        if gray is None or (not self.still and self.coast <= COAST):
            self.reference = None
            return
        h, w = gray.shape
        if self.last_hit != now and self.reference is None:
            return
        if self.last_hit == now:
            self.patch_roi = np.rint(np.clip(self.box, 0, 1) * (w, h, w, h)).astype(int)
        x, y, r, b = self.patch_roi
        patch = gray[y:b, x:r]
        if self.last_hit == now:
            self.reference = (patch.copy() if min(patch.shape) >= 6 and patch.std() >= 8 else None)
        elif self.reference is not None:
            if patch.shape != self.reference.shape:
                self.reference = None
                return
            diff = np.abs(patch.astype(np.int16) - self.reference)
            if diff.mean() > 12 or (diff > 24).mean() > .12:
                self.still = False
                # 横梁、纸箱容易挡住下半身。上部仍有纹理时只允许短时续显。
                head = diff[:len(diff)//2]
                if (self.coast <= COAST or head.mean() > 12 or (head > 24).mean() > .15
                        or self.reference[:len(head)].std() < 8):
                    if self.coast == BODY_COAST and now-self.last_hit <= .40:
                        shifted = self._nearby_patch(gray)
                        if shifted is not None:
                            return shifted
                    self.reference = None

    def visible_beside(self, other, box, now):
        """轻微交叠时，近期同时出现过的两条成熟轨迹可以短暂共存。"""
        if (not self.continuity or self.reference is None or now-self.last_hit > COAST
                or min(self.hits, other.hits) < 10 or self.partial or other.partial
                or now-self.last_strong > 1.5
                or now-min(self.last_det, other.last_det) > .50):
            return False
        predicted = self.box
        if iou(predicted, box) > .20 or _distance(predicted, box) < .60 or same_box(predicted, box):
            return False
        return sum(now-s <= .60 and s in other.recent for s in self.recent) >= 2

    def support_from_pose(self, poses, now, measured=()):
        """弱姿态只佐证已有框，不建轨、不改变位置，也不刷新最后命中时间。"""
        if poses is None or self.hits < 6 or now == self.last_hit:
            return
        for p in poses:
            if p[4] < .10 or iou(self.box, p) < .60:
                continue
            # 低位小框被隔离后，另一人可能挡住躯干而让完整骨架未能参与匹配。
            # 仅用和原轨高度重合、未被其他实测占用的头肩佐证短时显示。
            if (self.window and self.window.misses > SHORT_WINDOW
                    and now-self.last_hit <= BODY_COAST and p[4] >= .25
                    and min(p[7], p[22], p[25]) > .50 and iou(self.box, p) >= .75
                    and not any(iou(box, p) >= .40 for _, box in measured)):
                self.last_hint = now
                break
            joints = np.count_nonzero(p[7::3] > .30)
            # 正常姿态已经参加一对一关联，不能再给邻近的第二条轨迹续期。
            if p[4] >= .55 or (p[4] >= .15 and joints >= 4):
                continue
            if joints >= 4 or (p[4] >= .15 and joints >= 2 and np.count_nonzero(p[7::3] > .15) >= 6):
                self.last_hint = now
                break

    @property
    def visibility(self):
        if self.occluded:
            return 0.
        if self.hits < 2:
            return .08
        if self.coast == EXIT_COAST:
            return EXIT_COAST
        if self.still and self.reference is not None:
            return STILL_COAST
        if self.reference is not None and self.last_part >= self.last_hit:
            # 完整骨架消失后还有位置一致的局部实测，仍须有独立纹理支持。
            return min(STILL_COAST, max(BODY_COAST, self.last_part-self.last_hit + COAST))
        if (self.window and self.window.misses > SHORT_WINDOW and self.reference is None
                and self.last_hint < self.last_hit):
            return COAST if self.window.matched else 0.
        # 弱姿态和灰度都有支持时，允许一个额外的采样间隔。
        grace = .07 if self.coast == BODY_COAST and self.reference is not None else 0.
        supported = min(.80, self.last_hint - self.last_hit + COAST + grace)
        return max(.50 if self.still else COAST, supported,
                   self.coast if self.reference is not None else 0.)

    @property
    def lifetime(self):
        if not self.confirmed:
            return .38
        return OCCLUDED_TTL if self.occluded else max(.60, self.visibility)


class AdaptiveTracker:
    """两阶段关联，自适应卡尔曼滤波；时间单位为毫秒，帧间隔可变。"""
    def __init__(self, high=.40, *, continuity=True, window=False,
                 adaptive_nms=False, nms_frames=5):
        self.high = high
        self.continuity = continuity
        self.window = bool(continuity and window)
        self.candidates = _Candidates() if self.window else None
        self.nms = TrackNMS(nms_frames) if adaptive_nms else None
        self.tracks = []
        self._next_id = 1
        self._time = None

    @staticmethod
    def _match(tracks, observations, used, now, *, strong=False, gated=None):
        """按几何相似度一对一关联。每帧每条轨迹只能被修正一次。
        门控拒绝的观测记入 gated：本帧不再建新轨或重关联，避免抖动闪现新 ID。"""
        if not tracks or not observations:
            return
        pairs = []
        for t in tracks:
            if t.last_hit == now:
                continue
            box = t.box
            for i, o in observations.items():
                if i in used:
                    continue
                if t.occluded and (o.pose_only or not o.required):
                    continue  # 旧框须由主检测重新证实，避免姿态把正在续显的当前 ID 挤掉
                overlap = iou(box, o.box)
                if o.partial and o.pose_only:
                    if (not t.confirmed or t.hits < 5 or overlap < .50
                            or now-t.last_hit > BODY_COAST or t.coast == EXIT_COAST
                            or min(box[0], box[1], 1-box[2], 1-box[3]) >= EDGE_MARGIN):
                        continue
                if o.pose_only and not t.confirmed and not o.required:
                    # 中等姿态可确认已有多帧支持的主检测候选，不能累积纯姿态命中。
                    if t.hits < 2 or now-t.last_det > .20 or o.score < .32 or overlap < .50:
                        continue
                if now-t.last_hit > .60 and overlap < .45:
                    continue
                distance = _distance(box, o.box)
                if overlap < .20 and distance > (.55 if strong else .38):
                    continue
                quality = overlap - .25*distance - .20*(now-t.last_hit)
                pairs.append((quality, t, i))
        for _, t, i in sorted(pairs, key=lambda x: -x[0]):
            if t.last_hit != now and i not in used:
                o = observations[i]
                if o.pose_only and not o.required and not t.confirmed:
                    t.confirmed = True  # 已通过上面的跨帧主检测校验
                if t.correct(o, now):
                    used.add(i)
                elif gated is not None:
                    gated.add(i)

    def update(self, dets, ts_ms, poses=None, gray=None):
        now = ts_ms / 1000
        if self._time is not None and now <= self._time:
            return None  # 乱序/重复结果不能推进或回退滤波器
        dt = now - self._time if self._time is not None else 0.
        self._time = now
        if self.nms:
            self.nms.begin(ts_ms)
        if self.candidates is not None:
            self.candidates.advance(now)
        self.tracks = [t for t in self.tracks if now-t.last_hit <= t.lifetime]
        established, tentative_poses = [], []
        for t in self.tracks:
            if t.window:
                t.window.advance(now)
            t.predict(dt, now)
            if t.confirmed or math.isfinite(t.last_det):
                established.append(t)
            else:
                tentative_poses.append(t)

        observations = _observations(dets, poses, self.high, self.tracks, now,
                                     self.continuity, self.candidates, self.nms)
        used = set()
        gated = set()
        # 先分配有主检测支持的位置，再尝试重关联，避免偏移姿态抢占旧 ID。
        high, low, skeletons = {}, {}, {}
        for i, o in enumerate(observations):
            if o.pose_only:
                skeletons[i] = o
            elif o.score >= self.high or o.required == 1:
                # 姿态已证实的主检测优先于仅可续轨的局部框，避免后者抢到旧 ID。
                high[i] = o
            else:
                low[i] = o
        self._match(established, high, used, now, strong=True, gated=gated)
        self._match(established, low, used, now, gated=gated)
        recent = {t: t.box for t in established
                  if t.confirmed and 0 < now-t.last_hit <= RELINK_WINDOW}
        unmatched = {i: o.box for i, o in enumerate(observations)
                     if i not in used and i not in gated
                     and not o.pose_only and o.required}
        for t, i in relink_pairs(recent, unmatched):
            t.correct(observations[i], now, relink=True)
            used.add(i)
        # 尚未确认的纯姿态候选最后分配，即使位置更近也不能截走已确认的 ID。
        self._match(tentative_poses, high, used, now, strong=True, gated=gated)
        self._match(tentative_poses, low, used, now, gated=gated)
        self._match(established, skeletons, used, now, gated=gated)
        self._match(tentative_poses, skeletons, used, now, gated=gated)

        # 局部复检每五帧才有一次，检测候选等待下一次佐证。纯姿态候选须连续。
        self.tracks = [t for t in self.tracks if t.confirmed or t.last_hit == now
                       or now-t.last_det <= .38]
        for i, o in enumerate(observations):
            if i in used or i in gated or not o.required:
                continue
            if o.pose_only and any(t.confirmed and prediction_conflict(t.box, o.box)
                                   for t in self.tracks):
                continue
            self.tracks.append(_Track(self._next_id, o, now, self.continuity, self.window))
            self._next_id += 1

        measured, kept, result = [], [], []
        raw = {t.tid: t.detection for t in self.tracks
               if t.last_det == now and t.detection is not None} if self.nms else {}
        context = self.tracks if self.continuity else ()
        def duplicate(tid, box, oid, other):
            conflict = same_box(box, other)
            if tid in raw and oid in raw:
                conflict = self.nms.duplicate(raw[tid], raw[oid], ids=(tid, oid),
                                              geometric=conflict)
            return conflict and not _separate_people(box, other, context, now)

        for t in sorted(self.tracks, key=lambda t: (t.last_det != now, -t.last_hit, -t.hits)):
            gap = now - t.last_hit
            if t.occluded:
                continue
            # 先按预测位置找冲突，再核对当帧纹理。静止判定会将位置重置到上次命中点。
            conflicts = [(other, box) for other, box in measured
                         if prediction_conflict(t.box, box)
                         and not _separate_people(t.box, box, context, now)] if gap else ()
            if conflicts and not self.continuity:
                t.occluded = True
                continue
            shifted = t.check_still(gray, now, poses)
            if t.window:
                t.window.verify_patch(t, gray, gap)
            if conflicts and not all(t.visible_beside(other, box, now) for other, box in conflicts):
                # 遮挡解除后须重新命中才能显示。
                t.occluded = True
                continue
            t.support_from_pose(poses, now, measured)
            if (gap > COAST and not t.still and t.coast > COAST
                    and any(_stacked_fragment(t.box, other) for _, other in measured)):
                t.reference = None
            if not t.confirmed or gap > t.visibility:
                continue
            box = np.clip(t.box if shifted is None else shifted, 0, 1)
            x, y, r, b = box
            if x >= r or y >= b or any(duplicate(t.tid, box, oid, other) for oid, other in kept):
                continue
            kept.append((t.tid, box))
            if not gap:
                measured.append((t, box))
            result.append((t.tid, float(x), float(y), float(r-x), float(b-y), t.score))
        if self.nms:
            self.nms.record(raw)
        return result


def merge_detail(dets, detail, roi, poses=None, tracks=()):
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
        if match is not None and (iou(match, mapped) > .25 or same_box(match, mapped)):
            if match[4] < .35 and mapped[4] >= .55:
                match[4] = mapped[4]
        elif (mapped[4] >= .75
              or any(t.confirmed and iou(mapped, t.box) > .40 for t in tracks)
              or (poses is not None and any(iou(mapped, p) >= .25 for p in poses))):
            # 放大后背景物品也可能像人，孤立的局部候选须有较强证据。
            rows.append(mapped)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)
