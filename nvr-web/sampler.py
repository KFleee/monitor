#!/usr/bin/env python3
"""
训练数据采样器: 为俯视视角人体检测微调收集样本(三源策略)
- pos    有确认轨迹时定时抽帧, 并写入当前轨迹的 YOLO 格式预标注(同名 .txt, 需人工校验)
- motion 帧差检出运动但无轨迹覆盖时抽帧 —— 漏检候选(模型没看见但画面有动静),
         不写预标注(避免空标签把漏检固化成"背景"), 必须人工复核补标
- neg    无轨迹且无运动时低频抽帧 —— 背景/负样本, 人工确认为空后使用

输出(容器内默认 /app/dataset, compose 挂载到宿主机 ./dataset):
  {pos,motion,neg}/chNN_yyyymmdd_HHMMSS_mmm.jpg  (检测分辨率原始 JPEG)

防膨胀四道闸: neg 整帧缩略图去重(空景不重复采) + pos 按轨迹区域去重
(人在原地不动不重复采, 与人在画面中的占比无关 —— 俯视小目标也能感知动作) +
motion 靠 30s 冷却限速 + 每通道总量上限(SAMPLE_MAX_PER_CHANNEL, pos+motion 合计,
采满自动停) + 负样本上限(SAMPLE_NEG_MAX_PER_CH) + 全局总量上限(SAMPLE_MAX_TOTAL).
"""
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

# 容器内系统时区是 UTC, 但业务时间(文件名/日配额结算/时段窗口)必须用北京时间,
# 否则 "凌晨3-4点" 的窗口会落到错误的钟点(UTC 3-4 = 北京 11-12)
try:
    from zoneinfo import ZoneInfo
    _BJ = ZoneInfo("Asia/Shanghai")
except Exception:                      # tzdata 缺失时退化为系统时区并告警
    _BJ = None
    print("[sampler] 警告: 时区数据不可用, 时间语义退化为系统时区(UTC)", flush=True)

_JPEG_Q = 85          # 标注用, 质量 85 足够看清小目标
_THUMB = 24           # neg 整帧去重缩略图边长
_POS_THUMB = 32       # pos 轨迹区域去重缩略图边长
_DEDUP_DIFF = 5.0     # neg 整帧均值差阈值(0-255), 低于视为同一画面
_POS_CHANGE = 15      # pos 区域内单元差异超过此值(0-255)视为"变了"
_POS_CHANGE_FRAC = 0.01   # pos 区域"变了"的单元占比 ≥1% 才算有动作(静止时噪声≈0.1%)


class Sampler:
    """observe() 由检测管线逐帧调用(多线程), 内部自限速, 保存耗时毫秒级不阻塞推理."""

    def __init__(self):
        self.enabled = os.environ.get("SAMPLE_ENABLE", "0") in ("1", "true", "yes")
        if not self.enabled:
            return
        self.root = os.environ.get(
            "SAMPLE_DIR",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"))
        self.pos_interval = float(os.environ.get("SAMPLE_POS_INTERVAL", "10"))
        self.motion_cooldown = float(os.environ.get("SAMPLE_MOTION_COOLDOWN", "30"))
        self.neg_interval = float(os.environ.get("SAMPLE_NEG_INTERVAL", "600"))
        self.max_per_ch = int(os.environ.get("SAMPLE_MAX_PER_CHANNEL", "300"))
        self.neg_max_per_ch = int(os.environ.get("SAMPLE_NEG_MAX_PER_CH", "30"))
        self.max_per_day = int(os.environ.get("SAMPLE_MAX_PER_DAY", "150"))
        self.max_total = int(os.environ.get("SAMPLE_MAX_TOTAL", "30000"))
        # 通道采样时段限制: SAMPLE_TIME_WINDOWS="5:3-4,8:0-6" 表示 ch05 仅 3-4 点、
        # ch08 仅 0-6 点采集(本地时间, 闭区间), 其余通道不受限
        self._hour_windows: dict[int, set] = {}
        for part in os.environ.get("SAMPLE_TIME_WINDOWS", "").split(","):
            part = part.strip()
            if ":" in part and "-" in part:
                try:
                    ch_s, rng = part.split(":")
                    lo, hi = rng.split("-")
                    self._hour_windows[int(ch_s)] = set(range(int(lo), int(hi) + 1))
                except ValueError:
                    print(f"[sampler] SAMPLE_TIME_WINDOWS 格式错误: {part}", flush=True)
        # 仅采集指定通道: SAMPLE_CHANNELS="5,9"; 空=全部(还受 DETECT_CHANNELS 限制)
        _sc = os.environ.get("SAMPLE_CHANNELS", "").strip()
        self.only_channels = ({int(c) for c in _sc.split(",") if c.strip()}
                              if _sc else None)
        # HD 主码流采集: SAMPLE_HD=1 时, 保存瞬间用宿主机 ffmpeg 持续刷新的关键帧
        # (.hd/chXX.jpg, 主码流分辨率)替换子码流帧; 文件过期/缺失自动回退子码流帧
        self.hd_channels: set = set()
        self.hd_stale_sec = float(os.environ.get("SAMPLE_HD_STALE_SEC", "10"))
        if os.environ.get("SAMPLE_HD", "0") in ("1", "true", "yes"):
            self.hd_channels = {int(c) for c in
                                os.environ.get("SAMPLE_HD_CHANNELS", "").split(",")
                                if c.strip()}
        self._dirs: dict[str, str] = {}
        self._st: dict[int, dict] = {}   # ch -> 各源上次保存时刻/当日计数/缩略图
        self._total = 0
        self._paused = False
        self._stat = {"pos": 0, "motion": 0, "neg": 0}
        self._stat_t = time.time()
        self.lock = threading.Lock()
        try:
            for s in self._stat:
                d = os.path.join(self.root, s)
                os.makedirs(d, exist_ok=True)
                self._dirs[s] = d
        except OSError as e:
            print(f"[sampler] 输出目录不可写, 采集关闭: {e}", flush=True)
            self.enabled = False
            return
        print(f"[sampler] 数据采集开启: {self.root} | pos间隔={self.pos_interval:.0f}s "
              f"motion冷却={self.motion_cooldown:.0f}s neg间隔={self.neg_interval:.0f}s | "
              f"每通道上限{self.max_per_ch}(pos+motion)/{self.neg_max_per_ch}(neg) "
              f"日限{self.max_per_day} 总量{self.max_total}"
              + (f" | 时段限制: {os.environ.get('SAMPLE_TIME_WINDOWS')}"
                 if self._hour_windows else ""), flush=True)

    def accepts(self, ch: int, now: float) -> bool:
        """在计算帧差前排除暂停、未配置和不在采样时段的通道。"""
        if not self.enabled or self._paused:
            return False
        if self.only_channels is not None and ch not in self.only_channels:
            return False
        win = self._hour_windows.get(ch)
        return win is None or datetime.fromtimestamp(now, _BJ).hour in win

    # ---- detector 管线逐帧调用(frame=检测分辨率原图, tracks=归一化xywh轨迹,
    #      motion=帧差运动区域[像素xyxy], 可为空) ----
    def observe(self, ch: int, frame, tracks: list, motion: list):
        now = time.time()
        if not self.accepts(ch, now):
            return
        with self.lock:
            try:
                self._observe(ch, frame, tracks, motion, now)
            except Exception as e:
                print(f"[sampler] ch{ch} 保存失败: {e}", flush=True)

    def _observe(self, ch, frame, tracks, motion, now):
        # 全部时间语义用北京时间(容器系统时区是UTC, 不改会算错时段/日界/文件名)
        now_bj = datetime.fromtimestamp(now, _BJ) if _BJ else datetime.fromtimestamp(now)
        st = self._st.get(ch)
        if st is None:
            st = self._st[ch] = {"pos": 0.0, "motion": 0.0, "neg": 0.0,
                                 "thumb": None, "pthumb": None, "day": -1,
                                 "n": 0, "pm": 0, "ng": 0, "capped": False}
        # 按北京日期结算每日配额(北京时间零点刷新)
        day = now_bj.strftime("%Y%m%d")
        if st["day"] != day:
            st["day"], st["n"] = day, 0
        if self._total >= self.max_total:
            self._paused = True
            print(f"[sampler] 达总量上限 {self.max_total}, 采集暂停"
                  f"(归档 {self.root} 后重启进程可继续)", flush=True)
            return

        # 选源: motion 优先 —— 运动区域不被轨迹覆盖时, 大概率是轨迹漏掉的人,
        # 即使已有轨迹也值得单独留证(如"第二人漏检"); 其后 pos, 最后 neg
        src = None
        if self._motion_outside(tracks, motion, frame.shape):
            if now - st["motion"] >= self.motion_cooldown:
                src = "motion"
        elif tracks:
            if now - st["pos"] >= self.pos_interval:
                src = "pos"
        elif now - st["neg"] >= self.neg_interval:
            src = "neg"

        # 配额闸: pos+motion 受每通道总量/每日上限约束; neg 单独少量
        if src in ("pos", "motion"):
            if st["pm"] >= self.max_per_ch:
                if not st["capped"]:
                    st["capped"] = True
                    print(f"[sampler] ch{ch:02d} 已达每通道上限 {self.max_per_ch}"
                          f"(pos+motion), 该通道停止采集", flush=True)
                src = None
            elif st["n"] >= self.max_per_day:
                src = None
        elif src == "neg" and st["ng"] >= self.neg_max_per_ch:
            src = None
        if src is None:
            return

        # HD 主码流帧替换: 归一化坐标不受分辨率影响; 运动区域是像素坐标, 需按
        # 分辨率倍率缩放后再与高清帧配合使用
        if ch in self.hd_channels:
            hd = self._load_hd(ch, now)
            if hd is not None:
                h1, w1 = frame.shape[:2]
                h2, w2 = hd.shape[:2]
                if motion:
                    sx, sy = w2 / w1, h2 / h1
                    motion = [(x1 * sx, y1 * sy, x2 * sx, y2 * sy)
                              for x1, y1, x2, y2 in motion]
                frame = hd

        # 去重(按源差异化):
        # - neg: 整帧缩略图均值差, 空景几乎不变就不重复采
        # - pos: 只比对轨迹框区域, 用"变化单元占比"度量 —— 小目标在整帧/均值里
        #        占比过小感知不到, 裁出人的区域后"原地不动"被跳过, "有动作"正常保存
        # - motion: 画面变化本身就是触发条件, 不再去重(冷却+限额兜底)
        if src == "neg":
            thumb = cv2.resize(frame, (_THUMB, _THUMB),
                               interpolation=cv2.INTER_AREA)[:, :, 0].astype(np.int16)
            key, skip = "thumb", None
        elif src == "pos":
            thumb = self._track_thumb(frame, tracks)
            key = "pthumb"
            skip = None
        else:
            thumb, key, skip = None, "", None
        if thumb is not None and st[key] is not None:
            d = np.abs(thumb - st[key])
            if src == "neg":
                skip = float(d.mean()) < _DEDUP_DIFF
            else:
                skip = float((d > _POS_CHANGE).mean()) < _POS_CHANGE_FRAC
            if skip:
                return

        name = (f"ch{ch:02d}_"
                f"{now_bj.strftime('%Y%m%d_%H%M%S')}"
                f"_{int(now * 1000) % 1000:03d}")
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_Q])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        with open(os.path.join(self._dirs[src], name + ".jpg"), "wb") as f:
            f.write(buf.tobytes())
        if src == "pos" and tracks:
            # YOLO 格式预标注(class 0 person, 归一化 cx cy w h), 供标注工具预填
            with open(os.path.join(self._dirs[src], name + ".txt"), "w") as f:
                for _tid, x, y, w, h, _s in tracks:
                    f.write(f"0 {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}\n")
        st["thumb" if src == "neg" else "pthumb"] = thumb
        st[src] = now
        if src == "neg":
            st["ng"] += 1
        else:
            st["pm"] += 1
            st["n"] += 1
        self._total += 1
        self._stat[src] += 1
        if time.time() - self._stat_t >= 60:
            print(f"[sampler] 近期累计 pos={self._stat['pos']} "
                  f"motion={self._stat['motion']} neg={self._stat['neg']} "
                  f"(总量{self._total})", flush=True)
            self._stat_t = time.time()

    def _load_hd(self, ch: int, now: float):
        """读取宿主机 ffmpeg 持续刷新的主码流关键帧(.hd/chXX.jpg).

        文件超过 hd_stale_sec 未更新(流断了)或损坏(写一半被读到)时返回 None,
        由调用方回退子码流帧.
        """
        path = os.path.join(self.root, ".hd", f"ch{ch:02d}.jpg")
        try:
            if now - os.path.getmtime(path) > self.hd_stale_sec:
                return None
            return cv2.imread(path)
        except OSError:
            return None

    def _track_thumb(self, frame, tracks):
        """全部轨迹框联合区域(外扩10%)的缩略图 —— pos 去重只看人所在区域,
        避免整帧均值对小目标无感(俯视视角的人只占画面极小比例)."""
        if not tracks:
            return cv2.resize(frame, (_POS_THUMB, _POS_THUMB),
                              interpolation=cv2.INTER_AREA)[:, :, 0].astype(np.int16)
        h, w = frame.shape[:2]
        x1 = min(t[1] for t in tracks) * w
        y1 = min(t[2] for t in tracks) * h
        x2 = max(t[1] + t[3] for t in tracks) * w
        y2 = max(t[2] + t[4] for t in tracks) * h
        ex, ey = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        crop = frame[max(0, int(y1 - ey)):min(h, int(y2 + ey)),
                     max(0, int(x1 - ex)):min(w, int(x2 + ex))]
        return cv2.resize(crop, (_POS_THUMB, _POS_THUMB),
                          interpolation=cv2.INTER_AREA)[:, :, 0].astype(np.int16)

    def _motion_outside(self, tracks, motion, shape) -> bool:
        """是否存在不被任一轨迹框覆盖的运动区域(轨迹为归一化 xywh)."""
        if not motion:
            return False
        if not tracks:
            return True
        h, w = shape[:2]
        for rx1, ry1, rx2, ry2 in motion:
            cx, cy = (rx1 + rx2) / 2 / w, (ry1 + ry2) / 2 / h
            if not any(x <= cx <= x + bw and y <= cy <= y + bh
                       for _t, x, y, bw, bh, _s in tracks):
                return True
        return False
