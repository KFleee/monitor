#!/usr/bin/env python3
"""
Mac 原生检测进程: 双后端真并行
- 检测模型(yolo26s, CoreML):     ANE 神经引擎独占
- 姿态模型(yolo26n-pose, ONNX):  Mac CPU (onnxruntime, 与ANE真并行)
  注: CoreML 跨模型并发是伪并行(互相拖慢至~2倍延迟), 因此姿态走ONNX CPU
- 监听 TCP 接收容器转发帧, 按任务类型路由到对应模型

二进制协议(长度前缀):
  请求: 2B通道 + 8B时间戳ms + 2B宽 + 2B高 + 4B帧字节数 + 1B任务(0检测/1姿态/2局部复检/3高清E2/4按需E2) + BGR帧
        任务4在 BGR 后追加 0–64 个 !4f 近期轨迹框，长度包含追加部分。
  响应: 2B通道 + 8B时间戳ms + 1B任务 + 2B数量
        全图与局部检测沿用各自连接上的任务 0 回包，姿态回包为任务 1
        检测载荷: N×5×f32 (x1,y1,x2,y2,score 归一化)
        任务3回包附加 !H4fh (主框数、归一化 ROI、对齐偏差 ms)，随后主框、局部框各 N×5。
        任务4在任务3附加头之后、框之前增加 1B 原因编号。未命中高清则回任务0。
        姿态载荷: N×56×f32 (框4+分数1+关键点17×3, 归一化)
"""
import os
import socket
import struct
import threading
import time

import numpy as np
import cv2
import coremltools as ct
import onnxruntime as ort
from PIL import Image

from native_queue import NativeFrameQueue
from hd_e2 import MainStreams, detect_pair
from e2_policy import HINT, MAX_HINTS, REASONS

HD = MainStreams()

PORT = int(os.environ.get("DET_NATIVE_PORT", "17321"))
BASE = os.path.dirname(os.path.abspath(__file__))
DETECT_MODEL = os.environ.get(
    "DETECT_MODEL_COREML",
    os.path.join(BASE, "models", "yolo26s_person_v3_640.mlpackage"))
POSE_MODEL = os.environ.get(
    "POSE_MODEL",
    os.path.join(BASE, "models", "yolo26n-pose_416.onnx"))
CONF = float(os.environ.get("DETECT_CONF", "0.10"))
INPUT = int(os.environ.get("DETECT_INPUT", "640"))
# 姿态画布宽: 姿态ONNX固定416输入, 检测模型升级640(INPUT=640)时姿态仍走416, 需解耦
POSE_INPUT = int(os.environ.get("POSE_INPUT", "416") or 416) or INPUT
PERSON = 0

_t0 = time.time()
det_model = ct.models.MLModel(DETECT_MODEL, compute_units=ct.ComputeUnit.ALL)
_inputs = {i.name: i.type for i in det_model.get_spec().description.input}
_size = _inputs["image"].imageType
if (_size.width, _size.height) != (INPUT, INPUT):
    raise ValueError(f"CoreML 输入为 {_size.width}×{_size.height}，DETECT_INPUT={INPUT}")
_pose_sess = None
if os.path.exists(POSE_MODEL):
    _opt = ort.SessionOptions()
    _opt.intra_op_num_threads = 2
    _pose_sess = ort.InferenceSession(POSE_MODEL, sess_options=_opt,
                                      providers=["CPUExecutionProvider"])
print(f"[native] 检测(CoreML/ANE): {os.path.basename(DETECT_MODEL)} | "
      f"姿态(ONNX/CPU): {os.path.basename(POSE_MODEL) if _pose_sess else '无'} "
      f"(加载{time.time()-_t0:.1f}s)", flush=True)

det_q = NativeFrameQueue(maxsize=96)
pose_q = NativeFrameQueue(maxsize=32)
_reply_lock = threading.Lock()
_stats = {"det": 0, "pose": 0}
_stat_t = time.time()


def _letterbox(frame, S=INPUT):
    h0, w0 = frame.shape[:2]
    r = S / max(h0, w0)
    nw, nh = max(1, round(w0 * r)), max(1, round(h0 * r))
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas = np.full((S, S, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
    return canvas, r, px, py, w0, h0


def infer_det(frame):
    canvas, r, px, py, w0, h0 = _letterbox(frame)
    inputs = {"image": Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))}
    if "confidenceThreshold" in _inputs:
        inputs["confidenceThreshold"] = CONF
    out = det_model.predict(inputs)
    if "coordinates" in out:  # Apple NMS 返回归一化的中心点和宽高
        boxes = np.asarray(out["coordinates"]).reshape(-1, 4)
        if not len(boxes):
            return np.empty((0, 5), np.float32)
        confs = np.asarray(out["confidence"]).reshape(len(boxes), -1)
        cx, cy, w, h = boxes.T * INPUT
        d = np.column_stack((cx - w/2, cy - h/2, cx + w/2, cy + h/2,
                             confs.max(1), confs.argmax(1)))
    else:  # YOLO26 端到端输出 [1, N, 6]，坐标为画布像素 xyxy
        raw = next(iter(out.values()))
        if raw.ndim != 3 or raw.shape[-1] != 6:
            raise ValueError(f"不支持的 CoreML 输出 {raw.shape}")
        d = raw[0]
    dets = d[(d[:, 5] == PERSON) & (d[:, 4] >= CONF), :5].astype(np.float32)
    dets[:, :4] -= (px, py, px, py)
    dets[:, :4] /= (r*w0, r*h0, r*w0, r*h0)
    np.clip(dets[:, :4], 0, 1, out=dets[:, :4])
    return dets[(dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])]


def infer_pose(frame):
    """ONNX CPU 推理(原始输出需NMS), 返回 [框4+分数1+关键点17×3] 归一化列表."""
    canvas, r, px, py, w0, h0 = _letterbox(frame, POSE_INPUT)
    blob = (canvas[:, :, ::-1].transpose(2, 0, 1)[None]
            .astype(np.float32) / 255.0)
    raw = _pose_sess.run(None, {_pose_sess.get_inputs()[0].name: blob})[0]
    d = raw[0].T                                  # (A,56): cxcywh+cls+51kp
    scores = d[:, 4]
    keep = scores > CONF
    d, scores = d[keep], scores[keep]
    if not len(scores):
        return []
    cx, cy, w, h = d[:, :4].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    # NMS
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
        order = rest[inter / np.maximum(ua, 1e-9) < 0.45]
    persons = []
    for i in keep_idx[:20]:
        p = d[i]
        row = np.empty(56, np.float32)
        row[0] = (xyxy[i, 0] - px) / r / w0
        row[1] = (xyxy[i, 1] - py) / r / h0
        row[2] = (xyxy[i, 2] - px) / r / w0
        row[3] = (xyxy[i, 3] - py) / r / h0
        row[4] = float(scores[i])
        for k in range(17):
            row[5 + k * 3] = (p[5 + k * 3] - px) / r / w0
            row[6 + k * 3] = (p[6 + k * 3] - py) / r / h0
            row[7 + k * 3] = float(p[7 + k * 3])
        persons.append(row)
    return persons


def _stats_tick(kind):
    kind = "det" if kind == 0 else "pose"
    with _reply_lock:
        _stats[kind] = _stats.get(kind, 0) + 1
        now = time.time()
        if now - _stat_t >= 2:
            print(f"[native] 检测 {_stats.get('det',0)/(now-_stat_t):.0f}/s "
                  f"姿态 {_stats.get('pose',0)/(now-_stat_t):.0f}/s "
                  f"队列跳过累计 检测含复检={det_q.skipped} 姿态={pose_q.skipped}", flush=True)
            _stats["det"] = _stats["pose"] = 0
            globals()["_stat_t"] = now


def worker(model, q, infer, task):
    while True:
        conn, ch, ts, frame = q.get()
        try:
            if isinstance(frame, tuple):
                frame, at, hints = frame
                packet = None
                try:
                    sample = HD.choose(ch, frame, at) if INPUT == 640 else None
                    if sample is not None:
                        nv12, age = sample
                        demand = hints is not None and ch in HD.demand
                        main, roi, detail, reason = detect_pair(
                            nv12, ch, infer, HD.high, hints=hints if demand else None,
                            elapsed=at-HD.last_crop.get(ch, -float('inf')))
                        if reason != 'skip':
                            HD.last_crop[ch] = at
                        packet = (struct.pack("!HQBHH4fh", ch, ts, 4 if demand else 3,
                                              len(main)+len(detail), len(main), *roi, age)
                                  + (bytes([REASONS.index(reason)]) if demand else b'')
                                  + main.tobytes() + detail.tobytes())
                except Exception as exc:
                    print(f'[E2] ch{ch} 回退子帧 {type(exc).__name__}', flush=True)
                if packet is not None:
                    # 断线时交给外层处理，避免在未完整发送的包后追加子帧回包。
                    with _reply_lock:
                        conn.sendall(packet)
                    _stats_tick(0)
                    if reason != 'skip':
                        _stats_tick(0)
                    continue
            results = infer(frame)
            arr = np.array(results, np.float32).reshape(-1, 56 if task else 5)
            with _reply_lock:
                conn.sendall(struct.pack("!HQBH", ch, ts, task, len(arr)) +
                             arr.tobytes())
            _stats_tick(task)
        except OSError:
            pass                    # 连接已断
        except Exception as e:
            print(f"[native] 推理异常(task={task}): {e}", flush=True)


def handle_conn(conn: socket.socket, addr):
    print(f"[native] 连接: {addr}", flush=True)
    buf = bytearray()
    try:
        while True:
            while len(buf) >= 19:
                ch, ts, w, h, ln, task = struct.unpack("!HQHHIB", buf[:19])
                if ln > 8_000_000 or len(buf) > 16_000_000:
                    print(f"[native] 错位详情: ln={ln} buflen={len(buf)} "
                          f"头部={bytes(buf[:32]).hex()}", flush=True)
                    raise OSError("协议流错位, 关闭连接")
                if len(buf) < 19 + ln:
                    break
                raw = buf[19:19 + ln]
                del buf[:19 + ln]
                size = w*h*3
                hints = None
                if task == 4:
                    if not 0 <= ln-size <= MAX_HINTS*HINT.size or (ln-size) % HINT.size:
                        continue
                    hints = list(HINT.iter_unpack(raw[size:]))
                elif ln != size:
                    continue
                frame = np.frombuffer(raw, np.uint8, count=size).reshape(h, w, 3)
                if task == 1:
                    if _pose_sess is not None:
                        pose_q.put(conn, ch, ts, frame, auxiliary=True)
                elif task in (3, 4):
                    det_q.put(conn, ch, ts, (frame, time.monotonic(), hints))
                elif task in (0, 2):
                    det_q.put(conn, ch, ts, frame, auxiliary=task == 2)
            chunk = conn.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
    except OSError as e:
        print(f"[native] 连接异常退出: {e}", flush=True)
    except Exception as e:
        print(f"[native] 连接崩溃退出: {type(e).__name__}: {e}", flush=True)
    finally:
        det_q.disconnect(conn)
        pose_q.disconnect(conn)
        conn.close()
        print(f"[native] 断开: {addr}", flush=True)


def main():
    # 多路同时取帧时限制 OpenCV 内部并行，避免抢占姿态推理。
    cv2.setNumThreads(2)
    threading.Thread(target=worker,
                     args=(det_model, det_q, infer_det, 0),
                     daemon=True, name="det").start()
    if _pose_sess is not None:
        threading.Thread(target=worker,
                         args=(None, pose_q, infer_pose, 1),
                         daemon=True, name="pose").start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PORT))
    srv.listen(4)
    print(f"[native] 监听 0.0.0.0:{PORT}", flush=True)
    while True:
        conn, addr = srv.accept()
        threading.Thread(target=handle_conn, args=(conn, addr),
                         daemon=True).start()


if __name__ == "__main__":
    main()
