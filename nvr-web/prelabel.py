"""数据集预打标: 为 dataset-pending 生成 X-AnyLabeling 预标注 json.

默认模式
- pos:   采样器已带 YOLO txt 预标注 → 直接转 json(不重新推理, 保留采集时轨迹框)
- motion: 漏检候选, 大多无 txt → 用检测模型补跑推理
         (letterbox/640, conf=0.10, NMS IoU=0.45), 有检出写 json, 无检出留空待人工
- neg:   空景免标, 跳过
已有 .json 的图片(人工标注过)一律跳过, 不覆盖.

用法: python prelabel.py <pending根目录>
     (容器内挂载: -v <宿主机dataset-pending>:/work → python /prelabel.py /work)
Mac 全量重新推理: python prelabel.py <pending根目录> --refresh-coreml <新备份目录>
     对 pos、motion、neg 全部推理，仅刷新可确认的旧机器模板并补齐缺失 JSON。
"""
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT = 640
CONF = 0.10
IOU = 0.45
MODEL = os.environ.get("DETECT_MODEL") or "/app/models/yolo26s_person_r1_640.onnx"
VERSION = "4.3.5"


def letterbox(frame):
    """与 native_detector._letterbox 一致，640 方形画布居中填充。"""
    h0, w0 = frame.shape[:2]
    r = INPUT / max(h0, w0)
    nw, nh = max(1, round(w0 * r)), max(1, round(h0 * r))
    px, py = (INPUT - nw) // 2, (INPUT - nh) // 2
    canvas = np.full((INPUT, INPUT, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
    return canvas, r, px, py, w0, h0


def infer_persons(sess, frame):
    """推理单帧, 返回绝对像素 [(x1,y1,x2,y2,score)]. 解码与 native_detector 一致."""
    canvas, r, px, py, w0, h0 = letterbox(frame)
    blob = (canvas[:, :, ::-1].transpose(2, 0, 1)[None]
            .astype(np.float32) / 255.0)
    raw = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
    d = raw[0].T                                   # cxcywh + 各类别分数
    scores = d[:, 4]                               # class0=person
    keep = scores > CONF
    if not keep.any():
        return []
    d, scores = d[keep], scores[keep]
    cx, cy, w, h = d[:, :4].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    order = scores.argsort()[::-1]
    keep_idx = []
    while order.size:                              # NMS, 同 native_detector
        i = order[0]
        keep_idx.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
        yy1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
        xx2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
        yy1_ = np.minimum(xyxy[i, 3], xyxy[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy1_ - yy1, 0, None)
        ua = ((xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
              + (xyxy[rest, 2] - xyxy[rest, 0]) * (xyxy[rest, 3] - xyxy[rest, 1])
              - inter)
        order = rest[inter / np.maximum(ua, 1e-9) < IOU]
    out = []
    for i in keep_idx[:20]:
        x1 = (xyxy[i, 0] - px) / r
        y1 = (xyxy[i, 1] - py) / r
        x2 = (xyxy[i, 2] - px) / r
        y2 = (xyxy[i, 3] - py) / r
        if x2 - x1 < 2 or y2 - y1 < 2:             # 去退化小框
            continue
        out.append((x1, y1, x2, y2, float(scores[i])))
    return out


def yolo_txt_boxes(txt_path, W, H):
    """采样器 YOLO 预标注(归一化 cxcywh) → 绝对像素 xyxy."""
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    for line in open(txt_path):
        p = line.split()
        if len(p) != 5:
            continue
        c = int(p[0])
        if c != 0:
            continue
        cx, cy, w, h = map(float, p[1:])
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H, 0.0))
    return boxes


def annotation(img_path, boxes, W, H, *, scores=False, match_legacy=False):
    """生成 X-AnyLabeling 标注。旧版模板不写置信度。"""
    shapes = []
    for x1, y1, x2, y2, _s in boxes:
        x1, x2 = np.clip([x1, x2], 0, W)
        y1, y2 = np.clip([y1, y2], 0, H)
        p = [[round(float(x1), 1), round(float(y1), 1)],
             [round(float(x2), 1), round(float(y1), 1)],
             [round(float(x2), 1), round(float(y2), 1)],
             [round(float(x1), 1), round(float(y2), 1)]]
        # 旧采样器偶尔输出负高度，只有比对旧文件时才重建这些框。
        if not match_legacy and (p[2][0] <= p[0][0] or p[2][1] <= p[0][1]):
            continue
        shapes.append({"label": "person", "score": round(float(_s), 5) if scores else None, "points": p,
                       "group_id": None, "description": "", "difficult": False,
                       "shape_type": "rectangle", "flags": {},
                       "attributes": {}, "kie_linking": []})
    j = {"version": VERSION, "flags": {}, "checked": False, "shapes": shapes,
         "imagePath": os.path.basename(img_path), "imageData": None,
         "imageHeight": H, "imageWidth": W}
    return j


def write_json(img_path, boxes, W, H):
    j = annotation(img_path, boxes, W, H)
    with open(os.path.splitext(img_path)[0] + ".json", "w") as f:
        json.dump(j, f, ensure_ascii=False, indent=2)


def machine_template(path, raw, width, height):
    """只认本脚本逐字节生成的未复核非空模板，人工标注默认保护。"""
    try:
        data = json.loads(raw)
        if data.get("checked") is not False or not data["shapes"]:
            return False
        boxes = [(*s["points"][0], *s["points"][2], s["score"]) for s in data["shapes"]]
        for with_score in (False, True):
            doc = annotation(path, boxes, width, height, scores=with_score, match_legacy=not with_score)
            if raw == json.dumps(doc, ensure_ascii=False, indent=2).encode():
                return True
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        pass
    return False


def refresh_coreml(root: Path, archive: Path):
    """先在独立目录备份和生成预测，成功后原子替换，跳过并发更改。"""
    import csv
    import hashlib
    from collections import Counter
    from tempfile import NamedTemporaryFile

    os.environ.update(DETECT_INPUT=str(INPUT), DETECT_CONF=str(CONF), POSE_MODEL="")
    import native_detector as native

    images = sorted(p for folder in ("pos", "motion", "neg") for p in (root / folder).glob("*.jpg"))
    if not images or archive.is_relative_to(root):
        raise ValueError("找不到待标图片，或备份目录位于原标注目录内")
    archive.mkdir(parents=True, exist_ok=False)
    for tree in ("original", "predictions"):
        for sub in ("pos", "motion", "neg"):
            (archive / tree / sub).mkdir(parents=True)
    rows = []
    for image in images:
        rel = image.relative_to(root)
        name = rel.with_suffix(".json")
        current = root / name
        old = current.read_bytes() if current.exists() else None
        if old is not None:
            (archive / "original" / name).write_bytes(old)
        raw = image.read_bytes()
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法读取 {rel}")
        h, w = frame.shape[:2]
        action = "new" if old is None else ("refresh" if machine_template(image, old, w, h) else "protect")
        boxes = native.infer_det(frame)
        if not np.isfinite(boxes).all():
            raise ValueError(f"检测框异常 {rel}")
        pixels = [(x1*w, y1*h, x2*w, y2*h, s) for x1, y1, x2, y2, s in boxes
                  if (x2-x1)*w >= 2 and (y2-y1)*h >= 2]
        pred = annotation(image, pixels, w, h, scores=True)
        result = json.dumps(pred, ensure_ascii=False, indent=2, allow_nan=False).encode()
        (archive / "predictions" / name).write_bytes(result)
        rows.append(dict(image=str(rel), action=action, boxes=len(pred["shapes"]),
                         max_score=max((s["score"] for s in pred["shapes"]), default=0),
                         image_sha256=hashlib.sha256(raw).hexdigest(),
                         prediction_sha256=hashlib.sha256(result).hexdigest()))
    if not any(r["boxes"] for r in rows):
        raise RuntimeError("所有图片均未检出人，保留原文件，请先核对模型")
    with (archive / "manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            rel = Path(row["image"])
            name = rel.with_suffix(".json")
            target = root / name
            source = archive / "original" / name
            if row["action"] != "protect":
                with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    tmp.write((archive / "predictions" / name).read_bytes())
                    tmp_path = Path(tmp.name)
                try:
                    if not (root / rel).is_file() or hashlib.sha256((root / rel).read_bytes()).hexdigest() != row["image_sha256"]:
                        row["action"] = "changed"
                    elif row["action"] == "new":
                        try:
                            os.link(tmp_path, target)
                        except FileExistsError:
                            row["action"] = "changed"
                    elif target.is_file() and not target.is_symlink() and target.read_bytes() == source.read_bytes():
                        tmp_path.replace(target)
                    else:
                        row["action"] = "changed"
                finally:
                    tmp_path.unlink(missing_ok=True)
            writer.writerow(row)
    summary = dict(model=Path(native.DETECT_MODEL).name, conf=CONF, images=len(rows),
                   actions=dict(Counter(r["action"] for r in rows)),
                   predictions=sum(r["boxes"] for r in rows),
                   written_boxes=sum(r["boxes"] for r in rows if r["action"] in {"refresh", "new"}))
    (archive / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--refresh-coreml", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    root = args.root
    if args.refresh_coreml:
        return refresh_coreml(Path(root).resolve(), args.refresh_coreml.resolve())
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    stat = {}
    for sub in ("pos", "motion"):
        n_txt = n_inf = n_none = n_skip = 0
        for img_path in sorted(glob.glob(os.path.join(root, sub, "*.jpg"))):
            if os.path.exists(os.path.splitext(img_path)[0] + ".json"):
                n_skip += 1                        # 人工已标注, 不覆盖
                continue
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"[prelabel] 读取失败: {img_path}", flush=True)
                continue
            H, W = frame.shape[:2]
            txt_path = os.path.splitext(img_path)[0] + ".txt"
            boxes = yolo_txt_boxes(txt_path, W, H)
            if boxes:
                n_txt += 1                         # 已有预标注, 直接转换
            else:
                boxes = infer_persons(sess, frame)
                if boxes:
                    n_inf += 1                     # 推理补框
                else:
                    n_none += 1                    # 无检出: motion 留待人工
                    if sub == "pos":
                        write_json(img_path, [], W, H)  # pos 仍写空 json 标记已处理
                    continue
            write_json(img_path, boxes, W, H)
        stat[sub] = (n_txt, n_inf, n_none, n_skip)
    for sub, (n_txt, n_inf, n_none, n_skip) in stat.items():
        print(f"[prelabel] {sub}: txt转换={n_txt} 推理补框={n_inf} "
              f"无检出={n_none} 已有json跳过={n_skip}", flush=True)


if __name__ == "__main__":
    main()
