"""pending pos/motion 全量重预标注: 用官方 COCO yolo26m 替换 r1 模型预标签,
并输出 新旧标注分歧报告(分歧大的文件人工优先复核).
- 保护规则: json 里 description 含 '目视' 的人工/目视框不覆盖
- 输出: yolo26m 框写入 json(description='yolo26m-预标注-待复核'), score=置信度
用法: python annotate_pending.py [pending根目录]
"""
import glob
import json
import os
import sys

from ultralytics import YOLO

MODEL = "models/yolo26s.pt"
CONF = 0.10
LIMIT = int(os.environ.get("LIMIT", "0") or 0)
IMGSZ = 640
IOU_MATCH = 0.40


def xyxy_of(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0


def main(root):
    model = YOLO(MODEL)
    jobs = []   # (jpg, jf, old_boxes, sub)
    for sub in ("pos", "motion"):
        for jpg in sorted(glob.glob(os.path.join(root, sub, "*.jpg"))):
            jf = os.path.splitext(jpg)[0] + ".json"
            old = []
            mine = False
            if os.path.exists(jf):
                j = json.load(open(jf))
                done = any("yolo26m" in s.get("description", "")
                           for s in j.get("shapes", []))
                if done or any("目视" in s.get("description", "")
                               for s in j.get("shapes", [])):
                    continue   # 已是yolo26m标注或目视框: 跳过(断点续跑)
                for s in j.get("shapes", []):
                    old.append(xyxy_of(s["points"]))
            if mine:
                continue   # 目视框不覆盖
            jobs.append((jpg, jf, old, sub))
    print(f"待处理: {len(jobs)} 张", flush=True)

    paths = [j[0] for j in jobs]
    if LIMIT: paths = paths[:LIMIT]; jobs = jobs[:LIMIT]
    stats = {"agree": 0, "disagree": 0, "new": 0, "miss": 0}
    disagree_files = []
    for i, r in enumerate(model.predict(paths, conf=CONF, imgsz=IMGSZ,
                                        classes=[0], stream=True,
                                        verbose=False)):
        jpg, jf, old, sub = jobs[i]
        b = r.boxes
        dets = [(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(c))
                for x, c in zip(b.xyxy.tolist(), b.conf.tolist())]
        H, W = r.orig_shape

        hit_old, hit_new = set(), set()
        for ni, nbox in enumerate([d[:4] for d in dets]):
            for oi, obox in enumerate(old):
                if iou(nbox, obox) >= IOU_MATCH:
                    hit_old.add(oi)
                    hit_new.add(ni)
        if not old:
            stats["new"] += 1
        elif len(hit_old) == len(old) and len(hit_new) == len(old) and \
                len(dets) == len(old):
            stats["agree"] += 1
        else:
            stats["disagree"] += 1
            if len(disagree_files) < 400:
                disagree_files.append(
                    f"{sub}/{os.path.basename(jpg)} 旧{len(old)}框 "
                    f"新{len(dets)}框 (旧框未命中{len(old)-len(hit_old)}, "
                    f"新增{len(dets)-len(hit_new)})")

        shapes = []
        for x1, y1, x2, y2, s in dets:
            x1, x2 = min(max(x1, 0), W), min(max(x2, 0), W)
            y1, y2 = min(max(y1, 0), H), min(max(y2, 0), H)
            p = [[round(float(x1), 1), round(float(y1), 1)],
                 [round(float(x2), 1), round(float(y1), 1)],
                 [round(float(x2), 1), round(float(y2), 1)],
                 [round(float(x1), 1), round(float(y2), 1)]]
            shapes.append({"label": "person", "score": round(s, 3),
                           "points": p, "group_id": None, "description": "",
                           "difficult": False, "shape_type": "rectangle",
                           "flags": {}, "attributes": {}, "kie_linking": []})
        jf_out = jf
        if os.path.exists(jf_out):
            j = json.load(open(jf_out))
            j["shapes"] = shapes
        else:
            j = {"version": "4.3.5", "flags": {}, "checked": False,
                 "imagePath": os.path.basename(jpg), "imageData": None,
                 "imageHeight": H, "imageWidth": W, "shapes": shapes}
        json.dump(j, open(jf_out, "w"), ensure_ascii=False, indent=2)
        if (i + 1) % 100 == 0:
            print(f"进度 {i+1}/{len(jobs)} | 一致{stats['agree']} "
                  f"分歧{stats['disagree']} 新增{stats['new']}", flush=True)

    print(f"\n完成: 一致 {stats['agree']} | 分歧 {stats['disagree']} | "
          f"原无标注新增 {stats['new']}", flush=True)
    if disagree_files:
        print("\n分歧文件(人工优先复核):")
        for d in disagree_files:
            print("  ", d)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dataset-pending")
