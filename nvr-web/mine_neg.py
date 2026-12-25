"""neg 二意见挖掘: 用官方 COCO 预训练 yolo26m(非部署模型) 对 dataset-pending/neg
做第二意见检测, 与人工标注对比, 输出三类分歧报告:
  - 人工确认空但模型检出人  → 写入 json 框(供人工复核, 高价值)
  - 人工标了但模型没检出    → 可能是标注过松或模型盲区
  - 双方一致               → 佐证
不覆盖人工已画的框.
用法: python mine_neg.py [neg目录]  (默认 dataset-pending/neg)
"""
import glob
import json
import os
import sys

import numpy as np
from ultralytics import YOLO

MODEL = "models/yolo26m.pt"
CONF = 0.10
IMGSZ = 1280
IOU_MATCH = 0.40   # 框对匹配阈值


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


def write_shapes(json_path, dets, W, H):
    """模型检出框写入 X-AnyLabeling json(保留文件其余字段)."""
    j = json.load(open(json_path)) if os.path.exists(json_path) else {
        "version": "4.3.5", "flags": {}, "checked": False,
        "imagePath": os.path.basename(json_path).replace(".json", ".jpg"),
        "imageData": None, "imageHeight": H, "imageWidth": W}
    shapes = []
    for x1, y1, x2, y2, s in dets:
        x1, x2 = np.clip([x1, x2], 0, W)
        y1, y2 = np.clip([y1, y2], 0, H)
        p = [[round(float(x1), 1), round(float(y1), 1)],
             [round(float(x2), 1), round(float(y1), 1)],
             [round(float(x2), 1), round(float(y2), 1)],
             [round(float(x1), 1), round(float(y2), 1)]]
        shapes.append({"label": "person", "score": round(float(s), 3),
                       "points": p, "group_id": None, "description": "",
                       "difficult": False, "shape_type": "rectangle",
                       "flags": {}, "attributes": {}, "kie_linking": []})
    j["shapes"] = shapes
    with open(json_path, "w") as f:
        json.dump(j, f, ensure_ascii=False, indent=2)


def main(root):
    model = YOLO(MODEL)
    flagged = []
    agree_cnt = 0
    miss_cnt = 0
    n_user = n_empty = 0
    for jpg in sorted(glob.glob(os.path.join(root, "*.jpg"))):
        stem = os.path.splitext(jpg)[0]
        jpath = stem + ".json"
        j = json.load(open(jpath)) if os.path.exists(jpath) else None
        user_boxes = [xyxy_of(s["points"]) for s in (j.get("shapes", []) if j else [])]
        r = model.predict(jpg, conf=CONF, imgsz=IMGSZ, classes=[0], verbose=False)
        b = r[0].boxes
        dets = [(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(cf))
                for x, cf in zip(b.xyxy.tolist(), b.conf.tolist())]
        H, W = r[0].orig_shape

        if user_boxes:
            n_user += 1
            hit_users, hit_dets = set(), set()
            for di, dbox in enumerate([d[:4] for d in dets]):
                for ui, ubox in enumerate(user_boxes):
                    if iou(dbox, ubox) >= IOU_MATCH:
                        hit_users.add(ui)
                        hit_dets.add(di)
            missed = len(user_boxes) - len(hit_users)
            extra = len(dets) - len(hit_dets)
            miss_cnt += missed
            if missed == 0 and extra == 0:
                agree_cnt += 1
            elif missed or extra:
                print(f"[分歧] {os.path.basename(jpg)}: 人工{len(user_boxes)}框 "
                      f"模型{len(dets)}检, 人工漏配{missed}, 模型多出{extra}")
        else:
            n_empty += 1
            if dets:
                write_shapes(jpath, dets, W, H)
                flagged.append((os.path.basename(jpg), len(dets),
                                max(d[4] for d in dets)))
    print(f"\n汇总: 人工带框 {n_user} 张(其中双方完全一致 {agree_cnt}, "
          f"人工框模型未检出累计 {miss_cnt}), 确认空 {n_empty} 张")
    if flagged:
        print(f"⚠ 确认空但模型检出人(已写入json待复核): {len(flagged)} 张")
        for name, n, s in flagged:
            print(f"   {name}: {n}框, 最高分 {s:.2f}")
    else:
        print("确认空的图片模型也未检出人 → neg 纯度良好")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dataset-pending/neg")
