"""把回测分歧样本画成带框对照图：绿=线上预标注，黄=v3-A，其余色=v4 候选。"""
from backtest import HERE, OUT, WEB
from pathlib import Path
import csv, json, random
import cv2
import numpy as np

CAND = ['v3a_full', 'v3a_two_stage', 'v3c_full', 'v3c_two_stage', 'base_full', 'base_two_stage']
COLORS = {'v3-A': (0, 255, 255), 'v3a_full': (0, 128, 255), 'v3a_two_stage': (0, 80, 255),
          'v3c_full': (255, 0, 255), 'v3c_two_stage': (200, 0, 255), 'base_full': (0, 0, 255),
          'base_two_stage': (180, 0, 180)}
CELL = (480, 360)


def iou(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    ia = (a[2] - a[0]) * (a[3] - a[1])
    ib = (b[2] - b[0]) * (b[3] - b[1])
    return dx * dy / (ia + ib - dx * dy) if ia + ib - dx * dy else 0


def preannotation(path):
    boxes = []
    for line in (WEB / path).with_suffix('.txt').read_text().splitlines():
        _, x, y, w, h = map(float, line.split())
        boxes.append((x - w/2, y - h/2, x + w/2, y + h/2))
    return boxes


def detections(data, model, row, thr):
    return [d[:4] for d in data[model][row['path']] if d[4] >= thr]


def cell(row, center, models, gt, label):
    """以 center 为中心裁剪放大，画预标注与各模型 ≥0.36 的框。"""
    frame = cv2.imread(str(WEB / row['path']))
    h, w = frame.shape[:2]
    cx, cy = (center[0] + center[2]) / 2 * w, (center[1] + center[3]) / 2 * h
    bw = max((center[2] - center[0]) * w * 2.6, CELL[0] * .35)
    bh = max((center[3] - center[1]) * h * 2.6, CELL[1] * .35)
    left = int(np.clip(cx - bw / 2, 0, max(0, w - bw)))
    top = int(np.clip(cy - bh / 2, 0, max(0, h - bh)))
    view = frame[top:top + int(min(bh, h)), left:left + int(min(bw, w))]
    if not view.size:
        view = frame
        left, top = 0, 0
    sx, sy = view.shape[1] / w, view.shape[0] / h
    view = cv2.resize(view, CELL, interpolation=cv2.INTER_AREA)
    sx, sy = CELL[0] / w, CELL[1] / h

    def rect(box, color, thick):
        cv2.rectangle(view, (int((box[0] * w - left) * sx), int((box[1] * h - top) * sy)),
                      (int((box[2] * w - left) * sx), int((box[3] * h - top) * sy)), color, thick)
    for box in gt:
        rect(box, (0, 255, 0), 2)
    for m in models:
        for box in detections(DATA, m, row, .36):
            rect(box, COLORS[m], 1)
    cv2.putText(view, label, (3, 15), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def sheet(name, cells):
    rows_cells = [np.hstack(cells[i:i + 4]) for i in range(0, len(cells), 4)]
    cv2.imwrite(str(OUT / name), np.vstack(rows_cells), [1, 95])
    print(name, len(cells), flush=True)


def main():
    global DATA
    random.seed(20261231)
    rows = list(csv.DictReader((HERE / 'samples.csv').open()))
    DATA = {m: {p: np.asarray(d, np.float32).reshape(-1, 5)
                for p, d in map(json.loads, (OUT / f'{m}.jsonl').open())}
            for m in ['v3-A'] + CAND}
    pos = [r for r in rows if r['group'] == 'capture' and r['tag'] == 'pos']
    neg = [r for r in rows if r['group'] == 'capture' and r['tag'] == 'neg']
    motion = [r for r in rows if r['group'] == 'capture' and r['tag'] == 'motion']

    lost, gained = {m: [] for m in CAND}, {m: [] for m in CAND}
    for r in pos:
        gt = preannotation(r['path'])
        va = detections(DATA, 'v3-A', r, .36)
        for g in gt:
            if not any(iou(g, b) >= .5 for b in va):
                continue
            for m in CAND:
                if not any(iou(g, b) >= .1 for d in [.10] for b in detections(DATA, m, r, d)):
                    lost[m].append((r, g))
        for m in CAND:
            for b in detections(DATA, m, r, .36):
                if not any(iou(b, g) >= .1 for g in gt):
                    gained[m].append((r, b))
    for m in CAND:
        for group, name in ((lost[m], f'lost_{m}.jpg'), (gained[m], f'gained_{m}.jpg')):
            random.shuffle(group)
            sheet(name, [cell(r, g, ['v3-A', m], preannotation(r['path']),
                              f"{m[:10]} {r['channel']} {Path(r['path']).stem[-4:]}")
                         for r, g in group[:8]])

    alarms = [(r, m, b) for r in neg for m in ['v3-A'] + CAND
              for b in detections(DATA, m, r, .36)]
    random.shuffle(alarms)
    sheet('alarms.jpg', [cell(r, b, [m], [], f"{m[:10]} {r['channel']} neg")
                         for r, m, b in alarms[:8]])
    hits = [r for r in motion
            if any(d[4] >= .36 for d in DATA['base_full'][r['path']])
            and not any(d[4] >= .36 for d in DATA['v3-A'][r['path']])]
    random.shuffle(hits)
    sheet('motion_gain.jpg', [cell(r, (0.3, 0.3, 0.7, 0.7), ['v3-A', 'base_full'], [],
                                   f"{r['channel']} motion") for r in hits[:8]])


if __name__ == '__main__':
    main()
