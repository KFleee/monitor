"""用同一批 CoreML 预测比较单帧和穿插主码流后的最终显示框。"""
import csv
import json
import sys
from collections import Counter, defaultdict
from time import perf_counter

import cv2
import numpy as np

from infer import WEB, OUT, SRC, V4

sys.path[:0] = [str(WEB), str(WEB/'training')]
from adaptive_tracker import AdaptiveTracker, merge_detail
from evaluate import score


def inputs(group, data):
    if group == 'reviewed':
        gt = {}
        for name in data:
            gt[name] = []
            for line in (V4/'labels/train'/f'{name}.txt').read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                assert cls == 0
                gt[name].append((x-w/2, y-h/2, x+w/2, y+h/2))
        return gt, {}, {}, set()
    source = SRC if group == 'paired' else SRC/'confirm'
    old = json.loads((source/'core-a.json').read_text())
    labels = json.loads((source/'visual.json').read_text())
    gt = {n: (np.array(b)/[640, 360, 640, 360]).tolist() for n, b in labels.items()}
    assert set(gt) == set(data)
    pose = {n: np.asarray(old[n]['pose'], np.float32).reshape(-1, 56) for n in gt}
    gray = {}
    for n in gt:
        sub = cv2.imread(str(source/'pairs'/f'{n}_sub.png'))
        thumb = cv2.resize(sub, (192, 144), interpolation=cv2.INTER_AREA)
        gray[n] = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    times = (source/'pairs/times.jsonl').read_text().splitlines()
    near = {r['name'] for r in map(json.loads, times) if abs(r['delta']) <= .2}
    return gt, pose, gray, near


def proposals(rec, mode, pose=None, tracks=()):
    base, _, extra = mode.partition('+')
    det = np.asarray(rec[base]['boxes'], np.float32).reshape(-1, 5)
    if not extra:
        return det, rec[base]['ms']
    detail = rec['roi_fixed' if extra == 'E1' else 'roi_'+base]
    rows = np.asarray(detail['boxes'], np.float32).reshape(-1, 5)
    start = perf_counter()
    merged = merge_detail(det, rows, detail['roi'], pose, tracks)
    return merged, rec[base]['ms'] + detail['ms'] + (perf_counter()-start)*1000


def run(data, info, group, mode, period, phase):
    gt, poses, gray, near = info
    counts = defaultdict(Counter)
    costs = defaultdict(list)
    for n in sorted(data):
        channel, i = n[:4], int(n[-2:]) if period else 0
        if period:
            length = 8 if group == 'paired' else 48
            if i % length == 0:
                tracker = AdaptiveTracker(.36, continuity=False, window=False, adaptive_nms=False)
            use = mode if i % period == phase else 'sub'
            det, ms = proposals(data[n], use, poses[n], tracker.tracks)
            shown = tracker.update(det, 1000+500*(i % length), poses[n], gray[n])
            pred = [[x, y, x+w, y+h, float(s)] for _, x, y, w, h, s in shown]
            row = score(gt[n], pred, 0)
        else:
            det, ms = proposals(data[n], mode)
            row = score(gt[n], det.tolist(), .36)
        groups = ['all', channel] if group != 'continuous' else ['all']
        if not period and n in near:
            groups.append('near')
        for g in groups:
            counts[g].update(row)
            costs[g].append(ms)
    for g, c in counts.items():
        t, f, l = c['tp'], c['fp'], c['fn']
        median, p95 = np.percentile(costs[g], [50, 95])
        yield dict(channel=g, **c, precision=t/(t+f) if t+f else 0, recall=t/(t+l),
                   f1=2*t/(2*t+f+l), p50_ms=median, p95_ms=p95)


def write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def main():
    single, phases, summary = [], [], []
    for m in 'AC':
        for group, data in json.loads((OUT/f'{m}.json').read_text()).items():
            info = inputs(group, data)
            bases = ['area', 'C1', 'C2']
            if group != 'reviewed':
                bases.insert(0, 'sub')
            for base in bases:
                for suffix in ['', '+E1', '+E2']:
                    mode = base + suffix
                    meta = dict(model=m, dataset=group, mode=mode)
                    for row in run(data, info, group, mode, 0, 0):
                        single.append(dict(**meta, **row))
                    if group == 'reviewed':
                        continue
                    for period in ([1] if mode == 'sub' else [1, 2, 4]):
                        groups = defaultdict(list)
                        for phase in range(period):
                            for row in run(data, info, group, mode, period, phase):
                                groups[row['channel']].append(row)
                                phases.append(dict(**meta, period=period, phase=phase, **row))
                        for g, rows in groups.items():
                            fields = ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')
                            means = {k: sum(r[k] for r in rows)/period for k in fields}
                            f1 = [r['f1'] for r in rows]
                            summary.append(dict(**meta, period=period, channel=g, **means,
                                                min_f1=min(f1), max_f1=max(f1)))
            print(m, group, flush=True)
            write('single.csv', single)
            write('phases.csv', phases)
            write('tracking.csv', summary)


if __name__ == '__main__':
    main()
