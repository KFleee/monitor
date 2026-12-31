"""与上一轮回放用相同的全图预测、子码流姿态、标注和两种抽帧相位。"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'v3-ce-20261230'))
from replay import inputs, score, AdaptiveTracker, merge_detail
from infer import WEB, OUT, SRC, detect
from e2_policy import RecentTracks, decide
from hd_e2 import window


def boxes(rec):
    return np.asarray(rec['boxes'], np.float32).reshape(-1, 5)


def compare():
    samples = json.loads((OUT/'A.json').read_text())
    model = None
    results = []
    for group, length in [('paired', 8), ('continuous', 48)]:
        data = samples[group]
        gt, poses, gray, _ = inputs(group, data)
        source = SRC if group == 'paired' else SRC/'confirm'
        for mode in ('fixed', 'demand'):
            for phase in (0, 1):
                counts = defaultdict(Counter)
                for name, rec in sorted(data.items()):
                    ch, i = int(name[2:4]), int(name[-2:]) % length
                    if i == 0:
                        tracker = AdaptiveTracker(.36, continuity=False, window=False, adaptive_nms=False)
                        recent = RecentTracks()
                        last = -float('inf')
                    clock = 1000+500*i
                    det = boxes(rec['sub'])
                    extra = Counter()
                    if i % 2 == phase:
                        det = boxes(rec['area'])
                        extra['hd'] += 1
                        reason, targets = ('fixed', det) if mode == 'fixed' else decide(
                            det, recent.boxes(clock), .36, clock/1000-last)
                        if reason != 'skip':
                            last = clock/1000
                            extra['crops'] += 1
                            x, y = window(targets, ch, .36)
                            roi = (x/640, y/360, (x+320)/640, (y+320)/360)
                            if np.allclose(roi, rec['roi_area']['roi']):
                                detail = boxes(rec['roi_area'])
                            else:
                                if model is None:
                                    import coremltools as ct
                                    model = ct.models.MLModel(str(WEB/'models/yolo26s_person_v3_640.mlpackage'))
                                hd = cv2.imread(str(source/'pairs'/f'{name}_hd.png'))
                                k = hd.shape[1]//640
                                detail = detect(model, (640, 640), hd[y*k:(y+320)*k, x*k:(x+320)*k])
                                extra['new_windows'] += 1
                            det = merge_detail(det, detail, roi, poses[name], tracker.tracks)
                    shown = tracker.update(det, clock, poses[name], gray[name])
                    recent.update(tracker.tracks, clock)
                    pred = [[x, y, x+w, y+h, float(s)] for _, x, y, w, h, s in shown]
                    extra.update(score(gt[name], pred, 0))
                    for key in ('all', name[:4]):
                        counts[key].update(extra)
                for key, c in counts.items():
                    t, f, l = c['tp'], c['fp'], c['fn']
                    results.append(dict(dataset=group, channel=key, mode=mode, phase=phase,
                        tp=t, fp=f, fn=l, precision=t/(t+f), recall=t/(t+l), f1=2*t/(2*t+f+l),
                        hd=c['hd'], crops=c['crops'], new_windows=c['new_windows']))
    with (HERE/'offline.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    compare()
