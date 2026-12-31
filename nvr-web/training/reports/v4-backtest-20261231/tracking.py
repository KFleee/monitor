"""两种起始相位下回放历史配对帧，使用当前高清按需策略。"""
import csv
import json
from collections import Counter, defaultdict

import cv2
from backtest import (HERE, OUT, SRC, MODELS, package, check, inputs, detect, window,
                      AdaptiveTracker, RecentTracks, decide, merge_detail, score, save)


def sequences():
    for group, source, length in [('paired', SRC, 8), ('continuous', SRC/'confirm', 48)]:
        for line in (source/'hashes.txt').read_text().splitlines():
            digest, rel = line.split()
            check(source/rel, digest)
        folder = source/'pairs'
        names = [json.loads(line)['name'] for line in (folder/'times.jsonl').read_text().splitlines()]
        gt, poses, gray, _ = inputs(group, names)
        for phase in (0, 1):
            yield group, folder, length, phase, gt, poses, gray


def replay(model, group, folder, length, phase, gt, poses, gray):
    counts = defaultdict(Counter)
    for name in sorted(gt):
        ch, i = name[:4], int(name[-2:]) % length
        if not i:
            tracker = AdaptiveTracker(.36, continuity=False, window=False, adaptive_nms=False)
            recent = RecentTracks()
            last = -float('inf')
        clock = 1000+500*i
        hd = i % 2 == phase
        frame = cv2.imread(str(folder/f"{name}_{'hd' if hd else 'sub'}.png"))
        det = detect(model, (640, 640), frame)
        crop = False
        if hd:
            reason, targets = decide(det, recent.boxes(clock), .36, clock/1000-last)
            crop = reason != 'skip'
            if crop:
                last = clock/1000
                x, y = window(targets, int(ch[2:]), .36)
                k = frame.shape[1]//640
                assert frame.shape[:2] == (360*k, 640*k)
                detail = detect(model, (640, 640), frame[y*k:(y+320)*k, x*k:(x+320)*k])
                roi = (x/640, y/360, (x+320)/640, (y+320)/360)
                det = merge_detail(det, detail, roi, poses[name], tracker.tracks)
        shown = tracker.update(det, clock, poses[name], gray[name])
        recent.update(tracker.tracks, clock)
        pred = [[x, y, x+w, y+h, float(s)] for _, x, y, w, h, s in shown]
        result = score(gt[name], pred, 0)
        result.update(hd=int(hd), crops=int(crop))
        for key in ('all', ch):
            counts[key].update(result)
    for key, c in counts.items():
        t, f, l = c['tp'], c['fp'], c['fn']
        yield dict(dataset=group, channel=key, phase=phase, **c,
                   precision=t/(t+f), recall=t/(t+l), f1=2*t/(2*t+f+l))


def main():
    import coremltools as ct
    cv2.setNumThreads(1)
    frames = list(sequences())
    rows = []
    for m in MODELS:
        model = ct.models.MLModel(str(package(m)), compute_units=ct.ComputeUnit.ALL)
        for args in frames:
            for row in replay(model, *args):
                rows.append(dict(model=m, **row))
        print(m, flush=True)
        del model
    # 与已发布的同口径 v3-A 结果逐通道核对。
    with (HERE.parent/'hd-e2-demand-20261231/offline.csv').open() as f:
        for ref in csv.DictReader(f):
            if ref['mode'] == 'demand':
                row, = [r for r in rows if r['model'] == 'v3-A' and
                        all(str(r[k]) == ref[k] for k in ('dataset', 'phase', 'channel'))]
                for k in ('tp', 'fp', 'fn', 'hd', 'crops'):
                    assert row[k] == int(ref[k]), (k, row, ref)
    save('tracking.csv', rows)


if __name__ == '__main__':
    main()
