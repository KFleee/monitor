"""对缓存的单帧检测计分：测试集对照人工标注，新采通道按空景误报、预标注一致性与运动帧检出率。"""
from backtest import HERE, OUT, WEB, sys
from export_models import MODELS
from collections import Counter, defaultdict
from pathlib import Path
import csv, json
import numpy as np
from evaluate import load_split, score

CONF = (0.10, 0.36, 0.40)


def ground_truth(rows):
    """v2/v4 测试集用人工标注，capture 的 neg 视为空景，pos 用线上预标注，motion 无真值。"""
    gt, tests = {}, {}
    for v in (2, 4):
        tests[v] = load_split(WEB / f'training-output/v{v}/dataset', 'test')[1]
    for r in rows:
        key = r['path']
        if r['group'] in ('v2', 'v4'):
            channel, boxes = tests[int(r['group'][1:])][Path(key).name]
            assert channel == r['channel']
            gt[key] = boxes
        elif r['tag'] == 'neg':
            gt[key] = []
        elif r['tag'] == 'pos':
            boxes = []
            for line in (WEB / key).with_suffix('.txt').read_text().splitlines():
                cls, x, y, w, h = map(float, line.split())
                assert cls == 0
                boxes.append((x - w/2, y - h/2, x + w/2, y + h/2))
            gt[key] = boxes
    return gt


def load(model):
    return {p: np.asarray(d, np.float32).reshape(-1, 5)
            for p, d in map(json.loads, (OUT / f'{model}.jsonl').open())}


def groups_for(row):
    tag = row['tag'] if row['group'] == 'capture' else row['group']
    return [tag, f"{tag}/{row['channel']}"]


def main():
    rows = list(csv.DictReader((HERE / 'samples.csv').open()))
    gt = ground_truth(rows)
    out = []
    drift = []
    for m in MODELS:
        data = load(m)
        assert set(data) == {r['path'] for r in rows}
        counts = defaultdict(lambda: {f'{c:.2f}': Counter() for c in CONF})
        for r in rows:
            dets = data[r['path']].tolist()
            keys = groups_for(r)
            if r['group'] == 'capture' and r['tag'] == 'motion':
                for c in CONF:
                    hit = int(any(d[4] >= c for d in dets))
                    for g in keys:
                        counts[g][f'{c:.2f}'].update(
                            Counter(images=1, hit=hit, boxes=sum(d[4] >= c for d in dets)))
            else:
                for c in CONF:
                    row = score(gt[r['path']], dets, c)
                    for g in keys:
                        counts[g][f'{c:.2f}'].update(row)
        for g, by_conf in counts.items():
            for c, n in by_conf.items():
                n = dict(n)
                if 'hit' in n:
                    n['hit_rate'] = n['hit'] / n['images'] if n['images'] else None
                else:
                    n['precision'] = n['tp'] / (n['tp'] + n['fp']) if n['tp'] + n['fp'] else None
                    n['recall'] = n['tp'] / (n['tp'] + n['fn']) if n['tp'] + n['fn'] else None
                    n['false_alarm_rate'] = (n['false_alarm_images'] / n['empty']
                                             if n['empty'] else None)
                out.append(dict(model=m, group=g, threshold=c, **n))
        repeat = {p: np.asarray(d, np.float32).reshape(-1, 5)
                  for p, d in map(json.loads, (OUT / 'repeat' / f'{m}.jsonl').open())}
        diff = [float(np.abs(data[p] - repeat[p]).max()) for p in data
                if data[p].shape == repeat[p].shape and data[p].size]
        drift.append(dict(model=m, matched=len(diff),
                          shape_mismatch=sum(data[p].shape != repeat[p].shape for p in data),
                          max_abs_diff=max(diff) if diff else None))
        print(m, 'done', flush=True)
    for name, data in (('metrics.csv', out), ('drift.csv', drift)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        with (HERE / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    main()
