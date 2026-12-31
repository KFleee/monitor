"""离线 CoreML 回放。按模型顺序运行，绝不启动检测服务。"""
from pathlib import Path
import csv
import hashlib
import json
import sys
from time import perf_counter, sleep

import cv2
import numpy as np
from PIL import Image

WEB = Path(__file__).resolve().parents[3]
OUT = WEB / 'training-output/v3-ce-20261230'
SRC = WEB / 'training-output/v3-hd-20261230'
V4 = WEB / 'training-output/v4/dataset'
V3 = WEB / 'training-output/v3/dataset'
SIZES = {'area': (640, 640), 'C1': (864, 480), 'C2': (960, 544)}
# 固定区域左上角（以宽 640、高 360 为参照）。每帧至多追加一个 320 方形区域。
FIXED = {'ch02': (320, 0), 'ch05': (320, 0), 'ch06': (40, 0), 'ch09': (0, 0)}


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'摘要变化 {path}')


def samples():
    for group, d in [('paired', SRC), ('continuous', SRC/'confirm')]:
        for line in (d/'hashes.txt').read_text().splitlines():
            digest, rel = line.split()
            check(d/rel, digest)
        for row in map(json.loads, (d/'pairs/times.jsonl').read_text().splitlines()):
            n = row['name']
            yield group, n, d/'pairs'/f'{n}_hd.png', d/'pairs'/f'{n}_sub.png'
    seen = {r['image_sha256'] for r in csv.DictReader((V3/'manifest.csv').open())}
    for r in csv.DictReader((V4/'manifest.csv').open()):
        if r['cohort'] != 'new' or r['input_sha256'] == r['image_sha256']:
            continue
        p = V4/'originals'/Path(r['source']).name
        ann = V4/'annotations/train'/p.with_suffix('.json').name
        check(p, r['image_sha256'])
        check(ann, r['json_sha256'])
        check(V4/'labels/train'/p.with_suffix('.txt').name, r['label_sha256'])
        assert r['image_sha256'] not in seen and json.loads(ann.read_text())['checked']
        seen.add(r['image_sha256'])
        yield 'reviewed', p.stem, p, None


def dynamic_roi(rows, channel):
    """仅根据本帧全图检测选窗，低分或矮小的目标优先，空候选退回固定区域。"""
    if not len(rows):
        return FIXED[channel]
    x, y, r, b, conf = np.asarray(rows).T
    cx, cy = (x+r)*320, (y+b)*180
    weight = 1 + 2*(conf < .36) + ((b-y)*360 < 64)
    # 中心在窗口内且远离边缘的候选权重较大。
    def utility(pos):
        u, v = pos
        dist = np.maximum(abs(cx-u-160), abs(cy-v-160))
        return float((weight * np.clip((160-dist)/64, 0, 1)).sum())
    return max(((u, v) for u in range(0, 321, 20) for v in (0, 20, 40)), key=utility)


def detect(model, size, frame):
    w, h = size
    ih, iw = frame.shape[:2]
    scale = min(w/iw, h/ih)
    nw, nh = round(iw*scale), round(ih*scale)
    left, top = (w-nw)//2, (h-nh)//2
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    inp = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pred = next(iter(model.predict({'image': inp}).values()))
    assert pred.shape == (1, 300, 6)
    p = pred[0]
    d = p[(p[:, 5] == 0) & (p[:, 4] >= .1), :5].astype(np.float32)
    d[:, :4] -= (left, top, left, top)
    d[:, :4] /= (nw, nh, nw, nh)
    np.clip(d[:, :4], 0, 1, out=d[:, :4])
    assert np.isfinite(d).all()
    return d[(d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])]


def replay(m, frames):
    import coremltools as ct
    base = WEB/'models/yolo26s_person_v3_640.mlpackage' if m == 'A' else SRC/'c.mlpackage'
    models = {}
    for mode, size in SIZES.items():
        path = base if mode == 'area' else OUT/f'{m}{size[0]}.mlpackage'
        model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)
        desc = model.get_spec().description
        inp = desc.input[0].type.imageType
        assert desc.input[0].name == 'image' and (inp.width, inp.height) == size
        models[mode] = model
        for _ in range(3):
            detect(model, size, np.zeros((360, 640, 3), np.uint8))
    data = {}
    for i, (group, n, hdpath, subpath) in enumerate(frames):
        hd = cv2.imread(str(hdpath))
        sub = cv2.imread(str(subpath)) if subpath else None
        assert hd.shape[:2] in ((1080, 1920), (1440, 2560))
        rec = data.setdefault(group, {})[n] = {}
        modes = list(SIZES) + (['sub'] if sub is not None else [])
        rot = i % len(modes)
        for mode in modes[rot:]+modes[:rot]:
            key = mode if mode != 'sub' else 'area'
            sleep(.012)
            t = perf_counter()
            d = detect(models[key], SIZES[key], sub if mode == 'sub' else hd)
            rec[mode] = dict(ms=1000*(perf_counter()-t), boxes=d.tolist())
        for key in ['fixed'] + modes:
            sleep(.012)
            t = perf_counter()
            x, y = FIXED[n[:4]] if key == 'fixed' else dynamic_roi(rec[key]['boxes'], n[:4])
            k = hd.shape[1] // 640
            crop = hd[y*k:(y+320)*k, x*k:(x+320)*k]
            assert crop.shape[:2] == (320*k, 320*k)
            d = detect(models['area'], SIZES['area'], crop)
            rec['roi_'+key] = dict(ms=1000*(perf_counter()-t), boxes=d.tolist(),
                                    roi=[x/640, y/360, (x+320)/640, (y+320)/360])
        if i % 25 == 0:
            print(m, i, group, flush=True)
    (OUT/f'{m}.json').write_text(json.dumps(data))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    frames = list(samples())
    assert len(frames) == 220
    for m in sys.argv[1:] or ['A', 'C']:
        replay(m, frames)
