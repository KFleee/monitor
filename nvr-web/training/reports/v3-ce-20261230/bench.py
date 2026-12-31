"""按实际顺序串行调用，直接计入选窗、裁剪和合并。"""
from time import perf_counter, sleep

import coremltools as ct
import cv2
import numpy as np

from infer import WEB, OUT, SRC, SIZES, FIXED, detect, dynamic_roi
from replay import merge_detail, write


def run(models, mode, ch, hd, sub):
    base, _, extra = mode.partition('+')
    key = 'area' if base == 'sub' else base
    rows = detect(models[key], SIZES[key], sub if base == 'sub' else hd)
    if extra:
        x, y = FIXED[ch] if extra == 'E1' else dynamic_roi(rows.tolist(), ch)
        s = hd.shape[1] // 640
        roi = x/640, y/360, (x+320)/640, (y+320)/360
        crop = hd[y*s:(y+320)*s, x*s:(x+320)*s]
        detail = detect(models['area'], SIZES['area'], crop)
        rows = merge_detail(rows, detail, roi)
    return rows


def measure(m):
    base = WEB/'models/yolo26s_person_v3_640.mlpackage' if m == 'A' else SRC/'c.mlpackage'
    models = {k: ct.models.MLModel(str(base if k == 'area' else OUT/f'{m}{w}.mlpackage'),
                                  compute_units=ct.ComputeUnit.ALL)
              for k, (w, _) in SIZES.items()}
    modes = ['sub', 'area', 'C1', 'C2', 'sub+E1', 'sub+E2', 'area+E1', 'area+E2',
             'C1+E1', 'C1+E2', 'C2+E1', 'C2+E2']
    # 各方案均在相同的四路样本上逐帧串行执行，轮换先后顺序。
    times = {k: [] for k in modes}
    for i in range(48):
        ch = f'ch{(2, 5, 6, 9)[i%4]:02d}'
        name = f'{ch}_{2*(i//4):02d}'
        frames = [cv2.imread(str(SRC/'pairs'/f'{name}_{src}.png')) for src in ('hd', 'sub')]
        if i == 0:
            for _ in range(3):
                for k in SIZES:
                    run(models, k, ch, *frames)
        j = (i*5) % len(modes)
        for k in modes[j:]+modes[:j]:
            sleep(.025)
            start = perf_counter()
            run(models, k, ch, *frames)
            times[k].append(1000*(perf_counter()-start))
    for mode, t in times.items():
        yield dict(model=m, mode=mode, frames=len(t), p50_ms=float(np.median(t)),
                   p95_ms=float(np.percentile(t, 95)), mean_ms=float(np.mean(t)))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    write('timing.csv', [r for m in 'AC' for r in measure(m)])
