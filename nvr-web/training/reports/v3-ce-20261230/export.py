"""按 v3 登记权重在实验目录导出矩形 CoreML 包，发布目录只读。"""
import json
import shutil

import torch
from ultralytics import YOLO

from infer import check, WEB, SRC, OUT, SIZES


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    entry = json.loads((WEB/'training/versions.json').read_text())['versions']['v3']
    OUT.mkdir(parents=True, exist_ok=True)
    for model, meta in [('A', entry), ('C', entry['retained']['v3-C'])]:
        path = WEB/meta['weights']
        check(path, meta['sha256'])
        for width, height in SIZES.values():
            if width == 640:
                if model == 'A':
                    for rel, digest in entry['exports'].items():
                        if '.mlpackage/' in rel:
                            check(WEB/rel, digest)
                    continue
                target = SRC/'c.pt'
            else:
                target = OUT/f'{model}{width}.pt'
            if target.exists():
                check(target, meta['sha256'])
            else:
                shutil.copyfile(path, target)
            if not target.with_suffix('.mlpackage').exists():
                YOLO(str(target)).export(format='coreml', imgsz=(height, width), batch=1,
                                         dynamic=False, device='cpu', quantize=16,
                                         nms=False, max_det=300)


if __name__ == '__main__':
    main()
