"""在离线实验目录导出与 v3-A 规格相同的 CoreML 模型。"""
from pathlib import Path
import json, hashlib, shutil
WEB = Path(__file__).resolve().parents[3]
OUT = WEB/'training-output/v4-backtest-20261231'
V4 = WEB/'training-output/v4'
MODELS = ['v3-A','base_full','v3c_two_stage','v3a_full','v3a_two_stage','v3c_full','base_two_stage']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def package(m):
    return WEB/'models/yolo26s_person_v3_640.mlpackage' if m=='v3-A' else OUT/f'{m}.mlpackage'

if __name__=='__main__':
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    expected=json.loads((V4/'comparison.json').read_text())['weights_sha256']
    entry=json.loads((WEB/'training/versions.json').read_text())['versions']['v3']
    for rel,h in entry['exports'].items():
        if '.mlpackage/' in rel:
            assert digest(WEB/rel)==h
    for m in MODELS[1:]:
        source=V4/m/('unfrozen' if m.endswith('full') else 'stage2')/'weights/best.pt'
        assert digest(source)==expected[m],m
        if package(m).exists():
            continue
        target=OUT/f'{m}.pt'
        shutil.copyfile(source,target)
        YOLO(str(target)).export(format='coreml', imgsz=640, batch=1, dynamic=False,
                                 device='cpu', quantize=16, nms=False, max_det=300)
