"""对同一批 CoreML 框回放单帧 NMS。按原始图片独立评估，不把抽样图拼成轨迹。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from check_export import load_backend
from evaluate import IMGSZ, IOU, ROOT, THRESHOLDS, iou, load_split

sys.path.insert(0, str(ROOT))
from adaptive_tracker import _observations
from frame_nms import frame_nms_indices


def measure(gt, rows, threshold):
    """与 evaluate.score 的贪心匹配顺序一致，误报再拆出重复命中已匹配标注的框。"""
    remaining = list(range(len(gt)))
    tp = duplicate = fp = 0
    for row in sorted(rows, key=lambda x: -x[4]):
        if row[4] < threshold:
            continue
        overlaps = [iou(row, box) for box in gt]
        idx = max(remaining, key=overlaps.__getitem__, default=None)
        if idx is not None and overlaps[idx] >= IOU:
            remaining.remove(idx)
            tp += 1
        else:
            fp += 1
            duplicate += int(max(overlaps, default=0) >= IOU)
    return Counter(images=1, people=len(gt), boxes=tp+fp, tp=tp, fp=fp,
                   fn=len(remaining), duplicate=duplicate)


def compare(samples, predictions):
    counts = defaultdict(Counter)
    changes = []
    for name, (channel, gt) in samples.items():
        rows = np.asarray(predictions[name], dtype=np.float32).reshape(-1, 5)
        if not np.isfinite(rows).all() or np.any(rows[:, 2:4] <= rows[:, :2]):
            raise ValueError(f"无效预测框 {name}")
        old = _observations(rows, None, .40, [], 0., False)
        variants = {"raw": rows.tolist(),
                    "old": [(*o.box, o.score) for o in old],
                    "adaptive": rows[frame_nms_indices(rows)].tolist()}
        for threshold in THRESHOLDS:
            results = {}
            for stage, output in variants.items():
                results[stage] = measure(gt, output, threshold)
                for group in ("all", channel):
                    counts[group, threshold, stage].update(results[stage])
            before, after = results["old"], results["adaptive"]
            if after != before:
                changes.append(dict(image=name, threshold=threshold,
                                    **{f"delta_{k}": after[k]-before[k]
                                       for k in ("tp", "fp", "fn", "duplicate")}))
    return [dict(channel=ch, threshold=threshold, stage=stage, **values)
            for (ch, threshold, stage), values in counts.items()], changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v2")
    parser.add_argument("--dataset", type=Path, help="与 --model 同时指定，可独立于版本表评估")
    parser.add_argument("--model", type=Path, help="CoreML 模型包")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=["train", "val", "test"])
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.model):
        parser.error("--dataset 和 --model 需同时指定")
    if args.dataset:
        data, model = args.dataset.resolve(), args.model.resolve()
        if not model.is_dir() or model.suffix != ".mlpackage":
            parser.error("--model 应指向 .mlpackage")
        exports = {str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in model.rglob("*") if p.is_file()}
    else:
        if not (ROOT / "training/versions.json").is_file():
            parser.error("无本机版本表，请用 --dataset 和 --model 指定样本和权重")
        import versioning as v
        entry = v.read(v.REGISTRY)["versions"][args.version]
        data = v.snapshot(args.version, entry)
        exports = entry.get("deployment", entry)["exports"]
        for file, digest in exports.items():
            v.verify(ROOT/file, digest)
        model = ROOT / next(key.split(".mlpackage/")[0]+".mlpackage"
                            for key in exports if ".mlpackage/" in key)
    args.output.mkdir(parents=True, exist_ok=True)
    infer = None
    for split in args.splits:
        digest, samples = load_split(data, split)
        meta = dict(manifest_sha256=digest, exports=exports)
        path = args.output / f"{split}-raw.json"
        if not path.exists():
            if infer is None:
                infer, _ = load_backend(model, IMGSZ, 1)
            raw = {}
            for name in samples:
                frame = cv2.imread(str(data/"images"/split/name))
                raw[name] = np.asarray(infer(frame), np.float32).reshape(-1, 5).tolist()
            path.write_text(json.dumps(dict(**meta, predictions=raw), allow_nan=False))
        saved = json.loads(path.read_text())
        predictions = saved.pop("predictions")
        if saved != meta or predictions.keys() != samples.keys():
            raise ValueError(f"预测缓存与数据或模型不匹配 {path}")
        metrics, changes = compare(samples, predictions)
        for row in metrics:
            if row["channel"] == "all":
                print(split, row)
        with (args.output / f"{split}-metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0])
            writer.writeheader()
            writer.writerows(metrics)
        (args.output / f"{split}-changes.json").write_text(json.dumps(changes, indent=2))


if __name__ == "__main__":
    main()
