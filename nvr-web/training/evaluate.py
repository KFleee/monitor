"""对照两种预训练模型及两阶段权重的单帧人体检测效果。"""

import argparse
import csv
import gc
import json
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.10, 0.40)
IOU = 0.50
IMGSZ = 640


def load_split(dataset, split):
    """用固定清单确认只评估当初划分的样本，空标签和缺失标签分开处理。"""
    manifest = dataset / "manifest.csv"
    summary = json.loads((dataset / "summary.json").read_text(encoding="utf-8"))
    digest = sha256(manifest.read_bytes()).hexdigest()
    if summary["manifest_sha256"] != digest:
        raise ValueError("划分清单已改变")
    samples = {}
    with manifest.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            name = Path(row["source"]).name
            image = dataset / "images" / split / name
            label = dataset / "labels" / split / (image.stem + ".txt")
            raw = label.read_bytes()
            if sha256(image.read_bytes()).hexdigest() != row["image_sha256"] or (
                sha256(raw).hexdigest() != row["label_sha256"]
            ):
                raise ValueError(f"样本与划分清单不匹配 {name}")
            boxes = []
            for line in raw.decode().splitlines():
                cls, x, y, w, h = map(float, line.split())
                if cls != 0:
                    raise ValueError(f"非 person 类别 {label}")
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            samples[name] = row["channel"], boxes
    if not samples or len(samples) != summary["splits"][split]["images"]:
        raise ValueError("样本数量与清单不匹配")
    return digest, samples


def iou(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return dx * dy / (area_a + area_b - dx * dy)


def score(gt, predictions, threshold):
    """按置信度从高到低，每个预测只匹配尚未命中的最大 IoU 标注框。"""
    remaining = list(gt)
    selected = [p for p in predictions if p[4] >= threshold]
    for pred in sorted(selected, key=lambda p: p[4], reverse=True):
        if not remaining:
            break
        best = max(remaining, key=lambda box: iou(pred, box))
        if iou(pred, best) >= IOU:
            remaining.remove(best)
    tp = len(gt) - len(remaining)
    return Counter(images=1, tp=tp, fp=len(selected) - tp, fn=len(remaining),
                   empty=int(not gt), false_alarm_images=int(not gt and bool(selected)))


def aggregate(results, samples):
    groups = defaultdict(lambda: {f"{c:.2f}": Counter() for c in THRESHOLDS})
    pending = samples.copy()
    for result in results:
        channel, gt = pending.pop(Path(result.path).name)
        height, width = result.orig_shape
        predictions = [(x1 / width, y1 / height, x2 / width, y2 / height, conf)
                       for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist() if cls == 0]
        for c in THRESHOLDS:
            counts = score(gt, predictions, c)
            for group in ("all", channel):
                groups[group][f"{c:.2f}"].update(counts)
    if pending:
        raise ValueError(f"有 {len(pending)} 张图片未返回预测结果")
    for by_conf in groups.values():
        for m in by_conf.values():
            m["precision"] = m["tp"] / (m["tp"] + m["fp"]) if m["tp"] + m["fp"] else None
            m["recall"] = m["tp"] / (m["tp"] + m["fn"]) if m["tp"] + m["fn"] else None
            m["false_alarm_rate"] = m["false_alarm_images"] / m["empty"] if m["empty"] else None
    return dict(groups)


def markdown(report):
    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    split = "测试集" if report["split"] == "test" else "验证集"
    lines = [f"# {split}人体检测对照", "",
             f"各模型使用 PyTorch 权重、MPS 和 {IMGSZ} × {IMGSZ} 输入，按置信度降序逐帧匹配，"
             f"IoU ≥ {IOU:.2f}。每个框最多匹配一次。结果不含跟踪和姿态融合。",
             "空图误报按出现检测框的空标图数除以全部空标图数计算。分母为零用「—」表示。", ""]
    models = report["models"]
    for group in sorted(models["yolo26s"]):
        first = models["yolo26s"][group]["0.10"]
        title = "整体" if group == "all" else group
        lines.extend([f"## {title} · {first['images']} 张图 · {first['tp'] + first['fn']} 个人体框", "",
                      "| 模型 | 阈值 | 精确率 | 召回率 | TP | FP | FN | 空图误报 | 误报率 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for threshold in models["yolo26s"][group]:
            for model, metrics in models.items():
                m = metrics[group][threshold]
                lines.append(f"| {model} | {threshold} | {percent(m['precision'])} | {percent(m['recall'])} | "
                             f"{m['tp']} | {m['fp']} | {m['fn']} | {m['false_alarm_images']}/{m['empty']} | "
                             f"{percent(m['false_alarm_rate'])} |")
        lines.append("")
    return "\n".join(lines)


def evaluate(run, dataset, split):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "training-output" / "config"))
    import torch
    from ultralytics import YOLO

    weights = {name: ROOT / "models" / f"{name}.pt" for name in ("yolo26s", "yolo26n")}
    weights.update({s: run / s / "weights" / "best.pt" for s in ("stage1", "stage2")})
    for path in weights.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用")
    digest, samples = load_split(dataset, split)
    if sha256((run / "manifest.csv").read_bytes()).hexdigest() != digest:
        raise ValueError("评估数据划分与训练时不一致")
    report = dict(split=split, manifest_sha256=digest, imgsz=IMGSZ, iou=IOU, device="mps", models={})
    for name, path in weights.items():
        print(f"评估 {name} / {split} · {len(samples)} 张", flush=True)
        model = YOLO(path)
        if model.task != "detect" or model.names[0] != "person":
            raise ValueError(f"{path} 不是类别 0 为 person 的检测模型")
        # Ultralytics 先按严格大于过滤，再用 score() 实现两个含边界的阈值。
        results = model.predict(source=dataset / "images" / split, imgsz=IMGSZ, rect=False, device="mps",
                                stream=True, batch=4, conf=min(THRESHOLDS) - 1e-5, classes=[0],
                                max_det=300, verbose=False, save=False)
        report["models"][name] = aggregate(results, samples)
        del results, model
        gc.collect()
        torch.mps.empty_cache()
    out = run / f"{split}_metrics"
    out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out.with_suffix(".md"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "training-output" / "dataset")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.dataset.resolve(), args.split)
