"""对比同一版的父模型、全量和两阶段权重，兼容首轮历史报告。"""

import argparse
import csv
import gc
import json
import os
import math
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
            original = Path(row["source"]).name
            name = row.get("input_name", original)
            image = dataset / "images" / split / name
            label = dataset / "labels" / split / (image.stem + ".txt")
            raw = label.read_bytes()
            image_hash = row.get("input_sha256", row["image_sha256"])
            if image_hash != row["image_sha256"]:
                if sha256((dataset / "originals" / original).read_bytes()).hexdigest() != row["image_sha256"]:
                    raise ValueError(f"高清原图与清单不匹配 {original}")
            if sha256(image.read_bytes()).hexdigest() != image_hash or (
                sha256(raw).hexdigest() != row["label_sha256"]
            ):
                raise ValueError(f"样本与划分清单不匹配 {name}")
            if "version" in summary:
                annotation = dataset / "annotations" / split / (image.stem + ".json")
                if sha256(annotation.read_bytes()).hexdigest() != row["json_sha256"]:
                    raise ValueError(f"原始 JSON 与划分清单不匹配 {name}")
            boxes = []
            for line in raw.decode().splitlines():
                cls, x, y, w, h = map(float, line.split())
                if cls != 0:
                    raise ValueError(f"非 person 类别 {label}")
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            samples[name] = row["channel"], boxes
    if not samples or len(samples) != summary["splits"][split]["images"]:
        raise ValueError("样本数量与清单不匹配")
    if "version" in summary:
        for part, suffix in (("images", None), ("labels", ".txt"), ("annotations", ".json")):
            folder = dataset / part / split
            expected = {folder / (Path(n).stem + suffix if suffix else n) for n in samples}
            actual = {f for f in folder.rglob("*") if f.is_file() and f.name != ".DS_Store"}
            if actual != expected or any(f.is_symlink() for f in actual):
                raise ValueError(f"{folder} 文件与清单不一致")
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


def aggregate(results, samples, cohorts=None, empty_neg=None):
    groups = defaultdict(lambda: {f"{c:.2f}": Counter() for c in THRESHOLDS})
    pending = samples.copy()
    for result in results:
        name = Path(result.path).name
        channel, gt = pending.pop(name)
        groups_for_frame = ["all", channel]
        if cohorts:
            groups_for_frame.append(cohorts[name])
        if empty_neg and name in empty_neg and not gt:
            groups_for_frame.append("empty_neg")
        height, width = result.orig_shape
        predictions = [(x1 / width, y1 / height, x2 / width, y2 / height, conf)
                       for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist() if cls == 0]
        for c in THRESHOLDS:
            counts = score(gt, predictions, c)
            for group in groups_for_frame:
                groups[group][f"{c:.2f}"].update(counts)
    if pending:
        raise ValueError(f"有 {len(pending)} 张图片未返回预测结果")
    for by_conf in groups.values():
        for m in by_conf.values():
            m["precision"] = m["tp"] / (m["tp"] + m["fp"]) if m["tp"] + m["fp"] else None
            m["recall"] = m["tp"] / (m["tp"] + m["fn"]) if m["tp"] + m["fn"] else None
            m["false_alarm_rate"] = m["false_alarm_images"] / m["empty"] if m["empty"] else None
    return dict(groups)


def contrasts(report):
    """在同一划分上计算改变单个训练条件的指标差。"""
    from versioning import BASE_ROUTES, DATA_ROUTES, INPUT_ROUTES, INFERENCE_ROUTES, V4_ROUTES
    v4 = V4_ROUTES.keys() <= report["models"].keys()
    inference = INFERENCE_ROUTES.keys() <= report["models"].keys()
    if v4 or inference or INPUT_ROUTES.keys() <= report["models"].keys():
        lines = ["## 训练路线对照", "",
                 "各路线使用相同的真实子码流评估集。AP 和召回率的差值以百分点计，误报为图片数变化。"
                 "召回和空景误报的置信度为 0.40。", "",
                 "| 变化 | mAP50–95 | AP75 | 召回率 | 空景误报 |", "| --- | ---: | ---: | ---: | ---: |"]
        pairs = [
            ("全量加入模拟子码流", "mixed_full", "original_full"),
            ("两阶段加入模拟子码流", "mixed_two_stage", "original_two_stage"),
            ("原图组改为两阶段", "original_two_stage", "original_full"),
            ("混合组改为两阶段", "mixed_two_stage", "mixed_full"),
        ]
        if v4:
            pairs = [(f"{name} 全量改为两阶段", f"{prefix}_two_stage", f"{prefix}_full")
                     for prefix, name in (("v3a", "v3-A"), ("v3c", "v3-C"), ("base", "基座"))]
            for method, label in (("full", "全量"), ("two_stage", "两阶段")):
                pairs.extend([(f"{label}起点由基座改为 v3-A", f"v3a_{method}", f"base_{method}"),
                              (f"{label}起点由基座改为 v3-C", f"v3c_{method}", f"base_{method}"),
                              (f"{label}起点由 v3-A 改为 v3-C", f"v3c_{method}", f"v3a_{method}")])
        elif inference:
            pairs = [
                ("基座全量改为两阶段", "base_two_stage", "base_full"),
                ("全量起点由基座改为线上权重", "deployed_full", "base_full"),
            ]
        elif BASE_ROUTES.keys() <= report["models"].keys():
            pairs.extend([
                ("原图全量从原始基座起训", "base_full", "original_full"),
                ("原图两阶段从原始基座起训", "base_two_stage", "original_two_stage"),
                ("原始基座组改为两阶段", "base_two_stage", "base_full"),
            ])
        for label, after, before in pairs:
            a, b = (report["models"][key]["all"]["0.40"] for key in (after, before))
            ap, ap75 = (100 * (report["map"][after][k] - report["map"][before][k])
                        for k in ("map50_95", "map75"))
            recall = 100 * (a["recall"] - b["recall"])
            alarms = a["false_alarm_images"] - b["false_alarm_images"]
            lines.append(f"| {label} | {ap:+.2f} | {ap75:+.2f} | {recall:+.2f} | {alarms:+d} |")
        return lines + [""]
    if not DATA_ROUTES.keys() <= report["models"].keys():
        return []
    pairs = [
        ("全量加入 v1 数据", "combined_full", "new_full"),
        ("两阶段加入 v1 数据", "combined_two_stage", "new_two_stage"),
        ("新增组改为两阶段", "new_two_stage", "new_full"),
        ("合并组改为两阶段", "combined_two_stage", "combined_full"),
    ]
    def delta(a, b):
        return "—" if a is None or b is None else f"{100 * (a-b):+.2f}"
    lines = ["## 四组对照", "",
             "每行只改变一个条件。mAP 和召回率变化以百分点计，空景误报为图片数变化，负数表示误报减少。"
             "召回和误报按置信度 0.40 统计。两组的轮数上限相同，合并组每轮训练图片更多。", "",
             "| 变化 | mAP50–95 | 新增召回 | 历史召回 | 空景误报 |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, after, before in pairs:
        a, b = (report["models"][key] for key in (after, before))
        change = delta(report["map"][after]["map50_95"], report["map"][before]["map50_95"])
        recalls = [delta(a[g]["0.40"]["recall"], b[g]["0.40"]["recall"])
                   if g in a and g in b else "—" for g in ("new", "inherited")]
        alarms = a["all"]["0.40"]["false_alarm_images"] - b["all"]["0.40"]["false_alarm_images"]
        lines.append(f"| {label} | {change} | {recalls[0]} | {recalls[1]} | {alarms:+d} |")
    return lines + [""]


def markdown(report):
    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    split = "测试集" if report["split"] == "test" else "验证集"
    lines = [f"# {split}人体检测对照", "",
             f"各模型使用 PyTorch 权重、MPS 和 {IMGSZ} × {IMGSZ} 输入，按置信度降序逐帧匹配，"
             f"IoU ≥ {IOU:.2f}。每个框最多匹配一次。结果不含跟踪和姿态融合。",
             "空图误报按出现检测框的空标图数除以全部空标图数计算。分母为零用「—」表示。", ""]
    models = report["models"]
    reference = next(iter(models.values()))
    if "map" in report:
        lines.extend(["| 模型 | mAP50 | AP75 | mAP50–95 |", "| --- | ---: | ---: | ---: |"])
        for name, values in report["map"].items():
            ap75 = f"{values['map75']:.5f}" if "map75" in values else "—"
            lines.append(f"| {name} | {values['map50']:.5f} | {ap75} | {values['map50_95']:.5f} |")
        lines.append("")
    if "comparison" in report:
        decision = report["comparison"]
        winner = decision["winner"] or "并列"
        baseline = "超过" if decision["beats_parent"] else "未超过"
        lines.extend([f"验证集结果为 {winner}，最优候选{baseline}父模型。上线需另行确认。", ""])
    lines.extend(contrasts(report))
    titles = {"all": "整体", "new": "新增样本", "inherited": "历史样本", "empty_neg": "neg 目录的已确认空景"}
    for group in [g for g in titles if g in reference] + sorted(reference.keys() - titles.keys()):
        first = reference[group]["0.10"]
        title = titles.get(group, group)
        lines.extend([f"## {title} · {first['images']} 张图 · {first['tp'] + first['fn']} 个人体框", "",
                      "| 模型 | 阈值 | 精确率 | 召回率 | TP | FP | FN | 空图误报 | 误报率 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for threshold in reference[group]:
            for model, metrics in models.items():
                m = metrics[group][threshold]
                lines.append(f"| {model} | {threshold} | {percent(m['precision'])} | {percent(m['recall'])} | "
                             f"{m['tp']} | {m['fp']} | {m['fn']} | {m['false_alarm_images']}/{m['empty']} | "
                             f"{percent(m['false_alarm_rate'])} |")
        lines.append("")
    return "\n".join(lines)


def comparison_markdown(val, test):
    """仅展示已锁定的验证集决策，测试集用于描述最终效果。"""
    if val["split"] != "val" or test["split"] != "test" or any(
        val[k] != test[k] for k in ("manifest_sha256", "weights_sha256")
    ):
        raise ValueError("汇总所用的划分或权重不匹配")
    decision = val["comparison"]
    parent = decision["parent"]
    winner = decision["winner"] or "多组并列"
    better = "超过" if decision["beats_parent"] else "未超过"
    base = test["map"][parent]["map50_95"]
    lines = ["# 人体检测微调对照", "",
             f"验证集最优候选为 {winner}，按选版规则{better} {parent}。测试集只用于报告。未自动部署。", "",
             "下表的精确率、召回率及空景误报来自测试集，置信度为 0.40。差值以百分点计。", "",
             f"| 权重 | 验证 mAP50–95 | 测试 mAP50–95 | 测试相对 {parent} | 精确率 | 召回率 | 空景误报 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, groups in test["models"].items():
        m = groups["all"]["0.40"]
        ap = test["map"][name]["map50_95"]
        precision = "—" if m["precision"] is None else f"{m['precision']:.1%}"
        lines.append(f"| {name} | {val['map'][name]['map50_95']:.2%} | {ap:.2%} | "
                     f"{100 * (ap-base):+.2f} | {precision} | {m['recall']:.1%} | "
                     f"{m['false_alarm_images']}/{m['empty']} |")
    lines.extend(["", "[验证集明细](val_metrics.md) · [测试集明细](test_metrics.md) · [选版记录](comparison.json)", ""])
    lines.extend(contrasts(test))
    lines.extend(["## 损失曲线", ""])
    lines.extend(f"- [{name}]({name}/loss.png)" for name in test["models"] if name != parent)
    return "\n".join(lines) + "\n"


def run_dataset(run):
    """首轮的运行目录名是 round1，数据快照和后续版本统一使用 vN。"""
    from versioning import REGISTRY, read, snapshot
    if (run / "plan.json").is_file():
        spec = read(run / "plan.json")
        return snapshot(spec["version"], spec)
    for version, entry in read(REGISTRY)["versions"].items():
        if "run" in entry and run == ROOT / entry["run"]:
            return snapshot(version, entry)
    raise ValueError("找不到对应的版本数据集，请通过 --dataset 指定历史数据集")


def evaluate(run, dataset, split, *, interim=None):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "training-output" / "config"))
    import torch
    from ultralytics import YOLO

    from versioning import candidates, digest as file_digest, read, summarize, write
    spec = read(run / "plan.json") if (run / "plan.json").exists() else None
    if interim is not None and (not spec or split != "val" or interim not in spec["routes"]):
        raise ValueError("阶段性评估只能对计划中的候选使用验证集")
    if spec:
        if dataset.resolve() != run_dataset(run):
            raise ValueError("评估目录与本版训练快照不一致")
        weights = candidates(run, spec)
        baseline = spec.get("baseline", spec["parent"])
        if interim is not None:
            weights = {key: weights[key] for key in (baseline, interim)}
    else:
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
    cohorts, empty_neg = {}, set()
    if spec:
        with (dataset / "manifest.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                path = Path(row["source"])
                if row.get("cohort"):
                    cohorts[path.name] = row["cohort"]
                if path.parts[0] == "neg" and row["boxes"] == "0":
                    empty_neg.add(path.name)
        hashes = {name: file_digest(path) for name, path in weights.items()}
        if digest != spec["manifest_sha256"]:
            raise ValueError("版本数据已改变")
        if split == "test" and hashes != read(run / "comparison.json")["weights_sha256"]:
            raise ValueError("测试权重与验证时不一致")
        report.update(weights_sha256=hashes, map={})
    for name, path in weights.items():
        print(f"评估 {name} / {split} · {len(samples)} 张", flush=True)
        model = YOLO(path)
        if model.task != "detect" or model.names[0] != "person":
            raise ValueError(f"{path} 不是类别 0 为 person 的检测模型")
        if spec:
            metrics = model.val(data=str(dataset / "dataset.yaml"), split=split, imgsz=IMGSZ,
                                device="mps", batch=4, workers=0, rect=False, plots=False,
                                project=str(run / "metrics" / ("interim" if interim else split)),
                                name=name, exist_ok=True)
            scores = dict(map50=float(metrics.box.map50), map50_95=float(metrics.box.map))
            if spec.get("input_comparison") or spec.get("inference_input"):
                scores["map75"] = float(metrics.box.map75)
            if not all(map(math.isfinite, scores.values())):
                raise ValueError(f"无效的 mAP 指标 {name}")
            report["map"][name] = scores
            del metrics
        # Ultralytics 先按严格大于过滤，再用 score() 实现两个含边界的阈值。
        results = model.predict(source=dataset / "images" / split, imgsz=IMGSZ, rect=False, device="mps",
                                stream=True, batch=4, conf=min(THRESHOLDS) - 1e-5, classes=[0],
                                max_det=300, verbose=False, save=False)
        report["models"][name] = aggregate(results, samples, cohorts, empty_neg)
        del results, model
        gc.collect()
    if spec and split == "val" and interim is None:
        decision = summarize(report, baseline)
        report["comparison"] = decision
        write(run / "comparison.json", decision)
    out = run / (f"interim_{interim}" if interim else f"{split}_metrics")
    out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    write(out.with_suffix(".json"), report)
    if spec and split == "test":
        summary = comparison_markdown(read(run / "val_metrics.json"), report)
        tmp = run / ".comparison.md.tmp"
        tmp.write_text(summary, encoding="utf-8")
        tmp.replace(run / "comparison.md")
    print(out.with_suffix(".md"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--interim", help="仅在验证集上与父模型对照，不锁定选版结果")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    dataset = args.dataset or run_dataset(args.run.resolve())
    evaluate(args.run.resolve(), dataset.resolve(), args.split, interim=args.interim)
