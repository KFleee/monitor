"""将 X-AnyLabeling 人体框转换为独立的 YOLO 数据集，逐通道随机分层抽样。"""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def convert_shape(shape, width, height):
    if shape.get("shape_type") != "rectangle" or shape.get("label") != "person":
        raise ValueError("只接受 person 矩形框")
    points = shape["points"]
    if len(points) not in (2, 4) or any(len(pt) != 2 for pt in points):
        raise ValueError("矩形应有 2 个对角点或 4 个角点")
    if not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("坐标必须是有限数值")
    xs, ys = zip(*points)
    if len(set(xs)) != 2 or len(set(ys)) != 2 or len(set(zip(xs, ys))) != len(points):
        raise ValueError("矩形退化或角点异常")
    raw = (min(xs), min(ys), max(xs), max(ys))
    x1, y1, x2, y2 = clipped = (max(0, raw[0]), max(0, raw[1]),
                               min(width, raw[2]), min(height, raw[3]))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("裁剪后为空框")
    xywh = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
    return "0 " + " ".join(f"{v:.9f}" for v in xywh) + "\n", raw != clipped


def split_channel(records, seed, channel):
    """每组各留 15% 验证和测试，图片数四舍五入，再按最大余数分配正样本。"""
    total = len(records)
    holdout = (15 * total + 50) // 100
    targets = [total - 2 * holdout, holdout, holdout]
    rng = random.Random(f"{seed}:{channel}")
    positive = [r for r in records if r["boxes"]]
    negative = [r for r in records if not r["boxes"]]
    rng.shuffle(positive)
    rng.shuffle(negative)
    counts = [n * len(positive) // total for n in targets]
    remainder = len(positive) - sum(counts)
    order = list(range(3))
    rng.shuffle(order)  # 同余数时随机打破平局
    order.sort(key=lambda i: targets[i] * len(positive) % total, reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    for split, size, npos in zip(SPLITS, targets, counts):
        for pool, n in ((positive, npos), (negative, size - npos)):
            for _ in range(n):
                pool.pop()["split"] = split


def read_source(source, *, deduplicate=False, confirmed=None):
    images = {p for p in source.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    annotations = set(source.rglob("*.json"))
    if not images or {p.with_suffix(".json") for p in images} != annotations:
        raise ValueError("找不到配对数据，或存在缺少同名 JSON / 图片的样本")
    seen = {}
    stems = set()
    records, excluded = [], []
    for image in sorted(images):
        rel = image.relative_to(source).as_posix()
        channel = image.stem.partition("_")[0]
        if not re.fullmatch(r"ch\d+", channel) or image.stem in stems:
            raise ValueError(f"{rel} 通道名异常或文件名冲突")
        stems.add(image.stem)
        raw = image.with_suffix(".json").read_bytes()
        doc = json.loads(raw)
        if doc["imagePath"] != image.name or not isinstance(doc["shapes"], list):
            raise ValueError(f"{rel} 标注文件结构异常或图片名不匹配")
        # 本批已确认的残留标记仅对锁定的 JSON 原文有效。
        approved = (confirmed or {}).get(rel) == sha256(raw).hexdigest()
        if not approved and doc.get("checked") is not True:
            excluded.append({"source": rel, "reason": "unchecked"})
            continue
        if not approved and any(s.get("review_status") == "pending" for s in doc["shapes"]):
            excluded.append({"source": rel, "reason": "pending"})
            continue
        data = image.read_bytes()
        digest = sha256(data).hexdigest()
        with Image.open(BytesIO(data)) as im:
            im.load()
            width, height = im.size
            if (width, height) != (doc["imageWidth"], doc["imageHeight"]) or im.getexif().get(274, 1) != 1:
                raise ValueError(f"{rel} 图片尺寸或方向与标注不符")
        labels, clips = [], 0
        for shape in doc["shapes"]:
            try:
                label, clipped = convert_shape(shape, width, height)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{rel} 标注异常 {exc}") from exc
            if label in labels:
                raise ValueError(f"{rel} 存在重复框")
            labels.append(label)
            clips += int(clipped)
        if digest in seen:
            other, other_labels = seen[digest]
            if not deduplicate or other_labels != sorted(labels):
                raise ValueError(f"重复图片或复核标注冲突 {rel} 和 {other}")
            excluded.append(dict(source=rel, reason="duplicate", retained=other))
            continue
        seen[digest] = rel, sorted(labels)
        records.append(dict(source=rel, channel=channel, split=None, boxes=len(labels),
                            clipped=clips, image_sha256=digest, json_sha256=sha256(raw).hexdigest(),
                            labels="".join(labels)))
    return records, excluded


def counts(rows):
    return dict(images=len(rows), positive=sum(bool(r["boxes"]) for r in rows),
                negative=sum(not r["boxes"] for r in rows), boxes=sum(r["boxes"] for r in rows))


def stats(rows):
    return {"all": counts(rows), **{s: counts([r for r in rows if r["split"] == s]) for s in SPLITS}}


def assign_splits(records, seed, previous=()):
    """锁定历代已见图像的用途，只对新增样本按通道分层抽样。"""
    history = {}
    for manifest in previous:
        with manifest.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key, split = row["image_sha256"], row["split"]
                if split not in SPLITS or history.setdefault(key, split) != split:
                    raise ValueError(f"历史划分冲突 {key}")
    new = defaultdict(list)
    for r in records:
        r["split"] = history.get(r["image_sha256"])
        r["cohort"] = "new" if r["split"] is None else "inherited"
        if r["split"] is None:
            new[r["channel"]].append(r)
    for channel, rows in sorted(new.items()):
        split_channel(rows, seed, channel)
    return sum(map(len, new.values()))


def extend_snapshot(records, previous, excluded, policy, slots):
    """固定上一版训练、验证和测试归属，禁止更早的留出图片回流。"""
    if not previous or previous[-1].parent.parent.name != policy["inherit_splits"]:
        raise ValueError("历史快照与继承计划不符")
    seen = {}
    parent = {}
    for path in previous:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = row["image_sha256"]
                if seen.setdefault(key, row["split"]) != row["split"]:
                    raise ValueError(f"历史划分冲突 {key}")
                if path == previous[-1]:
                    parent[key] = row
    if excluded or not parent.keys() <= slots.keys() or {r["image_sha256"] for r in records} != slots.keys():
        raise ValueError("未覆盖完整的历史快照和本批标注")
    for r in records:
        key = r["image_sha256"]
        slot = slots[key]
        if r["source"] != slot["image"] or r["json_sha256"] != slot["json_sha256"]:
            raise ValueError(f"原图路径或标注与导入清单不符 {r['source']}")
        if key in parent:
            old = parent[key]
            if (slot["cohort"] != "inherited" or slot["split"] != old["split"]
                    or slot["image"] != old["source"] or slot["json_sha256"] != old["json_sha256"]):
                raise ValueError(f"历史划分或标注被修改 {r['source']}")
        elif key in seen or slot["split"] != "train" or slot["cohort"] != "new":
            raise ValueError(f"新增训练样本与历史记录冲突 {r['source']}")
        r.update(split=slot["split"], cohort=slot["cohort"])
    return len(slots) - len(parent)


def assign_input_splits(records, previous, source, excluded, policy):
    """历史留出集只作回归检查。新增组按采集时段固定，变体不单独入库。"""
    from versioning import verify

    manifest = verify(ROOT / policy["split_manifest"], policy["split_sha256"])
    with manifest.open(newline="") as f:
        slots = {}
        for row in csv.DictReader(f):
            digest = row["image_sha256"]
            if digest in slots or row["split"] not in SPLITS:
                raise ValueError(f"划分清单重复或无效 {digest}")
            slots[digest] = row
    if policy.get("inherit_splits"):
        return extend_snapshot(records, previous, excluded, policy, slots)
    inherited = {}
    for path in previous:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key, split = row["image_sha256"], row["split"]
                if split not in SPLITS or inherited.setdefault(key, split) != split or key in slots:
                    raise ValueError(f"历史划分冲突 {key}")
    keep = []
    channels = {s: set() for s in SPLITS}
    hd = 0
    for r in records:
        key = r["image_sha256"]
        if key in inherited:
            if inherited[key] != "train":
                excluded.append(dict(source=r["source"], reason="historical_holdout"))
                continue
            r.update(split="train", cohort="inherited")
        else:
            if key not in slots:
                excluded.append(dict(source=r["source"], reason="outside_input_plan"))
                continue
            row = slots[key]
            if "json_sha256" in row and (r["json_sha256"] != row["json_sha256"] or r["source"] != row["image"]):
                raise ValueError(f"标注与导入清单不符 {r['source']}")
            with Image.open(source / r["source"]) as image:
                size = image.size
            if size != (int(row["width"]), int(row["height"])) or row["channel"] != r["channel"]:
                raise ValueError(f"通道或尺寸不符 {r['source']}")
            split = row["split"]
            if split != "train" and size != tuple(policy["stream_size"]):
                raise ValueError(f"验证和测试只能使用真实子码流 {r['source']}")
            channels[split].add(r["channel"])
            hd += int(split == "train" and size == tuple(policy["hd_size"]))
            r.update(split=split, cohort="new")
        keep.append(r)
    expected = {row["channel"] for row in slots.values()}
    if not hd or not any(r["cohort"] == "inherited" for r in keep) or any(
            chs != expected for chs in channels.values()):
        raise ValueError("输入对照需要历史训练图、高清训练图和各目标通道已复核的训练、验证、测试样本")
    if policy.get("downsample"):
        expected_keys = slots.keys() | {k for k, split in inherited.items() if split == "train"}
        if excluded or {r["image_sha256"] for r in keep} != expected_keys:
            raise ValueError("必须完整覆盖历史训练集和本批去重后的全部标注")
    records[:] = keep
    return sum(r["cohort"] == "new" for r in records)


def inference_image(data, policy):
    """与 detector.NativeLink.send 相同的等比缩小，PNG 无损保存，补边交给加载器。"""
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    longest = max(h, w)
    size = policy["long_side"]
    if longest <= size:
        return None
    if policy["downsample"] != "INTER_AREA":
        raise ValueError("降采样方式与推理不符")
    target = tuple(max(1, round(x * size / longest)) for x in (w, h))
    resized = cv2.resize(frame, target, interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", resized)
    if not ok:
        raise ValueError("无法保存降采样图")
    return png.tobytes()


def prepare(source, output, seed, previous=(), *, version=None, compare_data=False, input_comparison=None,
            inference_input=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"保留已有数据，请指定新的 --output 目录 {output}")
    if output.is_relative_to(source):
        raise ValueError("输出目录不能位于原始数据内")
    records, excluded = read_source(source, deduplicate=bool(input_comparison),
                                    confirmed=(inference_input or {}).get("confirmed"))
    if input_comparison or inference_input:
        added = assign_input_splits(records, previous, source, excluded, input_comparison or inference_input)
    else:
        added = assign_splits(records, seed, previous)
    groups = defaultdict(list)
    for record in records:
        groups[record["channel"]].append(record)
    if {r["split"] for r in records} != set(SPLITS):
        raise ValueError("数据不足，无法划分非空的训练、验证和测试集")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as tmp:
        staging = Path(tmp)
        for split in SPLITS:
            for part in ("images", "labels", "annotations"):
                (staging / part / split).mkdir(parents=True)
        manifest = staging / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as f:
            fields = ["source", "channel", "split", "cohort", "boxes", "clipped",
                      "image_sha256", "json_sha256", "label_sha256"]
            if inference_input:
                fields += ["input_name", "input_sha256"]
                (staging / "originals").mkdir()
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in records:
                image = source / r["source"]
                split = r["split"]
                data = image.read_bytes()
                if sha256(data).hexdigest() != r["image_sha256"]:
                    raise ValueError(f"生成过程中原图被修改 {image}")
                annotation = image.with_suffix(".json")
                raw = annotation.read_bytes()
                if sha256(raw).hexdigest() != r["json_sha256"]:
                    raise ValueError(f"生成过程中标注被修改 {annotation}")
                name = image.name
                if inference_input:
                    png = inference_image(data, inference_input)
                    if png is not None:
                        if split != "train":
                            raise ValueError("留出集不允许高清图")
                        (staging / "originals" / name).write_bytes(data)
                        name, data = image.with_suffix(".png").name, png
                    r.update(input_name=name, input_sha256=sha256(data).hexdigest())
                (staging / "images" / split / name).write_bytes(data)
                (staging / "annotations" / split / annotation.name).write_bytes(raw)
                labels = r.pop("labels").encode()
                (staging / "labels" / split / (image.stem + ".txt")).write_bytes(labels)
                r["label_sha256"] = sha256(labels).hexdigest()
                writer.writerow(r)
        summary = dict(version=version, seed=seed, val_fraction=0.15, test_fraction=0.15, excluded=excluded,
                       new_images=added, inherited_images=len(records)-added,
                       cohorts={k: stats([r for r in records if r["cohort"] == k])
                                for k in ("new", "inherited")},
                       clipped_boxes=sum(r["clipped"] for r in records),
                       splits=stats(records), channels={ch: stats(rows) for ch, rows in sorted(groups.items())},
                       manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
        if input_comparison or inference_input:
            if inference_input:
                summary["inference_input"] = inference_input
                summary["downsampled"] = sum(r["input_sha256"] != r["image_sha256"] for r in records)
            else:
                summary["input_comparison"] = input_comparison
            denominator = len(records) if (inference_input or {}).get("inherit_splits") else added
            summary["val_fraction"] = summary["splits"]["val"]["images"] / denominator
            summary["test_fraction"] = summary["splits"]["test"]["images"] / denominator
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
        yaml = (f"path: {json.dumps(str(output), ensure_ascii=False)}\n"
                "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n")
        (staging / "dataset.yaml").write_text(yaml, encoding="utf-8")
        if compare_data:
            new = [r for r in records if r["split"] == "train" and r["cohort"] == "new"]
            if not new or len(new) == summary["splits"]["train"]["images"]:
                raise ValueError("数据对照需要同时包含新、旧训练样本")
            paths = "".join(f"./images/train/{Path(r['source']).name}\n" for r in new)
            (staging / "train-new.txt").write_text(paths, encoding="utf-8")
            (staging / "new.yaml").write_text(yaml.replace("train: images/train", "train: train-new.txt"),
                                              encoding="utf-8")
        staging.rename(output)
    print(output / "dataset.yaml")
    print(json.dumps(summary["splits"], indent=2))
    print("manifest SHA-256", summary["manifest_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dataset-labeled")
    parser.add_argument("--output", type=Path, required=True, help="独立试转换目录，正式版本由 train.py start 生成")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve(), args.seed)
