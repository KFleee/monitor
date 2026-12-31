"""冻结本批已完成标注的 pending 和 v1/v2 训练样本，保留原始 JSON 与取舍记录。"""
import csv
from collections import defaultdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from prepare_dataset import convert_shape
from versioning import WEB, OUTPUT, REGISTRY, digest, history, read, verify, write


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def copy_pair(image, annotation, target, image_hash, json_hash):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.with_suffix(".json").exists():
        raise ValueError(f"文件名冲突 {target}")
    shutil.copyfile(image, target)
    shutil.copyfile(annotation, target.with_suffix(".json"))
    verify(target, image_hash)
    verify(target.with_suffix(".json"), json_hash)


def freeze(folder):
    source = folder / "source"
    registry = read(REGISTRY)
    previous = history(dict(versions={v: registry["versions"][v] for v in ("v1", "v2")}))
    first, latest = ({r["image_sha256"]: r for r in rows(p)} for p in previous)
    if any(k not in latest or latest[k]["split"] != r["split"] for k, r in first.items()):
        raise ValueError("v2 未完整继承 v1")
    dataset = previous[-1].parent
    for key, r in latest.items():
        if r["split"] == "train":
            name = Path(r["source"])
            copy_pair(dataset / "images/train" / name.name,
                      dataset / "annotations/train" / name.with_suffix(".json").name,
                      source / name, key, r["json_sha256"])

    old = verify(OUTPUT / "v3-prep/split.csv", "c414aa053eb1a7f8aeb808e0052ccf37019a6902dc106a1cc4206627ff547b1e")
    slots = {r["image_sha256"]: r for r in rows(old)}
    pending = WEB / "dataset-pending"
    images = sorted(p for p in pending.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if {p.with_suffix(".json") for p in images} != set(pending.rglob("*.json")):
        raise ValueError("pending 图片与 JSON 未配对")
    groups = defaultdict(list)
    for image in images:
        groups[digest(image)].append(image)
    if groups.keys() & latest.keys() or any(r["split"] != "train" and k not in groups for k,r in slots.items()):
        raise ValueError("发现历史重复样本或缺失的留出样本")
    audit, split, confirmed = [], [], {}
    for key, group in sorted(groups.items()):
        # 同一帧独立标过多次，取最后保存的整份标注，避免叠加近似框。
        chosen = max(group, key=lambda p: (p.with_suffix(".json").stat().st_mtime_ns, p.name))
        rel = str(chosen.relative_to(pending))
        part = slots[key]["split"] if key in slots else "train"
        if key not in slots and not (chosen.name[5:13] == "20261222" or chosen.name[5:16] >= "20261224_17"):
            raise ValueError(f"计划外样本可能与留出时段重叠 {rel}")
        for image in group:
            annotation = image.with_suffix(".json")
            j = read(annotation)
            w, h = j["imageWidth"], j["imageHeight"]
            labels = [convert_shape(s, w, h)[0] for s in j["shapes"]]
            if j["imagePath"] != image.name or len(set(labels)) != len(labels):
                raise ValueError(f"异常标注 {image}")
            pending_boxes = sum(s.get("review_status") == "pending" for s in j["shapes"])
            sha = digest(annotation)
            path = str(image.relative_to(pending))
            audit.append(dict(image=path, selected=rel, split=part, image_sha256=key, json_sha256=sha,
                              boxes=len(labels), checked=j.get("checked"), pending_boxes=pending_boxes,
                              modified_ns=annotation.stat().st_mtime_ns))
            if image != chosen:
                backup = folder / "duplicates" / Path(path).with_suffix(".json")
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(annotation, backup)
                continue
            if j.get("checked") is not True or pending_boxes:
                confirmed[rel] = sha
            copy_pair(image, annotation, source / rel, key, sha)
            split.append(dict(image_sha256=key, split=part, channel=image.name.split("_")[0],
                              width=w, height=h, image=rel, json_sha256=sha))
    save_csv(folder / "pending.csv", audit)
    save_csv(folder / "split.csv", split)
    write(folder / "audit.json", dict(pending=len(audit), unique=len(split), confirmed=confirmed,
                                     added=len(groups.keys()-slots.keys()), removed=len(slots.keys()-groups.keys()),
                                     split_sha256=digest(folder / "split.csv")))


if __name__ == "__main__":
    target = OUTPUT / "v3-import"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        freeze(Path(tmp))
        Path(tmp).rename(target)
    print((target / "audit.json").read_text())
