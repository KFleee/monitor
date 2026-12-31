"""将已复核的新批次与 v3 原图合并，保留历史划分，校验快照后归档本批原件。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os

from import_v3 import copy_pair, rows, save_csv
from prepare_dataset import read_source
from versioning import OUTPUT, REGISTRY, WEB, history, read, verify, write, digest

BATCH = OUTPUT / "hard-20261230/manifest.csv"
PENDING = WEB / "dataset-pending"
IMPORT = OUTPUT / "v4-import"


def freeze(folder):
    manifests = history(read(REGISTRY))
    ds = OUTPUT / "v3/dataset"
    if manifests[-1].parent != ds:
        raise ValueError("需要已登记的 v3 快照")
    batch = {Path(row["pending"]).relative_to("dataset-pending").as_posix(): row
             for row in rows(BATCH)}
    records, excluded = read_source(PENDING)
    if excluded or len(records) != 144 or {r["source"] for r in records} != batch.keys():
        raise ValueError(f"待标目录与本批不符或未完成复核 {excluded}")
    known = {r["image_sha256"] for path in manifests for r in rows(path)}
    source = folder / "source"
    split = []
    for r in rows(ds / "manifest.csv"):
        rel = Path(r["source"])
        image = (ds / "originals" / rel.name if r["input_sha256"] != r["image_sha256"]
                 else ds / "images" / r["split"] / r["input_name"])
        ann = ds / "annotations" / r["split"] / rel.with_suffix(".json").name
        copy_pair(image, ann, source / rel, r["image_sha256"], r["json_sha256"])
        split.append(dict(image=str(rel), split=r["split"], image_sha256=r["image_sha256"],
                          json_sha256=r["json_sha256"], cohort="inherited"))
    for r in records:
        rel = r["source"]
        if r["image_sha256"] != batch[rel]["image_sha256"] or r["image_sha256"] in known:
            raise ValueError(f"原图变化或重复 {rel}")
        image = PENDING / rel
        copy_pair(image, image.with_suffix(".json"), source / rel, r["image_sha256"], r["json_sha256"])
        split.append(dict(image=rel, split="train", image_sha256=r["image_sha256"],
                          json_sha256=r["json_sha256"], cohort="new"))
    save_csv(folder / "split.csv", split)
    save_csv(folder / "pending.csv", [dict(image=r["source"], selected=r["source"], split="train",
                                          image_sha256=r["image_sha256"], json_sha256=r["json_sha256"],
                                          boxes=r["boxes"], checked=True) for r in records])
    write(folder / "audit.json", dict(images=len(records), inherited=len(split)-len(records),
                                      split_sha256=digest(folder / "split.csv")))


def archive():
    from train import check_data
    run = OUTPUT / "v4"
    dataset = check_data(run, read(run / "plan.json"))
    imported = {r["source"]: r for r in rows(dataset / "manifest.csv") if r["cohort"] == "new"}
    batch = rows(IMPORT / "pending.csv")
    if set(imported) != {r["image"] for r in batch} or len(batch) != 144:
        raise ValueError("归档批次不匹配")
    files = {}
    for r in batch:
        rel = Path(r["image"])
        if len(rel.parts) != 2 or rel.parts[0] not in ("motion", "pos", "neg"):
            raise ValueError(rel)
        for f, key in [(rel, "image_sha256"), (rel.with_suffix(".json"), "json_sha256")]:
            if imported[str(rel)][key] != r[key] or imported[str(rel)]["split"] != "train":
                raise ValueError(f)
            verify(PENDING / f, r[key])
            files[f] = r[key]
    dest = dataset / "reviewed-originals"
    dest.mkdir(mode=0o700)
    moved = []
    try:
        save_csv(dest / "archive.csv", batch)
        for f, key in files.items():
            (dest / f).parent.mkdir(exist_ok=True)
            verify(PENDING / f, key).rename(dest / f)
            moved.append(f)
        for f, key in files.items():
            verify(dest / f, key)
    except BaseException:
        for f in reversed(moved):
            if not os.path.lexists(PENDING / f):
                (dest / f).rename(PENDING / f)
        raise
    print(f"{len(batch)} 对原件已归档至 {dest}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "archive"])
    if parser.parse_args().action == "archive":
        archive()
    else:
        if IMPORT.exists():
            raise FileExistsError(IMPORT)
        with TemporaryDirectory(dir=OUTPUT) as tmp:
            freeze(Path(tmp))
            Path(tmp).rename(IMPORT)
        print(read(IMPORT / "audit.json"))
