"""Two-stage YOLO26s fine-tuning on Apple Silicon. Run from the project venv."""
import argparse
import csv
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

WEB = Path(__file__).resolve().parents[1]
OUTPUT = WEB / "training-output"
DATA = OUTPUT / "dataset"
os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(OUTPUT / "config"),
                  MPLBACKEND="Agg", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")

import torch
from ultralytics import YOLO, settings

STAGES = {
    "stage1": dict(epochs=15, freeze=10, lr0=0.001, patience=0),
    "stage2": dict(epochs=40, freeze=0, lr0=0.0002, patience=10),
}


def status(run, state, **info):
    values = dict(state=state, pid=os.getpid(), updated=datetime.now().astimezone().isoformat(), **info)
    tmp = run / ".status.tmp"
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(run / "status.json")
    print(values, flush=True)


@torch.inference_mode()
def heldout_loss(trainer, loader):
    """Mirror Ultralytics' FP32 validation loss on a separate, unaugmented loader."""
    model = trainer.ema.ema.eval()
    total = {k: torch.zeros_like(v) for k, v in trainer.loss_items.items()}
    count = 0
    for raw in loader:
        batch = trainer.validator.preprocess(raw)
        pred = model(batch["img"])
        for key, value in model.loss(batch, pred)[1].items():
            total[key] += value
        count += len(batch["img"])
    if count != len(loader.dataset):
        raise RuntimeError(f"Test loader returned {count} of {len(loader.dataset)} images")
    return {k: float(v / len(loader)) for k, v in total.items()}


def record_loss(run, stage, trainer, loader):
    n = trainer.epoch + 1
    epoch = n + (STAGES["stage1"]["epochs"] if stage == "stage2" else 0)
    train = {k: float(v) for k, v in trainer.tloss.items()}
    val = {k: float(trainer.metrics["val/" + k]) for k in train}
    test = heldout_loss(trainer, loader)
    row = dict(epoch=epoch, stage=stage, stage_epoch=n)
    for name, parts in (("train", train), ("val", val), ("test", test)):
        row[name + "_loss"] = round(sum(parts.values()), 7)
        if not math.isfinite(row[name + "_loss"]):
            raise RuntimeError(f"Non-finite {name} loss at epoch {epoch}")
        row.update({f"{name}/{k}": round(v, 7) for k, v in parts.items()})
    path = run / "loss.csv"
    previous = []
    if path.exists():
        with path.open(newline="") as file:
            previous = [r for r in csv.DictReader(file) if int(r["epoch"]) < epoch]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(previous + [row])
    tmp.replace(path)
    print("[loss]", row, flush=True)
    from plot_loss import plot_loss
    plot_loss(run)


def fit(run, stage, batch, checkpoint=None):
    config = STAGES[stage]
    source = WEB / "models/yolo26s.pt" if stage == "stage1" else run / "stage1/weights/best.pt"
    weights = checkpoint or source
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(weights)
    if checkpoint and (model.ckpt.get("optimizer") is None or model.ckpt["epoch"] < 0):
        raise ValueError("Resume requires an unstripped checkpoint with optimizer state")
    loader = None

    def started(t):
        nonlocal loader
        if t.device.type != "mps" or t.model.names != {0: "person"}:
            raise RuntimeError(f"Unexpected training setup: {t.device}, {t.model.names}")
        if Path(t.save_dir).resolve() != run / stage or t.args.freeze != config["freeze"]:
            raise RuntimeError("Unexpected run directory or freezing configuration")
        # Ultralytics calls its validation loader test_loader. The real test split is separate.
        loader = t.get_dataloader(t.data["test"], batch_size=t.test_loader.batch_size, rank=-1, mode="val")
        status(run, "training", stage=stage, device=str(t.device), batch=t.batch_size,
               trainable=sum(p.numel() for p in t.model.parameters() if p.requires_grad),
               start_epoch=t.start_epoch + 1, test_images=len(loader.dataset))

    def saved(t):
        n = t.epoch + 1
        if n % 5 == 0 or t.stop:
            dest = t.last.with_name(f"epoch-{n:03d}.pt")
            tmp = dest.with_suffix(".tmp")
            shutil.copyfile(t.last, tmp)
            tmp.replace(dest)
        # The trainer has already chosen best.pt and updated early stopping on val only.
        record_loss(run, stage, t, loader)
        status(run, "training", stage=stage, completed=n, total=t.epochs, batch=t.batch_size,
               device=str(t.device), val_map50_95=t.metrics.get("metrics/mAP50-95(B)"))

    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", saved)
    common = dict(data=str(DATA / "dataset.yaml"), device="mps", workers=0, batch=batch,
                  save_period=-1, plots=False)
    if checkpoint:
        model.train(resume=True, **common)
    else:
        model.train(project=str(run), name=stage, imgsz=640, seed=42, optimizer="AdamW",
                    amp=False, cache=False, warmup_epochs=1, warmup_bias_lr=0.0,
                    mosaic=0.3, close_mosaic=3, mixup=0.0, degrees=10, scale=0.3,
                    fliplr=0.5, flipud=0.0, **common, **config)
    if not (run / stage / "weights/best.pt").is_file():
        raise RuntimeError(f"No best checkpoint after {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT / "round1")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--resume", type=Path, help="Checkpoint from an interrupted stage in this run")
    parser.add_argument("--stage2-only", action="store_true", help="Start stage 2 after a completed stage 1")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    settings.update({"sync": False})
    checkpoint = args.resume.resolve() if args.resume else None
    stages = list(STAGES)
    if checkpoint:
        stage = checkpoint.parent.parent.name
        if stage not in STAGES or checkpoint.parent != run / stage / "weights":
            parser.error("Checkpoint must belong to this run's stage1 or stage2")
        stages = stages[stages.index(stage):]
    elif args.stage2_only:
        stages = ["stage2"]
    for stage in stages:
        if (run / stage).exists() and not (checkpoint and checkpoint.parent.parent == run / stage):
            parser.error(f"Refusing to overwrite {run / stage}")
    manifest = DATA / "manifest.csv"
    if checkpoint or args.stage2_only:
        if (run / manifest.name).read_bytes() != manifest.read_bytes():
            parser.error("Dataset split changed since training started")
    else:
        shutil.copyfile(manifest, run / manifest.name)
        shutil.copyfile(DATA / "summary.json", run / "split.json")
    try:
        for stage in stages:
            status(run, "starting", stage=stage)
            fit(run, stage, args.batch, checkpoint)
            checkpoint = None
            gc.collect()
            torch.mps.empty_cache()
        for split in ("val", "test"):
            status(run, "evaluating", split=split)
            subprocess.run([sys.executable, str(WEB / "training/evaluate.py"),
                            "--run", str(run), "--split", split], check=True)
        status(run, "complete")
    except BaseException as exc:
        status(run, "failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
