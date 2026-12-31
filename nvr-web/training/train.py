"""YOLO26s 版本化训练。无参数仅查看计划，start 才会创建版本并训练。"""
import argparse
import csv
from datetime import datetime
import fcntl
import multiprocessing
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from versioning import (WEB, OUTPUT, REGISTRY, ROUTES, DATA_ROUTES, INPUT_ROUTES, INFERENCE_ROUTES, V4_ROUTES, accept, digest,
                        history, initial_weights, plan, read, snapshot, verify, write)


def status(run, state, **info):
    values = dict(state=state, pid=os.getpid(), updated=datetime.now().astimezone().isoformat(), **info)
    tmp = run / ".status.tmp"
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(run / "status.json")
    print(values, flush=True)


def heldout_loss(trainer, loader):
    """Mirror Ultralytics' FP32 validation loss on a separate, unaugmented loader."""
    import torch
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
    epoch = n + (ROUTES["two_stage"]["stage1"]["epochs"] if stage == "stage2" else 0)
    train = {k: float(v) for k, v in trainer.tloss.items()}
    val = {k: float(trainer.metrics["val/" + k]) for k in train}
    import torch
    with torch.inference_mode():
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


def fit(run, stage, source, config, common, dataset, checkpoint=None):
    import torch
    from ultralytics import YOLO, settings
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    settings.update({"sync": False})
    weights = checkpoint or source
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(weights)
    new_only = run.name.startswith("new_")
    with (dataset / "manifest.csv").open(newline="") as f:
        expected = {r.get("input_name", Path(r["source"]).name) for r in csv.DictReader(f)
                    if r["split"] == "train" and (not new_only or r["cohort"] == "new")}
    if checkpoint and (model.ckpt.get("optimizer") is None or model.ckpt["epoch"] < 0):
        raise ValueError("Resume requires an unstripped checkpoint with optimizer state")
    if checkpoint and Path(model.ckpt["train_args"]["save_dir"]).resolve() != run / stage:
        raise ValueError("断点的原始训练目录与目标阶段不符")
    loader = None

    def started(t):
        nonlocal loader
        if t.device.type != "mps" or t.model.names != {0: "person"}:
            raise RuntimeError(f"Unexpected training setup: {t.device}, {t.model.names}")
        if Path(t.save_dir).resolve() != run / stage or t.args.freeze != config["freeze"]:
            raise RuntimeError("Unexpected run directory or freezing configuration")
        loaded = t.train_loader.dataset.im_files
        if len(loaded) != len(expected) or {Path(x).name for x in loaded} != expected:
            raise RuntimeError("实际加载的训练样本与候选组清单不同")
        if run.name.startswith("mixed_"):
            from substream import install_simulation

            policy = read(run.parent / "plan.json")["input_comparison"]
            if t.train_loader.num_workers != 0:
                raise ValueError("模拟子码流需要在训练进程内加载数据")
            offset = ROUTES["two_stage"]["stage1"]["epochs"] if stage == "stage2" else 0
            install_simulation(t.train_loader.dataset, policy, common["seed"], lambda: offset + t.epoch)
        # Ultralytics calls its validation loader test_loader. The real test split is separate.
        loader = t.get_dataloader(t.data["test"], batch_size=t.test_loader.batch_size, rank=-1, mode="val")
        status(run, "training", stage=stage, device=str(t.device), batch=t.batch_size,
               trainable=sum(p.numel() for p in t.model.parameters() if p.requires_grad),
               start_epoch=t.start_epoch + 1, train_images=len(loaded), test_images=len(loader.dataset))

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

    def validated(t):
        # Ultralytics 在最终验证后清空 MPS 缓存。先持久化结果，避免清理崩溃丢失进度。
        best = run / stage / "weights/best.pt"
        if Path(t.best).resolve() != best or not math.isfinite(t.metrics["metrics/mAP50-95(B)"]):
            raise RuntimeError("最终验证未产生有效的最佳权重和指标")
        write(run / stage / "complete.json", dict(source_sha256=digest(source), sha256=digest(best)))

    model.add_callback("on_train_start", started)
    model.add_callback("on_model_save", saved)
    model.add_callback("on_train_end", validated)
    data = str(dataset / ("new.yaml" if new_only else "dataset.yaml"))
    if checkpoint:
        model.train(resume=True, data=data, device="mps", workers=0, batch=common["batch"])
    else:
        model.train(project=str(run), name=stage, data=data, **common, **config)
    if not (run / stage / "weights/best.pt").is_file():
        raise RuntimeError(f"No best checkpoint after {stage}")


def check_data(run, spec):
    """检查快照实际文件，包括清单以外的额外图像。"""
    import yaml
    from evaluate import load_split

    dataset = snapshot(spec["version"], spec)
    verify(run / "manifest.csv", spec["manifest_sha256"])
    if spec.get("input_comparison") and read(dataset / "summary.json").get("input_comparison") != spec["input_comparison"]:
        raise ValueError("子码流对照参数与快照不符")
    if spec.get("inference_input"):
        policy = spec["inference_input"]
        if policy != read(dataset / "summary.json").get("inference_input") or policy["long_side"] != spec["common"]["imgsz"]:
            raise ValueError("推理降采样参数与快照或训练画布不符")
    splits = ("train", "val", "test")
    expected = dict(path=str(dataset), names={0: "person"}, **{s: f"images/{s}" for s in splits})
    if yaml.safe_load((dataset / "dataset.yaml").read_text()) != expected:
        raise ValueError("数据集配置已改变")
    if spec.get("new_only_routes") or (dataset / "new.yaml").exists():
        if yaml.safe_load((dataset / "new.yaml").read_text()) != dict(expected, train="train-new.txt"):
            raise ValueError("新增组只能改变训练样本，验证集和测试集须一致")
        with (dataset / "manifest.csv").open(newline="") as f:
            new = [f"./images/train/{Path(r['source']).name}" for r in csv.DictReader(f)
                   if r["split"] == "train" and r["cohort"] == "new"]
        if not new or (dataset / "train-new.txt").read_text().splitlines() != new:
            raise ValueError("新增训练样本与清单不同")
    for split in splits:
        load_split(dataset, split)
    return dataset


def isolated_fit(run, stage, source, config, common, dataset, checkpoint):
    """每阶段独立使用 MPS。只对原生崩溃且有断点的阶段有限重试。"""
    folder = run / stage
    done = folder / "complete.json"
    for attempt in range(3):
        proc = multiprocessing.get_context("spawn").Process(
            target=fit, args=(run, stage, source, config, common, dataset, checkpoint))
        proc.start()
        proc.join()
        code = proc.exitcode
        proc.close()
        if code == 0 or (code == -signal.SIGTRAP and done.is_file()):
            marker = read(done)
            verify(source, marker["source_sha256"])
            verify(folder / "weights/best.pt", marker["sha256"])
            if code:
                print(f"{stage} 最终验证后清理异常，已核验完成记录及权重", flush=True)
            return
        checkpoint = folder / "weights/last.pt"
        if code != -signal.SIGTRAP or attempt == 2 or not checkpoint.is_file():
            raise RuntimeError(f"{folder} 训练进程异常退出，退出码 {code}")
        print(f"{stage} 进程收到 SIGTRAP，从 {checkpoint} 恢复", flush=True)


def train_routes(run, spec, checkpoint=None, *, worker=None):
    """顺序运行，已完成的阶段只核验，不重复训练。"""
    worker = worker or fit
    for route, stages in spec["routes"].items():
        dataset = check_data(run, spec)
        branch = run / route
        branch.mkdir(exist_ok=True)
        source = initial_weights(spec, route)
        for stage, config in stages.items():
            folder = branch / stage
            best = folder / "weights/best.pt"
            done = folder / "complete.json"
            if done.exists():
                marker = read(done)
                verify(source, marker["source_sha256"])
                source = verify(best, marker["sha256"])
                continue
            if checkpoint and checkpoint.parent != folder / "weights":
                raise ValueError(f"应恢复尚未完成的阶段 {folder}")
            if folder.exists() and checkpoint is None:
                checkpoint = folder / "weights/last.pt"
                if not checkpoint.is_file():
                    raise ValueError(f"未找到断点，请先归档中断目录 {folder} 再恢复")
            status(run, "training", route=route, stage=stage)
            worker(branch, stage, source, config, spec["common"], dataset, checkpoint)
            if not done.exists():
                write(done, dict(source_sha256=digest(source), sha256=digest(best)))
            source = best
            checkpoint = None
        status(branch, "complete")
    if checkpoint:
        raise ValueError("所有阶段均已完成，无需加载断点")


def execute(run, spec, checkpoint):
    train_routes(run, spec, checkpoint, worker=isolated_fit)
    check_data(run, spec)
    for split in ("val", "test"):
        status(run, "evaluating", split=split)
        subprocess.run([sys.executable, str(WEB / "training/evaluate.py"),
                        "--run", str(run), "--split", split], check=True)
    status(run, "complete")
    print(json.dumps(read(run / "comparison.json"), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("plan", "verify", "start", "resume", "accept"), default="plan")
    parser.add_argument("version", nargs="?", help="明确版本号，如 v2")
    parser.add_argument("--checkpoint", type=Path, help="resume 时指定同一阶段的完整断点")
    parser.add_argument("--candidate", choices=[*ROUTES, *DATA_ROUTES, *INPUT_ROUTES, *INFERENCE_ROUTES, *V4_ROUTES],
                        help="accept 时选择下一代训练起点，不部署")
    args = parser.parse_args()
    if args.action != "plan" and not args.version:
        parser.error("必须指定版本号")
    if args.checkpoint and args.action != "resume":
        parser.error("--checkpoint 仅用于 resume")
    if (args.candidate is not None) != (args.action == "accept"):
        parser.error("仅 accept 需要 --candidate")
    registry = read(REGISTRY)
    if args.action == "verify":
        entry = registry["versions"].get(args.version, {})
        if not entry and args.version == f"v{len(registry['versions'])}":
            folder = OUTPUT / args.version
            if (folder / "plan.json").exists():
                entry = dict(read(folder / "plan.json"), run=folder.relative_to(WEB).as_posix())
        if "dataset" not in entry:
            parser.error("请指定已登记微调数据集的版本")
        dataset = check_data(WEB / entry["run"], dict(entry, version=args.version))
        summary = read(dataset / "summary.json")
        print(json.dumps(dict(version=args.version, dataset=str(dataset),
                              manifest_sha256=entry["manifest_sha256"], splits=summary["splits"]),
                         ensure_ascii=False, indent=2))
        return
    spec = plan(registry, args.version)
    run = OUTPUT / spec["version"]
    verify(WEB / spec["weights"], spec["sha256"])
    for route in spec.get("route_sources", {}):
        initial_weights(spec, route)
    if args.action == "plan":
        print(json.dumps(dict(deployed=registry["deployed"], planned=spec,
                              output=str(run), exists=run.exists()), ensure_ascii=False, indent=2))
        return

    if args.action == "start" and run.exists():
        parser.error(f"版本目录已存在，请使用 resume。{run}")
    if args.action in ("resume", "accept"):
        saved = read(run / "plan.json")
        if saved != dict(spec, manifest_sha256=saved["manifest_sha256"]):
            parser.error("版本、父权重或训练配置已变化")
        spec = saved
        if args.action == "accept":
            check_data(run, spec)
            accept(registry, run, spec, args.candidate)
            print(f"已登记 {args.version} / {args.candidate}，线上版本仍为 {registry['deployed']}")
            return
        if (run / "status.json").exists() and read(run / "status.json")["state"] == "complete":
            parser.error("训练和对照已完成，无需恢复")

    os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(OUTPUT / "config"),
                      MPLBACKEND="Agg", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if args.action == "start":
        from prepare_dataset import prepare
        previous = history(registry)
        run.mkdir(parents=True, exist_ok=False)
        try:
            prepare(WEB / spec["source"], WEB / spec["dataset"], spec["common"]["seed"],
                    previous, version=spec["version"], compare_data=bool(spec["new_only_routes"]),
                    input_comparison=spec.get("input_comparison"), inference_input=spec.get("inference_input"))
        except BaseException:
            if not any(run.iterdir()):
                run.rmdir()
            raise
        shutil.copyfile(run / "dataset/manifest.csv", run / "manifest.csv")
        spec["manifest_sha256"] = digest(run / "manifest.csv")
        write(run / "plan.json", spec)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(run, spec, args.checkpoint.resolve() if args.checkpoint else None)
        except BaseException as exc:
            status(run, "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
