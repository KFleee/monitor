"""对单个部署模型做离线回放，直接调用线上解码函数，不连接摄像头或启动服务。"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from evaluate import IMGSZ, IOU, ROOT, THRESHOLDS as EVAL_THRESHOLDS, load_split, score

THRESHOLDS = tuple(sorted(set(EVAL_THRESHOLDS) | {0.36}))


def load_backend(path, size, threads):
    """服务模块在导入时加载配置和模型，每个进程只验证一个模型。"""
    if not path.exists():
        raise FileNotFoundError(path)
    sys.path.insert(0, str(ROOT))
    os.environ.update(DETECT_INPUT=str(size), DETECT_CONF=str(min(THRESHOLDS)),
                      DETECT_NATIVE_HOST="", DETECT_ENABLE="1", SAMPLE_ENABLE="0")
    if path.suffix == ".mlpackage":
        os.environ.update(DETECT_MODEL_COREML=str(path), POSE_MODEL="")
        import native_detector as native

        spec = native.det_model.get_spec().description
        image = spec.input[0].type.imageType
        if spec.input[0].name != "image" or (image.width, image.height) != (size, size):
            raise ValueError(f"CoreML 输入不符合服务要求 {spec.input[0]}")
        outputs = {x.name: list(x.type.multiArrayType.shape) for x in spec.output}
        return native.infer_det, dict(backend="CoreML", outputs=outputs)
    if path.suffix == ".onnx":
        os.environ.update(DETECT_MODEL=str(path), DETECT_ORT_THREADS=str(threads), DETECT_IOU="0.45")
        from detector import DET

        outputs = {x.name: x.shape for x in DET.sess.get_outputs()}
        shape = next(iter(outputs.values()))
        if (DET.inp.shape != [1, 3, size, size] or len(shape) != 3 or shape[0] != 1
                or shape[1] not in (5, 84) or shape[2] != sum((size // s) ** 2 for s in (8, 16, 32))):
            raise ValueError(f"ONNX 输入或输出不符合服务要求 {DET.inp.shape} -> {outputs}")

        def infer(frame):
            boxes = DET._run_model(frame)
            height, width = frame.shape[:2]
            boxes[:, :4] /= (width, height, width, height)
            return boxes

        return infer, dict(backend="ONNX Runtime CPU", outputs=outputs, threads=threads, nms_iou=0.45)
    raise ValueError("模型须为 .mlpackage 或 .onnx")


def replay(infer, folder, samples, warmup):
    """单帧耗时包含预处理、推理和解码，排除读盘、模型加载、预热与指标计算。"""
    groups = defaultdict(lambda: {f"{c:.2f}": Counter() for c in THRESHOLDS})
    elapsed = []
    for name, (channel, gt) in samples.items():
        image = cv2.imread(str(folder / name))
        if image is None:
            raise ValueError(f"无法读取 {name}")
        if not elapsed:
            for _ in range(warmup):
                infer(image)
        start = perf_counter()
        predictions = infer(image)
        elapsed.append(1000 * (perf_counter() - start))
        boxes = np.asarray(predictions, dtype=np.float32).reshape(-1, 5)
        if (not np.isfinite(boxes).all() or (boxes[:, 4] > 1).any() or (boxes[:, 4] < 0).any()
                or (boxes[:, 2:4] < boxes[:, :2]).any()):
            raise ValueError(f"{name} 返回无效检测框或置信度")
        # 对齐框裁剪后再与图内标注匹配，避免画布填充区域影响 IoU。
        boxes[:, :4] = boxes[:, :4].clip(0, 1)
        for c in THRESHOLDS:
            counts = score(gt, boxes.tolist(), c)
            for group in ("all", channel):
                groups[group][f"{c:.2f}"].update(counts)
    for thresholds in groups.values():
        for m in thresholds.values():
            tp, fp, fn = m["tp"], m["fp"], m["fn"]
            m["precision"] = tp / (tp + fp) if tp + fp else None
            m["recall"] = tp / (tp + fn) if tp + fn else None
            m["false_alarm_rate"] = m["false_alarm_images"] / m["empty"] if m["empty"] else None
    mean = float(np.mean(elapsed))
    timing = dict(frames=len(elapsed), warmup=warmup, mean_ms=mean, fps=1000 / mean,
                  p50_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)))
    return timing, dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="显式指定离线数据集")
    source.add_argument("--version", help="数据集所属的模型版本，默认使用已部署版本")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--threads", type=int, default=1, help="ONNX Runtime 的 intra-op 线程数")
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.imgsz <= 0 or args.imgsz % 32:
        parser.error("请使用正整数线程数、非负预热次数和 32 的正整数倍输入尺寸")
    if args.output.suffix.lower() != ".json":
        parser.error("--output 须为 JSON 文件")
    if args.dataset is None:
        from versioning import REGISTRY, read, snapshot
        registry = read(REGISTRY)
        version = args.version or registry["deployed"]
        entry = registry["versions"].get(version, {})
        if "dataset" not in entry:
            parser.error(f"{version} 没有登记训练数据集")
        args.dataset = snapshot(version, entry)
    digest, samples = load_split(args.dataset, args.split)
    infer, backend = load_backend(args.model.resolve(), args.imgsz, args.threads)
    timing, groups = replay(infer, args.dataset / "images" / args.split, samples, args.warmup)
    report = dict(model=args.model.name, split=args.split, manifest_sha256=digest, iou=IOU,
                  dataset_version=json.loads((args.dataset / "summary.json").read_text()).get("version"),
                  imgsz=args.imgsz, timing=timing, metrics=groups, **backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(**backend, timing=timing, metrics=groups["all"]), indent=2))
    print(args.output)
    if not groups["all"][f"{min(THRESHOLDS):.2f}"]["tp"] and any(gt for _, gt in samples.values()):
        raise SystemExit("所有人体均漏检，请核查模型及坐标解码")


if __name__ == "__main__":
    main()
