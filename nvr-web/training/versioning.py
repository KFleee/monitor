"""YOLO26s 版本谱系。计划只读，候选、版本选择和线上部署分开记录。"""
from hashlib import sha256
import json
import math
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
REGISTRY = WEB / "training/versions.json"
OUTPUT = WEB / "training-output"
COMMON = dict(imgsz=640, device="mps", batch=4, workers=0, seed=42, optimizer="AdamW",
              amp=False, cache=False, warmup_epochs=1, warmup_bias_lr=0.0,
              mosaic=0.3, close_mosaic=3, mixup=0.0, degrees=10, scale=0.3,
              fliplr=0.5, flipud=0.0, save_period=-1, plots=False)
ROUTES = {
    "full": {
        "unfrozen": dict(epochs=55, freeze=0, lr0=0.0002, patience=10),
    },
    "two_stage": {
        "stage1": dict(epochs=15, freeze=10, lr0=0.001, patience=0),
        "stage2": dict(epochs=40, freeze=0, lr0=0.0002, patience=10),
    },
}
DATA_ROUTES = {f"{group}_{method}": stages for group in ("new", "combined")
               for method, stages in ROUTES.items()}
INPUT_ROUTES = {f"{group}_{method}": stages for group in ("original", "mixed")
                for method, stages in ROUTES.items()}
BASE_ROUTES = {f"base_{method}": stages for method, stages in ROUTES.items()}
INFERENCE_ROUTES = {**BASE_ROUTES, "deployed_full": ROUTES["full"]}
V4_ROUTES = {f"{start}_{method}": stages for start in ("v3a", "v3c", "base")
             for method, stages in ROUTES.items()}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"文件与版本记录不符 {path}")
    return path


def dataset_path(version):
    if not version.startswith("v") or not version[1:].isdecimal():
        raise ValueError(f"无效的数据集版本 {version}")
    return f"training-output/{version}/dataset"


def snapshot(version, entry):
    """每个版本只绑定自己的快照，路径和清单均须匹配。"""
    if entry["dataset"] != dataset_path(version):
        raise ValueError(f"{version} 的数据集路径不符")
    dataset = WEB / entry["dataset"]
    if dataset.resolve() != dataset:
        raise ValueError(f"版本数据集不能指向其他目录 {dataset}")
    verify(dataset / "manifest.csv", entry["manifest_sha256"])
    summary = read(dataset / "summary.json")
    if summary["version"] != version or summary["manifest_sha256"] != entry["manifest_sha256"]:
        raise ValueError(f"{version} 的数据集摘要不符")
    return dataset


def plan(registry, requested=None):
    versions = registry["versions"]
    previous = "base"
    for i in range(1, len(versions)):
        name = f"v{i}"
        if name not in versions or versions[name]["parent"] != previous:
            raise ValueError(f"版本谱系缺失或父版本错误 {name}")
        previous = name
    if registry["deployed"] not in versions:
        raise ValueError("部署版本未登记")
    version = f"v{len(versions)}"
    if requested is not None and requested != version:
        raise ValueError(f"下一版本应为 {version}，收到 {requested}")
    parent = versions[previous]
    routes = DATA_ROUTES if version in registry.get("compare_training_sets", []) else ROUTES
    comparison = registry.get("input_comparisons", {}).get(version)
    if comparison:
        if routes is DATA_ROUTES:
            raise ValueError("同一版本不能同时切换训练清单和输入处理方式")
        routes = INPUT_ROUTES
    route_sources = {}
    if version in registry.get("compare_base_weights", []):
        if not comparison:
            raise ValueError("基座对照需要同一份原图和输入对照划分")
        routes = {**routes, **BASE_ROUTES}
        base = versions["base"]
        route_sources = {route: dict(version="base", weights=base["weights"], sha256=base["sha256"])
                         for route in BASE_ROUTES}
    policy = registry.get("inference_inputs", {}).get(version)
    source = "dataset-labeled"
    baseline = previous
    if policy:
        if routes is not ROUTES or registry["deployed"] != previous:
            raise ValueError("推理输入对照需要上一版的部署权重和独立的训练计划")
        parent = parent["deployment"]
        baseline = parent["name"]
        source = policy["source"]
        if version == "v4":
            if baseline != "v3-A" or policy.get("inherit_splits") != previous:
                raise ValueError("v4 需要 v3-A、v3-C 及 v3 的固定划分")
            routes = V4_ROUTES
            starts = {"v3a": (baseline, parent), "v3c": ("v3-C", versions[previous]["retained"]["v3-C"]),
                      "base": ("base", versions["base"])}
        else:
            routes = INFERENCE_ROUTES
            starts = {"deployed": (baseline, parent), "base": ("base", versions["base"])}
        for route in routes:
            key, entry = starts[route.split("_")[0]]
            route_sources[route] = dict(version=key, weights=entry["weights"], sha256=entry["sha256"])
    return dict(version=version, parent=previous, weights=parent["weights"], sha256=parent["sha256"],
                source=source, dataset=dataset_path(version), common=COMMON, routes=routes,
                new_only_routes=[r for r in routes if r.startswith("new_")],
                **({"inference_input": policy, "baseline": baseline} if policy else {}),
                **({"input_comparison": comparison} if comparison else {}),
                **({"route_sources": route_sources} if route_sources else {}),
                selection="val mAP50-95, recall@0.40, fewer empty false alarms, precision@0.40")


def history(registry):
    return [snapshot(version, entry) / "manifest.csv"
            for version, entry in registry["versions"].items() if "run" in entry]


def candidates(run, spec):
    return {spec.get("baseline", spec["parent"]): verify(WEB / spec["weights"], spec["sha256"]),
            **{route: run / route / list(stages)[-1] / "weights/best.pt"
               for route, stages in spec["routes"].items()}}


def initial_weights(spec, route):
    source = spec.get("route_sources", {}).get(route, spec)
    return verify(WEB / source["weights"], source["sha256"])


def summarize(report, parent):
    """用同一验证集比较候选，父模型作为基线。"""
    if report["split"] != "val":
        raise ValueError("只能使用验证集选择候选")
    def rank(name):
        m = report["models"][name]["all"]["0.40"]
        key = (report["map"][name]["map50_95"], m["recall"],
               -m["false_alarm_images"], m["precision"] or 0.)
        if any(x is None or not math.isfinite(x) for x in key):
            raise ValueError(f"验证指标缺失或无效 {name}")
        return key

    scores = {name: rank(name) for name in report["models"] if name != parent}
    top = max(scores.values())
    leaders = [name for name, key in scores.items() if key == top]
    return dict(winner=leaders[0] if len(leaders) == 1 else None,
                beats_parent=top > rank(parent), parent=parent,
                manifest_sha256=report["manifest_sha256"],
                weights_sha256=report["weights_sha256"], validation_map=report["map"])


def accept(registry, run, spec, route):
    """只登记明确选定的下一代训练权重，不写服务配置或修改部署指针。"""
    if route not in spec["routes"] or read(run / "status.json")["state"] != "complete":
        raise ValueError("所有路线和评估必须都已完成")
    decision = read(run / "comparison.json")
    val = read(run / "val_metrics.json")
    test = read(run / "test_metrics.json")
    if decision != summarize(val, spec.get("baseline", spec["parent"])) or test["split"] != "test":
        raise ValueError("评估结果与已锁定的比较不一致")
    for key in ("manifest_sha256", "weights_sha256"):
        if test[key] != decision[key]:
            raise ValueError(f"测试和验证未使用相同的 {key}")
    verify(run / "manifest.csv", decision["manifest_sha256"])
    dataset = snapshot(spec["version"], spec)
    if decision["manifest_sha256"] != spec["manifest_sha256"] or run / "dataset" != dataset:
        raise ValueError("候选权重与版本数据集不匹配")
    paths = candidates(run, spec)
    if set(paths) != set(val["models"]) or set(paths) != set(test["models"]):
        raise ValueError("对照组不完整")
    for name, path in paths.items():
        verify(path, decision["weights_sha256"][name])
    if spec["version"] in registry["versions"] or registry != read(REGISTRY):
        raise ValueError("版本已存在或登记表已变更")
    route_source = spec.get("route_sources", {}).get(route)
    initial_weights(spec, route)
    registry["versions"][spec["version"]] = dict(
        parent=spec["parent"], selected=route, weights=paths[route].relative_to(WEB).as_posix(),
        sha256=decision["weights_sha256"][route], run=run.relative_to(WEB).as_posix(),
        dataset=spec["dataset"],
        manifest_sha256=decision["manifest_sha256"], val_map50_95=val["map"][route]["map50_95"],
        test_at_040=test["models"][route]["all"]["0.40"],
        **({"initialized_from": route_source} if route_source else {}))
    write(REGISTRY, registry)
