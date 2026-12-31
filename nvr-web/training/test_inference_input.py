"""推理输入、起始权重和多组对照的离线检查。"""
import csv
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from evaluate import contrasts
from prepare_dataset import extend_snapshot, inference_image, read_source
import versioning as v


class InferenceInputTests(unittest.TestCase):
    def test_v4_six_routes(self):
        registry = v.read(v.REGISTRY)
        registry["versions"] = {k: registry["versions"][k] for k in ("base", "v1", "v2", "v3")}
        registry["deployed"] = "v3"
        spec = v.plan(registry, "v4")
        self.assertEqual(spec["baseline"], "v3-A")
        self.assertEqual(len(spec["routes"]), 6)
        self.assertEqual(spec["inference_input"]["inherit_splits"], "v3")
        old = registry["versions"]["v3"]
        for prefix, entry in (("v3a", old["deployment"]), ("v3c", old["retained"]["v3-C"]),
                              ("base", registry["versions"]["base"])):
            for method, config in v.ROUTES.items():
                name = f"{prefix}_{method}"
                self.assertEqual(spec["routes"][name], config)
                self.assertEqual(spec["route_sources"][name]["sha256"], entry["sha256"])
                self.assertEqual(spec["route_sources"][name]["weights"], entry["weights"])
        models = {k: {"all": {"0.40": dict(recall=.9, false_alarm_images=1)}} for k in spec["routes"]}
        report = dict(models=models, map={k: dict(map50_95=.6, map75=.7) for k in models})
        report["map"]["v3c_two_stage"]["map50_95"] = .62
        self.assertIn("两阶段起点由 v3-A 改为 v3-C | +2.00", "\n".join(contrasts(report)))

    def test_v4_rejects_holdout_leakage_and_annotation_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous = []
            for version, key in (("v2", "older"), ("v3", "old")):
                path = Path(tmp) / version / "dataset/manifest.csv"
                path.parent.mkdir(parents=True)
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["image_sha256", "source", "json_sha256", "split"])
                    writer.writerow([key, key, key, "test"])
                previous.append(path)
            policy = dict(inherit_splits="v3")
            slots = {k: dict(image=k, json_sha256=k, split=s, cohort=c)
                     for k, s, c in [("old", "test", "inherited"), ("new", "train", "new")]}
            def assign(plan):
                records = [dict(image_sha256=k, source=k, json_sha256=k) for k in plan]
                self.assertEqual(extend_snapshot(records, previous, [], policy, plan), 1)
                return [r["split"] for r in records]
            self.assertEqual(assign(slots), ["test", "train"])
            for key, change in [("old", dict(split="train")), ("old", dict(json_sha256="changed")),
                                ("new", dict(split="val")), ("older", dict(split="train", cohort="new"))]:
                modified = deepcopy(slots)
                modified.setdefault(key, dict(image=key, json_sha256=key)).update(change)
                with self.assertRaises(ValueError):
                    assign(modified)

    def test_area_before_letterbox(self):
        policy = dict(downsample="INTER_AREA", long_side=640)
        frame = np.random.default_rng(42).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        raw = cv2.imencode(".jpg", frame)[1].tobytes()
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        expected = cv2.resize(decoded, (640, 360), interpolation=cv2.INTER_AREA)
        png = inference_image(raw, policy)
        self.assertTrue(np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), expected))
        self.assertIsNone(inference_image(png, policy))

    def test_confirmation_is_limited_to_exact_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            image = folder / "ch02_1.jpg"
            cv2.imwrite(str(image), np.zeros((30, 40, 3), np.uint8))
            ann = image.with_suffix(".json")
            v.write(ann, dict(imagePath=image.name, imageWidth=40, imageHeight=30, checked=False,
                              shapes=[dict(label="person", shape_type="rectangle", review_status="pending",
                                           points=[[1, 2], [20, 25]])]))
            confirmed = {image.name: v.digest(ann)}
            self.assertFalse(read_source(folder)[0])
            self.assertEqual(read_source(folder, confirmed=confirmed)[0][0]["boxes"], 1)
            ann.write_text(ann.read_text() + "\n")
            self.assertFalse(read_source(folder, confirmed=confirmed)[0])

    def test_deployment_and_base_share_one_recipe(self):
        registry = v.read(v.REGISTRY)
        registry["versions"] = {k: registry["versions"][k] for k in ("base", "v1", "v2")}
        registry["deployed"] = "v2"
        spec = v.plan(registry, "v3")
        self.assertEqual(list(spec["routes"]), ["base_full", "base_two_stage", "deployed_full"])
        self.assertEqual(spec["routes"]["base_full"], spec["routes"]["deployed_full"])
        self.assertEqual(spec["baseline"], "v2-E")
        self.assertEqual(spec["weights"], "models/yolo26s_person_v2e_640.pt")
        for name in v.BASE_ROUTES:
            self.assertEqual(spec["route_sources"][name]["weights"], "models/yolo26s.pt")
        self.assertEqual(spec["route_sources"]["deployed_full"]["sha256"], spec["sha256"])
        models = {k: {"all": {"0.40": dict(recall=.8, false_alarm_images=3)}} for k in spec["routes"]}
        report = dict(models=models, map={k: dict(map50_95=.5, map75=.4) for k in models})
        report["map"]["deployed_full"]["map50_95"] = .52
        report["map"]["base_two_stage"]["map50_95"] = .49
        lines = "\n".join(contrasts(report))
        self.assertIn("基座全量改为两阶段 | -1.00", lines)
        self.assertIn("全量起点由基座改为线上权重 | +2.00", lines)
