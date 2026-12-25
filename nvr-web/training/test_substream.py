"""v3 输入对照测试。使用临时图和模拟指标，不启动训练。"""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

import evaluate
from prepare_dataset import prepare, read_source
from substream import install_simulation
import versioning as v


class InputTests(unittest.TestCase):
    def setUp(self):
        self.policy = dict(hd_size=[1920, 1080], stream_size=[640, 480], simulate_probability=.5,
                           jpeg_quality=[65, 90], jpeg_probability=.5, blur_probability=.3)

    def test_plan_and_reporting(self):
        registry = dict(deployed="v2", versions={"base": dict(weights="base.pt", sha256="base-digest"),
                        "v1": dict(parent="base"), "v2": dict(parent="v1", weights="v2.pt", sha256="digest")},
                        compare_training_sets=["v2"], input_comparisons={"v3": self.policy},
                        compare_base_weights=["v3"])
        spec = v.plan(registry, "v3")
        self.assertEqual(spec["weights"], "v2.pt")
        self.assertEqual(spec["new_only_routes"], [])
        self.assertEqual(list(spec["routes"]), ["original_full", "original_two_stage",
                                               "mixed_full", "mixed_two_stage", "base_full", "base_two_stage"])
        self.assertEqual(spec["route_sources"], {
            r: dict(version="base", weights="base.pt", sha256="base-digest") for r in v.BASE_ROUTES})
        self.assertEqual(spec["common"]["imgsz"], 640)
        models = {k: {"all": {"0.40": dict(recall=.8, false_alarm_images=3)}} for k in spec["routes"]}
        report = dict(models=models, map={k: dict(map50_95=.5, map75=.4) for k in models})
        report["map"]["mixed_full"]["map75"] = .45
        report["map"]["base_full"]["map50_95"] = .53
        lines = "\n".join(evaluate.contrasts(report))
        self.assertIn("+5.00", lines)
        self.assertIn("-5.00", lines)
        self.assertIn("原图全量从原始基座起训 | +3.00", lines)
        self.assertIn("原图两阶段从原始基座起训 | +0.00", lines)
        self.assertIn("原始基座组改为两阶段 | -3.00", lines)

    def test_simulation_is_train_only_and_repeatable(self):
        hd = np.zeros((360, 640, 3), dtype=np.uint8)
        low = np.zeros((480, 640, 3), dtype=np.uint8)
        def original(i):
            return (hd, (1080, 1920), (360, 640)) if not i else (low, (480, 640), (480, 640))
        ds = SimpleNamespace(im_files=["hd.jpg", "real.jpg"], load_image=original,
                             augment=False, rect=False, imgsz=640)
        with self.assertRaises(ValueError):
            install_simulation(ds, self.policy, 42, lambda: 0)
        ds.augment = True
        install_simulation(ds, self.policy, 42, lambda: epoch)
        shapes = set()
        for epoch in range(32):
            frame, hw, resized = ds.load_image(0)
            self.assertEqual(resized, frame.shape[:2])
            self.assertEqual(hw, (1080, 1920))
            self.assertEqual(resized, ds.load_image(0)[2])
            self.assertIs(ds.load_image(1)[0], low)
            shapes.add(resized)
        self.assertEqual(shapes, {(360, 640), (480, 640)})
        self.assertEqual(hd.shape, (360, 640, 3))

    def test_slots_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "labeled"
            src.mkdir()
            keys = []
            for i in range(6):
                p = src / f"ch02_{i}.png"
                size = tuple(self.policy["hd_size" if i == 2 else "stream_size"])
                Image.new("RGB", size, (min(i, 4), 1, 2)).save(p)
                keys.append(v.digest(p))
                v.write(p.with_suffix(".json"), dict(imagePath=p.name, checked=True,
                        imageWidth=size[0], imageHeight=size[1], shapes=[]))
            old = root / "old.csv"
            old.write_text(f"image_sha256,split\n{keys[0]},train\n{keys[1]},test\n")
            slots = root / "slots.csv"
            slots.write_text("image_sha256,channel,split,width,height\n"
                             f"{keys[2]},ch02,train,1920,1080\n{keys[3]},ch02,val,640,480\n"
                             f"{keys[4]},ch02,test,640,480\n")
            self.policy.update(split_manifest=str(slots), split_sha256=v.digest(slots))
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(src, root/"v3", 42, [old], version="v3", input_comparison=self.policy)
            with (root/"v3/manifest.csv").open() as f:
                actual = {r["image_sha256"]: r["split"] for r in csv.DictReader(f)}
            self.assertEqual(actual, {keys[0]: "train", keys[2]: "train", keys[3]: "val", keys[4]: "test"})
            slots.write_text(slots.read_text().replace("train,1920", "val,1920"))
            with self.assertRaisesRegex(ValueError, "版本记录"):
                prepare(src, root/"invalid", 42, [old], version="v3", input_comparison=self.policy)
            self.policy["split_sha256"] = v.digest(slots)
            with self.assertRaisesRegex(ValueError, "真实子码流"):
                prepare(src, root/"invalid", 42, [old], version="v3", input_comparison=self.policy)
            js = src/"ch02_5.json"
            ann = v.read(js)
            ann["shapes"] = [dict(label="person", shape_type="rectangle", points=[[0, 0], [8, 9]])]
            v.write(js, ann)
            with self.assertRaisesRegex(ValueError, "冲突"):
                read_source(src, deduplicate=True)
