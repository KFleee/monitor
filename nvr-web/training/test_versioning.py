"""用临时文件和替身检查版本流程，不加载模型、摄像头或实际训练数据。"""
import contextlib
import io
import json
import signal
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from prepare_dataset import assign_splits, prepare
import evaluate
import train
import versioning as v


class VersionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "training-output"
        self.output.mkdir()
        self.run = self.output / "v2"
        self.parent = self.root / "release.pt"
        self.parent.write_bytes(b"parent")
        self.registry = self.root / "versions.json"
        v.write(self.registry, dict(deployed="v1", versions={
            "base": dict(parent=None),
            "v1": dict(parent="base", weights=self.parent.name, sha256=v.digest(self.parent))}))
        for module in (v, train):
            p = patch.multiple(module, WEB=self.root, OUTPUT=self.output, REGISTRY=self.registry)
            p.start()
            self.addCleanup(p.stop)
        self.spec = v.plan(v.read(self.registry))

    def test_default_is_read_only_and_sequential(self):
        before = list(self.root.iterdir())
        with patch.object(sys, "argv", ["train.py"]), contextlib.redirect_stdout(io.StringIO()) as out:
            train.main()
        self.assertEqual(json.loads(out.getvalue())["planned"]["version"], "v2")
        self.assertEqual(self.spec["dataset"], "training-output/v2/dataset")
        self.assertFalse(self.run.exists())
        self.assertEqual(before, list(self.root.iterdir()))
        for version in ("v1", "v3"):
            with self.assertRaises(ValueError):
                v.plan(v.read(self.registry), version)

    def test_equal_budget_and_independent_initialization(self):
        stages = self.spec["routes"]
        self.assertEqual([sum(s["epochs"] for s in r.values()) for r in stages.values()], [55, 55])
        calls = []
        def fake_fit(run, stage, source, config, common, dataset, checkpoint):
            calls.append((stage, source, config["freeze"], dataset))
            folder = run / stage / "weights"
            folder.mkdir(parents=True)
            (folder / "best.pt").write_text(stage)
        self.run.mkdir()
        with patch.dict(sys.modules, torch=Mock()), patch.object(train, "fit", fake_fit), \
             patch.object(train, "check_data", return_value=self.run / "dataset"), patch.object(train, "status"):
            train.train_routes(self.run, self.spec)
            train.train_routes(self.run, self.spec)  # 已完成的阶段直接跳过
            first = self.run / "two_stage/stage1/weights/best.pt"
            self.assertEqual(calls, [
                ("unfrozen", self.parent, 0, self.run / "dataset"),
                ("stage1", self.parent, 10, self.run / "dataset"),
                ("stage2", first, 0, self.run / "dataset")])
            first.write_text("changed")
            with self.assertRaises(ValueError):
                train.train_routes(self.run, self.spec)

    def test_base_routes_use_base_then_branch_best_and_record_origin(self):
        base = self.root / "base.pt"
        base.write_bytes(b"base")
        registry = v.read(self.registry)
        registry["versions"]["base"].update(weights=base.name, sha256=v.digest(base))
        registry["versions"]["v2"] = dict(parent="v1", weights=self.parent.name, sha256=v.digest(self.parent))
        registry.update(deployed="v2", input_comparisons={"v3": {"enabled": True}}, compare_base_weights=["v3"])
        v.write(self.registry, registry)
        spec = v.plan(registry)
        run = self.output / "v3"
        dataset = run / "dataset"
        dataset.mkdir(parents=True)
        manifest = run / "manifest.csv"
        manifest.write_text("fixture")
        (dataset / "manifest.csv").write_bytes(manifest.read_bytes())
        spec["manifest_sha256"] = v.digest(manifest)
        v.write(dataset / "summary.json", dict(version="v3", manifest_sha256=spec["manifest_sha256"]))
        calls = {}

        def fake_fit(branch, stage, source, config, common, data, checkpoint):
            calls[branch.name, stage] = (source, config["freeze"], data)
            best = branch / stage / "weights/best.pt"
            best.parent.mkdir(parents=True)
            best.write_text(f"{branch.name}/{stage}")

        with patch.object(train, "check_data", return_value=dataset), patch.object(train, "status"):
            train.train_routes(run, spec, worker=fake_fit)
            train.train_routes(run, spec, worker=Mock(side_effect=AssertionError("已完成阶段不应再训练")))
        self.assertEqual(len(calls), 9)
        self.assertEqual(calls["original_full", "unfrozen"], (self.parent, 0, dataset))
        self.assertEqual(calls["base_full", "unfrozen"], (base, 0, dataset))
        self.assertEqual(calls["base_two_stage", "stage1"], (base, 10, dataset))
        self.assertEqual(calls["base_two_stage", "stage2"],
                         (run / "base_two_stage/stage1/weights/best.pt", 0, dataset))

        weights = v.candidates(run, spec)
        metrics = {"all": {"0.40": dict(recall=.8, precision=.9, false_alarm_images=0)}}
        val = dict(split="val", manifest_sha256=spec["manifest_sha256"],
                   weights_sha256={k: v.digest(p) for k, p in weights.items()},
                   models={k: metrics for k in weights},
                   map={k: dict(map50_95=.6 if k == "base_two_stage" else .5) for k in weights})
        v.write(run / "val_metrics.json", val)
        v.write(run / "test_metrics.json", dict(val, split="test"))
        v.write(run / "comparison.json", v.summarize(val, "v2"))
        v.write(run / "status.json", {"state": "complete"})
        v.accept(registry, run, spec, "base_two_stage")
        entry = v.read(self.registry)["versions"]["v3"]
        self.assertEqual(entry["parent"], "v2")
        self.assertEqual(entry["initialized_from"], spec["route_sources"]["base_two_stage"])
        self.assertEqual(v.plan(v.read(self.registry))["sha256"], entry["sha256"])

    def test_cleanup_crash_requires_verified_completion(self):
        folder = self.run / "new_full/unfrozen"
        best = folder / "weights/best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"best")
        v.write(folder / "complete.json", dict(source_sha256=v.digest(self.parent), sha256=v.digest(best)))
        args = (folder.parent, folder.name, self.parent, {}, {}, self.run / "dataset", None)
        with patch.object(train.multiprocessing, "get_context") as context, contextlib.redirect_stdout(io.StringIO()):
            context.return_value.Process.return_value.exitcode = -signal.SIGTRAP
            train.isolated_fit(*args)
            best.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                train.isolated_fit(*args)
            (folder / "complete.json").unlink()
            with self.assertRaises(RuntimeError):
                train.isolated_fit(*args)
            (folder / "weights/last.pt").write_bytes(b"last")
            context.return_value.Process.reset_mock()
            with self.assertRaises(RuntimeError):
                train.isolated_fit(*args)
            self.assertEqual(context.return_value.Process.call_count, 3)
            self.assertEqual(context.return_value.Process.call_args.kwargs["args"][-1], folder / "weights/last.pt")

    def test_split_inheritance_and_conflicts(self):
        old = self.root / "old.csv"
        old.write_text("image_sha256,split\na,train\nb,val\nc,test\n")
        rows = [dict(image_sha256=k, channel="ch05", boxes=1) for k in "abc"]
        for ch in ("ch05", "ch09"):
            rows.extend(dict(image_sha256=f"{ch}-{i}", channel=ch, boxes=i%2) for i in range(20))
        self.assertEqual(assign_splits(rows, 42, [old]), 40)
        self.assertEqual([r["split"] for r in rows[:3]], ["train", "val", "test"])
        for ch in ("ch05", "ch09"):
            parts = [r["split"] for r in rows[3:] if r["channel"] == ch]
            self.assertEqual([parts.count(k) for k in ("train", "val", "test")], [14, 3, 3])
        bad = self.root / "bad.csv"
        bad.write_text("image_sha256,split\na,test\n")
        with self.assertRaises(ValueError):
            assign_splits(rows, 42, [old, bad])

    def test_validation_ranking_ignores_test(self):
        models = {name: {"all": {"0.40": dict(recall=.81, precision=.9, false_alarm_images=2)}}
                  for name in ("v1", "full", "two_stage")}
        report = dict(split="val", models=models, manifest_sha256="", weights_sha256={},
                      map={name: dict(map50_95=.52) for name in models})
        self.assertIsNone(v.summarize(report, "v1")["winner"])
        models["full"]["all"]["0.40"]["recall"] = .90
        self.assertEqual(v.summarize(report, "v1")["winner"], "full")
        report["map"]["two_stage"]["map50_95"] = .53
        self.assertEqual(v.summarize(report, "v1")["winner"], "two_stage")
        report["split"] = "test"
        with self.assertRaises(ValueError):
            v.summarize(report, "v1")

    def test_snapshot_preserves_annotations_and_rejects_changes(self):
        from PIL import Image
        source = self.root / "dataset-labeled"
        source.mkdir()
        for i in range(8):
            image = source / f"ch05_{i}.png"
            Image.new("RGB", (16, 16), (i, 0, 0)).save(image)
            v.write(image.with_suffix(".json"), dict(imagePath=image.name, checked=True,
                                                    imageWidth=16, imageHeight=16, shapes=[]))
        first = self.output / "v1/dataset"
        second = self.run / "dataset"
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(source, first, 42, version="v1")
            original = next((first / "annotations/train").glob("*.json"))
            edited = source / original.name
            raw = v.read(edited)
            raw["shapes"] = [dict(label="person", shape_type="rectangle", points=[[0, 0], [8, 9]])]
            v.write(edited, raw)
            prepare(source, second, 42, [first / "manifest.csv"], version="v2")
        self.assertEqual(v.read(original)["shapes"], [])
        updated = second / "annotations/train" / original.name
        self.assertEqual(v.read(updated), raw)
        self.assertEqual(v.read(second / "summary.json")["inherited_images"], 8)
        with self.assertRaises(FileExistsError):
            prepare(source, first, 42, version="v1")
        (self.run / "manifest.csv").write_bytes((second / "manifest.csv").read_bytes())
        self.spec["manifest_sha256"] = v.digest(second / "manifest.csv")
        self.assertEqual(train.check_data(self.run, self.spec), second)
        with self.assertRaises(ValueError):
            v.snapshot("v1", self.spec)
        updated.write_text("{}")
        with self.assertRaisesRegex(ValueError, "JSON"):
            train.check_data(self.run, self.spec)
        evaluate.load_split(first, "train")

    def test_four_routes_share_holdouts_and_exclude_old_training_images(self):
        from PIL import Image
        source = self.root / "dataset-labeled"
        source.mkdir()
        self.spec = v.plan(dict(v.read(self.registry), compare_training_sets=["v2"]))
        self.assertEqual(list(self.spec["routes"]), ["new_full", "new_two_stage",
                                                    "combined_full", "combined_two_stage"])
        self.assertEqual(self.spec["new_only_routes"], ["new_full", "new_two_stage"])
        first = self.output / "v1/dataset"
        second = self.run / "dataset"
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(20):
                image = source / f"ch09_{i:02}.png"
                Image.new("RGB", (16, 16), (i, 0, 0)).save(image)
                v.write(image.with_suffix(".json"), dict(imagePath=image.name, checked=True,
                                                        imageWidth=16, imageHeight=16, shapes=[]))
                if i == 9:
                    prepare(source, first, 42, version="v1")
            prepare(source, second, 42, [first / "manifest.csv"], version="v2", compare_data=True)
        manifest = second / "manifest.csv"
        (self.run / "manifest.csv").write_bytes(manifest.read_bytes())
        self.spec["manifest_sha256"] = v.digest(manifest)
        self.assertEqual(train.check_data(self.run, self.spec), second)
        listing = second / "train-new.txt"
        train_images = {p.name for p in (second / "images/train").glob("*.png")}
        added = {Path(p).name for p in listing.read_text().splitlines()}
        self.assertEqual(len(train_images), 12)
        self.assertEqual(len(added), 6)
        self.assertEqual(added, {p for p in train_images if p.startswith("ch09_1")})
        listing.write_text(listing.read_text() + "./images/train/ch09_00.png\n")
        with self.assertRaisesRegex(ValueError, "新增训练样本"):
            train.check_data(self.run, self.spec)

    def test_cohort_and_empty_neg_metrics(self):
        samples = {"a.jpg": ("ch05", []), "b.jpg": ("ch05", [(0, 0, 1, 1)])}
        frames = [Mock(path=name, orig_shape=(10, 10)) for name in samples]
        for frame in frames:
            frame.boxes.data.cpu.return_value.tolist.return_value = [[0, 0, 10, 10, .5, 0]]
        metrics = evaluate.aggregate(frames, samples, {"a.jpg": "new", "b.jpg": "inherited"}, {"a.jpg"})
        self.assertEqual(metrics["all"]["0.40"]["images"], 2)
        self.assertEqual(metrics["new"]["0.40"]["false_alarm_images"], 1)
        self.assertEqual(metrics["inherited"]["0.40"]["recall"], 1)
        self.assertEqual(metrics["empty_neg"]["0.40"]["false_alarm_rate"], 1)

    def test_four_candidate_ranking_and_contrasts(self):
        self.spec = v.plan(dict(v.read(self.registry), compare_training_sets=["v2"]))
        weights = v.candidates(self.run, self.spec)
        self.assertEqual(len(set(weights.values())), 5)
        m = {"0.40": dict(recall=.8, precision=.8, false_alarm_images=3)}
        report = dict(split="val", manifest_sha256="", weights_sha256={},
                      models={name: dict(all=m, new=m, inherited=m) for name in weights},
                      map={name: dict(map50_95=.4) for name in weights})
        report["map"]["combined_two_stage"]["map50_95"] = .45
        self.assertEqual(v.summarize(report, "v1")["winner"], "combined_two_stage")
        lines = "\n".join(evaluate.contrasts(report))
        self.assertEqual(lines.count("+5.00"), 2)

    def test_comparison_and_accept_do_not_deploy(self):
        self.run.mkdir()
        manifest = self.run / "manifest.csv"
        manifest.write_text("fixture")
        self.spec["manifest_sha256"] = v.digest(manifest)
        dataset = self.run / "dataset"
        dataset.mkdir()
        (dataset / "manifest.csv").write_bytes(manifest.read_bytes())
        v.write(dataset / "summary.json", dict(version="v2", manifest_sha256=v.digest(manifest)))
        v.write(self.run / "plan.json", self.spec)
        self.assertEqual(evaluate.run_dataset(self.run), dataset)
        weights = v.candidates(self.run, self.spec)
        for name in ("full", "two_stage"):
            path = weights[name]
            path.parent.mkdir(parents=True)
            path.write_text(name)
        torch = Mock()
        yolo = Mock()
        yolo.return_value.task = "detect"
        yolo.return_value.names = {0: "person"}
        # 测试排名与验证排名相反，不能影响锁定的推荐。
        yolo.return_value.val.side_effect = [Mock(box=Mock(map=x, map50=.8))
                                           for x in (.4, .6, .4, .6, .5, .4, .5, .6)]
        m = dict(precision=.9, recall=.8, images=2, tp=1, fp=0, fn=0, empty=1,
                 false_alarm_rate=0, false_alarm_images=0)
        with patch.dict(sys.modules, torch=torch, ultralytics=Mock(YOLO=yolo)), \
             patch.object(evaluate, "load_split", return_value=(v.digest(manifest), {})), \
             patch.object(evaluate, "aggregate", return_value={"all": {"0.10": m, "0.40": m}}), \
             contextlib.redirect_stdout(io.StringIO()):
            evaluate.evaluate(self.run, dataset, "val", interim="full")
            self.assertFalse((self.run / "comparison.json").exists())
            self.assertFalse((self.run / "val_metrics.json").exists())
            self.assertEqual(set(v.read(self.run / "interim_full.json")["models"]), {"v1", "full"})
            with self.assertRaises(ValueError):
                evaluate.evaluate(self.run, dataset, "test", interim="full")
            for split in ("val", "test"):
                evaluate.evaluate(self.run, dataset, split)
        self.assertEqual(v.read(self.run / "comparison.json")["winner"], "full")
        summary = (self.run / "comparison.md").read_text()
        self.assertIn("验证集最优候选为 full", summary)
        self.assertIn("| two_stage | 50.00% | 60.00% | +20.00 |", summary)
        v.write(self.run / "status.json", {"state": "complete"})
        v.accept(v.read(self.registry), self.run, self.spec, "full")
        registry = v.read(self.registry)
        self.assertEqual(registry["deployed"], "v1")
        self.assertEqual(registry["versions"]["v2"]["dataset"], "training-output/v2/dataset")
        self.assertEqual(v.history(registry), [dataset / "manifest.csv"])
        next_plan = v.plan(registry)
        self.assertEqual((next_plan["version"], next_plan["parent"]), ("v3", "v2"))
        self.assertEqual(next_plan["sha256"], v.digest(weights["full"]))
        with self.assertRaises(ValueError):
            v.accept(registry, self.run, self.spec, "two_stage")


if __name__ == "__main__":
    unittest.main()
