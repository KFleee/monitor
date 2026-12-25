"""静态图与流式首阶段应完全一致，历史阶段只能进一步缩小结果。"""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from adaptive_tracker import _observations
from frame_nms import frame_nms_indices
from prelabel import annotation, image_predictions, infer_persons, refresh_coreml
from track_nms import TrackNMS, stream_indices


PERSON = [.47, .50, .62, .84, .80]
LEFT = [.47, .50, .58, .79, .70]
RIGHT = [.51, .63, .62, .84, .45]


class FrameTests(unittest.TestCase):
    def test_complete_body_can_outrank_aligned_fragment_without_changing_score(self):
        body = [.2, .2, .4, .7, .43]
        for part in ([.21, .2, .39, .46, .48], [.22, .43, .39, .69, .53]):
            for rows in ([part, body], [body, part]):
                keep = frame_nms_indices(rows)
                self.assertEqual([rows[i] for i in keep], [body])
                self.assertEqual(stream_indices(rows, TrackNMS()), keep)
                self.assertAlmostEqual(image_predictions(rows, 640, 480)[0][4], .43)
            self.assertEqual(frame_nms_indices([part, [*body[:4], .12]]), [0])

    def test_onnx_preselection_preserves_strong_neighbors_for_image_nms(self):
        # 两个高分邻人，另有一份弱重复预测。
        raw = np.array([[[200, 220, 200], [300]*3, [100]*3, [200]*3,
                         [.90, .80, .20]]], np.float32)
        sess = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="img")],
                               run=lambda *args: [raw])
        pixels = infer_persons(sess, np.zeros((640, 640, 3), np.uint8))
        rows = np.array(pixels) / (640, 640, 640, 640, 1)
        self.assertEqual(len(image_predictions(rows, 640, 640)), 2)

    def test_independent_images_match_cold_stream(self):
        rows = np.array([RIGHT, LEFT, [*LEFT[:4], .25]], np.float32)
        original = rows.copy()
        expected = image_predictions(rows, 640, 480)
        self.assertEqual(len(expected), 2)
        self.assertEqual(image_predictions([], 640, 480), [])
        image_predictions([PERSON], 1920, 1080)
        self.assertEqual(image_predictions(rows, 640, 480), expected)
        self.assertEqual(frame_nms_indices(rows), [0, 1])
        self.assertEqual(stream_indices(rows, TrackNMS()), [0, 1])
        obs = _observations(rows, None, .4, [], 0, False, nms=TrackNMS())
        self.assertEqual({tuple(o.detection) for o in obs}, {tuple(r) for r in rows[:2]})
        np.testing.assert_array_equal(rows, original)

    def test_earlier_suppression_is_final(self):
        # 第一轮抑制左框的副本。第二轮看到旧人体框后再抑制右边的局部框。
        rows = np.array([RIGHT, LEFT, [*LEFT[:4], .25]], np.float32)
        nms = TrackNMS()
        for _ in range(3):
            nms.record({1: PERSON})
        with patch.object(nms, "filter_candidates", wraps=nms.filter_candidates) as temporal:
            self.assertEqual(stream_indices(rows, nms), [1])
            self.assertEqual(temporal.call_args.args[1], [0, 1])
        self.assertEqual(frame_nms_indices(rows), [0, 1])

    def test_history_does_not_enter_image_prelabel(self):
        rows = [[.2,.2,.3,.4,.86], [.216,.2,.316,.4,.81]]
        self.assertEqual(frame_nms_indices(rows), [0, 1])
        with patch.object(TrackNMS, "__init__", side_effect=AssertionError("图片读取了轨迹")):
            self.assertEqual(len(image_predictions(rows, 640, 480)), 2)
        self.assertEqual(frame_nms_indices([[0,0,0,.2,.7], [np.nan,0,.1,.2,.9]]), [])

    def test_refresh_uses_provenance_and_protects_manually_modified_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"pending"
            prev = Path(tmp)/"prev"
            prev.mkdir()
            (root/"pos").mkdir(parents=True)
            data = cv2.imencode(".jpg", np.zeros((48,64,3), np.uint8))[1].tobytes()
            digest = lambda raw: hashlib.sha256(raw).hexdigest()
            saved = {}
            with (prev/"manifest.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["image", "image_sha256", "prediction_sha256"])
                for key in ("empty", "checked", "edited", "other", "new"):
                    img = root/"pos"/(key+".jpg")
                    img.write_bytes(data)
                    if key == "new":
                        continue
                    old = annotation(img, [], 64, 48, scores=True)
                    old["checked"] = key == "checked"
                    before = json.dumps(old).encode()
                    writer.writerow([str(img.relative_to(root)), digest(data), digest(before)
                                     if key != "other" else "unrelated"])
                    if key == "edited":
                        old["flags"]["review"] = True
                    saved[key] = json.dumps(old).encode()
                    img.with_suffix(".json").write_bytes(saved[key])
            archive = Path(tmp)/"batch"
            native = SimpleNamespace(DETECT_MODEL="mock.mlpackage",
                                     infer_det=lambda frame: [PERSON, [*PERSON[:4], .24]])
            with patch.dict(sys.modules, native_detector=native), patch.dict(os.environ), redirect_stdout(io.StringIO()):
                refresh_coreml(root, archive, [prev])
            for key in ("checked", "edited", "other"):
                self.assertEqual((root/"pos"/(key+".json")).read_bytes(), saved[key])
            for key in ("new", "empty"):
                result = json.loads((root/"pos"/(key+".json")).read_text())
                self.assertFalse(result["checked"])
                self.assertEqual(len(result["shapes"]), 1)
            self.assertEqual((archive/"original/pos/empty.json").read_bytes(), saved["empty"])
            self.assertEqual(json.loads((archive/"summary.json").read_text())["actions"],
                             dict(protect=3, new=1, refresh=1))
