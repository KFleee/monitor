"""在 nvr-web 下运行 python -m unittest discover -s tests。无需模型或摄像头。"""
import json
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_tracker import AdaptiveTracker, merge_detail

with patch.dict(os.environ, DETECT_ENABLE="0", SAMPLE_ENABLE="0", DETECT_NATIVE_HOST="",
                TRACK_ADAPTIVE_CHANNELS="6", TRACK_DETAIL_ROI=""):
    import detector

EMPTY = np.empty((0, 5), np.float32)


def det(x=.2, s=.8):
    return np.array([[x, .2, x+.1, .4, s]], np.float32)


def pose(s=.8):
    return np.pad(det(s=s), ((0, 0), (0, 51)), constant_values=.7)


class TrackingTests(unittest.TestCase):
    def test_motion_and_short_occlusion(self):
        tr = AdaptiveTracker()
        for i in range(18):
            x = .2 + .01*i
            boxes = tr.update(EMPTY if i in (10, 11) else det(x), round(i*1000/15))
            self.assertEqual([b[0] for b in boxes], [1])
            self.assertAlmostEqual(boxes[0][1], x, delta=.012)
        self.assertEqual(tr.update(EMPTY, 1500), [])
        self.assertEqual(tr.update(det(.37), 1800)[0][0], 2)

    def test_irregular_time_and_turn(self):
        tr = AdaptiveTracker()
        for ts in (0, 65, 132, 201, 267, 334, 401, 472, 555, 620, 693):
            x = .25 + .2 * (334 - abs(ts-334)) / 1000
            box, = tr.update(det(x), ts)
            self.assertEqual(box[0], 1)
            self.assertAlmostEqual(box[1], x, delta=.022)
        self.assertIsNone(tr.update(det(.8), 680))
        self.assertIsNone(tr.update(det(.8), 693))

    def test_pose_continues_same_track_without_a_second_box(self):
        tr = AdaptiveTracker()
        for i in range(20):
            boxes = tr.update(det() if i in (0, 19) else EMPTY, i*67, pose())
            self.assertEqual([b[0] for b in boxes], [1])

    def test_weak_and_partial_pose(self):
        tr = AdaptiveTracker()
        self.assertFalse(tr.update(det(s=.16), 0))
        self.assertFalse(tr.update(EMPTY, 67, pose(.22)))
        self.assertFalse(tr.update(EMPTY, 134))
        box, = tr.update(det(), 201)
        partial = pose(.22)
        partial[0, 3] = .32
        for i in range(1, 5):
            curr, = tr.update(EMPTY, 201+67*i, partial)
            np.testing.assert_allclose(curr[1:5], box[1:5], atol=.005)

    def test_detail_mapping_clipping_and_duplicates(self):
        roi = (.1, .1, .6, .6)
        sub = np.array([[.2, .2, .4, .6, .9], [0, .2, .5, .5, .8]], np.float32)
        np.testing.assert_allclose(merge_detail(EMPTY, sub, roi), det(s=.9), atol=1e-6)
        original = det(s=.2)
        np.testing.assert_allclose(merge_detail(original, sub, roi), det(s=.9))
        np.testing.assert_allclose(original, det(s=.2))

    def test_sparse_detail_and_two_people(self):
        tr = AdaptiveTracker()
        for i in range(20):
            ds = np.vstack((det(.31), det(.2, .44))) if i % 5 == 0 else det(.31)
            boxes = tr.update(ds, round(i*1000/15))
            self.assertEqual({b[0] for b in boxes}, {1, 2} if i >= 5 else {1})


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.s = detector.TrackingStream(6, None)

    def test_pose_first_and_detection_first(self):
        for ts in (100, 200):
            self.s.register(ts, ts-100, True, None)
        self.s.receive(100, "poses", pose())
        self.s.receive(100, "dets", EMPTY)
        self.s.receive(200, "dets", det())
        self.s.receive(200, "poses", pose(.7))
        with self.s.cv:
            for ts in (100, 200):
                k, frame = self.s._ready()
                self.assertEqual(k, ts)
                self.assertEqual(frame.media_ms, ts-100)
                self.assertIsNotNone(frame.poses)

    def test_out_of_order_and_timeout(self):
        for ts in (100, 200):
            self.s.register(ts, ts, True, None)
        self.s.receive(200, "dets", det())
        self.s.receive(100, "dets", det())
        with self.s.cv, patch.object(time, "monotonic", return_value=self.s.pending[200].deadline+1):
            ts, frame = self.s._ready()
        self.assertEqual(ts, 200)
        self.assertIsNone(frame.poses)
        self.s.register(300, 300, False, None)
        self.s.reset()
        self.s.receive(300, "dets", det())
        self.assertFalse(self.s.pending)

    def test_both_publication_paths(self):
        messages = []
        d = detector.Detector()
        d.hub = type("Hub", (), {"broadcast": lambda self, ch, buf: messages.append(json.loads(buf[3:]))})()
        d.process_dets(4, 123, det())
        d._publish(6, 124, AdaptiveTracker().update(det(), 0), media_ms=0, poses=pose())
        self.assertEqual([m["type"] for m in messages], ["det", "pose", "det"])
        self.assertEqual([m.get("mediaMs") for m in messages], [None, 0, 0])
        self.assertEqual(messages[0]["boxes"], messages[2]["boxes"])

    def test_jpeg_timestamp_and_cpu_queue(self):
        d = detector.Detector()
        d.enabled = True
        image = np.zeros((40, 60, 3), np.uint8)
        for i in range(80):
            d.submit(6, image, 100.31+i)
        self.assertEqual(set(d.streams[6].pending), set(range(100, 164)))
        d.process_dets(6, 100, det())
        with d.streams[6].cv:
            self.assertEqual(d.streams[6]._ready()[0], 100)


if __name__ == "__main__":
    unittest.main()
