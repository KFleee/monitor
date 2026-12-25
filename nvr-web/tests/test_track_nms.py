"""两种追踪器共用的无姿态 NMS，全部输入为归一化的主检测框。"""
import os
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_tracker import AdaptiveTracker
from frame_nms import frame_duplicate, frame_nms_indices, iou
from track_nms import TrackNMS, stream_indices

with patch.dict(os.environ, DETECT_ENABLE="0", SAMPLE_ENABLE="0", DETECT_NATIVE_HOST="",
                TRACK_ADAPTIVE_CHANNELS="6", TRACK_DETAIL_ROI=""):
    import detector


def person(x, score=.81):
    return [x, .20, x+.10, .40, score]


def step(tracker, frame, *rows, interval=500):
    return tracker.update(np.asarray(rows, np.float32).reshape(-1, 5), ts_ms=frame*interval)


BENT = [[.7422, .4504, .8352, .6767, .4844], [.7039, .4969, .8328, .7750, .4524]]
TRACKERS = (AdaptiveTracker, detector.IoUTracker)


class TrackNMSTests(unittest.TestCase):
    def test_ch06_bent_person_duplicates_without_pose(self):
        self.assertAlmostEqual(iou(*BENT), .401, places=3)
        for kind in TRACKERS:
            for enabled in (False, True):
                with self.subTest(kind=kind, enabled=enabled):
                    t = kind(adaptive_nms=enabled)
                    for i in range(6):
                        result = step(t, i, *BENT[::(-1)**i], interval=67)
                    self.assertEqual(len(result), 1 if enabled else 2)
                    if enabled:
                        self.assertAlmostEqual(result[0][-1], .4844, places=4)
                        self.assertEqual(len(t.tracks), 1)

    def test_approach_stationary_person_and_separate(self):
        for kind in TRACKERS:
            for interval in (67, 500):
                with self.subTest(kind=kind, interval=interval):
                    t = kind(adaptive_nms=True)
                    for i, x in enumerate([.30, .275, .25, .235, .216, .235, .25, .275, .30]):
                        rows = [person(.2, .86), person(x)]
                        output = step(t, i, *rows[::(-1)**i], interval=interval)
                        self.assertEqual({b[0] for b in output}, {1, 2})
                        self.assertEqual(min(output, key=lambda b: b[1])[0], 1)
                    self.assertEqual(len(t.nms.frames), 5)

    def test_two_moving_people_do_not_merge_on_approach(self):
        for kind in TRACKERS:
            with self.subTest(kind=kind):
                t = kind(adaptive_nms=True)
                for i, gap in enumerate([.12, .10, .08, .06, .04, .025, .015, -.013, -.027, -.04]):
                    output = step(t, i, person(.4-gap/2), person(.4+gap/2))
                    self.assertEqual({b[0] for b in output}, {1, 2})

    def test_two_old_tracks_cannot_rescue_one_missing_person_or_clones(self):
        for kind in TRACKERS:
            t = kind(adaptive_nms=True)
            for i, x in enumerate([.3, .275, .25, .235]):
                step(t, i, person(.2), person(x))
            self.assertEqual(len(step(t, 4, person(.2), person(.202))), 1)
            self.assertEqual(len(step(t, 5, person(.2))), 1)
            self.assertEqual(len(t.nms.frames[-1]), 1)

    def test_perspective_and_vertical_queue_are_not_a_bent_person(self):
        # CH05 的远处人体与前景相交；两人纵向排队时也可能有相同宽度。
        far = [.684, .119, .738, .247, .61]
        front = [.640, .125, .736, .378, .83]
        back = [.827, .106, .877, .175, .42]
        nearer = [.825, .122, .875, .226, .45]
        for pair in ((far, front), (back, nearer)):
            self.assertEqual(frame_nms_indices(np.asarray(pair)), [0, 1])
        # CH06 头部框即使探出人体顶边也不应按远处人放行。
        head = [.162, .356, .231, .617, .58]
        body = [.120, .377, .233, .833, .68]
        self.assertTrue(frame_duplicate(head, body))

    def test_approach_history_expires_and_weak_candidate_cannot_borrow_it(self):
        nms = TrackNMS(3)
        for x in (.30, .275, .25):
            nms.record({1: person(.2), 2: person(x)})
        self.assertFalse(nms.duplicate(person(.2), person(.22)))
        self.assertTrue(frame_duplicate(person(.2), person(.22, .12)))
        for _ in range(3):
            nms.record({})
        self.assertFalse(nms.duplicate(person(.2), person(.22)))
        self.assertFalse(any(nms.frames))

    def test_corrected_body_overlap_cannot_use_raw_fragment_as_perspective_evidence(self):
        nms = TrackNMS()
        for _ in range(2):
            nms.record({1: person(.3)})
        # 低重叠原始框在补全后发生冲突，不应仅凭原来的高度差认定有两个人。
        scale = np.array([640, 480, 640, 480, 1])
        a = np.array([260, 281, 293, 365, .52]) / scale
        b = np.array([202, 311, 287, 477, .64]) / scale
        self.assertFalse(nms.duplicate(a, b))
        self.assertTrue(nms.duplicate(a, b, ids=(2, 3), geometric=True))

    def test_track_level_parallel_duplicates_and_independent_neighbors(self):
        for kind in TRACKERS:
            for gap, moving, want in ((.04, True, 1), (.07, True, 2), (.04, False, 2)):
                with self.subTest(kind=kind, gap=gap, moving=moving):
                    t = kind(adaptive_nms=True)
                    shown = []
                    for i in range(10):
                        x = .2 + (.008*i if moving else 0)
                        out = step(t, i, person(x, .52), person(x+gap, .51), interval=67)
                        if i >= 4:
                            shown.append([b[0] for b in out])
                    self.assertTrue(all(len(row) == want for row in shown), shown)
                    self.assertEqual(len({tuple(row) for row in shown}), 1)

    def test_split_requires_a_single_recent_full_body(self):
        left = [.47, .50, .58, .79, .70]
        right = [.51, .63, .62, .84, .45]
        full = [.47, .50, .62, .84, .80]
        for other in (False, True):
            nms = TrackNMS()
            self.assertFalse(nms.duplicate(left, right))
            for _ in range(3):
                nms.record({1: full, 2: right} if other else {1: full})
            self.assertEqual(nms.duplicate(left, right), not other)
            nms.record({1: person(.01)})
            self.assertFalse(nms.duplicate(left, right))

    def test_window_is_per_channel_and_ages_in_detection_frames(self):
        for kind in TRACKERS:
            t = kind(adaptive_nms=True, nms_frames=3)
            step(t, 0, person(.2))
            step(t, 1)
            self.assertIsNone(step(t, 1, person(.4)))
            self.assertIsNone(step(t, 0, person(.4)))
            self.assertEqual(len(t.nms.frames), 2)
            step(t, 2)
            step(t, 3)
            self.assertEqual(list(t.nms.frames), [{}, {}, {}])
            step(t, 9, person(.5))
            self.assertEqual(len(t.nms.frames), 1)
        with patch.multiple(detector, TRACK_NMS_CHANNELS={6}, TRACK_NMS_FRAMES=7):
            stream = detector.TrackingStream(6, None)
            other = detector.TrackingStream(2, None)
            self.assertIsNone(other.tracker.nms)
            step(stream.tracker, 0, person(.2))
            stream.reset()
            self.assertEqual(len(stream.tracker.nms.frames), 0)
            self.assertEqual(stream.tracker.nms.frames.maxlen, 7)

    def test_pose_only_updates_cannot_create_history_or_change_ranking(self):
        for kind in TRACKERS:
            t = kind(adaptive_nms=True)
            rows = np.array([person(.2)], np.float32)
            step(t, 0, *rows)
            p = np.pad(rows, ((0, 0), (0, 51)), constant_values=.8)
            t.update(np.empty((0, 5), np.float32), ts_ms=67, poses=p)
            self.assertEqual(t.nms.frames[-1], {})
        regular = detector.IoUTracker(adaptive_nms=True)
        raw = np.array(BENT, np.float32)
        boosted = raw.copy()
        boosted[1, 4] = .50
        result, = regular.update(boosted, ts_ms=0, raw_dets=raw)
        self.assertAlmostEqual(result[-1], BENT[0][4], places=4)

    def test_cpu_preselection_retains_two_strong_candidates_only_when_enabled(self):
        d = detector.Detector()
        # 两框 IoU 约 0.67，第三个是同位置的低分密集候选。
        d.inp = unittest.mock.Mock()
        d.sess = unittest.mock.Mock()
        d.sess.run.return_value = [np.array([[[30, 34, 30], [40]*3, [20]*3,
                                              [30]*3, [.9, .8, .2]]], np.float32)]
        with patch.multiple(detector, TRACK_NMS_CHANNELS={6}, DETECT_INPUT=96):
            frame = np.zeros((96, 96, 3), np.uint8)
            self.assertEqual(len(d._infer_persons(6, frame, [])), 2)
            self.assertEqual(len(d._infer_persons(1, frame, [])), 1)


if __name__ == "__main__":
    unittest.main()
