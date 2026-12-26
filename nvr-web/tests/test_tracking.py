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


class IoUTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tr = detector.IoUTracker()
        for _ in range(5):
            self.first, = self.tr.update(det())

    def test_short_gap_reconnects_nearby_but_not_distant_person(self):
        self.tr.update(EMPTY)
        nearby, = self.tr.update(det(.26))
        self.assertEqual(nearby[0], self.first[0])
        self.assertAlmostEqual(nearby[1], .26, delta=.015)
        self.tr.update(EMPTY)
        distant, = self.tr.update(det(.78))
        self.assertNotEqual(distant[0], nearby[0])

    def test_current_detection_wins_over_older_coasting_track(self):
        # 右侧人移向左侧人，最后一帧只有右侧人被检测到。
        pair = self.tr.update(np.vstack([det(), det(.27)]))
        right = max(pair, key=lambda b: b[1])
        self.tr.update(np.vstack([det(), det(.237)]))
        current, = self.tr.update(det(.218, .95))
        self.assertEqual(current[0], right[0])
        self.assertAlmostEqual(current[1], .218, delta=.005)
        self.assertAlmostEqual(current[5], .95)

    def test_tall_neighbors_keep_both_ids(self):
        rows = np.vstack([det(), det(.268)])
        rows[:, 3] = .5
        ids = []
        for pair in (rows, rows[::-1]):
            boxes = sorted(self.tr.update(pair), key=lambda b: b[1])
            self.assertEqual(len(boxes), 2)
            ids.append([b[0] for b in boxes])
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[0][0], self.first[0])
        self.assertNotEqual(*ids[0])

    def test_low_score_continuation_does_not_block_new_high_score_track(self):
        rows = np.vstack([det(s=.2), det(.75)])
        left, right = sorted(self.tr.update(rows), key=lambda b: b[1])
        self.assertEqual(left[0], self.first[0])
        self.assertAlmostEqual(left[5], .2)
        self.assertNotEqual(right[0], left[0])


@patch.multiple(detector, POSE_CHANNELS={1, 2, 4}, POSE_FUSE=True)
class IoUPoseTests(unittest.TestCase):
    def setUp(self):
        self.d = detector.Detector()
        self.d.hub = unittest.mock.Mock()
        self.person = pose()
        self.person[0, 5::3] = np.resize([.23, .27], 17)
        self.person[0, 6::3] = np.linspace(.21, .39, 17)

    def boxes(self, ts, rows, ch=4):
        self.d.process_dets(ch, ts, rows)
        payload = self.d.hub.broadcast.call_args.args[1]
        return json.loads(payload[3:])["boxes"]

    def test_pose_alone_cannot_start_track(self):
        for ts in (100, 200):
            self.d.process_pose(4, ts, self.person)
            self.assertEqual(self.boxes(ts, EMPTY), [])

    def test_offset_pose_cannot_duplicate_a_detection(self):
        initial, = self.boxes(100, det())
        self.person[0, [0, 2]] += .07
        self.person[0, 5::3] += .07
        self.d.process_pose(4, 200, self.person)
        self.assertEqual(self.boxes(200, det()), [initial])

    def test_same_frame_pose_bridges_missed_detections(self):
        for ts in (300, 400, 500):
            initial, = self.boxes(ts, det())
        # 连续两帧主检漏检，超过普通滑行的可见帧数。
        for ts in (600, 700):
            self.d.process_pose(4, ts, self.person)
            self.assertEqual([b[0] for b in self.boxes(ts, EMPTY)], [initial[0]])

    def test_stale_future_or_weak_pose_cannot_promote_low_score_detection(self):
        # 每个场景单独用一路，避免复用前一个场景的姿态历史。
        for ch, pose_ts, score in ((1, 410, .8), (2, 1100, .8), (4, 1000, .11)):
            with self.subTest(pose_ts=pose_ts, score=score):
                self.person[0, 4] = score
                self.d.process_pose(ch, pose_ts, self.person.copy())
                self.assertEqual(self.boxes(1000, det(s=.2), ch), [])

    def test_channel_without_pose_ignores_pose_results(self):
        self.d.process_pose(3, 100, self.person)
        self.assertEqual(self.boxes(100, det(s=.2), ch=3), [])
        current, = self.boxes(200, det(), ch=3)
        self.assertAlmostEqual(current[5], .8)


class TrackingTests(unittest.TestCase):
    def test_size_consistency_uses_only_last_four_events(self):
        tr = AdaptiveTracker(.4, continuity=False)
        # 2 FPS 下第 5 次离群观测到来时，第 1 次还在两秒期限内，
        # 但必须退出四帧窗口，否则真实的持续尺寸变化仍会被拒绝。
        heights = []
        for i, height in enumerate([100] * 7 + [185, 160, 160, 160, 160]):
            half = height / 960
            row = np.array([[.3, .5-half, .4, .5+half, .85]], np.float32)
            box, = tr.update(row, i * 500)
            self.assertEqual(box[0], 1)
            heights.append(box[4] * 480)
        np.testing.assert_allclose(heights[-5:], [100, 100, 100, 100, 160], atol=.1)

    def test_four_frame_size_window_keeps_minimum_duration_at_15fps(self):
        tr = AdaptiveTracker(.4, continuity=False)
        for i in range(7):
            tr.update(det(), i * 67)
        for i in range(6):
            row = np.array([[.2, .14, .3, .46, .85]], np.float32)
            box, = tr.update(row, (7 + i) * 67)
            # 从首次变化到第 5 帧只有 268 ms，第 6 帧达到 335 ms。
            self.assertAlmostEqual(box[4], .20 if i < 5 else .32, delta=.001)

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

    def test_detail_needs_support_and_can_resume_a_track(self):
        roi = (.1, .1, .6, .6)
        sub = np.array([[.2, .2, .4, .6, .62]], np.float32)
        self.assertEqual(len(merge_detail(EMPTY, sub, roi)), 0)
        tr = AdaptiveTracker()
        tr.update(det(), 0)
        for rows in (merge_detail(EMPTY, sub, roi, pose()),
                     merge_detail(EMPTY, sub, roi, tracks=tr.tracks)):
            np.testing.assert_allclose(rows, det(s=.62), atol=1e-6)

    def test_nested_partial_and_full_detections(self):
        tr = AdaptiveTracker()
        upper = np.array([[.21, .2, .29, .28, .85]], np.float32)
        box, = tr.update(np.vstack([upper, det()]), 0, pose())
        self.assertAlmostEqual(box[4], .2)
        other, = tr.update(det(), 67)
        self.assertEqual(box[0], other[0])

    def test_sparse_detail_and_two_people(self):
        tr = AdaptiveTracker()
        for i in range(20):
            ds = np.vstack((det(.31), det(.2, .44))) if i % 5 == 0 else det(.31)
            boxes = tr.update(ds, round(i*1000/15))
            self.assertEqual({b[0] for b in boxes}, {1, 2} if i >= 5 else {1})


class AdaptiveContinuityTests(unittest.TestCase):
    def setUp(self):
        self.tr = AdaptiveTracker()
        self.gray = np.random.default_rng(2).integers(0, 256, (120, 160), dtype=np.uint8)

    def mature(self, gray=None):
        # 15 fps，最后一次命中在 1000 ms。微小偏移产生残余速度，便于发现漏检漂移。
        for i in range(16):
            box, = self.tr.update(det(.2 + i*.0004), round(i*1000/15),
                                  gray=self.gray if gray is None else gray)
        return box

    def test_still_with_texture_holds_position_and_id(self):
        last = self.mature()
        for i in range(1, 19):  # 连续漏检 1.2 秒
            box, = self.tr.update(EMPTY, 1000 + round(i*1000/15), gray=self.gray)
            self.assertEqual(box[0], last[0])
            np.testing.assert_allclose(box[1:5], last[1:5], atol=1e-5)
        resumed, = self.tr.update(det(.206), 2267, gray=self.gray)
        self.assertEqual(resumed[0], last[0])

    def test_matching_texture_does_not_extend_expiry(self):
        last = self.mature()
        for ts in (1200, 1600, 2000, 2490):
            box, = self.tr.update(EMPTY, ts, gray=self.gray)
            self.assertEqual(box[0], last[0])
        self.assertEqual(self.tr.update(EMPTY, 2510, gray=self.gray), [])
        fresh, = self.tr.update(det(.206), 2567, gray=self.gray)
        self.assertNotEqual(fresh[0], last[0])

    def test_departure_changes_only_the_person_patch(self):
        self.mature()
        vacant = self.gray.copy()
        vacant[24:48, 33:49] = 128
        self.assertTrue(self.tr.update(EMPTY, 1267, gray=vacant))
        self.assertEqual(self.tr.update(EMPTY, 1300, gray=vacant), [])
        self.assertEqual(self.tr.update(EMPTY, 1400, gray=self.gray), [])

    def test_flat_background_is_not_evidence_for_long_coast(self):
        flat = np.full_like(self.gray, 128)
        self.mature(flat)
        self.assertEqual(self.tr.update(EMPTY, 1550, gray=flat), [])

    def test_walk_from_still_then_miss(self):
        last = self.mature()
        for i in range(1, 10):
            x = .206 + i*.02
            box, = self.tr.update(det(x), 1000 + round(i*1000/15), gray=self.gray)
            self.assertEqual(box[0], last[0])
            self.assertAlmostEqual(box[1], x, delta=.005)
        # 移动中的人不能仅因画面不变而延长续显。
        self.assertTrue(self.tr.update(EMPTY, 1867, gray=self.gray))
        self.assertEqual(self.tr.update(EMPTY, 1900, gray=self.gray), [])

    def test_one_strong_detection_does_not_linger(self):
        self.assertTrue(self.tr.update(det(s=.9), 0, gray=self.gray))
        self.assertEqual(self.tr.update(EMPTY, 133, gray=self.gray), [])

    def test_weak_pose_can_only_bridge_a_short_gap_in_a_mature_track(self):
        hint = pose(.18)
        hint[0, 7::3] = .19
        hint[0, 7:14:3] = .45
        for i in range(6):
            self.assertEqual(self.tr.update(EMPTY, 67*i, hint), [])
        for i in range(6, 14):
            start, = self.tr.update(det(), 67*i)
        for i in range(14, 25):
            current, = self.tr.update(EMPTY, 67*i, hint)
            np.testing.assert_allclose(current[:5], start[:5], atol=1e-6)
        self.assertEqual(self.tr.update(EMPTY, 67*25, hint), [])

    def test_distant_hint_cannot_keep_a_track(self):
        self.mature()
        hint = pose(.12)
        hint[0, [0, 2]] += .2
        for ts in (1100, 1200, 1400, 1550):
            boxes = self.tr.update(EMPTY, ts, hint)
        self.assertEqual(boxes, [])

    def test_high_score_fragment_and_weak_full_body_alternate(self):
        initial, = self.tr.update(det(), 0)
        upper = np.array([[.21, .20, .29, .30, .91]], np.float32)
        full = det(s=.22)
        for i in range(1, 19):
            rows = (upper, full, np.vstack([upper, full]))[(i-1) % 3]
            box, = self.tr.update(rows, round(i*1000/15))
            self.assertEqual(box[0], initial[0])
            self.assertAlmostEqual(box[2], initial[2], delta=.005)
            self.assertAlmostEqual(box[4], initial[4], delta=.005)

    def test_sustained_shorter_body_converges(self):
        initial, = self.tr.update(det(), 0)
        short = np.array([[.21, .20, .29, .30, .91]], np.float32)
        for i in range(1, 25):
            box, = self.tr.update(short, round(i*1000/15))
            self.assertEqual(box[0], initial[0])
            if i <= 4:
                self.assertAlmostEqual(box[4], initial[4], delta=.005)
        self.assertAlmostEqual(box[4], .10, delta=.005)
        self.assertAlmostEqual(box[2], .20, delta=.005)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.s = detector.TrackingStream(6, None)

    def test_continuity_channel_scope_survives_reset(self):
        with patch.object(detector, "TRACK_CONTINUITY_CHANNELS", {6}):
            self.s.reset()
            self.assertTrue(self.s.tracker.continuity)
            self.assertFalse(detector.TrackingStream(2, None).tracker.continuity)

    def test_window_is_opt_in_per_continuity_channel_and_resets(self):
        with patch.object(detector, "TRACK_CONTINUITY_CHANNELS", {6, 14}), \
                patch.object(detector, "TRACK_WINDOW_CHANNELS", {2, 6}):
            self.s.reset()
            self.assertTrue(self.s.tracker.window)
            self.s.tracker.update(det(), 500)
            self.s.reset()
            self.assertFalse(self.s.tracker.candidates.frames)
            self.assertFalse(self.s.tracker.tracks)
            self.assertFalse(detector.TrackingStream(2, None).tracker.window)
            self.assertFalse(detector.TrackingStream(14, None).tracker.window)

    def test_newer_main_releases_wait_for_older_pose(self):
        self.s.register(10, 0, True, None)
        self.s.register(20, 66, True, None)
        self.s.receive(10, 'dets', det())
        self.s.receive(20, 'dets', det())
        with self.s.cv, patch.object(self.s.cv, 'wait', side_effect=AssertionError('stalled')):
            self.assertEqual(self.s._ready()[0], 10)
        self.s.receive(10, 'poses', pose())
        self.assertIsNone(self.s.pending[20].poses)

    def test_native_outbox_preserves_channels_and_task_types(self):
        with patch('threading.Thread.start'):
            link = detector.NativeLink('localhost', 0)
        sock = link.sock = unittest.mock.Mock()
        for ch, ts, task in [(6, 100, 0), (2, 100, 0), (6, 200, 0), (6, 200, 1), (6, 150, 0)]:
            self.assertTrue(link.send(ch, ts, 1, 1, bytes(3), task))
        self.assertEqual([(key, v[0]) for key, v in link._outbox.items()],
                         [((6, 0), 200), ((2, 0), 100), ((6, 1), 200)])
        link._drop(sock)
        self.assertFalse(link._outbox)
        self.assertFalse(link.send(6, 300, 1, 1, bytes(3)))

    def test_roi_is_sent_as_auxiliary(self):
        d = detector.Detector()
        d.enabled = True
        d.native, d.detail = unittest.mock.Mock(), unittest.mock.Mock()
        with patch.object(detector, 'DETAIL_ROIS', {6: (.1, .1, .6, .6)}):
            d.submit(6, np.zeros((100, 100, 3), np.uint8), 123, detail_due=True)
        self.assertEqual(d.detail.send.call_args.kwargs, {'task': 2})

    def test_native_motion_only_for_active_sampling_channels(self):
        d = detector.Detector()
        d.enabled = True
        frame = np.zeros((40, 60, 3), np.uint8)
        d.native = unittest.mock.Mock()
        d.native.send.return_value = True
        d.sampler.enabled = True
        d.sampler._paused = False
        d.sampler.only_channels = {6}
        d.sampler._hour_windows = {6: {9}}
        with patch.object(d, "_motion_rois", return_value=[]) as motion:
            d.submit(2, frame, 3600000)
            d.submit(6, frame, 1)
            motion.assert_not_called()
            self.assertIsNone(d.streams[6].pending[1].sample)
            d.submit(6, frame, 3600000)  # UTC 01:00，北京 09:00
            motion.assert_called_once_with(6, frame)
            self.assertIsNotNone(d.streams[6].pending[3600000].sample)
            self.assertEqual(d.native.send.call_count, 3)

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
