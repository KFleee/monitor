"""不连接主码流即可回归高清选帧、复检坐标和协议分包。"""
import os
import struct
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import hd_e2
with patch.dict(os.environ, DETECT_ENABLE='0', SAMPLE_ENABLE='0', DETECT_NATIVE_HOST=''):
    import detector


class E2Test(unittest.TestCase):
    def test_same_fov_and_fresh_only(self):
        reader = hd_e2.Reader()
        sub = np.zeros((480, 640, 3), np.uint8)
        ref = np.zeros((72, 160), np.uint8)
        now = time.monotonic()
        buf = bytearray(3*32)
        struct.pack_into('=Q', buf, 32, 1)
        frame = hd_e2.Slot(buf, 1, 4, 4)
        reader.frames.extend([(now-.5, ref, frame), (now-.15, ref, frame), (now-.04, ref+100, frame)])
        self.assertEqual(reader.choose(sub, now)[1], 150)
        struct.pack_into('=Q', buf, 32, 4)
        self.assertIsNone(frame.snapshot())
        self.assertIsNone(reader.choose(sub, now))
        self.assertIsNone(reader.choose(sub, now+1))

    def test_weak_and_small_win(self):
        self.assertEqual(hd_e2.window([], 9, .36), (0, 0))
        strong = [.04, .1, .16, .8, .8]
        weak = [.84, .3, .94, .42, .18]
        self.assertGreater(hd_e2.window([strong, strong, weak], 9, .36)[0], 260)

    def test_two_inputs_from_one_frame(self):
        f = np.zeros((1944, 2304), np.uint8)
        infer = Mock(return_value=np.empty((0, 5), np.float32))
        _, roi, _, reason = hd_e2.detect_pair(f, 9, infer, .36)
        self.assertEqual(reason, "fixed")
        self.assertEqual(roi, (0, 0, .5, 8/9))
        self.assertEqual([c.args[0].shape for c in infer.call_args_list],
                         [(360, 640, 3), (640, 640, 3)])

    def test_partial_reply_then_fallback(self):
        s = Mock()
        p = struct.pack('!HQBHH4fh', 6, 11, 3, 2, 1, .1, 0, .6, .9, 74)
        p += np.zeros((2, 5), np.float32).tobytes()
        s.recv.side_effect = [p[:28], p[28:]+struct.pack('!HQBH', 6, 12, 0, 0), b'']
        link = detector.NativeLink.__new__(detector.NativeLink)
        link._drop = Mock()
        link.on_e2, link.on_dets = Mock(), Mock()
        link._reader(s)
        ch, ts, main, detail, _, age, reason = link.on_e2.call_args.args
        self.assertEqual(reason, "fixed")
        self.assertEqual((ch, ts, len(main), len(detail), age), (6, 11, 1, 1, 74))
        self.assertEqual(link.on_dets.call_args.args[:2], (6, 12))

    def test_staggered_schedule_and_disabled(self):
        det = detector.Detector.__new__(detector.Detector)
        det.accepts = Mock(return_value=True)
        det.sampler = Mock()
        det.sampler.accepts.return_value = False
        det.native = Mock()
        det.streams = {1: Mock(), 2: Mock()}
        det._e2_count = {}
        frame = np.zeros((360, 640, 3), np.uint8)
        with patch.multiple(detector, HD_E2_EVERY=2, DETAIL_ROIS={}):
            for ts in range(4):
                for ch in det.streams:
                    det.submit(ch, frame, ts)
        self.assertEqual([call.kwargs['task'] for call in det.native.send.call_args_list],
                         [0, 4, 4, 0, 0, 4, 4, 0])
        with patch.object(detector, 'HD_E2_EVERY', 0):
            det.submit(2, frame, 5)
        self.assertEqual(det.native.send.call_args.kwargs['task'], 0)

    def test_no_hd_for_channels_outside_list(self):
        streams = hd_e2.MainStreams()
        streams.refresh = time.monotonic()+1
        streams.channels = {2}
        self.assertIsNone(streams.choose(1, None, time.monotonic()))
        self.assertFalse(streams.readers)

    def test_demand_skip_timer_and_targets(self):
        from e2_policy import decide
        main = np.array([[.1, .2, .3, .8, .8]], np.float32)
        self.assertEqual(decide(main, [], .36, 3)[0], 'skip')
        self.assertEqual(decide(main, [], .36, 4)[0], 'timer')
        self.assertEqual(decide(main[:0], [], .36, 4)[0], 'timer')
        self.assertEqual(decide(main, [main[0, :4]], .36, 1)[0], 'skip')
        main[0, 4] = .36
        self.assertEqual(decide(main, [], .36, 1)[0], 'skip')
        main[0, 4] = .10
        self.assertEqual(decide(main, [], .36, 1)[0], 'weak')
        main[0, 4] = .83
        main[0, 3] = .3
        self.assertEqual(decide(main, [], .36, 1)[0], 'small')

    def test_skip_runs_only_full_and_lost_crops_last_position(self):
        frame = np.zeros((1620, 1920), np.uint8)
        rows = np.array([[.05, .1, .18, .7, .8]], np.float32)
        infer = Mock(return_value=rows)
        main, _, detail, reason = hd_e2.detect_pair(frame, 6, infer, .36, hints=[], elapsed=1)
        self.assertEqual((infer.call_count, len(main), len(detail), reason), (1, 1, 0, 'skip'))
        _, roi, _, reason = hd_e2.detect_pair(frame, 6, infer, .36,
                                              hints=[(.82, .3, .97, .6)], elapsed=1)
        self.assertEqual((infer.call_count, reason), (3, 'lost'))
        self.assertGreater(roi[0], .4)

    def test_track_expiry_reset_and_unconfirmed(self):
        from e2_policy import HINT
        stream = detector.TrackingStream(6, Mock())
        t = Mock(confirmed=False, last_hit=1., tid=1, box=(.1, .1, .2, .4))
        stream.recent.update([t], 1000)
        self.assertEqual(stream.hints(1500), b'')
        t.confirmed = True
        stream.recent.update([t], 1000)
        stream.recent.update([], 1500)
        self.assertEqual(stream.hints(2000), HINT.pack(*t.box))
        self.assertFalse(stream.hints(2300))
        stream.reset()
        self.assertFalse(stream.hints(2000))

    def test_demand_reply_fragmented_and_coalesced(self):
        s = Mock()
        p = struct.pack('!HQBHH4fhB', 6, 11, 4, 0, 0, 0, 0, 0, 0, -24, 0)
        p += struct.pack('!HQBHH4fhB', 6, 12, 4, 1, 0, .1, 0, .6, .9, 74, 3)
        p += np.zeros((1, 5), np.float32).tobytes()
        s.recv.side_effect = [p[:33], p[33:53], p[53:], b'']
        link = detector.NativeLink.__new__(detector.NativeLink)
        link._drop = Mock()
        link.on_e2 = Mock()
        link._reader(s)
        first, second = link.on_e2.call_args_list
        self.assertEqual(first.args[-2:], (-24, 'skip'))
        self.assertEqual(second.args[-2:], (74, 'lost'))
        self.assertEqual(len(second.args[3]), 1)
