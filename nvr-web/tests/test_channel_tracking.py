"""测试 all 通道选择及 H.264 / JPEG 共用的追踪入口。"""
import importlib.util
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

with patch.dict(os.environ, DETECT_ENABLE="0", SAMPLE_ENABLE="0", DETECT_NATIVE_HOST="",
                TRACK_ADAPTIVE_CHANNELS="6", TRACK_DETAIL_ROI=""):
    import detector


class ChannelTests(unittest.TestCase):
    def test_follow_configured_channels(self):
        with patch.object(detector, "CHANNELS", [1, 2, 16, 19]):
            for key in ("TRACK_ADAPTIVE_CHANNELS", "POSE_CHANNELS"):
                for raw, expected in [("all", {1, 2, 16, 19}), ("2, 16", {2, 16}), ("", set())]:
                    with patch.dict(os.environ, {key: raw}):
                        self.assertEqual(detector._tracking_channels(key), expected)


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "视频入口测试在 nvr-web 镜像运行")
class VideoTrackingTests(unittest.TestCase):
    def setUp(self):
        import app
        self.app = app
        self.det = MagicMock(streams={16: MagicMock()})
        self.enterContext(patch.multiple(app, DET=self.det, HUB=MagicMock(), CAPTURE_WIDTH=640,
                                         POSE_CHANNELS={16}, POSE_EVERY=1,
                                         DETECT_CHANNELS_HIGH={16}, DETECT_FPS_HIGH=2))
        self.worker = app.ChannelWorker(16)

    def check_pair(self, i, media_ms):
        det = self.det.submit.call_args_list[i]
        pose = self.det.submit_pose.call_args_list[i]
        self.assertEqual(det.args[0], 16)
        self.assertIs(det.args[1], pose.args[1])
        self.assertEqual(det.args[2], pose.args[2])
        self.assertTrue(det.kwargs["pose_due"])
        self.assertEqual(det.kwargs["media_ms"], media_ms)

    def test_batch_same_arrival_time(self):
        w = self.worker
        w._raw_buf = bytearray()
        w._frame_stride, w._frame_w, w._frame_h = 12, 2, 2
        with patch.object(self.app.time, "time_ns", return_value=1000000000):
            w._feed_detector(bytes(24))
        self.check_pair(0, 0)
        self.check_pair(1, 500)
        self.assertEqual([c.args[2] for c in self.det.submit.call_args_list], [1000, 1001])

    def test_jpeg_uses_frame_clock_and_resets_on_connect(self):
        frame = np.zeros((576, 704, 3), np.uint8)
        def read():
            if self.det.submit.call_count == 2:
                self.worker.stop()
                return False, None
            return True, frame

        with patch.object(self.app.cv2, "VideoCapture") as cap, patch.object(self.app, "time") as clock:
            cap.return_value.read.side_effect = read
            clock.time.side_effect = [100., 100.25, 100.5]
            self.worker._run_jpeg()
        self.det.streams[16].reset.assert_called_once()
        self.check_pair(0, 100000)
        self.check_pair(1, 100500)
        self.assertEqual(self.det.submit.call_args.args[1].shape, (524, 640, 3))
