"""实时队列及 TCP 协议回归，不加载权重、不连接摄像头。"""
import importlib.util
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from native_queue import NativeFrameQueue


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.q = NativeFrameQueue(maxsize=3)
        self.conn = object()
        clock_patch = patch('native_queue.time')
        self.clock = clock_patch.start()
        self.addCleanup(clock_patch.stop)
        self.clock.monotonic.return_value = 10.
        # 这些测试都是同步的。若没有有效帧，直接报错，避免挂起测试进程。
        self.q._cv.wait = Mock(side_effect=AssertionError("队列意外为空"))

    def test_latest_per_channel_keeps_turn(self):
        self.q.put(self.conn, 6, 1, 'old')
        self.q.put(self.conn, 2, 1, 'other')
        for ts in range(2, 101):
            self.q.put(self.conn, 6, ts, 'new')
        self.q.put(self.conn, 6, 90, 'late')
        self.assertEqual(self.q.get(), (self.conn, 6, 100, 'new'))
        self.q.put(self.conn, 6, 101, 'next')
        self.assertEqual(self.q.get(), (self.conn, 2, 1, 'other'))
        self.assertEqual(self.q.get(), (self.conn, 6, 101, 'next'))
        self.assertEqual(self.q.skipped, 100)

    def test_priority_and_overflow(self):
        self.q.put(self.conn, 6, 1, 'detail', auxiliary=True)
        for ch in (2, 6, 4):
            self.q.put(self.conn, ch, 1, 'main')
        self.q.put(self.conn, 1, 2, 'detail', auxiliary=True)
        self.assertEqual([self.q.get()[1] for _ in range(3)], [2, 6, 4])
        self.assertEqual(self.q.skipped, 2)

    def test_same_channel_auxiliary_and_reconnect(self):
        old = object()
        self.q.put(old, 6, 1000, 'stale')
        self.q.put(self.conn, 6, 1, 'detail', auxiliary=True)
        self.q.put(self.conn, 6, 1, 'main')
        self.q.disconnect(old)
        self.assertEqual([self.q.get()[3] for _ in range(2)], ['main', 'detail'])

    def test_skip_old_jobs_using_local_time(self):
        self.q.put(self.conn, 2, 123, 'old main')
        self.clock.monotonic.return_value += .2
        self.q.put(self.conn, 6, 124, 'old pose', auxiliary=True)
        self.clock.monotonic.return_value += .06
        self.q.put(self.conn, 4, 1, 'fresh', auxiliary=True)
        self.assertEqual(self.q.get(), (self.conn, 4, 1, 'fresh'))
        self.assertEqual(self.q.skipped, 2)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'native_detector.py'
        spec = importlib.util.spec_from_file_location('_native_test', path)
        self.native = importlib.util.module_from_spec(spec)
        ct = Mock()
        size = SimpleNamespace(width=640, height=640)
        image = SimpleNamespace(name='image', type=SimpleNamespace(imageType=size))
        ct.models.MLModel.return_value.get_spec.return_value.description.input = [image]
        with patch.dict(sys.modules, coremltools=ct, onnxruntime=Mock(), PIL=Mock()), \
                patch.dict('os.environ', DETECT_INPUT='640'), patch('builtins.print'):
            spec.loader.exec_module(self.native)
        self.native._pose_sess = Mock()

    def request(self, task):
        self.native.det_q = Mock()
        self.native.pose_q = Mock()
        conn = Mock()
        packet = struct.pack('!HQHHIB', 6, 1234, 2, 1, 6, task) + bytes(range(6))
        conn.recv.side_effect = [packet[:12], packet[12:], b'']
        with patch('builtins.print'):
            self.native.handle_conn(conn, 'test')
        return conn

    def test_route_and_reply(self):
        for task, response, width in ((0, 0, 5), (1, 1, 56), (2, 0, 5)):
            with self.subTest(task=task):
                c = self.request(task)
                q = self.native.pose_q if task == 1 else self.native.det_q
                q.put.assert_called_once()
                self.assertEqual(q.put.call_args.kwargs, {'auxiliary': task != 0})
                args = q.put.call_args.args
                self.assertEqual(args[:3], (c, 6, 1234))
                self.assertEqual(args[3].shape, (1, 2, 3))
                q.get.side_effect = [args, StopIteration]
                rows = np.arange(width, dtype=np.float32).reshape(1, width)
                with self.assertRaises(StopIteration):
                    self.native.worker(None, q, lambda _: rows, response)
                c.sendall.assert_called_once_with(struct.pack('!HQBH', 6, 1234, response, 1)
                                                 + rows.tobytes())

    def test_missing_pose_model_never_returns_a_second_detection(self):
        self.native._pose_sess = None
        self.request(1)
        self.native.det_q.put.assert_not_called()
        self.native.pose_q.put.assert_not_called()
