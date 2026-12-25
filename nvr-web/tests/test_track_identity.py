"""只用逐帧输入和可见框核验追踪 ID，不依赖摄像头或模型。"""
import unittest

import numpy as np

from adaptive_tracker import AdaptiveTracker


def person(x=.20, y=.20):
    return [x, y, x + .10, y + .20, .85]


def pose(x=.20, y=.20):
    row = np.array(person(x, y) + [0.] * 51, dtype=np.float32)
    # 强姿态观测，关键点分布在框内。
    row[5::3] = x + np.resize([.03, .07], 17)
    row[6::3] = y + np.linspace(.01, .19, 17)
    row[7::3] = .8
    return row[None, :]


def step(tracker, frame, *people, poses=None):
    dets = np.asarray(people, dtype=np.float32).reshape(-1, 5)
    return tracker.update(dets, round(frame * 1000 / 15), poses)


class TrackIdentityTests(unittest.TestCase):
    def test_single_detection_jumps_without_leaving_a_second_id(self):
        # 旧框与新框 IoU 约 0.176。原算法会同时显示两个 ID 达 4 帧。
        for x, y in ((.27, .20), (.20, .34)):
            with self.subTest(x=x, y=y):
                tr = AdaptiveTracker()
                for i in range(5):
                    old, = step(tr, i, person())
                for i in range(5, 12):
                    boxes = step(tr, i, person(x, y))
                    self.assertEqual([b[0] for b in boxes], [old[0]])
                    # 不能只隐藏新框，让旧 ID 继续停在原处。
                    np.testing.assert_allclose(boxes[0][1:3], [x, y], atol=.02)

    def test_recover_after_brief_occlusion_at_shifted_position(self):
        tr = AdaptiveTracker()
        for i in range(5):
            old, = step(tr, i, person())
        for i in (5, 6):
            step(tr, i)
        for i in range(7, 12):
            boxes = step(tr, i, person(.27))
            self.assertEqual([b[0] for b in boxes], [old[0]])
            self.assertAlmostEqual(boxes[0][1], .27, delta=.02)

    def test_offset_pose_alone_does_not_duplicate_the_detector(self):
        tr = AdaptiveTracker()
        old, = step(tr, 0, person())
        for i in range(1, 12):
            boxes = step(tr, i, person(), poses=pose(y=.34))
            self.assertEqual([b[0] for b in boxes], [old[0]])
            self.assertAlmostEqual(boxes[0][2], .20, delta=.01)

    def test_two_real_detections_side_by_side_keep_separate_ids(self):
        tr = AdaptiveTracker()
        left, right = person(), person(.27)
        first, = step(tr, 0, left)
        for i in range(1, 6):
            people = (right, left) if i % 2 else (left, right)
            a, b = sorted(step(tr, i, *people), key=lambda box: box[1])
            self.assertEqual(a[0], first[0])
            self.assertNotEqual(a[0], b[0])
            if i == 1:
                second_id = b[0]
            self.assertEqual(b[0], second_id)
        # 左侧人短时被挡，右侧人仍有观测，不能被旧轨抢走。
        for i in (6, 7):
            boxes = {b[0]: b for b in step(tr, i, right)}
            self.assertAlmostEqual(boxes[second_id][1], .27, delta=.01)
        a, b = sorted(step(tr, 8, right, left), key=lambda box: box[1])
        self.assertEqual((a[0], b[0]), (first[0], second_id))

    def test_far_arrival_does_not_inherit_a_missing_person_id(self):
        tr = AdaptiveTracker()
        for i in range(5):
            old, = step(tr, i, person())
        for i in (5, 6):
            distant, = [b for b in step(tr, i, person(.73)) if b[1] > .60]
            self.assertNotEqual(distant[0], old[0])
        left, right = sorted(step(tr, 7, person(.73), person()), key=lambda box: box[1])
        self.assertEqual((left[0], right[0]), (old[0], distant[0]))

    def test_ambiguous_jump_does_not_choose_an_id_by_input_order(self):
        for pair in ((person(), person(.34)), (person(.34), person())):
            tr = AdaptiveTracker()
            for i in range(5):
                old = step(tr, i, *pair)
            # 新框与两条旧轨的中心距离均为 0.7 个框宽。两条预测都应隐藏。
            current, = step(tr, 5, person(.27))
            self.assertNotIn(current[0], {b[0] for b in old})
            self.assertAlmostEqual(current[1], .27, delta=.005)
            # 下一帧全员漏检，不能让隐藏的旧框弹回来。
            self.assertEqual([b[0] for b in step(tr, 6)], [current[0]])

    def test_occluded_id_is_hidden_until_measured_and_expires(self):
        for return_frame, reuse in ((16, True), (19, False)):
            with self.subTest(return_frame=return_frame):
                tr = AdaptiveTracker()
                for i in range(5):
                    left, right = sorted(step(tr, i, person(), person(.27)), key=lambda b: b[1])
                for i in range(5, return_frame):
                    visible, = step(tr, i, person(.27))
                    self.assertEqual(visible[0], right[0])
                a, b = sorted(step(tr, return_frame, person(), person(.27)), key=lambda b: b[1])
                self.assertEqual(a[0] == left[0], reuse)
                self.assertEqual(b[0], right[0])

    def test_pose_only_requires_consecutive_strong_frames_and_joints(self):
        tr = AdaptiveTracker()
        weak, sparse = pose(), pose()
        weak[0, 4] = .39
        sparse[0, 7+5*3::3] = .1
        for i, p in enumerate([weak]*5 + [sparse]*5 + [pose(), pose(), weak, pose(), pose()]):
            self.assertEqual(step(tr, i, poses=p), [])
        confirmed, = step(tr, i+1, poses=pose())
        resumed, = step(tr, i+2, person())
        self.assertEqual(confirmed[0], resumed[0])

    def test_pose_cannot_revive_a_conflicting_old_track(self):
        tr = AdaptiveTracker()
        for i in range(5):
            step(tr, i, person())
        # 超出放宽关联的时间窗，旧位置的偏移骨架不能再造第二个框。
        for i in range(11, 16):
            visible, = step(tr, i, person(.27), poses=pose())
            self.assertAlmostEqual(visible[1], .27, delta=.005)

    def test_tentative_pose_cannot_steal_a_confirmed_id(self):
        for x in (.25, .27):  # 常规关联和放宽门限的重关联
            with self.subTest(x=x):
                tr = AdaptiveTracker()
                for i in range(5):
                    old, = step(tr, i, person())
                step(tr, 5, person(), poses=pose(.29))
                for i in (6, 7):
                    current, = step(tr, i, person(x))
                    self.assertEqual(current[0], old[0])

    def test_weak_pose_during_miss_cannot_resurrect_hidden_id(self):
        tr = AdaptiveTracker()
        for i in range(5):
            old, = step(tr, i, person())
        for i in (11, 12):
            current, = step(tr, i, person(.27))
        self.assertNotEqual(old[0], current[0])
        weak = pose()
        weak[0, 4] = .16
        visible, = step(tr, 13, poses=weak)
        self.assertEqual(visible[0], current[0])
        self.assertAlmostEqual(visible[1], .27, delta=.005)

    def test_moderate_pose_can_confirm_repeated_main_detections(self):
        tr = AdaptiveTracker()
        weak = person()
        weak[4] = .15
        p = pose()
        p[0, 4] = .36
        self.assertFalse(step(tr, 0, weak, poses=p))
        self.assertFalse(step(tr, 1, weak))
        box, = step(tr, 2, poses=p)
        np.testing.assert_allclose(box[1:5], [.20, .20, .10, .20], atol=.01)

    def test_pose_confirmed_body_wins_over_low_score_fragment_on_standing(self):
        # CH02 起身时，腿部局部框在恢复高度后比完整人体更贴近旧框。
        tr = AdaptiveTracker()
        for i in range(6):
            old, = step(tr, i, [.230, .353, .296, .671, .70])
        full = [.247, .343, .365, .726, .334]
        lower = [.233, .553, .294, .677, .221]
        p = pose(.257, .357)
        p[0, 2:5] = [.369, .714, .778]
        for i in range(6, 16):
            box, = step(tr, i, lower, full, poses=p)
            self.assertEqual(box[0], old[0])
            self.assertAlmostEqual(box[5], full[4], places=3)
        np.testing.assert_allclose(box[1:5], [.247, .343, .118, .383], atol=.01)

    def test_border_fragment_and_pose_corroborate_without_pose_only_birth(self):
        tr = AdaptiveTracker()
        partial = [.004, .32, .10, .4, .17]
        edge = pose(x=0)
        edge[0, 4] = .42
        self.assertFalse(step(tr, 0, partial, poses=edge))
        self.assertFalse(step(tr, 1, poses=edge))
        box, = step(tr, 2, partial, poses=edge)
        np.testing.assert_allclose(box[1:5], [0, .20, .10, .20], atol=.01)


if __name__ == "__main__":
    unittest.main()
