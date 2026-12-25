"""固定机位追踪回归。以媒体毫秒驱动，不需要模型或录像机。"""
import unittest

import numpy as np

from adaptive_tracker import AdaptiveTracker


EMPTY = np.empty((0, 5), np.float32)


def box(x=.3, y=.25, w=.10, h=.2, score=.8):
    return np.array([[x, y, x+w, y+h, score]], np.float32)


def pose(b, joints=range(17)):
    p = np.pad(b, ((0, 0), (0, 51)))
    x, y, r, z = b[0, :4]
    p[0, 5::3] = (x+r)/2
    p[0, 6::3] = np.linspace(y, z, 17)
    for i in joints:
        p[0, 7+3*i] = .9
    return p


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(4).integers(0, 256, (144, 192), dtype=np.uint8)

    def mature(self, fn, enabled=True):
        tr = AdaptiveTracker(continuity=enabled)
        for i in range(7):
            tr.update(fn(i), 67*i, gray=self.gray)
        return tr

    def test_interior_requires_evidence_and_does_not_renew_its_own_timer(self):
        for enabled in [False, True]:
            tr = self.mature(lambda _: box(), enabled)
            self.assertEqual(bool(tr.update(EMPTY, 742, gray=self.gray)), enabled)
            self.assertEqual(bool(tr.update(EMPTY, 895, gray=self.gray)), enabled)
            self.assertEqual(tr.update(EMPTY, 910, gray=self.gray), [])
            self.assertEqual(tr.tracks[0].last_hit, .402)
        tr = self.mature(lambda _: box())
        self.assertFalse(tr.update(EMPTY, 742, gray=np.zeros_like(self.gray)))
        self.assertFalse(tr.update(EMPTY, 770, gray=self.gray))

    def test_small_patch_motion_is_display_only(self):
        tr = self.mature(lambda _: box())
        shifted = np.roll(self.gray, 2, axis=1)
        visible, = tr.update(EMPTY, 736, gray=shifted)
        self.assertAlmostEqual(visible[1], .30 + 2/192, places=4)
        self.assertAlmostEqual(tr.tracks[0].box[0], .30, places=4)
        self.assertFalse(tr.update(EMPTY, 851, gray=shifted))

    def test_exit_tangent_and_inward_are_different(self):
        leaving = self.mature(lambda i: box(.075-.01*i))
        self.assertTrue(leaving.update(EMPTY, 530, gray=self.gray))
        self.assertFalse(leaving.update(EMPTY, 600, gray=self.gray))
        self.assertFalse(leaving.update(EMPTY, 730, gray=self.gray))
        tangent = self.mature(lambda i: box(.01, .20+.009*i))
        self.assertTrue(tangent.update(EMPTY, 741, gray=self.gray))
        self.assertFalse(tangent.update(EMPTY, 830, gray=self.gray))
        entering = self.mature(lambda i: box(.004*i))
        self.assertTrue(entering.update(EMPTY, 860, gray=self.gray))

    def test_three_head_and_shoulder_points_only_continue_mature_edge_tracks(self):
        edge = box(.42, .8)
        p = pose(edge, (0, 5, 6))
        tr = AdaptiveTracker()
        for i in range(7):
            self.assertFalse(tr.update(EMPTY, i*67, p))
        tr = self.mature(lambda _: edge)
        for i in range(7, 16):
            current, = tr.update(EMPTY, i*67, p)
            self.assertEqual(current[0], 1)
        self.assertTrue(tr.tracks[0].partial)
        self.assertEqual(tr.tracks[0].last_det, .402)

    def test_no_id_handoff_to_legs_when_full_body_pose_matches(self):
        body = box(.40, .3, .11, .22)
        legs = box(.46, .46, .065, .145)
        p = pose(box(.40, .29, .11, .31, .34))
        tr = self.mature(lambda _: body)
        for i in range(7, 22):
            current, = tr.update(legs, i*67, p if i<14 else None, self.gray)
            self.assertEqual(current[0], 1)
            self.assertLess(current[2], .35)
        self.assertLessEqual(tr.tracks[0].last_hit, .871)

    def test_separate_foreground_and_background_then_occlusion(self):
        back = box(.42, .15, .06, .16)
        front = box(.39, .18, .15, .46)
        tr = self.mature(lambda i: np.vstack([back, box(.39, .30-.02*i, .15, .46)]))
        self.assertEqual({b[0] for b in tr.update(np.vstack([front, back]), 469)}, {1, 2})
        visible = tr.update(front, 536)
        self.assertEqual(len(visible), 2)
        self.assertEqual(len(tr.update(front, 1080)), 1)

    def test_light_overlap_needs_joint_history_and_current_texture(self):
        for enabled, frames, changed, expected in [
            (True, 12, False, 2), (False, 12, False, 1),
            (True, 7, False, 1), (True, 12, True, 1),
        ]:
            with self.subTest(enabled=enabled, frames=frames, changed=changed):
                tr = AdaptiveTracker(continuity=enabled)
                both = np.vstack([box(), box(.37)])
                for i in range(frames):
                    tr.update(both, 67*i, gray=self.gray)
                image = np.zeros_like(self.gray) if changed else self.gray
                out = tr.update(box(.37), frames*67, gray=image)
                self.assertEqual(len(out), expected)
                # 冲突存在时，即使静止轨迹仍有纹理，也不延至 1.5 秒。
                self.assertEqual(len(tr.update(box(.37), frames*67+240, gray=self.gray)), 1)

    def test_close_or_unrelated_tracks_do_not_get_overlap_grace(self):
        for x, together in [(.35, True), (.37, False)]:
            tr = AdaptiveTracker()
            for i in range(22):
                obs = np.vstack([box(), box(x)]) if together or i < 16 else (box() if i%2 else box(x))
                tr.update(obs, i*67, gray=self.gray)
            self.assertEqual(sum(t.hits >= 10 and not t.occluded for t in tr.tracks), 2)
            self.assertEqual(len(tr.update(box(x), 22*67, gray=self.gray)), 1)

    def test_upper_and_lower_fragments_do_not_gain_extra_time(self):
        upper, lower = box(), box(.31, .49)
        tr = self.mature(lambda _: np.vstack([upper, lower]))
        self.assertEqual(len(tr.update(upper, 737, gray=self.gray)), 1)

    def test_weak_one_sided_expansion_does_not_move_whole_box(self):
        tr = self.mature(lambda _: box())
        expanded, = tr.update(EMPTY, 469, pose(box(.30, .25, .22, .2, .23)))
        self.assertAlmostEqual(expanded[1] + expanded[3]/2, .35, delta=.025)


if __name__ == '__main__':
    unittest.main()
