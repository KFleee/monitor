"""CH06 滑窗回归。坐标使用检测分辨率，时间使用媒体毫秒。"""
import unittest

import numpy as np

from adaptive_tracker import AdaptiveTracker


def det(x=381, y=176, w=62, h=109, score=.8):
    return np.array([[x/640, y/480, (x+w)/640, (y+h)/480, score]], np.float32)


def skeleton(row):
    p = np.pad(row, ((0, 0), (0, 51)))
    x, y, r, b = row[0, :4]
    p[0, 5::3] = .5*(x+r)
    p[0, 6::3] = np.linspace(y, b, 17)
    p[0, 7::3] = .9
    return p


EMPTY = np.empty((0, 5), np.float32)
CHAIR = det(417, 257, 34, 67, .508)


class TrackingWindowTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(6).integers(0, 256, (144, 192), dtype=np.uint8)

    def mature(self, n=7, gray=None, enabled=True):
        tr = AdaptiveTracker(window=enabled)
        for i in range(n):
            tr.update(det(), 600-(n-1-i)*60, gray=gray)
        return tr

    def test_isolate_a_lower_box_before_normal_matching_relink_and_creation(self):
        for anomalous in (CHAIR, det(391, 231, 43, 70, .93)):
            tr = self.mature()
            t, = tr.tracks
            history = list(t.window.history)
            self.assertEqual(len(history), 5)
            for stamp in (667, 734, 801):
                b, = tr.update(np.vstack([anomalous, anomalous]), stamp)
                self.assertEqual(b[0], 1)
                self.assertAlmostEqual(b[2]*480, 176, places=3)
                self.assertEqual(t.last_hit, .6)
                self.assertEqual(list(t.window.history), history)
                self.assertEqual(len(tr.tracks), 1)
            self.assertEqual(len(tr.candidates.frames), 3)
            self.assertEqual(tr.update(det(), 868)[0][0], 1)
            self.assertEqual(t.window.misses, 0)

    def test_three_misses_then_hide_but_keep_id(self):
        tr = self.mature()
        for i in (1, 2, 3):
            self.assertEqual(len(tr.update(EMPTY, 600+50*i)), 1)
        self.assertIsNone(tr.update(EMPTY, 750))
        self.assertIsNone(tr.update(CHAIR, 745))
        self.assertEqual(tr.tracks[0].window.misses, 3)
        self.assertEqual(tr.update(EMPTY, 800), [])
        self.assertEqual(tr.update(det(), 850)[0][0], 1)
        self.assertFalse(self.mature().update(EMPTY, 1101))

    def test_candidates_have_no_majority_vote_or_self_renewing_display(self):
        tr = self.mature(n=10, gray=self.gray)
        for stamp in range(667, 3750, 67):
            boxes = tr.update(CHAIR, stamp, gray=self.gray)
            self.assertTrue(all(b[0] == 1 and b[2]*480 < 190 for b in boxes))
            if stamp > 2100:
                self.assertEqual(boxes, [])
        self.assertFalse(tr.tracks)
        # 独立的头肩出现，不能把这个位置永久屏蔽。
        fresh = det(417, 257, 34, 67, .88)
        self.assertEqual(tr.update(fresh, 3830, skeleton(fresh))[0][0], 2)

    def test_age_limit_and_late_reacquisition(self):
        tr = self.mature(n=10, gray=self.gray)
        t = tr.tracks[0]
        self.assertEqual(tr.update(CHAIR, 667, gray=self.gray)[0][0], 1)
        self.assertEqual(tr.update(EMPTY, 1500, gray=self.gray)[0][0], 1)
        self.assertFalse(t.window.history)
        self.assertEqual(len(tr.candidates.frames), 1)
        self.assertEqual(tr.update(det(), 1600, gray=self.gray)[0][0], 1)
        self.assertEqual(len(t.window.history), 1)
        self.assertEqual(tr.update(det(), 3250, gray=self.gray)[0][0], 2)

    def test_real_bending_standing_and_walking_are_not_frozen(self):
        tr = self.mature()
        bent = det(382, 220, 60, 66)
        for i in range(1, 12):
            b, = tr.update(bent, 600+i*67, skeleton(bent))
            self.assertEqual(b[0], 1)
        self.assertLess(b[4]*480, 80)
        b, = tr.update(det(), 1420, skeleton(det()))
        self.assertEqual(b[0], 1)
        self.assertLess(b[2]*480, 205)
        enabled, disabled = self.mature(), self.mature(enabled=False)
        for i in range(1, 11):
            row = det(381+10*i)
            self.assertEqual(enabled.update(row, 600+i*67), disabled.update(row, 600+i*67))

    def test_pose_hits_count_but_predictions_and_partial_crops_do_not(self):
        tr = self.mature()
        for i in range(1, 5):
            tr.update(EMPTY, 600+i*67, skeleton(det(score=.31)))
        t = tr.tracks[0]
        self.assertTrue(t.window.history[-1].upper)
        self.assertEqual(t.window.history[-1].at, .868)
        tr.update(det(h=50), 935)
        self.assertTrue(t.partial)
        tr.update(EMPTY, 1002)
        self.assertEqual(t.window.history[-1].at, .868)

    def test_still_needs_matching_pixels_and_edge_exit_has_priority(self):
        tr = self.mature(n=10, gray=self.gray)
        self.assertTrue(tr.update(EMPTY, 1200, gray=self.gray))
        self.assertEqual(tr.update(EMPTY, 1260, gray=np.zeros_like(self.gray)), [])
        tr = AdaptiveTracker(window=True)
        for i in range(7):
            tr.update(det(48-6*i), 67*i, gray=self.gray)
        self.assertTrue(tr.update(EMPTY, 530, gray=self.gray))
        self.assertFalse(tr.update(EMPTY, 560, gray=self.gray))


if __name__ == '__main__':
    unittest.main()
