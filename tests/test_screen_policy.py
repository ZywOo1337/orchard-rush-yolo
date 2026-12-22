"""运行 python -m unittest discover -s tests。只生成候选路线，不操作鼠标。"""
import unittest

from autoplay import Detection
from screen_policy import ScreenSwipePlanner


def fruit(x, confidence=.29, label='kiwi', size=60):
    return Detection(label, confidence, (x, 180, x + size, 180 + size))


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.planner = ScreenSwipePlanner()

    def plan(self, tick, *detections):
        return self.planner.plan(detections, tick, (541, 960, 3))

    def test_weak_needs_consistent_motion(self):
        self.assertIsNone(self.plan(0, fruit(330)))
        self.assertIsNone(self.plan(2, fruit(340)))
        self.assertIsNotNone(self.plan(4, fruit(350)))

    def test_jitter_is_not_motion(self):
        for tick, x in enumerate([330, 340, 330, 340, 330, 330]):
            self.assertIsNone(self.plan(tick, fruit(x)))

    def test_duplicate_labels_do_not_hide_bombs_or_neighbor(self):
        self.plan(0, fruit(330, .28, 'peach'), fruit(331, .93, 'mango'),
                  fruit(360, .83, 'orange'), fruit(330, .91, 'bomb'))
        self.assertEqual({t.label for t in self.planner.fruits}, {'mango', 'orange'})
        self.assertEqual(len(self.planner.bombs), 1)

    def test_weak_pomegranate_needs_three_recent_observations(self):
        target = fruit(370, .32, 'pomegranate', 110)
        for tick in (0, 2, 10, 12):
            self.assertIsNone(self.plan(tick, target))
        self.assertIsNotNone(self.plan(14, target))
        self.assertTrue(self.planner.pending_is_special())

    def test_certain_pomegranate_still_starts_immediately(self):
        self.assertIsNotNone(self.plan(0, fruit(370, .95, 'pomegranate', 110)))
        self.assertTrue(self.planner.pending_is_special())

    def test_old_swipe_does_not_transfer_to_different_fruit(self):
        self.plan(0, fruit(330, .95))
        path = self.plan(2, fruit(340, .95))
        self.assertIsNotNone(path)
        self.planner.confirm_swipe(path, 2)
        self.plan(11, fruit(385, .95, 'pineapple'))
        new = next(t for t in self.planner.fruits if t.label == 'pineapple')
        self.assertEqual(new.swipes, 0)
