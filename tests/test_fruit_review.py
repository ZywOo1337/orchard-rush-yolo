"""只用测试画面和模拟时钟，不接管桌面鼠标。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from autoplay import Detection
from fruit_review import _is_fragment, review_fruits
from screen_autoplay import _check_swipe, _RunStats
from screen_overlay import _visible_boxes
from screen_policy import ScreenSwipePlanner, motion_pixels


SHAPE = (541, 960, 3)
RECT = (400, 210, 470, 280)
PATH = ((390, 245), (480, 245))


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros(SHAPE, np.uint8)
        self.crop = np.zeros((68, 68, 3), np.uint8)

    @patch('fruit_review._classify')
    def test_correct_high_score_orange_without_creating_disabled_class(self, classify):
        box = Detection('orange', .94, RECT)
        classify.return_value = np.array([[0., .98, .01, .01, 0.]]), [self.crop]
        self.assertEqual(review_fruits([box], self.frame, {'orange', 'peach'})[0].label, 'peach')
        self.assertEqual(review_fruits([box], self.frame, {'orange'}), [box])
        weak = Detection('mango', .13, RECT)
        updated = review_fruits([weak], self.frame, {'mango', 'peach'})[0]
        self.assertLess(updated.confidence, .35)

    @patch('fruit_review._classify')
    def test_cut_fruit_cannot_hide_bomb_or_pomegranate(self, classify):
        protected = [Detection('bomb', .17, RECT), Detection('pomegranate', .97, RECT)]
        classify.return_value = np.array([[.02, 0., 0., 0., .98]]), [self.crop]
        boxes = protected + [Detection('banana', .91, RECT)]
        self.assertEqual(review_fruits(boxes, self.frame, {'banana'}), protected)
        self.assertEqual(classify.call_args.args[1], [RECT])

    def test_lemon_juice_outside_center_is_not_a_seed(self):
        self.crop[:] = (83, 222, 221)
        self.crop[:18] = (118, 175, 210)
        self.assertFalse(_is_fragment('lemon', .99, self.crop))
        self.crop[26:42, 29:39] = (70, 157, 175)
        self.crop[29:39, 32:36] = (134, 203, 219)
        self.assertTrue(_is_fragment('lemon', .82, self.crop))

    def test_lemon_needs_multiple_signs_of_a_slice(self):
        flat = (100, 130, 170, 177)
        self.crop[12:40, 12:56] = (76, 220, 220)
        self.assertFalse(_is_fragment('lemon', .95, self.crop, flat))
        self.crop[41:47, 15:53] = (235, 237, 245)
        self.assertTrue(_is_fragment('lemon', .86, self.crop, flat))
        # 完整圆果、低碎片分数、仅有白色光标，都不能凭一道白光过滤。
        self.assertFalse(_is_fragment('lemon', .95, self.crop, RECT))
        self.assertFalse(_is_fragment('lemon', .70, self.crop, flat))
        self.crop[12:40] = 0
        self.assertFalse(_is_fragment('lemon', .95, self.crop, flat))

    def test_overlay_merges_duplicate_peaches_but_keeps_bomb_and_neighbor(self):
        boxes = [Detection('peach', .9, RECT), Detection('peach', .4, RECT),
                 Detection('orange', .8, RECT), Detection('bomb', .6, RECT),
                 Detection('peach', .85, (435, 210, 505, 280))]
        shown = list(_visible_boxes(SimpleNamespace(width=960, height=541), SHAPE, boxes))
        self.assertEqual([s[1] for s in shown], ['桃子 90%', '桃子 85%', '炸弹 60%'])

    def test_motion_threshold_is_inclusive_and_uses_all_channels(self):
        planner = ScreenSwipePlanner()
        planner.observe_motion(self.frame, 1)
        self.frame[:4, :4, 1] = 21
        self.frame[4:8, :4, 2] = 22
        mask = planner.observe_motion(self.frame, 2)
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[1, 0])
        expected = cv2.resize(self.frame[:540], (240, 135), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(motion_pixels(self.frame), expected)

    def test_last_cut_follows_refreshed_swipe(self):
        planner = ScreenSwipePlanner()
        for tick, top in [(0, 240), (2, 210)]:
            path = planner.plan([Detection('peach', .9, (400, top, 470, top + 70))], tick, SHAPE)
        self.assertIsNotNone(path)
        shifted = ((390, 187), (480, 187))
        planner.apply_refreshed_path(path, shifted)
        planner.confirm_swipe(shifted, 2, impact_tick=6)
        self.assertEqual(planner.recent_cuts[0][:2], (6, (435, 187)))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros(SHAPE, np.uint8)
        self.guard = Mock()
        self.planner = ScreenSwipePlanner(bomb_verifier=self.guard)
        self.path = self.planner.plan([Detection('pomegranate', .92, (380, 190, 490, 300))], 60, SHAPE)
        self.assertTrue(self.planner.pending_is_special())

    def check(self, fresh):
        capture = Mock()
        capture.latest.return_value = fresh
        with patch('screen_autoplay.time.perf_counter', return_value=1.035):
            approved, _ = _check_swipe(capture, self.planner, self.path, (100, 150), 1., .006,
                                        _RunStats(), lambda *args: True, self.guard, fallback_frame=self.frame)
        return approved

    def test_no_old_frame_for_burst(self):
        self.assertIsNone(self.check(None))
        self.assertIsNone(self.planner.approved_burst)

    def test_bomb_in_first_segment_cancels_entire_swipe(self):
        self.guard.guard_path_has_bomb.return_value = True
        self.assertIsNone(self.check(SimpleNamespace(captured_at=1.03, pixels=self.frame)))
        self.assertIsNone(self.planner.approved_burst)

    def test_risky_return_segment_keeps_only_checked_single_swipe(self):
        self.guard.guard_path_has_bomb.side_effect = [False, True]
        self.assertIsNotNone(self.check(SimpleNamespace(captured_at=1.03, pixels=self.frame)))
        self.assertEqual(self.guard.guard_path_has_bomb.call_count, 2)
        self.assertIsNone(self.planner.approved_burst)

    def test_safe_burst_uses_fresh_image_for_all_three_segments(self):
        self.guard.guard_path_has_bomb.return_value = False
        fresh = self.frame.copy()
        self.assertIsNotNone(self.check(SimpleNamespace(captured_at=1.03, pixels=fresh)))
        self.assertEqual(len(self.planner.approved_burst), 4)
        calls = self.guard.guard_path_has_bomb.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call.args[0] is fresh for call in calls))
