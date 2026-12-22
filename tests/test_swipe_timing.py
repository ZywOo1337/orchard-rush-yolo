"""模拟窗口和鼠标，测试过程不会注入真实桌面输入。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from autoplay import Detection
from screen_autoplay import _RunStats, _check_swipe
from screen_policy import ScreenSwipePlanner, center_of
from screen_region import FullscreenControl, LEFT_DOWN, LEFT_UP, SWIPE_STEPS


class AimTest(unittest.TestCase):
    def plan_banana(self, width, height):
        self.planner = ScreenSwipePlanner()
        for tick, y in [(0, 250), (2, 220)]:
            box = Detection('banana', .93, (330, y, 330 + width, y + height))
            path = self.planner.plan([box], tick, (541, 960, 3), lead_ticks=2)
        self.assertIsNotNone(path)
        return path

    def test_cross_short_axis(self):
        a, b = self.plan_banana(110, 40)
        self.assertEqual(a[0], b[0])
        self.assertGreater(abs(b[1] - a[1]), 40)
        a, b = self.plan_banana(40, 110)
        self.assertEqual(a[1], b[1])
        self.assertGreater(abs(b[0] - a[0]), 40)

    def test_retarget_even_without_texture(self):
        path = self.plan_banana(110, 40)
        frame = np.zeros((541, 960, 3), np.uint8)
        updated = self.planner.refresh_swipe(path, None, frame, 4, 2, None)
        self.assertAlmostEqual(center_of((*updated[0], *updated[1]))[1], 183, delta=1)
        self.assertTrue(self.planner.clear_before_swipe(updated, None, frame, 4))

    def test_retry_clock_starts_when_crossing_target(self):
        path = self.plan_banana(110, 40)
        self.planner.confirm_swipe(path, 2, impact_tick=6)
        next_box = Detection('banana', .93, (330, 145, 440, 185))
        self.assertIsNone(self.planner.plan([next_box], 7, (541, 960, 3)))
        self.assertEqual(self.planner.fruits[0].swipe_tick, 6)


class DragTest(unittest.TestCase):
    def setUp(self):
        self.screen = object.__new__(FullscreenControl)
        self.screen.region = SimpleNamespace(client=None, left=0, top=0,
                                             owns_local_point=lambda point: True,
                                             screen_point=lambda point: point)
        self.screen.armed = True
        self.screen._allows_target = Mock(return_value=True)
        self.screen._check_motion = Mock(return_value=True)
        self.events = []
        self.cursor = (20, 20)
        self.screen.control = SimpleNamespace(key_down=lambda key: False, cursor=lambda: self.cursor,
                                              move_pointer=self.move, button=self.events.append)

    def move(self, point):
        self.cursor = point
        self.events.append(point)

    @patch('screen_region.sleep_until')
    def test_interpolate_before_press_and_track_midpoint(self, sleep):
        self.assertTrue(self.screen.swipe((300, 300), (420, 300)))
        self.assertEqual(self.events[2:4], [(300, 300), LEFT_DOWN])
        self.assertEqual(self.events[4:-1], [(x, 300) for x in range(320, 421, 20)])
        self.assertEqual(self.events[-1], LEFT_UP)
        self.assertEqual(sleep.call_count, SWIPE_STEPS + 3)
        stats = _RunStats()
        mid = self.screen.last_midpoint
        self.assertEqual(stats.record_midpoint(self.screen, mid - .018, 1), round(mid * 60))
        self.assertIsNone(stats.record_midpoint(self.screen, mid - .018, 3))

    @patch('screen_region.sleep_until')
    def test_window_change_releases_button(self, sleep):
        self.cursor = (300, 300)
        self.screen._check_motion.side_effect = [True, True, True, False]
        self.assertFalse(self.screen.swipe((300, 300), (420, 300)))
        self.assertEqual(self.events[-1], LEFT_UP)
        self.assertNotIn((420, 300), self.events)


class GuardTest(unittest.TestCase):
    @patch('screen_autoplay.time.perf_counter', side_effect=[1.01, 1.02, 1.021, 1.022, 1.024])
    @patch('screen_autoplay.crosses_moving_bomb', return_value=False)
    def test_wait_is_not_counted_twice_and_both_timings_are_checked(self, crosses, clock):
        path = ((230, 240), (330, 240))
        capture = Mock()
        capture.latest.return_value = SimpleNamespace(
            pixels=np.zeros((541, 960, 3), np.uint8), captured_at=1.018)
        planner = Mock()
        planner.pending_is_special.return_value = False
        planner.refresh_swipe.return_value = path
        planner.clear_before_swipe.return_value = True
        planner.fresh_bomb_motion.return_value = [((650, 250, 720, 320), 0, -5)]
        approved, next_delay = _check_swipe(capture, planner, path, (150, 150), 1., .007,
                                            _RunStats(), lambda *args: True)
        self.assertEqual(approved[0], path)
        self.assertAlmostEqual(next_delay, .7 * .007 + .3 * .004)
        self.assertEqual(crosses.call_count, 2)
        self.assertAlmostEqual(crosses.call_args_list[0].kwargs['approach_ticks'], .18)
        self.assertAlmostEqual(crosses.call_args_list[1].kwargs['approach_ticks'], .72)
