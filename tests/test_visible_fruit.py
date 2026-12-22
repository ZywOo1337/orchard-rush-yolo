"""覆盖有识别框但未出刀的情形，只模拟时间和画面，不操作桌面。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from autoplay import Detection
from screen_autoplay import _check_swipe, _LatestInference, _RunStats
from screen_policy import ScreenSwipePlanner, center_of


SHAPE = (541, 960, 3)


def peach(x, score=.91):
    return Detection('peach', score, (x, 200, x + 68, 268))


class FirstSwipeTest(unittest.TestCase):
    """复现上一个目标的拖动历史影响下一颗水果。只模拟检测框和执行回执。"""

    def setUp(self):
        self.planner = ScreenSwipePlanner()

    def plan(self, tick, x, y=200, label='orange', bomb=False):
        fruit = Detection(label, .94, (x, y, x + 60, y + 60))
        boxes = [fruit]
        if bomb:
            boxes.append(Detection('bomb', .95, fruit.rect))
        return self.planner.plan(boxes, tick, SHAPE, lead_ticks=2)

    def first_orange(self):
        self.plan(0, 300)
        path = self.plan(2, 310)
        self.assertIsNotNone(path)
        self.planner.confirm_swipe(path, 2, impact_tick=4)
        return self.planner.fruits[0]

    def test_peach_near_previous_orange_can_get_first_swipe(self):
        orange = self.first_orange()
        for tick in range(6, 13):
            path = self.plan(tick, 330 + (tick - 6) * 5, label='peach')
            if path:
                break
        self.assertIsNotNone(path)
        target = self.planner.pending[1][0][0]
        self.assertNotEqual(target.track_id, orange.track_id)
        self.assertEqual((target.label, target.swipes, target.swipe_label), ('peach', 0, None))
        self.assertEqual((orange.label, orange.swipes), ('orange', 1))

    def test_same_label_in_old_position_after_fast_ascent_is_new(self):
        self.plan(0, 300, 300)
        path = self.plan(2, 300, 268)
        self.planner.confirm_swipe(path, 2, impact_tick=4)
        self.assertIsNone(self.plan(6, 300, 284))
        self.assertIsNotNone(self.plan(7, 300, 289))
        self.assertEqual(self.planner.pending[1][0][0].swipes, 0)

    def test_continuing_orange_keeps_cooldown(self):
        orange = self.first_orange()
        for tick in (6, 7, 8):
            self.assertIsNone(self.plan(tick, 300 + 5 * tick))
            self.assertEqual(orange.wait_reason, '补切冷却')
        self.assertEqual(len(self.planner.fruits), 1)
        self.assertIsNotNone(self.plan(9, 345))
        self.assertIs(self.planner.pending[1][0][0], orange)

    def test_stable_larger_box_can_resume_but_smaller_fragment_cannot(self):
        for size in (82, 36):
            planner = ScreenSwipePlanner()
            for t in range(19):
                r = 30 if t <= 2 else size // 2
                x = 300 + t * 6
                fruit = Detection('watermelon', .91, (x-r, 240-r, x+r, 240+r))
                path = planner.plan([fruit], t, SHAPE)
                if t == 2:
                    planner.confirm_swipe(path, t, impact_tick=4)
                if 3 <= t < 14:
                    self.assertIsNone(path)
            self.assertEqual(path is not None, size == 82)

    def test_persistent_motion_after_three_drags_has_bounded_rechecks(self):
        count = 0
        for tick in range(70):
            path = self.plan(tick, 200 + 6 * tick, label='kiwi')
            if path:
                self.planner.confirm_swipe(path, tick, impact_tick=tick + 2)
                count += 1
        self.assertEqual(count, 5)

    def test_weak_kiwi_needs_matching_moving_texture(self):
        texture = np.random.default_rng(12).integers(0, 255, (16, 16, 3), dtype=np.uint8)
        for moving in (False, True):
            planner = ScreenSwipePlanner()
            for tick in range(5):
                x = 240 + 8 * tick
                frame = np.zeros(SHAPE, np.uint8)
                left = x if moving else 240
                frame[200:264, left:left+64] = texture.repeat(4, 0).repeat(4, 1)
                fruit = Detection('kiwi', .18, (x, 200, x+64, 264))
                path = planner.plan([fruit], tick, SHAPE, frame=frame)
            self.assertEqual(path is not None, moving)

    def test_new_fruit_still_needs_motion_and_bomb_clearance(self):
        self.first_orange()
        for tick in range(6, 20):
            self.assertIsNone(self.plan(tick, 330, label='peach'))
        for tick in range(20, 35):
            self.assertIsNone(self.plan(tick, 330 + 5 * (tick - 20), label='peach', bomb=True))

    def test_pair_does_not_charge_fruit_that_moved_outside_line(self):
        for tick in (0, 1):
            path = self.planner.plan([peach(260 + tick * 10), peach(350 + tick * 10)], tick, SHAPE)
        self.assertEqual(len(self.planner.pending[1]), 2)
        first, second = self.planner.fruits
        recorded = self.planner.confirm_swipe(path, 1, impact_tick=10)
        self.assertEqual([t.track_id for t in recorded], [first.track_id])
        self.assertEqual((first.swipes, second.swipes), (1, 0))
        self.assertEqual(len(self.planner.recent_cuts), 1)

    def test_log_separates_no_plan_cancelled_plan_and_drag(self):
        stats = _RunStats()
        stats.logger = Mock()
        self.plan(0, 300)
        stats.record_targets(self.planner, 0)
        stats.flush_targets()
        self.assertIn('可见1 规划0 拖动0 累计登记0 等待连续确认1', stats.logger.info.call_args.args[0])
        self.plan(2, 310)
        stats.record_targets(self.planner, 2)
        stats.cancel_plan('炸弹拦截')
        stats.flush_targets()
        self.assertIn('可见1 规划1 拖动0 累计登记0 炸弹拦截1', stats.logger.info.call_args.args[0])
        path = self.plan(4, 320)
        stats.record_targets(self.planner, 4)
        stats.record_drag(self.planner.confirm_swipe(path, 4, impact_tick=6), 1)
        stats.flush_targets()
        self.assertIn('可见1 规划1 拖动1 累计登记1', stats.logger.info.call_args.args[0])
        self.plan(7, 335)
        stats.record_targets(self.planner, 7)
        stats.flush_targets()
        self.assertIn('可见1 规划0 拖动0 累计登记1 补切冷却1', stats.logger.info.call_args.args[0])


class VisibleFruitTest(unittest.TestCase):
    def test_same_tick_does_not_replace_an_observation(self):
        region = object()
        # 首张与第二张相距 4 毫秒，第三张才是下一个运动刻度。
        clock = [1., 1.004, 1.017]
        seen = []
        def latest(*, after, timeout):
            stamp = next((t for t in clock if t > after), None)
            if stamp is None:
                inference._closed = True
                return None
            seen.append(stamp)
            return SimpleNamespace(region=region, captured_at=stamp, capture_ms=1.,
                                   pixels=np.zeros((90, 160, 3), np.uint8))
        inference = _LatestInference(SimpleNamespace(latest=latest), lambda frame: [])
        inference.select(region)
        inference._run()
        self.assertIsNone(inference._error)
        self.assertEqual(seen, [1., 1.017])

    def first_cut(self, positions, score=.91, step=1, overlap=False):
        planner = ScreenSwipePlanner()
        for tick, x in enumerate(positions):
            if tick % step:
                continue
            boxes = [peach(x, score)]
            if overlap:
                boxes.append(Detection('bomb', .94, boxes[0].rect))
            if planner.plan(boxes, tick, SHAPE, lead_ticks=5.8):
                return tick
        return None

    def test_slow_motion_at_both_frame_rates(self):
        positions = [300 + 2 * i for i in range(20)]
        self.assertEqual(self.first_cut(positions), 4)
        self.assertEqual(self.first_cut(positions, step=2), 4)

    def test_repeated_frames_do_not_permanently_reset_weak_track(self):
        positions = [300 + (i // 2) * 6 for i in range(20)]
        self.assertEqual(self.first_cut(positions, .27), 4)

    def test_static_jitter_and_one_jump_do_not_count_as_travel(self):
        for xs in ([300] * 20, [300, 302, 301, 299, 301] * 4, [300, 300, 309, 309, 309, 309]):
            self.assertIsNone(self.first_cut(xs, .27))

    def test_slow_fruit_still_cannot_cross_bomb(self):
        self.assertIsNone(self.first_cut([300 + 2 * i for i in range(20)], overlap=True))

    def test_rejected_fruit_does_not_starve_safe_neighbor(self):
        planner = ScreenSwipePlanner()
        for i in (0, 1):
            planner.plan([peach(280 + i * 10), peach(600 + i * 10, .80)], i, SHAPE)
        self.assertLess(planner.pending[1][0][0].center[0], 500)
        planner.defer_blocked_fruit(1)
        planner.plan([peach(300), peach(620, .80)], 2, SHAPE)
        self.assertGreater(planner.pending[1][0][0].center[0], 500)

    def test_rejected_pair_cannot_immediately_rebuild_the_same_pair(self):
        planner = ScreenSwipePlanner()
        for i in (0, 1):
            planner.plan([peach(260 + i * 10), peach(350 + i * 10)], i, SHAPE)
        self.assertEqual(len(planner.pending[1]), 2)
        planner.defer_blocked_fruit(1)
        planner.plan([peach(280), peach(370)], 2, SHAPE)
        self.assertEqual(len(planner.pending[1]), 1)

    def test_border_fallback_stays_in_board_and_respects_control_exclusion(self):
        planner = ScreenSwipePlanner()
        for i in (0, 1):
            path = planner.plan([peach(50 - 16 * i)], i, SHAPE, lead_ticks=1)
        self.assertIsNotNone(path)
        frame = np.zeros(SHAPE, np.uint8)
        short = planner.refresh_swipe(path, None, frame, 2, 2, None)
        self.assertIsNotNone(short)
        self.assertAlmostEqual(center_of((*short[0], *short[1]))[0], 20, delta=1)
        self.assertTrue(all(x >= 9 for x, _ in short))
        self.assertIsNone(planner.refresh_swipe(path, None, frame, 2, 2, lambda *args: False))

    def test_report_separates_waiting_for_motion_and_cooldown(self):
        planner, stats = ScreenSwipePlanner(), _RunStats()
        for i in (0, 1):
            boxes = [peach(300)]
            self.assertIsNone(planner.plan(boxes, i, SHAPE))
            stats.record_wait(planner, boxes)
        self.assertEqual(stats.actions['位移不足'], 1)
        planner.last_swipe = 1
        self.assertIsNone(planner.plan(boxes, 2, SHAPE))
        stats.record_wait(planner, boxes)
        self.assertEqual(stats.actions['出刀间隔'], 1)

    def test_wait_for_real_frame_instead_of_skipping_or_reusing_old_bomb_image(self):
        frame = np.zeros(SHAPE, np.uint8)
        for delay in (.022, .060):
            planner = ScreenSwipePlanner()
            for i in (0, 1, 2):
                path = planner.plan([peach(300 + 10 * i), Detection('bomb', .93, (760,130,824,194))],
                                    i, SHAPE)
            self.assertIsNotNone(path)
            captured = 2 / 60
            newer = SimpleNamespace(captured_at=captured+.033, pixels=frame)
            def latest(after, timeout):
                return newer if timeout >= delay else None
            with patch('screen_autoplay.time.perf_counter', return_value=captured+.035):
                approval, _ = _check_swipe(SimpleNamespace(latest=latest), planner, path, (440,230),
                                            captured, .006, _RunStats(), lambda *a: True, fallback_frame=frame)
            self.assertEqual(approval is not None, delay == .022)
