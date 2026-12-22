"""重现没有首刀、并排上升及石榴被复查拦下的情况。不会移动真实鼠标。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from autoplay import Detection
from screen_autoplay import _RunStats, _check_swipe
from screen_policy import (ScreenSwipePlanner, aiming_motion, crosses_hazard, hazard_envelope,
                           rotating_travel)


SHAPE = (541, 960, 3)


def box(name, x, y, confidence=.94, side=60):
    return Detection(name, confidence, (x, y, x + side, y + side))


class FirstSwipeRecovery(unittest.TestCase):
    def test_normal_bottom_launch_does_not_wait_for_whole_fruit(self):
        planner = ScreenSwipePlanner()
        for tick, top in enumerate([497, 478, 463]):
            fruit = Detection('watermelon', .98, (190, top, 296, 541))
            path = planner.plan([fruit], tick, SHAPE, lead_ticks=5)
        self.assertIsNotNone(path)

    def test_explosion_stops_pending_and_new_swipes_until_clear(self):
        planner = ScreenSwipePlanner()
        clear = np.zeros(SHAPE, np.uint8)
        flash = clear.copy()
        flash[150:250] = 230
        def scene(t):
            return [box('peach', 250+6*t, 220), box('bomb', 740, 190)]
        for t in range(3):
            path = planner.plan(scene(t), t, SHAPE, frame=clear)
        self.assertIsNotNone(path)
        self.assertFalse(planner.clear_before_swipe(path, (100, 100), flash, 3))
        self.assertIsNone(planner.plan(scene(3), 3, SHAPE, frame=flash))
        self.assertEqual(planner.wait_reason, '爆炸动画停刀')
        self.assertEqual(planner.fruits[0].swipes, 0)
        self.assertIsNotNone(planner.plan(scene(4), 4, SHAPE, frame=clear))

    def test_local_splash_does_not_stop_swipe(self):
        planner = ScreenSwipePlanner()
        frame = np.zeros(SHAPE, np.uint8)
        frame[100:310, 430:680] = 255
        for t in range(3):
            path = planner.plan([box('peach', 250+6*t, 220), box('bomb', 740, 190)],
                                t, SHAPE, frame=frame)
        self.assertIsNotNone(path)

    def test_pause_summary_without_file_ignores_explosion_frames_only(self):
        planner = ScreenSwipePlanner()
        stats = _RunStats()
        frame = np.zeros(SHAPE, np.uint8)
        for t in range(10):
            if t == 5:
                frame[150:250] = 230
            planner.plan([box('banana', 300, 210), box('bomb', 740, 190)], t, SHAPE, frame=frame)
            stats.record_targets(planner, t)
        number = planner.fruits[0].track_id
        self.assertEqual(stats.visible_frames[number], 5)
        self.assertEqual(stats.targets[number, 'banana']['爆炸动画停刀'], 5)
        with patch('builtins.print') as output:
            stats.finish_session()
        self.assertIn('未登记 1 条', output.call_args.args[0])
        self.assertIn(f'#{number} banana 可见 5 帧', output.call_args.args[0])
        self.assertNotIn('爆炸动画停刀', output.call_args.args[0])

    def test_pause_reports_cancellations_across_log_windows_and_resets(self):
        planner = ScreenSwipePlanner()
        stats = _RunStats()
        for t in range(6):
            path = planner.plan([box('peach', 240+6*t, 180)], t, SHAPE)
            stats.record_targets(planner, t)
            if path:
                stats.cancel_plan('炸弹拦截')
            if t == 2:
                stats.flush_targets()
        with patch('builtins.print') as output:
            stats.finish_session()
            stats.finish_session()
        output.assert_called_once()
        summary = output.call_args.args[0]
        self.assertIn('peach 可见 6 帧', summary)
        self.assertIn('炸弹拦截 5 次', summary)
        self.assertFalse(stats.wait_counts)
        self.assertFalse(stats.last_labels)

    def test_bottom_clipping_and_duplicate_frame_do_not_waste_first_swipe(self):
        planner = ScreenSwipePlanner()
        # 前三帧仅露出上半部，中间出现重复帧。第四帧轮廓完整。
        for tick, (top, bottom) in enumerate([(518, 541), (500, 541), (500, 541), (476, 536)]):
            fruit = Detection('lemon', .93, (526, top, 618, bottom))
            path = planner.plan([fruit], tick, SHAPE, lead_ticks=5)
            if tick < 3:
                self.assertIsNone(path)
        self.assertIsNotNone(path)
        self.assertEqual(planner.fruits[0].swipes, 0)
        refreshed = planner.refresh_swipe(path, None, np.zeros(SHAPE, np.uint8), 5, 3, None)
        self.assertIsNotNone(refreshed)
        self.assertLess(abs((refreshed[0][1] + refreshed[1][1]) / 2 - 419), 30)

    def test_falling_fruit_is_not_held_for_clipping(self):
        planner = ScreenSwipePlanner()
        for tick in range(2):
            fruit = Detection('orange', .95, (300, 451 + 12*tick, 380, 530 + 11*tick))
            path = planner.plan([fruit], tick, SHAPE, lead_ticks=1)
        self.assertIsNotNone(path)

    def test_stutter_does_not_change_raw_tracking_velocity(self):
        planner = ScreenSwipePlanner()
        for tick, y in enumerate([403, 385, 367, 349, 349]):
            planner.plan([box('banana', 320, y)], tick, SHAPE)
        track = planner.fruits[0]
        before = track.vy
        self.assertLess(aiming_motion(track, SHAPE)[3], before - 4)
        self.assertEqual(track.vy, before)

    def test_bottom_clipping_cannot_override_bomb_overlap(self):
        planner = ScreenSwipePlanner()
        for tick, top in enumerate([518, 500, 500, 476, 457, 440]):
            fruit = Detection('lemon', .93, (526, top, 618, min(top+60, 541)))
            bomb = Detection('bomb', .95, fruit.rect)
            self.assertIsNone(planner.plan([fruit, bomb], tick, SHAPE, lead_ticks=5))

    def test_slow_banana_with_repeated_frames(self):
        planner = ScreenSwipePlanner()
        for tick in range(10):
            x = 300 + (tick // 2) * 2
            path = planner.plan([box('banana', x, 220)], tick, SHAPE)
            if path:
                break
        self.assertEqual(tick, 6)
        self.assertIsNotNone(path)
        self.assertEqual(planner.fruits[0].swipes, 0)

    def test_weak_lemon_requires_visual_motion(self):
        patch_pixels = np.random.default_rng(7).integers(0, 255, (16, 16, 3), dtype=np.uint8)
        texture = patch_pixels.repeat(4, 0).repeat(4, 1)
        for moving in (True, False):
            planner = ScreenSwipePlanner()
            for tick in range(5):
                frame = np.zeros(SHAPE, np.uint8)
                x = 220 + (tick // 2) * 8
                left = x if moving else 220
                frame[200:264, left:left+64] = texture
                path = planner.plan([box('lemon', x, 200, .17, 64)], tick, SHAPE, frame=frame)
                if tick < 4:
                    self.assertIsNone(path)
            self.assertEqual(path is not None, moving)

    def test_single_parallel_bomb_allows_only_clear_path(self):
        planner = ScreenSwipePlanner()
        for tick in range(3):
            y = 340 - 6 * tick
            path = planner.plan([box('pineapple', 300, y), box('bomb', 376, y)], tick, SHAPE)
            if tick < 2:
                self.assertIsNone(path)
        self.assertIsNotNone(path)
        self.assertLess(max(x for x, _ in path), 365)
        self.assertFalse(crosses_hazard(path, [hazard_envelope(planner.bombs[0], tick, shape=SHAPE)]))

    def test_closing_or_overlapping_bomb_prevents_swipe(self):
        for start, dx in ((376, -4), (302, 0)):
            planner = ScreenSwipePlanner()
            for tick in range(8):
                y = 340 - 6 * tick
                path = planner.plan([box('peach', 300, y), box('bomb', start+tick*dx, y)], tick, SHAPE)
                self.assertIsNone(path)

    def test_diagonally_departing_fruit_is_not_held_by_box_corners(self):
        planner = ScreenSwipePlanner()
        for tick in range(4):
            fruit = box('greenapple', 400 + 2*tick, 250 - 4*tick)
            bomb = box('bomb', 340 - 2*tick, 195 - 5*tick)
            path = planner.plan([fruit, bomb], tick, SHAPE, lead_ticks=5)
        self.assertIsNotNone(path)
        self.assertFalse(crosses_hazard(path, [hazard_envelope(planner.bombs[0], tick, shape=SHAPE)]))

    def test_late_crossing_only_allowed_with_short_enough_delay(self):
        for lead in (4, 9):
            planner = ScreenSwipePlanner()
            for tick in range(3):
                # 第三个观测时中心相距 201 像素，每刻度接近 15 像素。
                # 短延迟下抬起鼠标时预计仍有 45 像素净距，长延迟下则已重叠。
                fruit = box('kiwi', 340, 411 - 10*tick)
                bomb = box('bomb', 340, 180 + 5*tick)
                path = planner.plan([fruit, bomb], tick, SHAPE, lead_ticks=lead)
            self.assertEqual(path is not None, lead == 4)

    def test_rotating_box_needs_real_pixel_motion(self):
        for moving in (True, False):
            planner = ScreenSwipePlanner()
            for tick, (x, y) in enumerate([(400,180), (395,179), (390,184), (390,184), (384,179)]):
                frame = np.zeros(SHAPE, np.uint8)
                if moving:
                    frame[y:y+60,x:x+60] = (90, 130 + 30*tick, 245)
                path = planner.plan([box('lemon', x, y, .27)], tick, SHAPE, frame=frame)
            self.assertEqual(path is not None, moving)

    def test_textureless_centre_needs_strong_edge_motion_and_three_steps(self):
        planner = ScreenSwipePlanner()
        for t, x in enumerate((400, 395, 390, 390, 384)):
            planner.plan([box('lemon', x, 180, .27)], t, SHAPE)
        track = planner.fruits[0]
        mask = np.zeros(SHAPE[:2], dtype=bool)
        self.assertFalse(rotating_travel(track, mask, SHAPE))
        mask[180:240, 384:444] = True
        mask[190:230, 394:434] = False
        self.assertTrue(rotating_travel(track, mask, SHAPE))
        track.motion_history = track.motion_history[1:]
        self.assertFalse(rotating_travel(track, mask, SHAPE))

    def test_pause_summary_counts_once_per_track_across_log_windows(self):
        planner = ScreenSwipePlanner()
        stats = _RunStats()
        stats.logger = Mock()
        for t in range(6):
            fruit = box('peach', 200 + 6*t, 220)
            path = planner.plan([fruit, box('banana', 670, 210)], t, SHAPE)
            stats.record_targets(planner, t)
            if path:
                stats.record_drag(planner.confirm_swipe(path, t), 1)
            if t == 2:
                stats.flush_targets()
        stats.flush_targets()
        missed = next(tr.track_id for tr in planner.fruits if tr.label == 'banana')
        with patch('builtins.print') as output:
            stats.finish_session()
            stats.finish_session()
        output.assert_called_once()
        self.assertIn('已登记拖动 1 条，未登记 1 条', output.call_args.args[0])
        self.assertIn(f'未登记编号 #{missed}', stats.logger.info.call_args.args[0])

    def test_rejected_pomegranate_changes_angle_and_rechecks(self):
        guard = Mock()
        planner = ScreenSwipePlanner(bomb_verifier=guard)
        fruit = box('pomegranate', 320, 180, side=120)
        capture = Mock()
        frame = np.zeros(SHAPE, np.uint8)
        paths = []
        for tick in (60, 62, 64):
            path = planner.plan([fruit], tick, SHAPE)
            paths.append(path)
            now = tick / 60
            capture.latest.return_value = SimpleNamespace(captured_at=now+.025, pixels=frame)
            guard.guard_path_has_bomb.return_value = tick < 64
            with patch('screen_autoplay.time.perf_counter', return_value=now+.035):
                approved, _ = _check_swipe(capture, planner, path, (100, 150), now, .006,
                                           _RunStats(), lambda *args: True, guard)
            self.assertEqual(approved is not None, tick == 64)
            self.assertEqual(planner.fruits[0].swipes, 0)
        self.assertEqual(len(set(paths)), 3)
        self.assertEqual(capture.latest.call_count, 3)
        self.assertEqual(guard.guard_path_has_bomb.call_count, 5)
        planner.confirm_swipe(path, tick, strokes=3)
        self.assertEqual(planner.fruits[0].swipes, 3)
        self.assertEqual(planner.fruits[0].blocked_paths, 0)
