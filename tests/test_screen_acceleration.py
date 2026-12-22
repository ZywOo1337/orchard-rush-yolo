"""测试加速路径和短轨迹瞄准。无需显卡，不移动鼠标。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from autoplay import Detection, Detector
from screen_inference import prepare_graph
from screen_policy import Track, ScreenSwipePlanner, smooth_aim


class PredictionTest(unittest.TestCase):
    def setUp(self):
        self.detector = object.__new__(Detector)
        self.detector.device = '0'
        self.detector.imgsz = 576
        self.detector.confidence = .11
        self.detector.model = Mock()
        self.detector._screen_graph = Mock()
        self.frame = np.zeros((321, 600, 3), np.uint8)

    @staticmethod
    def result():
        return SimpleNamespace(names={0: 'peach', 1: 'bomb'}, boxes=SimpleNamespace(
            data=torch.tensor([[10., 20., 60., 70., .75, 0.], [25., 30., 75., 80., .5, 1.]])))

    def test_accelerated_boxes_retain_overlapping_bomb(self):
        self.detector._screen_graph.predict.return_value = self.result()
        detections = self.detector.detect(self.frame)
        self.assertEqual(detections, [Detection('peach', .75, (10, 20, 60, 70)),
                                      Detection('bomb', .50, (25, 30, 75, 80))])
        self.detector.model.predict.assert_not_called()

    def test_size_change_reprocesses_current_frame(self):
        self.detector._screen_graph.predict.side_effect = ValueError('模拟尺寸变化')
        self.detector.model.predict.return_value = [self.result()]
        with patch('builtins.print'):
            result = self.detector.detect(self.frame)
        self.assertIsNone(self.detector._screen_graph)
        self.assertIs(self.detector.model.predict.call_args.args[0], self.frame)
        self.assertEqual(self.detector.model.predict.call_args.kwargs['conf'], .11)
        self.assertEqual(result[-1].label, 'bomb')

    @patch('screen_inference.ScreenGraph')
    def test_cpu_never_attempts_capture(self, graph):
        predictor = SimpleNamespace(model=SimpleNamespace(format='pt'), device=torch.device('cpu'))
        self.assertIsNone(prepare_graph(predictor, self.frame))
        graph.assert_not_called()

    @patch('screen_inference.torch.cuda.device')
    @patch('screen_inference.ScreenGraph', side_effect=RuntimeError('模拟不支持'))
    def test_capture_failure_falls_back(self, graph, device):
        predictor = SimpleNamespace(model=SimpleNamespace(format='pt'), device=torch.device('cuda'))
        with patch('builtins.print'):
            self.assertIsNone(prepare_graph(predictor, self.frame))
        graph.assert_called_once()


class MotionTest(unittest.TestCase):
    def test_too_few_frames_or_interrupted_tracking(self):
        t = Track('banana', (200, 220, 280, 260), (240, 240), (240, 240), 0, .9)
        for tick in range(1, 3):
            t.update('banana', (200+tick, 220, 280+tick, 260), .9, tick)
        self.assertIsNone(smooth_aim(t, .3))
        t.update('banana', (203, 220, 283, 260), .9, 3)
        self.assertIsNotNone(smooth_aim(t, .3))
        t.update('banana', (204, 220, 284, 260), .9, 9)
        self.assertIsNone(smooth_aim(t, .3))

    def test_recent_history_is_bounded_and_cleared_on_swipe(self):
        planner = ScreenSwipePlanner()
        for tick in range(10):
            y = 250 - 6 * tick
            box = Detection('peach', .95, (320, y, 390, y+70))
            path = planner.plan([box], tick, (541, 960, 3))
        track = planner.fruits[0]
        self.assertEqual(len(track.recent_centers), 5)
        self.assertIsNotNone(path)
        planner.confirm_swipe(path, 9)
        self.assertFalse(track.recent_centers)

    def test_static_speed_is_not_inferred_from_repeated_timestamps(self):
        t = Track('banana', (200, 220, 280, 260), (240, 240), (240, 240), 0, .9)
        for _ in range(10):
            t.update('banana', t.rect, .9, 0)
        self.assertIsNone(smooth_aim(t, .3))

    def test_bomb_prediction_is_separate(self):
        t = Track('bomb', (200, 220, 280, 260), (240, 240), (240, 240), 0, .9)
        for tick in range(1, 7):
            t.update('bomb', (200+tick, 220, 280+tick, 260), .9, tick)
        self.assertFalse(t.recent_centers)
        self.assertAlmostEqual(t.vx, 1.)
