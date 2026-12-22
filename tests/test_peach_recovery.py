"""桃子补检不能改变高分橙子、炸弹和用户选择的类别。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from autoplay import Detection
from screen_autoplay import _game_detections, peach_regions, recover_peaches


class PeachRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((180, 320, 3), np.uint8)
        self.rect = (150, 80, 171, 101)

    def test_orange_and_seed_do_not_become_peach(self):
        cv2.circle(self.frame, (160, 90), 10, (52, 151, 212), -1)
        self.assertFalse(list(peach_regions(self.frame)))
        cv2.circle(self.frame, (160, 90), 10, (124, 187, 218), -1)
        cv2.ellipse(self.frame, (160, 90), (10, 10), 0, 90, 270, (71, 141, 209), -1)
        self.assertEqual(len(list(peach_regions(self.frame))), 1)
        cv2.circle(self.frame, (160, 90), 5, (10, 10, 110), -1)
        self.assertFalse(list(peach_regions(self.frame)))

    @patch('screen_autoplay.peach_regions')
    def test_protect_existing_boxes(self, regions):
        regions.return_value = [self.rect]
        for label, score in [('orange', .85), ('bomb', .15), ('peach', .83), ('banana', .24)]:
            boxes = [Detection(label, score, self.rect)]
            self.assertEqual(recover_peaches(boxes, self.frame), boxes)

    @patch('screen_autoplay.peach_regions')
    def test_fill_gap_without_duplicate(self, regions):
        regions.return_value = [self.rect]
        low = Detection('peach', .14, self.rect)
        for old in ([], [low]):
            boxes = recover_peaches(old, self.frame)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0].label, 'peach')
            self.assertLess(boxes[0].confidence, .35)
        self.assertEqual(_game_detections([], {'orange'}, {'bomb'}, self.frame), [])
