import unittest

import numpy as np

from drive_agent_3d.segmentation_errors import confusion_matrix, ranked_errors


class SegmentationErrorsTest(unittest.TestCase):
    def test_direction_ignore_high_ids_and_ties(self):
        truth = np.array([-1, 15, 15, 15, 0, 14, 14], dtype=np.int8)
        pred = np.array([2, 10, 10, 15, 15, 13, 14], dtype=np.uint8)
        matrix = confusion_matrix(truth, pred)
        self.assertEqual(matrix.shape, (16, 16))
        self.assertEqual(matrix.sum(), 6)
        self.assertEqual(matrix.trace(), 2)
        self.assertEqual(ranked_errors(matrix), [(15, 10, 2), (0, 15, 1), (14, 13, 1)])

    def test_frames_without_errors(self):
        for actual in ([-1, -1], [1, 2]):
            matrix = confusion_matrix(np.array(actual), np.array([1, 2]))
            self.assertEqual(ranked_errors(matrix), [])
            self.assertEqual(matrix.sum(), matrix.trace())
