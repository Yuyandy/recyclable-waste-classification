import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import classification_metrics, confusion_matrix, stratified_group_split
from hog import cell_histograms, descriptor_length, gradients, hog_descriptor


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(3), [100, 60, 20]).tolist()
        self.groups = list(range(len(self.labels)))
        # 5 duplicate pairs in class 0
        for k in range(5):
            self.groups[2 * k + 1] = self.groups[2 * k]

    def test_partition_is_complete_and_disjoint(self):
        splits = stratified_group_split(self.labels, self.groups)
        flat = [i for s in splits for i in s]
        self.assertEqual(sorted(flat), list(range(len(self.labels))))

    def test_stratified_proportions(self):
        train, val, test = stratified_group_split(self.labels, self.groups)
        labels = np.asarray(self.labels)
        for cls, n in [(0, 100), (1, 60), (2, 20)]:
            self.assertAlmostEqual((labels[train] == cls).sum() / n, 0.70, delta=0.03)
            self.assertAlmostEqual((labels[test] == cls).sum() / n, 0.15, delta=0.05)

    def test_duplicates_stay_together(self):
        splits = stratified_group_split(self.labels, self.groups)
        where = {i: s for s, idx in enumerate(splits) for i in idx}
        for k in range(5):
            self.assertEqual(where[2 * k], where[2 * k + 1])

    def test_deterministic(self):
        self.assertEqual(
            stratified_group_split(self.labels, self.groups, seed=1),
            stratified_group_split(self.labels, self.groups, seed=1),
        )


class MetricTests(unittest.TestCase):
    def test_confusion_counts(self):
        cm = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], n_classes=3)
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_metrics_known_values(self):
        m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], n_classes=2)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["macro_f1"], (2 / 3 + 0.8) / 2)

    def test_missing_class_gives_zero_not_nan(self):
        m = classification_metrics([0, 0], [0, 0], n_classes=2)
        self.assertEqual(m["per_class"]["1"]["f1"], 0.0)


class HogTests(unittest.TestCase):
    def test_descriptor_length(self):
        img = np.random.default_rng(0).random((96, 128))
        self.assertEqual(hog_descriptor(img).shape, (descriptor_length(96, 128),))
        self.assertEqual(descriptor_length(96, 128), 11 * 15 * 36)

    def test_vertical_edge_votes_for_zero_degrees(self):
        img = np.zeros((32, 32))
        img[:, 16:] = 1.0
        _, angle = gradients(img)
        self.assertTrue(np.allclose(angle[:, 15:17], 0.0))
        hist = cell_histograms(img)
        votes = hist.sum(axis=(0, 1))
        # 0 deg is between bin 8 (170) and bin 0 (10)
        self.assertAlmostEqual(votes[0] + votes[8], votes.sum())

    def test_horizontal_edge_votes_for_ninety_degrees(self):
        img = np.zeros((32, 32))
        img[16:, :] = 1.0
        votes = cell_histograms(img).sum(axis=(0, 1))
        self.assertEqual(int(np.argmax(votes)), 4)

    def test_blocks_are_unit_norm_and_contrast_invariant(self):
        img = np.random.default_rng(1).random((64, 64))
        d1 = hog_descriptor(img)
        d2 = hog_descriptor(img * 3.0)
        blocks = d1.reshape(-1, 36)
        np.testing.assert_allclose(np.linalg.norm(blocks, axis=1), 1.0, atol=1e-3)
        np.testing.assert_allclose(d1, d2, atol=1e-5)

    def test_rejects_color_image(self):
        with self.assertRaises(ValueError):
            hog_descriptor(np.zeros((32, 32, 3)))


if __name__ == "__main__":
    unittest.main()
