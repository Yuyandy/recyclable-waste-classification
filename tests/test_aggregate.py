import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aggregate import acc_without, run_group
from common import CLASSES


def make_cm(rows):
    cm = [[0] * len(CLASSES) for _ in CLASSES]
    for (t, p), n in rows.items():
        cm[CLASSES.index(t)][CLASSES.index(p)] = n
    return cm


class AggregateTest(unittest.TestCase):
    def test_acc_without_trash(self):
        cm = make_cm({("trash", "paper"): 50, ("glass", "glass"): 8, ("glass", "plastic"): 2})
        self.assertAlmostEqual(acc_without(cm, "trash"), 0.8)

    def test_predicted_trash_is_still_wrong(self):
        cm = make_cm({("paper", "paper"): 3, ("paper", "trash"): 1})
        self.assertAlmostEqual(acc_without(cm, "trash"), 0.75)

    def test_run_group(self):
        self.assertEqual(run_group("resnet18_wce_s2"), "resnet18_wce")
        self.assertEqual(run_group("resnet18_scratch_wce_s0"), "resnet18_scratch_wce")
        self.assertEqual(run_group("hog_hog_color"), "hog_color")


if __name__ == "__main__":
    unittest.main()
