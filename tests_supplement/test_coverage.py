import json
import unittest

import numpy as np

from crack.measure import score
from supplement.coverage import TARGETS, calibrate, peaks, roc_fpr


class CoverageTest(unittest.TestCase):
    def test_partial_cells_and_maxima_match_v1(self):
        p = np.zeros((129, 257), np.float32)
        y = np.zeros_like(p, np.uint8)
        y[0, 0] = y[128, 256] = 255
        p[127, 127], p[0, 128], p[1, 256] = 0.8, 0.2, 0.1
        p[128, 0], p[128, 255], p[128, 256] = 0.3, 0.6, 0.4
        pos, neg = peaks(p, y)
        np.testing.assert_array_equal(pos, np.float32([0.8, 0.4]))
        np.testing.assert_array_equal(neg, np.float32([0.2, 0.1, 0.3, 0.6]))
        for cutoff in (0, 0.4, 0.6, 0.8, 1):
            truth = score(p, y, cutoff)
            self.assertEqual(np.count_nonzero(pos >= cutoff), truth["tile_tp"])
            self.assertEqual(np.count_nonzero(neg >= cutoff), truth["tile_fp"])

    def test_calibration_locks_highest_inclusive_threshold(self):
        p = [0.9] * 17 + [0.3, 0.3, 0.1]
        n = [0.4, 0.3, 0.2, 0.1]
        result = calibrate([("val", p, []), ("val", [], n)])
        self.assertEqual(set(result), {"cov85", "cov90", "cov95"})
        json.dumps(result, allow_nan=False)
        for pct in TARGETS:
            r = result[f"cov{pct}"]
            self.assertEqual(r["target"], pct / 100)
            self.assertEqual(r["cutoff"], float(np.float32(0.9 if pct == 85 else 0.3)))
            self.assertEqual(r["val_coverage"], 0.85 if pct == 85 else 0.95)
            self.assertEqual(r["val_fpr"], 0 if pct == 85 else 0.5)
            self.assertLess(np.mean(np.float32(p) > r["cutoff"]), r["target"])

    def test_reject_mixed_splits_and_missing_classes(self):
        for forbidden in ("train", "test", "validation", None):
            with self.assertRaises(ValueError):
                calibrate([("val", [0.8], [0.1]), (forbidden, [0.8], [0.1])])
        for records in ([], [("val", [], [])], [("val", [0.6], [])], [("val", [], [0.6])]):
            with self.assertRaises(ValueError):
                calibrate(records)

    def test_roc_leftmost_at_exact_coverage_and_linear_ties(self):
        pos = [0.9, 0.6, 0.6, 0.2]
        neg = [1, 0.8, 0.6, 0.6, 0.1]
        # A negative at .8 is excluded at TPR=.25 and included immediately above.
        cases = [(0, 0), (0.25, 0.2), (0.5, 0.6), (0.75, 0.8), (1, 0.8)]
        for t, fpr in cases:
            self.assertAlmostEqual(roc_fpr(pos, neg, t), fpr)
        self.assertAlmostEqual(roc_fpr([1, 1], [1, 1], 0.9), 0.9)
        self.assertEqual(roc_fpr([0.8], [0.1], 1), 0)
        self.assertEqual(roc_fpr([0], [1], 0.2), 1)

    def test_invalid_inputs(self):
        for bad in ([-0.01], [1.1], [np.nan], [np.inf], [[0.1]], ["x"]):
            with self.assertRaises(ValueError):
                calibrate([("val", bad, [0.4])])
            with self.assertRaises(ValueError):
                roc_fpr([0.5], bad, 0.9)
        for t in (-0.1, 2, np.nan, None, True, [0.9]):
            with self.assertRaises(ValueError):
                roc_fpr([0.8], [0.1], t)
        for p, n in (([], [0.1]), ([0.8], [])):
            with self.assertRaises(ValueError):
                roc_fpr(p, n, 0.9)
        for p, g in (
            ([0.1], [1]),
            ([[np.nan]], [[1]]),
            ([[0.1]], [[1, 0]]),
            ([[1.1]], [[1]]),
            ([[0.1]], [[np.nan]]),
        ):
            with self.assertRaises(ValueError):
                peaks(p, g)


if __name__ == "__main__":
    unittest.main()
