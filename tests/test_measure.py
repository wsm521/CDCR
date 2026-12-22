"""Run from CrackSeg with python -m unittest discover -s tests -p test_measure.py."""

import json
import unittest

import numpy as np

from crack.measure import aggregate, calibrate, score


class CalibrationTests(unittest.TestCase):
    def test_streaming_global_dice_and_tie_break(self):
        # Two equally good thresholds (0.25 and 0.75) with different FP counts.
        # Reuse the same image buffers to catch implementations retaining arrays.
        def samples():
            p = np.array([[0.75, 0.25]], dtype=np.float32)
            y = np.array([[1, 1]], dtype=np.uint8)
            yield p, y
            p[:] = 0.25
            y[:] = 0
            yield p, y

        result = calibrate(samples())
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["threshold"], 0.75)
        self.assertAlmostEqual(result["dice"], 2 / 3)
        self.assertEqual(result["negative_tiles"], 1)
        self.assertGreater(result["lowfp"], 0.25)
        self.assertEqual(result["lowfp_tile_fpr"], 0.0)
        json.dumps(result, allow_nan=False)

    def test_different_sizes_and_histogram_edges(self):
        rng = np.random.default_rng(123)
        samples = [
            (rng.integers(0, 65, size=shape).astype(np.float32) / 64, rng.random(shape) > 0.85)
            for shape in [(27, 7), (2, 8), (136, 261)]
        ]
        cal = calibrate(iter(samples))
        brute = max(
            (aggregate(score(p, g, t) for p, g in samples)["dice"], t) for t in np.arange(65) / 64
        )
        self.assertEqual((cal["dice"], cal["threshold"]), brute)
        for val in [0, 1]:
            p = np.array([[val]], dtype=np.float32)
            c = calibrate([(p, np.ones_like(p))])
            self.assertEqual(c["threshold"], val)
            self.assertEqual(c["dice"], 1.0)
            self.assertIsNone(c["lowfp"])

    def test_lowfp_uses_negative_tile_maxima_only(self):
        # 21 whole tiles plus a positive 1-pixel-wide edge tile.
        p = np.zeros((128, 128 * 21 + 1), dtype=np.float32)
        p[0, ::128] = np.arange(22) / 32
        p[0, -1] = 1
        y = np.zeros_like(p, dtype=np.uint8)
        y[-1, -1] = 1
        cal = calibrate([(p, y)])
        self.assertEqual(cal["negative_tiles"], 21)
        self.assertEqual(cal["negative_tile_q95"], 19 / 32)
        summary = aggregate([score(p, y, cal["lowfp"])])
        self.assertEqual(summary["tile_fpr"], 1 / 21)
        self.assertEqual(cal["lowfp_tile_fpr"], summary["tile_fpr"])

    def test_no_positives_and_saturated_peaks(self):
        g = np.zeros((1, 1), dtype=bool)
        for value in (0.0, 0.7, 1.0):
            p = np.full(g.shape, value, dtype=np.float32)
            c = calibrate([(p, g)])
            self.assertFalse(c["calibrated"])
            self.assertIsNone(c["dice"])
            self.assertEqual(score(p, g, c["lowfp"])["fp"], 0)

    def test_hires_strips(self):
        p = np.zeros((1025, 2048), dtype=np.float32)
        y = np.zeros_like(p, dtype=bool)
        p[-1, -1] = 1
        y[-1, -1] = True
        cal = calibrate(((p, y),))
        self.assertEqual(cal["pixels"], p.size)
        self.assertEqual(cal["negative_tiles"], 9 * 16 - 1)
        self.assertEqual(cal["dice"], 1)


class MetricTests(unittest.TestCase):
    def test_pixel_image_and_macro_counts(self):
        p = np.array([[0.5, 0.7], [0.1, 0.3]], dtype=np.float32)
        row1 = score(p, np.array([[1, 0], [1, 0]], dtype=np.uint8), 0.5)
        row2 = score(p, np.zeros_like(p), 0.5)
        row3 = score(p, np.zeros_like(p), 0.8)
        for row in (row1, row2, row3):
            self.assertTrue(all(type(v) is int for v in row.values()))
        m = aggregate([row1, row2, row3])
        self.assertEqual([m[k] for k in ("tp", "fp", "fn", "tn")], [1, 3, 1, 7])
        self.assertEqual(m["dice"], 1 / 3)
        self.assertEqual(m["iou"], 1 / 5)
        self.assertAlmostEqual(m["miou"], (1 / 5 + 7 / 11) / 2)
        self.assertEqual(m["precision"], 1 / 4)
        self.assertEqual(m["recall"], 1 / 2)
        self.assertEqual(m["macro_n"], 2)
        self.assertEqual(m["macro_dice"], 1 / 4)
        self.assertEqual(m["tile_recall"], 1)
        self.assertEqual(m["tile_fpr"], 0.5)
        self.assertEqual(m["image_fpr"], 0.5)
        self.assertNotIn("cldice", m)
        json.dumps(m, allow_nan=False)

    def test_partial_tile_presence_not_pixel_overlap(self):
        p = np.zeros((129, 129), dtype=np.float32)
        g = np.zeros_like(p, dtype=bool)
        p[0, 0] = p[-1, 0] = 1
        g[1, 1] = g[-1, -1] = True
        m = aggregate([score(p, g, 0.5)])
        self.assertEqual(m["tile_recall"], 0.5)
        self.assertEqual(m["tile_fpr"], 0.5)
        self.assertEqual(m["dice"], 0.0)
        self.assertIsNone(m["image_fpr"])

    def test_unsupported_ratios_are_null(self):
        z = np.zeros((3, 4), dtype=bool)
        empty = aggregate([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["miou"])
        m = aggregate([score(z, z, 0.5, cldice=True)])
        for k in ("dice", "iou", "precision", "recall", "tile_recall", "macro_dice", "cldice"):
            self.assertIsNone(m[k])
        self.assertEqual(m["miou"], 1)
        self.assertEqual(m["image_fpr"], 0)
        json.dumps(m, allow_nan=False)
        miss = aggregate([score(z, ~z, 0.5, cldice=True)])
        self.assertEqual(miss["dice"], 0)
        self.assertIsNone(miss["precision"])
        self.assertEqual(miss["recall"], 0)
        self.assertEqual(miss["cldice"], 0)

    def test_optional_centerline_score(self):
        line = np.zeros((16, 16), dtype=bool)
        line[4, 1:11] = True
        predicted = line.copy()
        predicted[4, 6:11] = False
        row = score(predicted, line, 0.5, cldice=True)
        self.assertEqual(aggregate([row])["cldice"], 2 / 3)
        disjoint = score(np.roll(line, 1, axis=0), line, 0.5, cldice=True)
        self.assertEqual(aggregate([disjoint])["cldice"], 0)
        thick = np.ones((6, 10), dtype=bool)
        self.assertEqual(aggregate([score(thick, thick, 0.5, cldice=True)])["cldice"], 1)
        with self.assertRaises(ValueError):
            aggregate([row, score(line, line, 0.5)])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            calibrate(iter(()))
        for p in ([[np.nan]], [[np.inf]], [[1.5]], [[-0.1]], [], [[1, 0]]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                calibrate([(p, [[1]])])
        with self.assertRaises(ValueError):
            score([[1]], [[1]], None)


if __name__ == "__main__":
    unittest.main()
