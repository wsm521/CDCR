"""Independent synthetic and integration tests; no original experiment is written."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.special import expit

from crack.engine import seed_all, save
from crack.structure import Refiner
from supplement import experiment as parent
from cdcr_hyst import experiment as ex, batch, report


class Pipeline(unittest.TestCase):
    def test_filter(self):
        p = np.array([[0.91, 0.0, 0.0, 0.75], [0, 0.1, 0, 0], [0, 0, 0.16, 0.08]], dtype=np.float32)
        expected = np.array([[0.91, 0, 0, 0.75], [0, 0.91, 0, 0], [0, 0, 0.91, 0]], np.float32)
        np.testing.assert_array_equal(ex.combine(p), expected)
        with self.assertRaises(ValueError):
            ex.combine(np.array([[np.nan]], np.float32))
        with self.assertRaises(ValueError):
            ex.calibrate([dict(split="test")], None, None, "cpu")

    def test_free_check_and_wait(self):
        with patch.object(batch.time, "sleep"), patch.object(
            batch, "free", side_effect=[{"2": "u2", "3": "u3"}, {"2": "changed", "3": "u3"}]
        ):
            self.assertEqual(batch.choose("auto"), ("3", "u3"))
        with patch.object(batch.signal, "signal"), patch.object(
            batch, "list_jobs", side_effect=[([], [("deepcrack", 43)], []), ([], [], batch.ORDER)]
        ), patch.object(batch, "previous_stopped", return_value=False), patch.object(
            batch.time, "sleep"
        ) as pause, patch.object(
            batch, "choose"
        ) as choose, patch.object(
            batch, "report"
        ) as finish, contextlib.redirect_stdout(
            io.StringIO()
        ):
            batch.schedule("auto")
            choose.assert_not_called()
            pause.assert_called_once_with(45)
            finish.assert_called_once()

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            cwd = os.getcwd()
            try:
                os.chdir(folder)
                self.run_demo()
            finally:
                os.chdir(cwd)

    def run_demo(self):
        seed_all(17)
        ds = "deepcrack"
        maps = Path("frozen")
        root = Path("results")
        target = root / "deepcrack_mixer_17"
        upstream = Path("upstream")
        head = Refiner("full").eval()
        # Synthetic 384 x 544 imagery with a diagonal, a weak continuation and a false alarm.
        rng = np.random.default_rng(13)
        parts = {}
        for split in ["val", "test"]:
            rows = []
            for i in range(3):
                key = f"{ds}/{split}/X{i}-1"
                y = np.zeros((384, 544), np.uint8)
                y[60:64, 90:472] = 1
                logits = rng.normal(-6, 0.3, y.shape).astype(np.float32)
                logits[y > 0] = 1.7
                logits[60:64, 270:275] = -1.2
                logits[255:260, 348:360] = -0.4
                p = Path("data/ready") / (key + ".png")
                p.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(p), y * 255))
                q = maps / (key + ".npy")
                q.parent.mkdir(parents=True, exist_ok=True)
                np.save(q, logits)
                rows.append(dict(key=key, split=split, ds=ds, h=384, w=544, fg=int(y.sum())))
            parts[split] = rows
        val, test = parts["val"], parts["test"]
        locks = dict(dataset=ds, seed=17, validation={})
        for mode in ex.CONTROLS:
            model = head if mode == "full" else None
            rec = parent.calibrate(val, maps, mode, model, "cpu")
            locks["validation"][mode] = rec
            pred = parent.evaluate(test, maps, mode, model, "cpu", rec)
            save(pred, upstream / "test" / (mode + ".json"))
        old = ex.controls(upstream, locks, val, test, target)
        lock = ex.calibrate(val, maps, head, "cpu")
        # With the identity refiner, the entire combined output must equal the
        # original independent hysteresis pipeline for every threshold and image.
        self.assertEqual(lock["calibration"], locks["validation"]["hysteresis"]["calibration"])
        doc = ex.evaluate(test, maps, head, "cpu", lock, old)
        self.assertEqual(doc["rows"], pred["rows"])
        self.assertEqual(doc["summary"], pred["summary"])
        save(doc, target / "test/cdcr_hyst.json")
        sizes = report.generate(root, (ds,), (17,), draws=10)
        self.assertEqual(sizes["metrics"], 16)
        bad = dict(lock, keys=[test[0]["key"]])
        with self.assertRaises(ValueError):
            ex.evaluate(test, maps, head, "cpu", bad, old)
        old["rows"][0]["positive_peaks"][0] = 0.0
        with self.assertRaises(RuntimeError):
            ex.evaluate(test, maps, head, "cpu", lock, old)
        self.assertFalse(Path("runs").exists())
        from torch import no_grad

        with no_grad():
            head.net[-1].bias.fill_(2.0)
        for p, y in ex.stream(val, maps, head, "cpu", "val"):
            self.assertGreater(p[61, 271], float(expit(1.7)))
            self.assertEqual(p[61, 271], p[61, 260])
            self.assertLess(p[61, 271], 1.0)
