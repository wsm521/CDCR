import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from supplement import report


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = "deepcrack"
        self.seeds = (17, 29)
        for seed in self.seeds:
            folder = self.root / f"deepcrack_mixer_{seed}" / "test"
            folder.mkdir(parents=True)
            for mode in report.MODES:
                rows = []
                for i, key in enumerate(["A-1", "A-2", "B-1"]):
                    hit = int(mode == "full" and ((i < 2) == (seed == 17)))
                    one = dict(
                        tp=hit,
                        fp=0,
                        fn=1 - hit,
                        tn=1,
                        seam_tp=hit,
                        seam_fp=0,
                        seam_fn=1 - hit,
                        tile_tp=hit,
                        tile_fp=0,
                        tile_fn=1 - hit,
                        tile_tn=1,
                    )
                    rows.append(dict(key=f"deepcrack/test/{key}", **dict.fromkeys(report.OPS, one)))
                if mode == "full":
                    rows.reverse()  # pairing uses source identifiers, never raw list order
                hits = sum(r["threshold"]["tp"] for r in rows)
                dice = 2 * hits / (hits + 3)
                scores = dict(
                    dice=dice,
                    seam_dice=dice,
                    tile_recall=hits / 3,
                    tile_fpr=0.0,
                    precision=1.0 if hits else None,
                    recall=hits / 3,
                    iou=hits / 3,
                )
                doc = dict(
                    dataset=self.src,
                    mode=mode,
                    split="test",
                    rows=rows,
                    summary=dict.fromkeys(report.OPS, scores),
                    calibration=dict.fromkeys(report.OPS, 0.5),
                )
                (folder / (mode + ".json")).write_text(json.dumps(doc))
        self.f = self.root / "deepcrack_mixer_29/test/blocked.json"

    def read(self, name):
        with (self.root / (name + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_shared_bootstrap_and_interaction(self):
        counts = report.generate(self.root, (self.src,), self.seeds, draws=400)
        self.assertEqual(counts, {"metrics": 64, "means": 232, "contrasts": 84})
        metrics = self.read("metrics")
        self.assertEqual({v["groups"] for v in metrics}, {"2"})
        self.assertEqual({v["cutoff"] for v in metrics}, {"0.5"})
        means = self.read("means")
        m = next(v for v in means if v["metric"] == "dice" and v["mode"] == "full")
        self.assertAlmostEqual(float(m["mean"]), 0.65)
        self.assertAlmostEqual(float(m["sd"]), np.std([0.8, 0.5], ddof=1))
        contrasts = self.read("contrasts")
        a = next(
            v for v in contrasts if v["comparison"] == report.INTERACTION and v["metric"] == "dice"
        )
        self.assertAlmostEqual(float(a["delta_pp"]), 65.0)
        self.assertAlmostEqual(float(a["delta_17_pp"]), 80.0)
        self.assertAlmostEqual(float(a["delta_29_pp"]), 50.0)
        self.assertAlmostEqual(float(a["sd_pp"]), np.std([80.0, 50.0], ddof=1))
        self.assertAlmostEqual(float(a["lo95_pp"]), 50.0)
        self.assertAlmostEqual(float(a["hi95_pp"]), 65.0)
        # Each unit is hit by exactly one seed. Every shared resample
        # has paired mean coverage gain of exactly 50 percentage points.
        b = next(
            v
            for v in contrasts
            if v["comparison"] == "full-hysteresis"
            and v["metric"] == "tile_recall"
            and v["op"] == "cov90"
        )
        for k in ("delta_pp", "lo95_pp", "hi95_pp"):
            self.assertAlmostEqual(float(b[k]), 50.0)

    def test_single_seed(self):
        report.generate(self.root, (self.src,), (17,), draws=20)
        self.assertTrue(all(v["sd"] == "" for v in self.read("means")))
        self.assertTrue(all(v["sd_pp"] == "" for v in self.read("contrasts")))

    def test_input_guards(self):
        original = self.f.read_text()
        changes = [
            lambda d: d.update(split="val"),
            lambda d: d["rows"].pop(),
            lambda d: d["rows"].append(d["rows"][0]),
            lambda d: d["rows"][0]["threshold"].update(tile_tn=7),
            lambda d: d["summary"]["threshold"].update(dice=0.77),
            lambda d: d["calibration"].update(threshold=0.1),
        ]
        for mutate in changes:
            d = json.loads(original)
            mutate(d)
            self.f.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                report.generate(self.root, (self.src,), self.seeds, draws=2)
        self.assertFalse(list(self.root.glob("*.csv")))

    def test_invalid_batch(self):
        for seeds in ((), (17, 17)):
            with self.assertRaises(ValueError):
                report.generate(self.root, (self.src,), seeds)


if __name__ == "__main__":
    unittest.main()
