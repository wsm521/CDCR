import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cdcr_hyst import report


class HystReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.seeds = (17, 29, 43)
        self.sources = ("crack500", "deepcrack")
        for ds in self.sources:
            for seed in self.seeds:
                folder = self.root / f"{ds}_mixer_{seed}" / "test"
                folder.mkdir(parents=True)
                for mode in report.MODES:
                    rows = []
                    for i, name in enumerate(("A-1", "A-2", "B-1")):
                        hit = int(
                            (mode == "cdcr_hyst" and (i < 2 or seed == 43))
                            or (mode in ("full", "hysteresis") and i == 2)
                        )
                        r = dict(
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
                        rows.append(dict(key=f"{ds}/test/{name}", **dict.fromkeys(report.OPS, r)))
                    if mode == "hysteresis":
                        rows.reverse()
                    n = sum(row["threshold"]["tp"] for row in rows)
                    d = 2 * n / (3 + n)
                    scores = dict(
                        dice=d,
                        seam_dice=d,
                        tile_recall=n / 3,
                        tile_fpr=0.0,
                        precision=1.0 if n else None,
                        recall=n / 3,
                        iou=n / 3,
                        cldice=d,
                    )
                    doc = dict(
                        dataset=ds,
                        split="test",
                        mode=mode,
                        rows=rows,
                        summary=dict.fromkeys(report.OPS, scores),
                        calibration=dict.fromkeys(report.OPS, 0.5),
                        descriptive_roc_fpr=dict.fromkeys(report.OPS[1:], 1 - n / 3),
                    )
                    (folder / (mode + ".json")).write_text(json.dumps(doc))
        self.example = folder / "cdcr_hyst.json"

    def read(self, kind):
        with (self.root / (kind + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    def make_report(self, seeds=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return report.generate(self.root, self.sources, seeds or self.seeds, draws=200)

    def test_paired_seed_mean_and_group_intervals(self):
        self.assertEqual(
            self.make_report(), dict(metrics=96, means=232, contrasts=128, roc_descriptive=24)
        )
        data = self.read("contrasts")
        self.assertEqual({r["groups"] for r in data if r["dataset"] == "crack500"}, {"3"})

        def pair(key):
            return next(
                r
                for r in data
                if r["dataset"] == "deepcrack"
                and r["op"] == "threshold"
                and r["metric"] == "dice"
                and r["comparison"] == key
            )

        c = pair(report.PRIMARY)
        self.assertEqual(c["groups"], "2")
        self.assertAlmostEqual(float(c["delta_pp"]), np.mean([30, 30, 50]))
        self.assertAlmostEqual(float(c["sd_pp"]), np.std([30, 30, 50], ddof=1))
        for seed, delta in zip(self.seeds, [30, 30, 50]):
            self.assertAlmostEqual(float(c[f"delta_{seed}_pp"]), delta)
        self.assertAlmostEqual(float(pair(report.INTERACTION)["delta_pp"]), np.mean([-20, -20, 0]))
        # DeepCrack group A has two positives, group B one. The same
        # multiplicities apply to all methods and seed pairs.
        w = np.random.default_rng(report.BOOTSTRAP_SEED).multinomial(2, [0.5, 0.5], size=200)
        a, b = 2 * w[:, 0], w[:, 1]
        d = ((2 * (2 * a / (2 * a + b)) + 1) / 3 - 2 * b / (a + 2 * b)) * 100
        np.testing.assert_allclose(
            [float(c["lo95_pp"]), float(c["hi95_pp"])], np.quantile(d, [0.025, 0.975])
        )
        text = (self.root / "overview.txt").read_text()
        self.assertIn("cdcr_hyst-hysteresis", text)
        self.assertIn("seed 43", text)
        roc = next(r for r in self.read("roc_descriptive") if r["mode"] == "hysteresis")
        self.assertAlmostEqual(float(roc["cdcr_hyst_minus_method_pp"]), -4 * 100 / 9)

    def test_single_seed(self):
        self.make_report((17,))
        self.assertEqual(self.read("contrasts")[0]["sd_pp"], "")
        self.assertEqual(self.read("means")[0]["sd"], "")
        self.assertEqual(self.read("roc_descriptive")[0]["paired_sd_pp"], "")

    def test_guard_key_summary_and_roc(self):
        old = self.example.read_text()
        for field in ("missing", "duplicate", "count", "rate", "roc", "split"):
            with self.subTest(field=field):
                doc = json.loads(old)
                if field == "missing":
                    doc["rows"].pop()
                if field == "duplicate":
                    doc["rows"].append(doc["rows"][1])
                if field == "count":
                    doc["rows"][0]["cov90"]["tn"] += 1
                if field == "rate":
                    doc["summary"]["threshold"]["dice"] = 0.003
                if field == "roc":
                    doc["descriptive_roc_fpr"]["cov90"] = -1
                if field == "split":
                    doc["split"] = "val"
                self.example.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    self.make_report()

    def test_arguments(self):
        for sources, seeds, draws in (((), (17,), 30), (("d",), (17, 17), 10), (("d",), (17,), 0)):
            with self.assertRaises(ValueError):
                report.generate(self.root, sources, seeds, draws)


if __name__ == "__main__":
    unittest.main()
