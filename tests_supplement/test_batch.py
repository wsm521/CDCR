"""Run the production scheduler and report dimensions against synthetic records."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

from supplement import batch
from supplement.experiment import SOURCES, SEEDS, MODES, OPS, save
from supplement.summary import summarize


class BatchTests(unittest.TestCase):
    def test_summary_dimensions(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            for ds in SOURCES:
                for seed in SEEDS:
                    dst = root / batch.name(ds, seed)
                    validation = {}
                    for m in MODES:
                        q = dict(
                            tp=1,
                            tn=1,
                            fp=0,
                            fn=0,
                            seam_tp=1,
                            seam_fp=0,
                            seam_fn=0,
                            tile_tp=1,
                            tile_fp=0,
                            tile_tn=1,
                            tile_fn=0,
                        )
                        rec = dict(
                            key=ds + "/test/X-1",
                            positive_peaks=[0.9],
                            negative_peaks=[0.1],
                            **dict.fromkeys(OPS, q),
                        )
                        scores = dict(
                            dice=1.0,
                            seam_dice=1.0,
                            recall=1.0,
                            precision=1.0,
                            iou=1.0,
                            tile_fpr=0.0,
                            tile_recall=1.0,
                            cldice=1.0,
                            tile_tp=1,
                            tile_fp=0,
                        )
                        cal = dict.fromkeys(OPS, 0.5)
                        validation[m] = dict(
                            calibration=cal,
                            split="val",
                            inherits=None,
                            achieved=dict.fromkeys(OPS, dict(coverage=1.0, fpr=0.0)),
                        )
                        save(
                            dict(
                                split="test",
                                dataset=ds,
                                mode=m,
                                rows=[rec],
                                calibration=cal,
                                summary=dict.fromkeys(OPS, scores),
                                descriptive_roc_fpr={"cov85": 0.0, "cov90": 0.0, "cov95": 0.0},
                            ),
                            dst / "test" / (m + ".json"),
                        )
                    save(dict(validation=validation), dst / "locked.json")
            tables = summarize(root, draws=10)
            self.assertEqual(
                tables,
                dict(metrics=192, means=464, contrasts=168, coverage=192, roc_descriptive=48),
            )
            data = json.loads((dst / "test/full.json").read_text())
            data["rows"][0]["positive_peaks"] = [0.01]
            save(data, dst / "test/full.json")
            with self.assertRaises(ValueError):
                summarize(root, draws=10)

    def test_schedule(self):
        self.assertEqual(set(batch.JOBS), {(d, s) for d in SOURCES for s in SEEDS})

        class Job:
            def poll(self):
                return 0

        availability = [{"1": "occupied-immediately", "2": "free-2"}, {"2": "free-2"}]

        def free(spec):
            return (
                availability.pop(0) if availability else {str(i): f"free-{i}" for i in range(3, 9)}
            )

        started = []

        def launch(cmd, stdout, stderr, env):
            started.append((cmd[-2:], env["CUDA_VISIBLE_DEVICES"]))
            return Job()

        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(
            io.StringIO()
        ), patch.object(batch, "OUT", Path(temp)), patch.object(batch, "free", free), patch.object(
            batch, "done", return_value=True
        ), patch.object(
            batch.signal, "signal"
        ), patch.object(
            batch.time, "sleep"
        ), patch.object(
            batch.subprocess, "Popen", launch
        ):
            (Path(temp) / "logs").mkdir()
            batch.schedule(batch.JOBS.copy(), "auto", 4)
        self.assertEqual([t for t, gpu in started], [[d, str(s)] for d, s in batch.JOBS])
        self.assertEqual(
            [gpu for t, gpu in started],
            ["free-2", "free-3", "free-4", "free-5", "free-6", "free-3"],
        )
