"""Full smoke of all eight configurations on synthetic data in an isolated folder."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from supplement.experiment import calibrate, read_json, run_job, compare_v1, MODES
from supplement.summary import summarize


class PipelineTests(unittest.TestCase):
    def test_guard(self):
        with self.assertRaises(ValueError):
            calibrate([dict(split="test")], None, "full", None, "cpu")
        with self.assertRaises(ValueError):
            calibrate([dict(split="val")], None, "blocked", None, "cpu")
        with self.assertRaises(ValueError):
            run_job(Path("runs/main/subdir"), "deepcrack", 17, (), "cpu")

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            cwd = Path.cwd()
            try:
                os.chdir(temp)
                self.exercise()
            finally:
                os.chdir(cwd)

    def exercise(self):
        src, seed = "deepcrack", 17
        root, maps = Path("example"), Path("cache")
        dst = root / f"{src}_mixer_{seed}"
        g = np.random.default_rng(31)
        slices = []
        for part in ["train", "val", "test"]:
            rows = []
            for i in range(2):
                key = f"{src}/{part}/source{i}-1"
                y = np.zeros((256, 528), np.uint8)
                y[55 + i : 58 + i, 115:390] = 1
                z = g.normal(-5, 0.5, size=y.shape).astype(np.float32) + y * 7
                z[165:167, 88:92] = 1
                f = Path("data/ready") / (key + ".png")
                f.parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(cv2.imwrite(str(f), y * 255))
                path = maps / (key + ".npy")
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, z)
                rows.append(dict(ds=src, split=part, key=key, h=256, w=528, fg=int(y.sum())))
            slices.append(rows)
        run_job(dst, src, seed, slices, "cpu", demo=True, demo_cache=maps)
        doc = read_json(dst / "test/full.json")
        compare_v1(doc, doc)
        tampered = read_json(dst / "test/full.json")
        tampered["rows"][0]["threshold"]["tp"] += 1
        with self.assertRaises(RuntimeError):
            compare_v1(doc, tampered)
        for mode in MODES:
            locked = read_json(dst / "validation" / (mode + ".json"))
            self.assertEqual(
                locked["calibration"], read_json(dst / "test" / (mode + ".json"))["calibration"]
            )
        self.assertEqual(read_json(dst / "test/blocked.json")["calibration"], doc["calibration"])
        stamps = {p: p.stat().st_mtime_ns for p in dst.rglob("*") if p.is_file()}
        run_job(dst, src, seed, slices, "cpu", demo=True, demo_cache=maps)
        self.assertEqual(stamps, {p: p.stat().st_mtime_ns for p in stamps})
        sizes = summarize(root, (src,), (seed,), draws=20)
        self.assertEqual(sizes["metrics"], 32)
        self.assertEqual(sizes["roc_descriptive"], 24)
        self.assertFalse(Path("runs/main").exists())
