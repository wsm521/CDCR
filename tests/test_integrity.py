"""Regression checks for stale outputs and restricted device selection."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from crack import batch, engine
from crack.integrity import map_digest


class JobIntegrity(unittest.TestCase):
    def test_invalid_or_empty_completion_markers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            batch, "KINDS", ["mixer"]
        ), patch.object(batch, "SOURCES", ["deepcrack"]), patch(
            "crack.data.subset", return_value=[{"key": "example"}]
        ):
            root = Path(tmp)
            folder = root / "deepcrack_mixer_17"
            folder.mkdir()
            flag = folder / "fit_done.json"
            for data in (
                "not-json",
                "{}",
                '{"source":"deepcrack","stage":"fit","seed":17,"backbone":"mixer"}',
            ):
                flag.write_text(data)
                with self.assertRaisesRegex(RuntimeError, "Invalid completed job"):
                    batch.launch(root, "fit", "auto", [17])
            self.assertFalse((root / "summary.csv").exists())

    def test_mask_changes_even_if_foreground_area_is_constant(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                Path("data/ready").mkdir(parents=True)
                Path("data/index.csv").write_text("key,fg\nfake,1\n")
                Path("requirements.txt").write_text("torch")
                Path("run").write_text("#!/bin/bash")
                Path("data/ready/fake.jpg").write_bytes(b"rgb")
                m = Path("data/ready/fake.png")
                m.write_bytes(bytes([1, 0]))
                original = m.stat()
                before = batch.digest()
                m.write_bytes(bytes([0, 1]))
                os.utime(m, ns=(original.st_atime_ns, original.st_mtime_ns))
                self.assertNotEqual(batch.digest(), before)
            finally:
                os.chdir(cwd)

    def test_cache_reuse_requires_same_backbone_stride_and_map(self):
        rows = [{"key": "synthetic", "split": "train", "ds": "test"}]
        net = torch.nn.Conv2d(3, 1, 1).eval()
        result = np.ones((8, 8), np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            engine, "read", return_value=(None, None)
        ), patch.object(
            engine, "predict", return_value=result
        ) as predictor, contextlib.redirect_stdout(
            io.StringIO()
        ):
            folder = Path(tmp)
            engine.cache_logits(net, rows, folder, "cpu")
            engine.cache_logits(net, rows, folder, "cpu")
            self.assertEqual(predictor.call_count, 1)
            self.assertTrue(map_digest(folder, rows))
            with self.assertRaisesRegex(RuntimeError, "model or stride"):
                engine.cache_logits(net, rows, folder, "cpu", stride=256)
            with self.assertRaisesRegex(RuntimeError, "logits have changed"):
                engine.cache_logits(net, [dict(rows[0], rgb="replaced")], folder, "cpu")
            original = net.bias.detach().clone()
            with torch.no_grad():
                net.bias.add_(4)
            with self.assertRaisesRegex(RuntimeError, "model or stride"):
                engine.cache_logits(net, rows, folder, "cpu")
            with torch.no_grad():
                net.bias.copy_(original)
            np.save(folder / "synthetic.npy", -result)
            with self.assertRaisesRegex(RuntimeError, "logits have changed"):
                engine.cache_logits(net, rows, folder, "cpu")
            with self.assertRaisesRegex(RuntimeError, "logits have changed"):
                map_digest(folder, rows)


class DeviceSelection(unittest.TestCase):
    @staticmethod
    def devices(flag):
        if flag.startswith("--query-compute-apps"):
            return ["GPU-c"]
        return ["0, GPU-a, 24000, 0", "1, GPU-b, 24000, 0", "2, GPU-c, 24000, 0"]

    def test_only_visible_idle_devices_are_candidates(self):
        with patch.object(batch, "gpu_lines", self.devices), patch.dict(
            os.environ, CUDA_VISIBLE_DEVICES="1,2"
        ), patch.object(batch, "_runtime_uuids", return_value={"b", "GPU-c"}):
            self.assertEqual(batch.free("auto"), {"1": "GPU-b"})
            self.assertEqual(batch.free("2"), {})
            for invalid in ["0", "0,1", "9"]:
                with self.assertRaises(ValueError):
                    batch.free(invalid)

    def test_unset_and_disabled_are_different(self):
        with patch.object(batch, "gpu_lines", self.devices), patch.dict(os.environ, {}):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(set(batch.free("auto")), {"0", "1"})
            for value in ["", "-1"]:
                os.environ["CUDA_VISIBLE_DEVICES"] = value
                with self.assertRaises(ValueError):
                    batch.free("auto")


if __name__ == "__main__":
    unittest.main()
