"""CPU checks against the unchanged V1 trainer on synthetic data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from crack import engine
from crack.structure import refine_loss
from supplement import heads


class TestSupplementHeads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "maps"
        self.cache.mkdir()
        self.rows, self.labels = [], {}
        rng = np.random.default_rng(15)
        for key, h, w in [("one", 520, 540), ("two", 384, 544)]:
            self.rows.append(dict(key=key, h=h, w=w, split="train"))
            np.save(self.cache / f"{key}.npy", rng.normal(size=(h, w)).astype("float32"))
            mask = np.zeros((h, w), np.uint8)
            mask[96:100, 80:194] = 1
            self.labels[key] = mask

        def read(row, labels_only):
            self.assertTrue(labels_only)
            return self.labels[row["key"]]

        for module in (heads, engine):
            mock = patch.object(module, "read", read)
            mock.start()
            self.addCleanup(mock.stop)

    def train(self, mode, epochs=1, name="extra"):
        return heads.fit_head(self.rows, self.cache, self.root / name, "cpu", 17, mode, epochs)

    def equal_weights(self, a, b):
        self.assertFalse(a.training or b.training)
        self.assertEqual(a.mode, b.mode)
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)

    def test_v1_parity(self):
        for mode in ("local", "direction", "full"):
            with self.subTest(mode=mode):
                v1 = self.root / "v1"
                ref = engine.fit_head(self.rows, self.cache, v1, "cpu", 17, mode, 1)
                self.equal_weights(self.train(mode), ref)
                self.equal_weights(heads.load_head(v1 / f"{mode}.pt", mode, "cpu"), ref)

    def test_crossed_condition(self):
        local = self.train("local")
        with patch.object(heads, "refine_loss", wraps=refine_loss) as fn:
            fitted = self.train("local_bfps")
        self.assertEqual(fitted.mode, "local")
        self.assertEqual([call.args[2] for call in fn.call_args_list], ["full"] * len(self.rows))
        self.assertTrue(
            any(not torch.equal(a, b) for a, b in zip(local.parameters(), fitted.parameters()))
        )
        with patch.object(
            engine, "refine_loss", side_effect=lambda z, y, _: refine_loss(z, y, "full")
        ):
            ref = engine.fit_head(self.rows, self.cache, self.root / "ref", "cpu", 17, "local", 1)
        self.equal_weights(fitted, ref)
        path = self.root / "extra/local_bfps.pt"
        self.equal_weights(fitted, heads.load_head(path, "local_bfps", "cpu"))
        with self.assertRaises(ValueError):
            heads.load_head(path, "full", "cpu")

    def test_epoch_resume(self):
        expected = self.train("local_bfps", 2, "expected")

        def stop_after_epoch(obj, path):
            engine.save(obj, path)
            raise InterruptedError()

        with patch.object(heads, "save", side_effect=stop_after_epoch):
            with self.assertRaises(InterruptedError):
                self.train("local_bfps", 2)
        self.assertTrue((self.root / "extra/local_bfps_last.pt").is_file())
        self.equal_weights(self.train("local_bfps", 2), expected)
        with patch.object(heads, "cached", side_effect=AssertionError("unexpected cache read")):
            self.equal_weights(self.train("local_bfps", 2), expected)
        with self.assertRaises(ValueError):
            heads.fit_head(self.rows, self.cache, self.root / "extra", "cpu", 43, "local_bfps", 2)

    def test_no_other_splits_or_writes_to_cache(self):
        with patch.object(heads, "cached", side_effect=AssertionError("unexpected cache read")):
            for split in ("val", "test"):
                bad = self.rows + [dict(self.rows[0], split=split)]
                with self.assertRaises(ValueError):
                    heads.fit_head(bad, self.cache, self.root, "cpu", 17, "local")
            with self.assertRaises(ValueError):
                self.train("local_bfps", name="maps/sub")
            with self.assertRaises(ValueError):
                self.train("inside")


if __name__ == "__main__":
    unittest.main()
