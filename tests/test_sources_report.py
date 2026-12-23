"""CRACK500 layouts and the sampling units in the main paired report."""
import csv
import hashlib
import io
from unittest.mock import patch
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from crack.prepare import crack500_folders, crack500_pairs
from crack.report import paired


class ModelSources(unittest.TestCase):
    def test_transient_download_retry_keeps_hash_check(self):
        from scripts import setup_backbones as setup

        digest = hashlib.sha256(b"model").hexdigest()
        with patch.object(setup.time, "sleep"), patch.object(
            setup.urllib.request,
            "urlopen",
            side_effect=[ConnectionResetError(), io.BytesIO(b"model"), io.BytesIO(b"wrong")],
        ) as fetch:
            self.assertEqual(setup.download("model", digest), b"model")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                setup.download("model", digest)
            self.assertEqual(fetch.call_count, 3)


class Crack500Sources(unittest.TestCase):
    def test_equivalent_layouts(self):
        splits = ("train", "val", "test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zipped, extracted, legacy = (root / s for s in ("zipped", "extracted", "legacy"))
            zipped.mkdir()
            legacy.mkdir()
            with ZipFile(zipped / "archive.zip", "w") as archive:
                for split in splits:
                    sub = f"{split}data"
                    folder = f"CRACK500/{sub}/{sub}"
                    archive.writestr(f"CRACK500/{split}crop/{split}crop/a.jpg", b"crop")
                    with ZipFile(legacy / f"{sub}.zip", "w") as old:
                        for name in (
                            "b_mask.png",
                            "a.JPG",
                            "b.jpg",
                            "a_mask.png",
                            "c.txt",
                            "._a.JPG",
                            "nested/c.jpg",
                        ):
                            data = f"{split}/{name}".encode()
                            archive.writestr(f"{folder}/{name}", data)
                            old.writestr(f"{sub}/{name}", data)
                            dst = extracted / folder / name
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(data)
            for path in (zipped, extracted, legacy):
                with self.subTest(path=path), crack500_folders(path) as folders:
                    self.assertEqual(tuple(folders), splits)
                    for split, folder in folders.items():
                        pairs = crack500_pairs(folder, 2)
                        self.assertEqual(
                            [(k, x.read_bytes(), y.read_bytes()) for k, x, y in pairs],
                            [
                                ("a", f"{split}/a.JPG".encode(), f"{split}/a_mask.png".encode()),
                                ("b", f"{split}/b.jpg".encode(), f"{split}/b_mask.png".encode()),
                            ],
                        )

    def test_reject_crops_and_bad_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "archive.zip", "w") as z:
                z.writestr("CRACK500/traincrop/traincrop/a_1_1.jpg", b"")
            with self.assertRaisesRegex(ValueError, "Kaggle"), crack500_folders(root):
                pass
            (root / "a.jpg").touch()
            (root / "b_mask.png").touch()
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                crack500_pairs(root, 1)
            (root / "b_mask.png").rename(root / "a_mask.png")
            with self.assertRaisesRegex(ValueError, "Expected 250"):
                crack500_pairs(root, 250)
            with ZipFile(root / "duplicates.zip", "w") as z:
                for split in ("train", "val", "test"):
                    for name in ("a.jpg", "a.JPG", "a_mask.png"):
                        z.writestr(f"CRACK500/{split}data/{split}data/{name}", b"")
            with crack500_folders(root) as folders, self.assertRaisesRegex(ValueError, "Duplicate"):
                crack500_pairs(folders["train"], 1)


class PairedReport(unittest.TestCase):
    def test_deepcrack_resamples_sources_and_crack500_resamples_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset in ("deepcrack", "crack500"):
                folder = root / f"{dataset}_mixer_17" / dataset
                folder.mkdir(parents=True)
                for mode, hits in (("full", [4, 2, 0]), ("base", [1, 1, 3])):
                    rows = []
                    for name, tp in zip(("z-1", "a", "z-2"), hits):
                        counts = dict(
                            tp=tp,
                            fp=0,
                            fn=4 - tp,
                            tile_tp=tp,
                            tile_fp=0,
                            tile_fn=4 - tp,
                            tile_tn=1,
                            seam_tp=tp,
                            seam_fp=0,
                            seam_fn=4 - tp,
                        )
                        rows.append(
                            dict(key=f"{dataset}/test/{name}", threshold=counts, lowfp=counts)
                        )
                    data = dict(
                        dataset=dataset,
                        split="test",
                        mode=mode,
                        rows=rows,
                        summary={"threshold": {}, "lowfp": {}},
                    )
                    (folder / f"{mode}.json").write_text(json.dumps(data))
            self.assertEqual(paired(root), 20)
            with (root / "paired.csv").open() as f:
                records = [row for row in csv.DictReader(f) if row["metric"] == "recall"]
            self.assertEqual(len(records), 4)
            for row in records:
                # z-1 and z-2 have opposite changes, so they cancel when sampled together.
                grouped = row["dataset"] == "deepcrack"
                change = [1, 0] if grouped else [3, 1, -3]
                support = [4, 8] if grouped else [4, 4, 4]
                n = len(change)
                self.assertEqual((row["n"], row["groups"], row["draws"]), ("3", str(n), "2000"))
                self.assertAlmostEqual(float(row["delta"]), 1 / 12)
                weights = np.random.default_rng(20261219).multinomial(n, [1 / n] * n, 2000)
                expected = np.quantile((weights @ change) / (weights @ support), [0.025, 0.975])
                np.testing.assert_allclose([float(row["lo95"]), float(row["hi95"])], expected)


if __name__ == "__main__":
    unittest.main()
