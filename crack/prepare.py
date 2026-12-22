"""Normalize mask polarity and build deterministic source-level splits. No model outputs."""
import hashlib, io, csv, re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/ready"


def read(b, mode):
    with Image.open(io.BytesIO(b)) as im:
        return np.array(im.convert(mode))


def put(rows, ds, split, k, x, mask):
    # Only explicitly named members are read, and no archive paths are extracted.
    assert re.fullmatch(r"[\w .()-]+", k), k
    a = read(x, "RGB")
    assert mask.shape == a.shape[:2], (ds, k, a.shape, mask.shape)
    ident = f"{ds}/{split}/{k}"
    folder = OUT / ds / split
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (k + ".jpg")).write_bytes(x)
    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / (k + ".png"), compress_level=1)
    rows.append(
        dict(
            ds=ds,
            split=split,
            key=ident,
            h=len(a),
            w=a.shape[1],
            fg=int(mask.sum()),
            rgb=hashlib.sha256(a).hexdigest(),
        )
    )


def main():
    rows = []
    p = RAW / "crack500"
    # CRACK500 source IDs excluded to avoid overlap between partitions.
    excl = {
        "train": [
            "20160328_151056",
            "20160328_151243",
            "20160328_154452",
            "20160328_154454",
            "20160329_103609",
            "20160329_103800",
            "20160329_111111",
        ],
        "val": ["20160329_103807"],
        "test": [],
    }
    # Degrees clockwise, applied to these training masks only.
    rot = {
        "20160326_142327": 180,
        "20160326_142354": 180,
        "20160326_144512": 90,
        "20160326_150319": 90,
        "20160330_170428": 90,
    }
    for split, expected in [("train", 250), ("val", 50), ("test", 200)]:
        with ZipFile(p / (split + "data.zip")) as z:
            files = sorted(
                f
                for f in z.namelist()
                if f.startswith(split + "data/")
                and f.lower().endswith(".jpg")
                and not Path(f).name.startswith(".")
            )
            assert len(files) == expected, (split, len(files))
            for f in files:
                k = Path(f).stem
                if k in excl[split]:
                    continue
                mask = read(z.read(f[:-4] + "_mask.png"), "L") > 0
                if split == "train" and k in rot:
                    mask = np.rot90(mask, -rot[k] // 90)
                put(rows, "crack500", split, k, z.read(f), mask)
        print("prepared", split, Counter(x["split"] for x in rows), flush=True)
    with ZipFile(RAW / "deepcrack/DeepCrack.zip") as z:

        def files(split):
            return sorted(
                f
                for f in z.namelist()
                if f.startswith(split + "_img/") and f.lower().endswith(".jpg")
            )

        def family(f):
            return re.sub(r"-\d+$", "", Path(f).stem)

        # Keep related views together and remove shared train/test stems from training only.
        reserved = set(map(family, files("test")))
        keys = set(map(family, files("train"))) - reserved
        val = set(
            sorted(keys, key=lambda x: hashlib.sha256(("20261219:" + x).encode()).digest())[
                : max(1, round(len(keys) * 0.15))
            ]
        )
        for part in ["train", "test"]:
            for f in files(part):
                if part == "train" and family(f) in reserved:
                    continue
                role = "test" if part == "test" else "val" if family(f) in val else "train"
                k = Path(f).stem
                put(
                    rows,
                    "deepcrack",
                    role,
                    k,
                    z.read(f),
                    read(z.read(part + "_lab/" + k + ".png"), "L") > 127,
                )
    counts = Counter((r["ds"], r["split"]) for r in rows)
    print("counts", counts, "empty", Counter(r["ds"] for r in rows if r["fg"] == 0))
    assert len({r["key"] for r in rows}) == len(rows)
    assert (
        counts["crack500", "train"] == 243
        and counts["crack500", "val"] == 49
        and counts["crack500", "test"] == 200
    )
    assert [counts["deepcrack", k] for k in ("train", "val", "test")] == [229, 59, 237]
    for name in ["crack500", "deepcrack"]:
        r0 = {r["rgb"] for r in rows if r["ds"] == name and r["split"] != "test"}
        dup = [r["key"] for r in rows if r["split"] == "test" and r["rgb"] in r0]
        assert not dup, (name, dup[:20])
    dst = ROOT / "data/index.csv"
    with dst.with_suffix(".tmp").open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    dst.with_suffix(".tmp").replace(dst)
    print("manifest", len(rows), hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
