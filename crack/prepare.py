"""Normalize mask polarity and build deterministic source-level splits. No model outputs."""
import hashlib, io, csv, re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile
import numpy as np
from PIL import Image
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/ready"
CRACK500_COUNTS = {"train": 250, "val": 50, "test": 200}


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


@contextmanager
def crack500_folders(root):
    """Open the original split archives or the Kaggle v1 tree, zipped or extracted."""
    archives = {s: root / f"{s}data.zip" for s in CRACK500_COUNTS}
    with ExitStack() as stack:
        if all(p.is_file() for p in archives.values()):
            yield {
                s: ZipPath(stack.enter_context(ZipFile(p))) / f"{s}data"
                for s, p in archives.items()
            }
            return

        def mirror(base):
            return {s: base / "CRACK500" / f"{s}data" / f"{s}data" for s in CRACK500_COUNTS}

        folders = mirror(root)
        if not all(p.is_dir() for p in folders.values()):
            candidates = []
            for path in sorted(root.glob("*.zip")):
                if path.name.startswith("."):
                    continue
                folders = mirror(ZipPath(stack.enter_context(ZipFile(path))))
                if all(p.is_dir() for p in folders.values()):
                    candidates.append(folders)
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one Kaggle v1 ZIP or extracted CRACK500/{{split}}data/"
                    f"{{split}}data/ tree, or three *data.zip files under {root}"
                )
            folders = candidates[0]
        yield folders


def crack500_pairs(folder, expected):
    """Match only direct children of a full-image folder, before exclusions."""
    images, masks = {}, {}
    if not folder.is_dir():
        raise ValueError(f"Missing full-image folder {folder}")
    for item in folder.iterdir():
        name = item.name
        if name.startswith(".") or not item.is_file():
            continue
        if name.lower().endswith(".jpg"):
            target, key = images, name[:-4]
        elif name.endswith("_mask.png"):
            target, key = masks, name.removesuffix("_mask.png")
        else:
            continue
        if key in target:
            raise ValueError(f"Duplicate CRACK500 member for {key} in {folder}")
        target[key] = item
    if images.keys() != masks.keys():
        missing = sorted(images.keys() ^ masks.keys())
        raise ValueError(f"Unpaired CRACK500 images or masks in {folder}: {missing[:5]}")
    if len(images) != expected:
        raise ValueError(f"Expected {expected} full-image pairs in {folder}, got {len(images)}")
    return [(k, images[k], masks[k]) for k in sorted(images)]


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
    with crack500_folders(p) as folders:
        for split, expected in CRACK500_COUNTS.items():
            for k, image, label in crack500_pairs(folders[split], expected):
                if k in excl[split]:
                    continue
                mask = read(label.read_bytes(), "L") > 0
                if split == "train" and k in rot:
                    mask = np.rot90(mask, -rot[k] // 90)
                put(rows, "crack500", split, k, image.read_bytes(), mask)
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
