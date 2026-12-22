"""Distance to tile boundaries for the fixed-head experiment. Run with python -m scripts.seam_distance."""
import numpy as np
import torch, os, csv, json, time
from pathlib import Path
from scipy.special import expit
from crack.batch import free, digest
from crack.data import read, subset, grid
from crack.structure import Refiner
from crack.engine import seed_all, refined, cached
from crack.evaluate import seam
from crack.measure import score

root = Path("runs/main")
dst = root
assert digest() == (root / "fingerprint").read_text().strip()
spec = os.environ.get("CDCR_GPU", "auto")
avail = free(spec)
time.sleep(2)
other = free(spec)
gpu = next((uid for number, uid in avail.items() if other.get(number) == uid), None)
if gpu is None:
    raise RuntimeError("No idle GPU available for this request")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu
seed_all(17)
cuts = [0, 4, 8, 16, 32, 48, 51]


def distance(size, pad):
    x = np.arange(size)
    d = np.full(size, 10000)
    for i in range(512 - pad, size, 512):
        d = np.minimum(d, np.where(x < i, i - x - 1, x - i))
    return d


for ds in ("deepcrack", "crack500"):
    head = Refiner("full")
    j = root / (ds + "_mixer_17")
    head.load_state_dict(torch.load(j / "full.pt", map_location="cpu", weights_only=True)["model"])
    head = head.to("cuda").eval()
    refs = {}
    for name in ("full", "blocked"):
        dat = json.loads((j / ds / (name + ".json")).read_text())
        refs[name] = {q["key"]: q["threshold"] for q in dat["rows"]}
        if name == "full":
            t = dat["calibration"]["threshold"]
        else:
            assert t == dat["calibration"]["threshold"]
    rows = []
    for i, r in enumerate(subset(ds, "test"), 1):
        z = cached(r, j / "maps")
        y = read(r, True).astype(bool)
        h, w = y.shape
        _, _, dy, dx = grid(h, w)
        bins = np.digitize(
            np.minimum(distance(h, dy)[:, None], distance(w, dx)[None, :]), cuts[1:]
        ).astype("uint8")
        pred = {}
        for name in refs:
            p = expit(refined(z, head, "cuda", blocked=name == "blocked"))
            counts = score(p, y, t)
            counts.update(seam(p, y, t))
            assert all(refs[name][r["key"]][k] == v for k, v in counts.items()), (r["key"], name)
            pred[name] = p >= t

        def group(mask):
            return np.bincount(bins[mask], minlength=len(cuts))

        a = pred["full"]
        b = pred["blocked"]
        ct = {
            "size": np.bincount(bins.ravel(), minlength=len(cuts)),
            "gt": group(y),
            "full_tp": group(a & y),
            "blocked_tp": group(b & y),
            "full_fp": group(a & ~y),
            "blocked_fp": group(b & ~y),
            "changed": group(a != b),
            "fixed": group((a != b) & (a == y)),
        }
        for k, d in enumerate(cuts):
            rows.append(dict(key=r["key"], d=d, **{f: int(v[k]) for f, v in ct.items()}))
        if i % 25 == 0:
            print(ds, i, flush=True)
    out = dst / f"distance_{ds}.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        ds,
        len(rows),
        "checks passed",
        sum(q["changed"] for q in rows if q["d"] >= 51),
        "outside changes",
        flush=True,
    )
