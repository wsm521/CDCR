"""Paired resampling at the source-image level, separately per seed and source."""
import csv, json, sys
from pathlib import Path
import numpy as np


def aggregate(x):
    # x: counts for a whole source image, or sum over bootstrap samples.
    a, b, c, d, e, f, g, h, i, j = np.moveaxis(x, -1, 0)
    den = np.stack([2 * a + b + c, a + c, d + f, e + g, 2 * h + i + j], -1)
    num = np.stack([2 * a, a, d, e, 2 * h], -1)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0)


def values(data, op):
    fields = "tp fp fn tile_tp tile_fp tile_fn tile_tn seam_tp seam_fp seam_fn".split()
    return np.array([[r[op][k] for k in fields] for r in data["rows"]], np.int64)


def paired(root):
    out = []
    for path in sorted(root.glob("*_*_*/*/full.json")):
        folder = path.parent
        a = json.loads(path.read_text())
        for f in sorted(folder.glob("*.json")):
            if f == path:
                continue
            b = json.loads(f.read_text())
            if [r["key"] for r in a["rows"]] != [r["key"] for r in b["rows"]]:
                raise ValueError(f)
            n = len(a["rows"])
            for op in ("threshold", "lowfp"):
                if op not in a["summary"] or op not in b["summary"]:
                    continue
                va = values(a, op)
                vb = values(b, op)

                def diff(w):
                    return aggregate(w @ va) - aggregate(w @ vb)

                delta = diff(np.ones(n, dtype=np.int64))
                w = np.random.default_rng(20261219).multinomial(n, np.full(n, 1 / n), size=2000)
                bt = diff(w)
                for k, metric in enumerate(
                    ["dice", "recall", "tile_recall", "tile_fpr", "seam_dice"]
                ):
                    if not np.isfinite(delta[k]):
                        continue
                    d = bt[np.isfinite(bt[:, k]), k]
                    lo, hi = np.quantile(d, [0.025, 0.975])
                    out.append(
                        dict(
                            job=folder.parent.name,
                            split=a["split"],
                            dataset=a["dataset"],
                            n=n,
                            comparison="full-" + b["mode"],
                            op=op,
                            metric=metric,
                            delta=delta[k],
                            lo95=lo,
                            hi95=hi,
                            draws=len(d),
                        )
                    )
    if out:
        tmp = root / "paired.tmp"
        with tmp.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=out[0])
            writer.writeheader()
            writer.writerows(out)
        tmp.replace(root / "paired.csv")
    return len(out)


if __name__ == "__main__":
    print(paired(Path(sys.argv[1])))
