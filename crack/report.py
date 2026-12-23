"""Paired bootstrap by image on CRACK500 and by source group on DeepCrack."""
import csv, json, re, sys
from pathlib import Path
import numpy as np


def aggregate(x):
    # x: counts for a whole source image, or sum over bootstrap samples.
    a, b, c, d, e, f, g, h, i, j = np.moveaxis(x, -1, 0)
    den = np.stack([2 * a + b + c, a + c, d + f, e + g, 2 * h + i + j], -1)
    num = np.stack([2 * a, a, d, e, 2 * h], -1)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0)


def _weights(dataset, keys):
    if dataset == "deepcrack":
        sources = [re.sub(r"-\d+$", "", Path(k).stem) for k in keys]
        groups, ids = np.unique(sources, return_inverse=True)
        n = len(groups)
    else:
        n = len(keys)
        ids = np.arange(n)
    draws = np.random.default_rng(20261219).multinomial(n, np.full(n, 1 / n), size=2000)
    return ids, np.vstack((np.ones(n, dtype=np.int64), draws))


def _scores(data, op, ids, weights):
    fields = "tp fp fn tile_tp tile_fp tile_fn tile_tn seam_tp seam_fp seam_fn".split()
    counts = np.array([[r[op][k] for k in fields] for r in data["rows"]], np.int64)
    grouped = np.zeros((weights.shape[1], len(fields)), np.int64)
    np.add.at(grouped, ids, counts)
    return aggregate(weights @ grouped)


def paired(root):
    out = []
    for path in sorted(root.glob("*_*_*/*/full.json")):
        folder = path.parent
        a = json.loads(path.read_text())
        keys = [r["key"] for r in a["rows"]]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(f"Empty or duplicate image keys in {path}")
        ids, weights = _weights(a["dataset"], keys)
        full = {
            op: _scores(a, op, ids, weights) for op in ("threshold", "lowfp") if op in a["summary"]
        }
        for f in sorted(folder.glob("*.json")):
            if f == path:
                continue
            b = json.loads(f.read_text())
            if (a["dataset"], a["split"]) != (b["dataset"], b["split"]) or keys != [
                r["key"] for r in b["rows"]
            ]:
                raise ValueError(f"Unpaired data in {f}")
            for op, scores in full.items():
                if op not in b["summary"]:
                    continue
                diff = scores - _scores(b, op, ids, weights)
                delta, bt = diff[0], diff[1:]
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
                            n=len(keys),
                            groups=weights.shape[1],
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
