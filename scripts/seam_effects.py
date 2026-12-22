"""Estimate paired seam and interior effects from saved MixerCSeg predictions."""
import csv
import json
from pathlib import Path
import re

import numpy as np


HERE = SNAPSHOT = Path("runs/main")
SEED, DRAWS = 20261219, 2000
SIZES = {"crack500": (200, 200), "deepcrack": (237, 60)}
PAIRS = (
    ("full", "base"),
    ("full", "blocked"),
    ("full", "inside"),
    ("direction", "local"),
    ("full", "direction"),
)
MODES = tuple(dict.fromkeys(m for pair in PAIRS for m in pair))
FIELDS = (
    "tp",
    "fp",
    "fn",
    "tn",
    "seam_tp",
    "seam_fp",
    "seam_fn",
    "tile_tp",
    "tile_fp",
    "tile_fn",
    "tile_tn",
)


def rows_and_weights(ds):
    job = SNAPSHOT / f"{ds}_mixer_17"
    data = {}
    for mode in MODES:
        d = json.loads((job / ds / f"{mode}.json").read_text())
        assert (d["dataset"], d["mode"], d["split"]) == (ds, mode, "test")
        v = json.loads((job / "validation" / f"{mode}.json").read_text())
        assert (v["dataset"], v["mode"], v["split"]) == (ds, mode, "val")
        assert d["calibration"] == v["calibration"]
        keys = [r["key"] for r in d["rows"]]
        if mode == "full":
            reference = keys
        assert keys == reference and len(keys) == len(set(keys))
        assert all(k.startswith(ds + "/test/") for k in keys)
        data[mode] = d
    for mode in ("blocked", "inside"):
        assert data[mode]["calibration"] == data["full"]["calibration"]
    ids = [re.sub(r"-\d+$", "", Path(k).stem) for k in keys] if ds == "deepcrack" else keys
    groups, index = np.unique(ids, return_inverse=True)
    n = len(groups)
    assert (len(keys), n) == SIZES[ds]
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    # Identical paired draws for every method, region and operating point.
    # The first weight vector is the observed sample.
    return data, index, np.vstack((np.ones(n, np.int64), draws))


def scores(totals):
    tp, fp, fn, _, s, f, g, pos, bad, miss, clean = totals.T

    def ratio(a, b):
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)

    def dice(a, b, c):
        return ratio(2 * a, 2 * a + b + c)

    seam, outside = dice(s, f, g), dice(tp - s, fp - f, fn - g)
    # The contrast of these two regional gaps is the difference in gains.
    return {
        "dice": dice(tp, fp, fn),
        "seam_dice": seam,
        "outside_dice": outside,
        "seam_minus_outside": seam - outside,
        "recall": ratio(tp, tp + fn),
        "tile_fpr": ratio(bad, bad + clean),
        "tile_recall": ratio(pos, pos + miss),
    }


def audit(ds, summaries, contrasts, cells):
    data, index, weights = rows_and_weights(ds)
    images, sources = SIZES[ds]
    for op in ("threshold", "lowfp"):
        info = dict(dataset=ds, op=op, images=images, groups=sources)
        methods, per = {}, {}
        for mode, result in data.items():
            counts = np.array([[r[op][k] for k in FIELDS] for r in result["rows"]], np.int64)
            assert (counts >= 0).all() and (counts[:, :3] >= counts[:, 4:7]).all()
            labels = counts[:, [0, 1, 4, 7, 8]] + counts[:, [2, 3, 6, 9, 10]]
            if mode == "full" and op == "threshold":
                reference = labels
            np.testing.assert_array_equal(labels, reference)
            per[mode] = counts
            grouped = np.zeros((sources, len(FIELDS)), dtype=np.int64)
            np.add.at(grouped, index, counts)
            totals = weights @ grouped
            metrics = methods[mode] = scores(totals)
            saved = result["summary"][op]
            np.testing.assert_array_equal(totals[0], [saved[k] for k in FIELDS])
            for name in ("dice", "seam_dice", "recall", "tile_fpr", "tile_recall"):
                np.testing.assert_allclose(metrics[name][0], saved[name], rtol=0, atol=1e-12)
            t = dict(zip(FIELDS, totals[0]))
            outside = {"outside_" + k: t[k] - t["seam_" + k] for k in ("tp", "fp", "fn")}
            summaries.append(
                dict(
                    **info,
                    method=mode,
                    cutoff=result["calibration"][op],
                    **t,
                    **outside,
                    **{k: v[0] for k, v in metrics.items()},
                )
            )

        for a, b in PAIRS:
            tag = dict(**info, comparison=f"{a}-{b}")
            for k, va in methods[a].items():
                diff = 100 * (va - methods[b][k])
                draws = diff[1:][np.isfinite(diff[1:])]
                assert np.isfinite(diff[0]) and draws.size
                lo, hi = np.quantile(draws, [0.025, 0.975])
                contrasts.append(
                    dict(
                        **tag, metric=k, delta_pp=diff[0], lo95_pp=lo, hi95_pp=hi, draws=draws.size
                    )
                )

            # Without cell IDs only net changes and bounds on losses are identified.
            pos, neg = reference[:, 3], reference[:, 4]
            ha, fa = per[a][:, 7:9].T
            hb, fb = per[b][:, 7:9].T
            cells.append(
                dict(
                    **tag,
                    negative=neg.sum(),
                    positive=pos.sum(),
                    delta_false_alarms=(fa - fb).sum(),
                    delta_misses=(hb - ha).sum(),
                    false_alarms_per_image_delta=(fa - fb).mean(),
                    misses_per_image_delta=(hb - ha).mean(),
                    lost_hits_min=np.maximum(hb - ha, 0).sum(),
                    lost_hits_max=np.minimum(hb, pos - ha).sum(),
                )
            )


def main():
    summary, effects, cells = [], [], []
    for ds in SIZES:
        audit(ds, summary, effects, cells)
    for name, records in (("methods", summary), ("effects", effects), ("cells", cells)):
        with (HERE / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for row in effects:
        if row["op"] == "threshold" and row["metric"] in (
            "seam_dice",
            "outside_dice",
            "seam_minus_outside",
        ):
            print(
                f"{row['dataset']:10} {row['comparison']:16} {row['metric']:19} "
                f"{row['delta_pp']:+.4f} [{row['lo95_pp']:+.4f}, {row['hi95_pp']:+.4f}] pp"
            )


if __name__ == "__main__":
    main()
