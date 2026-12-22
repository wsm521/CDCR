"""Paired CDCR and hysteresis analysis from locked predictions.

All bootstrap replicates use the same source multiplicities across methods and
seeds. Pool counts before computing each rate. Average within-seed differences,
then take source-bootstrap quantiles. Training-seed variability is separate.
"""
import json
from pathlib import Path

import numpy as np

from supplement.coverage import roc_fpr
from supplement.report import (
    BOOTSTRAP_SEED,
    FIELDS,
    METRICS,
    OPS,
    _scores,
    _summary,
    _weights,
    _write,
)

MODES = ("base", "full", "hysteresis", "cdcr_hyst")
PAIRS = (("cdcr_hyst", "hysteresis"), ("cdcr_hyst", "full"), ("full", "base"))
INTERACTION = "(cdcr_hyst-hysteresis)-(full-base)"
PRIMARY = "cdcr_hyst-hysteresis"


def _deltas(values):
    for left, right in PAIRS:
        yield f"{left}-{right}", values[left] - values[right]
    yield INTERACTION, (
        (values["cdcr_hyst"] - values["hysteresis"]) - (values["full"] - values["base"])
    )


def _check_roc(doc):
    rates = doc["descriptive_roc_fpr"]
    for op in OPS[1:]:
        if not 0 <= rates[op] <= 1:
            raise ValueError("Invalid descriptive ROC rate")
    # The production runner archives per-image peaks. They are optional in
    # compact exports. When present recompute every reported cell statistic.
    rows = doc["rows"]
    fields = ("positive_peaks", "negative_peaks")
    if any(k in r for k in fields for r in rows):
        if not all(k in r for k in fields for r in rows):
            raise ValueError("Missing image cell scores")
        pos, neg = (np.asarray([x for row in rows for x in row[k]], np.float32) for k in fields)
        for op in OPS[1:]:
            if not np.isclose(roc_fpr(pos, neg, int(op[3:]) / 100), rates[op], rtol=0, atol=1e-12):
                raise ValueError("ROC rates disagree with cell peaks")
        for op in OPS:
            cutoff = doc["calibration"][op]
            actual = int((pos >= cutoff).sum()), int((neg >= cutoff).sum())
            expected = tuple(sum(row[op][k] for row in rows) for k in ("tile_tp", "tile_fp"))
            if actual != expected:
                raise ValueError("Locked cell counts disagree with cell peaks")
    return [rates[op] for op in OPS[1:]]


def _dataset(root, ds, seeds, draws, tables):
    keys = labels = None
    samples = {(op, mode): [] for mode in MODES for op in OPS}
    roc = {mode: [] for mode in MODES}
    for seed in seeds:
        folder = root / f"{ds}_mixer_{seed}" / "test"
        for mode in MODES:
            path = folder / (mode + ".json")
            doc = json.loads(path.read_text(encoding="utf8"))
            if (doc["dataset"], doc["split"], doc["mode"]) != (ds, "test", mode):
                raise ValueError(f"Wrong dataset, split or method in {path}")
            rows = {r["key"]: r for r in doc["rows"]}
            if not rows or len(rows) != len(doc["rows"]):
                raise ValueError(f"Missing or duplicate keys in {path}")
            if keys is None:
                keys = sorted(rows)
                ids, weights = _weights(ds, keys, draws)
                info = dict(dataset=ds, images=len(keys), groups=weights.shape[1])
            if sorted(rows) != keys:
                raise ValueError(f"Unpaired test keys in {path}")
            if any(not 0 <= doc["calibration"][op] <= 1 for op in OPS):
                raise ValueError(f"Invalid cutoff in {path}")
            roc[mode].append(_check_roc(doc))
            for op in OPS:
                counts = np.asarray([[rows[k][op][field] for field in FIELDS] for k in keys])
                if (
                    counts.dtype.kind not in "iu"
                    or (counts < 0).any()
                    or (counts[:, :3] < counts[:, 4:7]).any()
                ):
                    raise ValueError(f"Invalid counts in {path} at {op}")
                counts = counts.astype(np.int64, copy=False)
                support = counts[:, [0, 1, 4, 7, 8]] + counts[:, [2, 3, 6, 9, 10]]
                if labels is None:
                    labels = support
                if not np.array_equal(labels, support):
                    raise ValueError(f"Unpaired reference masks in {path} at {op}")
                by_source = np.zeros((info["groups"], len(FIELDS)), np.int64)
                np.add.at(by_source, ids, counts)
                pooled = weights @ by_source
                rates = _scores(pooled)
                summary = doc["summary"][op]
                totals = dict(zip(FIELDS, pooled[0]))
                if any(k in summary and summary[k] != v for k, v in totals.items()):
                    raise ValueError(f"Incorrect summary counts in {path} at {op}")
                for metric, values in rates.items():
                    value = summary[metric]
                    valid = (value is None and np.isnan(values[0])) or (
                        value is not None and np.isclose(value, values[0], rtol=0, atol=1e-12)
                    )
                    if not valid:
                        raise ValueError(f"Incorrect {metric} in {path} at {op}")
                cl = summary.get("cldice") if op == "threshold" else None
                if cl is not None and not 0 <= cl <= 1:
                    raise ValueError("Invalid clDice")
                if op == "threshold" and any("pred_skeleton" in r[op] for r in doc["rows"]):
                    p, ph, g, gh = [
                        sum(v[op][f] for v in rows.values())
                        for f in (
                            "pred_skeleton",
                            "pred_skeleton_hit",
                            "gt_skeleton",
                            "gt_skeleton_hit",
                        )
                    ]
                    denom = ph * g + gh * p
                    estimate = 2 * ph * gh / denom if denom else (0.0 if p or g else None)
                    if estimate != cl and (
                        estimate is None
                        or cl is None
                        or not np.isclose(estimate, cl, atol=1e-12, rtol=0)
                    ):
                        raise ValueError(f"Incorrect clDice in {path}")
                tables["metrics"].append(
                    dict(
                        **info,
                        seed=seed,
                        mode=mode,
                        op=op,
                        cutoff=doc["calibration"][op],
                        **{k: summary[k] for k in rates},
                        cldice=cl,
                        **totals,
                    )
                )
                rates["cldice"] = np.full(draws + 1, np.nan)
                if cl is not None:
                    rates["cldice"][0] = cl
                samples[op, mode].append(np.stack([rates[k] for k in METRICS]))

    for mode in MODES:
        for j, op in enumerate(OPS[1:]):
            rates = np.asarray(roc[mode])[:, j]
            diff = 100 * (np.asarray(roc["cdcr_hyst"])[:, j] - rates)
            mean, sd, n = _summary(rates)
            delta, spread, _ = _summary(diff)
            tables["roc_descriptive"].append(
                dict(
                    **info,
                    mode=mode,
                    target_coverage=int(op[3:]) / 100,
                    n_seeds=n,
                    fpr_mean=mean,
                    fpr_sd=sd,
                    cdcr_hyst_minus_method_pp=delta,
                    paired_sd_pp=spread,
                    **{f"fpr_seed_{s}": v for s, v in zip(seeds, rates)},
                )
            )
    for op in OPS:
        by_mode = {mode: np.stack(samples[op, mode]) for mode in MODES}
        for mode, values in by_mode.items():
            for j, metric in enumerate(METRICS):
                if op != "threshold" and metric == "cldice":
                    continue
                mean, sd, n = _summary(values[:, j, 0])
                tables["means"].append(
                    dict(
                        **info,
                        mode=mode,
                        op=op,
                        metric=metric,
                        mean=mean,
                        sd=sd,
                        n_seeds=len(seeds),
                        defined_seeds=n,
                    )
                )
        for pair, differences in _deltas(by_mode):
            for j, metric in enumerate(METRICS[:4]):
                pp = differences[:, j] * 100
                mean, sd, n = _summary(pp[:, 0])
                boot = np.mean(pp[:, 1:], axis=0)
                boot = boot[np.isfinite(boot)]
                lo, hi = (
                    np.quantile(boot, [0.025, 0.975])
                    if mean is not None and len(boot)
                    else (None, None)
                )
                tables["contrasts"].append(
                    dict(
                        **info,
                        op=op,
                        comparison=pair,
                        metric=metric,
                        delta_pp=mean,
                        sd_pp=sd,
                        lo95_pp=lo,
                        hi95_pp=hi,
                        n_seeds=len(seeds),
                        defined_seeds=n,
                        **{
                            f"delta_{s}_pp": v if np.isfinite(v) else None
                            for s, v in zip(seeds, pp[:, 0])
                        },
                        draws=len(boot),
                        requested_draws=draws,
                        bootstrap_seed=BOOTSTRAP_SEED,
                    )
                )


def _overview(sources, seeds, tables):
    def val(v, decimal=False):
        return "NA" if v is None else (f"{100*v:.2f}" if decimal else f"{v:+.3f}")

    lines = [
        "CDCR + hysteresis, frozen validation cutoffs. Primary contrast is " + PRIMARY + ".",
        "Changes in percentage points. Lower FPR is better.",
        "95% source bootstrap conditional on fitted seeds. SD is across seed pairs.",
    ]
    for ds in sources:
        lines.extend(
            [
                "",
                f"{ds}  seeds={list(seeds)}",
                "Mean test percentages at validation Dice cutoffs",
                "method            Dice     seam Dice   cell FPR    coverage",
            ]
        )
        for mode in MODES:
            metrics = {
                t["metric"]: t["mean"]
                for t in tables["means"]
                if (t["dataset"], t["mode"], t["op"]) == (ds, mode, "threshold")
            }
            lines.append(
                f"{mode:<14}" + " ".join(f"{val(metrics[k],True):>10}" for k in METRICS[:4])
            )
        lines.append(
            "Paired changes   "
            + "   ".join(f"seed {s}" for s in seeds)
            + "    mean    SD    [95% CI]"
        )
        for r in tables["contrasts"]:
            if r["dataset"] != ds or (r["op"], r["comparison"]) not in (
                ("threshold", PRIMARY),
                ("cov90", PRIMARY),
                ("threshold", INTERACTION),
            ):
                continue
            if r["comparison"] == INTERACTION and r["metric"] not in ("dice", "seam_dice"):
                continue
            op = "interaction" if r["comparison"] == INTERACTION else r["op"]
            values = " ".join(f'{val(r[f"delta_{s}_pp"]):>8}' for s in seeds)
            sd = "NA" if r["sd_pp"] is None else f"{r['sd_pp']:.3f}"
            lines.append(
                f"{op:<11} {r['metric']:<11} {values}  {val(r['delta_pp'])}  "
                f"{sd}  [{val(r['lo95_pp'])}, {val(r['hi95_pp'])}]"
            )
    lines.extend(
        [
            "",
            "Interaction = " + INTERACTION,
            "cov90 uses a 90% validation cell coverage target. Inspect actual test coverage.",
            "roc_descriptive.csv uses matched test coverage only for descriptive interpolation.",
        ]
    )
    return "\n".join(lines) + "\n"


def generate(root: Path, sources: tuple[str, ...], seeds: tuple[int, ...], draws=2000):
    """Export fractional scores, sample SD and paired percentage-point intervals."""
    root = Path(root)
    if (
        not sources
        or len(set(sources)) != len(sources)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or draws < 1
    ):
        raise ValueError("Require unique nonempty sources and seeds and positive draws")
    tables = dict(metrics=[], means=[], contrasts=[], roc_descriptive=[])
    for source in sources:
        _dataset(root, source, seeds, draws, tables)
    text = _overview(sources, seeds, tables)
    for kind, records in tables.items():
        _write(root / (kind + ".csv"), records)
    temp = root / "overview.tmp"
    temp.write_text(text, encoding="utf8")
    temp.replace(root / "overview.txt")
    print(text, flush=True)
    return {name: len(records) for name, records in tables.items()}
