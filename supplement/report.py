"""Paired tables from the locked CDCR supplement predictions.

Pool confusion counts within each seed first. For intervals, draw source groups
once per dataset and use the same multiplicities across methods AND seeds.
Intervals condition on the observed seeds. Sample SD across seeds is separate.
"""
import csv
import json
from pathlib import Path
import re

import numpy as np

BOOTSTRAP_SEED = 20261219
MODES = ("base", "area", "hysteresis", "local", "local_bfps", "direction", "full", "blocked")
OPS = ("threshold", "cov85", "cov90", "cov95")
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
METRICS = ("dice", "seam_dice", "tile_fpr", "tile_recall", "precision", "recall", "iou", "cldice")
COVERAGE_PAIRS = (
    ("full", "hysteresis"),
    ("full", "base"),
    ("full", "area"),
    ("full", "local_bfps"),
)
ABLATION_PAIRS = (
    ("full", "direction"),
    ("full", "blocked"),
    ("local_bfps", "local"),
    ("direction", "local"),
)
INTERACTION = "(full-local_bfps)-(direction-local)"


def _scores(x):
    """Rows are pooled samples. Undefined rates stay undefined."""
    tp, fp, fn, _, st, sf, sm, pos, bad, miss, clean = x.T

    def ratio(a, b):
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)

    return dict(
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        seam_dice=ratio(2 * st, 2 * st + sf + sm),
        tile_fpr=ratio(bad, bad + clean),
        tile_recall=ratio(pos, pos + miss),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        iou=ratio(tp, tp + fp + fn),
    )


def _weights(dataset, keys, draws):
    names = (
        [re.sub(r"-\d+$", "", Path(key).stem) for key in keys] if dataset == "deepcrack" else keys
    )
    groups, ids = np.unique(names, return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    w = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.ravel(ids), np.vstack([np.ones(n, dtype=np.int64), w])


def _summary(values):
    """Require all requested seeds for a reported mean or sample SD."""
    defined = int(np.isfinite(values).sum())
    if defined < len(values):
        return None, None, defined
    return (
        float(np.mean(values)),
        float(np.std(values, ddof=1)) if len(values) > 1 else None,
        defined,
    )


def _write(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _contrasts(op, by_mode):
    # Arrays are indexed by seed and then paired resample. The first
    # resample is always the actual observed population.
    pairs = COVERAGE_PAIRS + (ABLATION_PAIRS if op == "threshold" else ())
    for a, b in pairs:
        yield f"{a}-{b}", by_mode[a] - by_mode[b]
    if op == "threshold":
        yield INTERACTION, (
            (by_mode["full"] - by_mode["local_bfps"]) - (by_mode["direction"] - by_mode["local"])
        )


def _dataset(root, dataset, seeds, draws, tables):
    keys = reference = None
    scores = {(op, mode): [] for op in OPS for mode in MODES}
    for seed in seeds:
        folder = root / f"{dataset}_mixer_{seed}" / "test"
        for mode in MODES:
            file = folder / f"{mode}.json"
            doc = json.loads(file.read_text(encoding="utf8"))
            if (doc["split"], doc["dataset"], doc["mode"]) != ("test", dataset, mode):
                raise ValueError(f"Wrong dataset, mode or split in {file}")
            rows = {r["key"]: r for r in doc["rows"]}
            if not rows or len(rows) != len(doc["rows"]):
                raise ValueError(f"Empty or duplicate image keys in {file}")
            if keys is None:
                keys = sorted(rows)
                ids, weights = _weights(dataset, keys, draws)
                info = dict(dataset=dataset, images=len(keys), groups=weights.shape[1])
            elif sorted(rows) != keys:
                raise ValueError(f"Unpaired image keys in {file}")
            if mode == "full":
                full_cutoff = doc["calibration"]["threshold"]
            if mode == "blocked" and doc["calibration"]["threshold"] != full_cutoff:
                raise ValueError(f"Blocked intervention changed the Dice cutoff in {file}")
            for op in OPS:
                cutoff = doc["calibration"][op]
                if not np.isfinite(cutoff):
                    raise ValueError(f"Invalid cutoff in {file}, {op}")
                counts = np.asarray([[rows[key][op][k] for k in FIELDS] for key in keys])
                if (
                    counts.dtype.kind not in "iu"
                    or (counts < 0).any()
                    or (counts[:, :3] < counts[:, 4:7]).any()
                ):
                    raise ValueError(f"Invalid confusion counts in {file}, {op}")
                counts = counts.astype(np.int64, copy=False)
                labels = counts[:, [0, 1, 4, 7, 8]] + counts[:, [2, 3, 6, 9, 10]]
                if reference is None:
                    reference = labels
                elif not np.array_equal(reference, labels):
                    raise ValueError(f"Ground-truth support mismatch in {file}, {op}")
                grouped = np.zeros((weights.shape[1], len(FIELDS)), np.int64)
                np.add.at(grouped, ids, counts)
                totals = weights @ grouped
                rates = _scores(totals)
                summary = doc["summary"][op]
                for name, vec in rates.items():
                    value = summary[name]
                    if not (
                        (value is None and np.isnan(vec[0]))
                        or (value is not None and np.isclose(value, vec[0], atol=1e-12, rtol=0))
                    ):
                        raise ValueError(f"Counts disagree with {name} in {file}, {op}")
                cldice = summary.get("cldice") if op == "threshold" else None
                score = {k: summary[k] for k in rates}
                tables["metrics"].append(
                    dict(
                        **info,
                        seed=seed,
                        mode=mode,
                        op=op,
                        cutoff=cutoff,
                        **score,
                        cldice=cldice,
                        **dict(zip(FIELDS, totals[0])),
                    )
                )
                rates["cldice"] = np.full(draws + 1, np.nan)
                if cldice is not None:
                    rates["cldice"][0] = cldice
                scores[op, mode].append(np.stack([rates[k] for k in METRICS]))
    for op in OPS:
        modes = {m: np.stack(scores[op, m]) for m in MODES}
        for mode, arr in modes.items():
            for j, metric in enumerate(METRICS):
                if op != "threshold" and metric == "cldice":
                    continue
                mean, sd, defined = _summary(arr[:, j, 0])
                tables["means"].append(
                    dict(
                        **info,
                        mode=mode,
                        op=op,
                        metric=metric,
                        mean=mean,
                        sd=sd,
                        n_seeds=len(seeds),
                        defined_seeds=defined,
                    )
                )
        for comparison, delta in _contrasts(op, modes):
            for j, metric in enumerate(METRICS[:4]):
                # A resample is retained only when all paired seeds are defined.
                pp = delta[:, j] * 100.0
                mean, sd, defined = _summary(pp[:, 0])
                boot = pp[:, 1:].mean(axis=0)
                boot = boot[np.isfinite(boot)]
                lo, hi = (
                    np.quantile(boot, [0.025, 0.975])
                    if mean is not None and len(boot)
                    else (None, None)
                )
                per_seed = {
                    f"delta_{seed}_pp": v if np.isfinite(v) else None
                    for seed, v in zip(seeds, pp[:, 0])
                }
                tables["contrasts"].append(
                    dict(
                        **info,
                        op=op,
                        comparison=comparison,
                        metric=metric,
                        delta_pp=mean,
                        sd_pp=sd,
                        lo95_pp=lo,
                        hi95_pp=hi,
                        n_seeds=len(seeds),
                        defined_seeds=defined,
                        **per_seed,
                        draws=len(boot),
                        requested_draws=draws,
                        bootstrap_seed=BOOTSTRAP_SEED,
                    )
                )


def generate(root: Path, sources: tuple[str, ...], seeds: tuple[int, ...], draws=2000):
    """Write metrics/means in [0,1] and paired contrasts in percentage points."""
    root = Path(root)
    if (
        not sources
        or len(set(sources)) != len(sources)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or draws < 1
    ):
        raise ValueError("Require unique nonempty sources, seeds and positive draws")
    tables = dict(metrics=[], means=[], contrasts=[])
    for dataset in sources:
        _dataset(root, dataset, seeds, draws, tables)
    for name, rows in tables.items():
        _write(root / f"{name}.csv", rows)
    return {name: len(rows) for name, rows in tables.items()}
