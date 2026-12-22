"""Human-readable overview plus validation/test and ROC comparisons."""
import csv

import numpy as np

from .coverage import TARGETS, roc_fpr
from .experiment import SOURCES, SEEDS, read_json
from .report import generate, MODES, OPS, _write


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(root, sources=SOURCES, seeds=SEEDS, draws=2000):
    sizes = generate(root, sources, seeds, draws)
    coverage_rows, descriptive, overview = [], [], []
    contrasts = read_csv(root / "contrasts.csv")
    for ds in sources:
        by_mode = {mode: [] for mode in MODES}
        for seed in seeds:
            folder = root / f"{ds}_mixer_{seed}"
            locked = read_json(folder / "locked.json")["validation"]
            for mode in MODES:
                v = locked[mode]
                t = read_json(folder / "test" / (mode + ".json"))
                if t["calibration"] != v["calibration"] or v["split"] != "val":
                    raise RuntimeError(f"Calibration mismatch {ds} {seed} {mode}")
                pos, neg = (
                    np.asarray([x for r in t["rows"] for x in r[k]], dtype=np.float32)
                    for k in ("positive_peaks", "negative_peaks")
                )
                for pct in TARGETS:
                    if roc_fpr(pos, neg, pct / 100) != t["descriptive_roc_fpr"][f"cov{pct}"]:
                        raise ValueError("ROC does not match archived cell scores")
                by_mode[mode].append(t)
                for op in OPS:
                    a = v["achieved"][op]
                    b = t["summary"][op]
                    cutoff = v["calibration"][op]
                    if (int((pos >= cutoff).sum()), int((neg >= cutoff).sum())) != (
                        b["tile_tp"],
                        b["tile_fp"],
                    ):
                        raise ValueError("Archived cell scores disagree with counts")
                    coverage_rows.append(
                        dict(
                            dataset=ds,
                            seed=seed,
                            method=mode,
                            op=op,
                            calibration_source=v["inherits"] or mode,
                            cutoff=v["calibration"][op],
                            val_coverage=a["coverage"],
                            val_fpr=a["fpr"],
                            test_coverage=b["tile_recall"],
                            test_fpr=b["tile_fpr"],
                            test_dice=b["dice"],
                            test_seam_dice=b["seam_dice"],
                            test_precision=b["precision"],
                            test_recall=b["recall"],
                        )
                    )
        for mode in MODES:
            for pct in TARGETS:
                key = f"cov{pct}"
                vals = np.array([t["descriptive_roc_fpr"][key] for t in by_mode[mode]])
                full = np.array([t["descriptive_roc_fpr"][key] for t in by_mode["full"]])
                diff = (full - vals) * 100
                descriptive.append(
                    dict(
                        dataset=ds,
                        method=mode,
                        target_coverage=pct / 100,
                        fpr_mean=vals.mean(),
                        fpr_sd=vals.std(ddof=1) if len(vals) > 1 else None,
                        full_minus_method_pp=diff.mean(),
                        paired_sd_pp=diff.std(ddof=1) if len(vals) > 1 else None,
                        **{f"fpr_seed_{s}": x for s, x in zip(seeds, vals)},
                    )
                )
        overview += [
            "",
            f"{ds}  seeds={list(seeds)}",
            "Validation Dice cutoff, test % mean across seeds",
            "method           Dice   SeamDice   cellTPR  cellFPR  | ROC FPR at 90% cell TPR (descriptive)",
        ]
        for mode, docs in by_mode.items():

            def mean(m):
                return np.mean([t["summary"]["threshold"][m] for t in docs]) * 100

            roc = np.mean([t["descriptive_roc_fpr"]["cov90"] for t in docs]) * 100
            overview.append(
                f"{mode:15} {mean('dice'):6.2f} {mean('seam_dice'):9.2f} "
                f"{mean('tile_recall'):9.2f} {mean('tile_fpr'):8.2f}  | {roc:7.2f}"
            )
        overview += [
            "Paired changes, percentage points [95% source bootstrap]. Negative FPR delta favors full."
        ]
        for c in contrasts:
            if c["dataset"] != ds or not (
                (
                    c["op"] == "threshold"
                    and c["comparison"] in ("full-local_bfps", "full-blocked", "full-base")
                    and c["metric"] in ("dice", "seam_dice")
                )
                or (
                    c["op"] == "cov90"
                    and c["comparison"] in ("full-hysteresis", "full-area", "full-base")
                    and c["metric"] in ("tile_recall", "tile_fpr")
                )
            ):
                continue
            fmt = lambda k: f"{float(c[k]):+.3f}" if c[k] else "NA"
            overview.append(
                f"{c['op']:10} {c['comparison']:19} {c['metric']:12} {fmt('delta_pp')} "
                f"[{fmt('lo95_pp')}, {fmt('hi95_pp')}]"
            )
    _write(root / "coverage.csv", coverage_rows)
    _write(root / "roc_descriptive.csv", descriptive)
    sizes.update(coverage=len(coverage_rows), roc_descriptive=len(descriptive))
    text = "\n".join(overview) + "\n"
    tmp = root / "overview.tmp"
    tmp.write_text(text)
    tmp.replace(root / "overview.txt")
    print(text, flush=True)
    return sizes
