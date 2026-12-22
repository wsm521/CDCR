"""Freeze validation cutoffs before accessing held-out predictions.

All numeric experiment choices live in this package. The server's original
implementation and completed V1 artifacts are read-only inputs.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from crack.data import read
from crack.engine import build, cache_logits, cached, save, seed_all, train
from crack.evaluate import seam, view
from crack.measure import aggregate, calibrate as dice_calibrate, score
from . import coverage
from .heads import MODES as HEADS, fit_head, load_head
from .report import MODES, OPS

SOURCES = ("crack500", "deepcrack")
SEEDS = (17, 29, 43)
OLD = Path("runs/main")
OUT = Path("runs/cdcr_supplement")
ORIGINAL = tuple(m for m in MODES if m != "local_bfps")


def read_json(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(path, record):
    if path.exists():
        if read_json(path) != record:
            raise RuntimeError(f"Changed inputs or settings at {path}. Refusing to mix results.")
    else:
        save(record, path)


def probabilities(row, folder, mode, head, device):
    p = view(cached(row, folder), mode, head, device)
    y = read(row, True)
    if not np.isfinite(p).all() or int(y.sum()) != int(row["fg"]):
        raise ValueError(f"Bad predictions or foreground count for {row['key']}")
    return p, y


def calibrate(rows, cache, mode, head, device, shared=None):
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("Only the validation partition can determine cutoffs")
    if (shared is not None) != (mode == "blocked"):
        raise ValueError("Only the blocked intervention inherits full cutoffs")
    observations = []

    def stream():
        for i, row in enumerate(rows, 1):
            p, y = probabilities(row, cache, mode, head, device)
            observations.append(("val", *coverage.peaks(p, y)))
            if i % 20 == 0 or i == len(rows):
                print(f"val {mode} {i}/{len(rows)}", flush=True)
            yield p, y

    if shared is None:
        opt = dice_calibrate(stream())
        if not opt["calibrated"]:
            raise ValueError("no positives on validation")
        cov = coverage.calibrate(observations)
        cutoffs = dict(threshold=opt["threshold"], **{k: v["cutoff"] for k, v in cov.items()})
    else:
        for _ in stream():
            pass
        cutoffs = shared.copy()
    pos = np.concatenate([p for _, p, n in observations])
    neg = np.concatenate([n for _, p, n in observations])
    perf = {
        op: dict(
            coverage=float((pos >= t).mean()),
            fpr=float((neg >= t).mean()),
            positive_cells=len(pos),
            negative_cells=len(neg),
        )
        for op, t in cutoffs.items()
    }
    if set(cutoffs) != set(OPS) or not len(pos) or not len(neg):
        raise ValueError("invalid validation support")
    return dict(
        mode=mode,
        split="val",
        calibration=cutoffs,
        achieved=perf,
        keys=[r["key"] for r in rows],
        inherits="full" if shared is not None else None,
    )


def summarize(records):
    summary = aggregate(records)
    tp, fp, fn = (sum(r["seam_" + k] for r in records) for k in ("tp", "fp", "fn"))
    den = 2 * tp + fp + fn
    summary.update(seam_tp=tp, seam_fp=fp, seam_fn=fn, seam_dice=2 * tp / den if den else None)
    return summary


def evaluate(rows, cache, mode, head, device, locked):
    if not rows or any(r["split"] != "test" or r["ds"] != rows[0]["ds"] for r in rows):
        raise ValueError("expected one held-out source")
    if locked["split"] != "val" or locked["mode"] != mode or set(locked["calibration"]) != set(OPS):
        raise ValueError("missing or inconsistent validation lock")
    if set(locked["keys"]) & {r["key"] for r in rows}:
        raise ValueError("validation and test overlap")
    cutoffs = locked["calibration"]
    records = []
    pos, neg = [], []
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        p, y = probabilities(row, cache, mode, head, device)
        a, b = coverage.peaks(p, y)
        pos.append(a)
        neg.append(b)
        # Keep class-separated peaks so the descriptive ROC can be reconstructed
        # without loading any network or image. No decision rule is fitted here.
        item = {"key": row["key"], "positive_peaks": a.tolist(), "negative_peaks": b.tolist()}
        for op, t in cutoffs.items():
            q = score(p, y, t, cldice=(op == "threshold"))
            q.update(seam(p, y, t))
            if q["tile_tp"] != int((a >= t).sum()) or q["tile_fp"] != int((b >= t).sum()):
                raise RuntimeError("Cell counts disagree with thresholded cell peaks")
            item[op] = q
        records.append(item)
        if i == 1 or i % 20 == 0 or i == len(rows):
            print(f"test {mode} {i}/{len(rows)} {time.monotonic()-start:.1f}s", flush=True)
    summary = {op: summarize([r[op] for r in records]) for op in OPS}
    # This is descriptive interpolation only. No test threshold leaves roc_fpr.
    a, b = np.concatenate(pos), np.concatenate(neg)
    roc = {f"cov{pct}": coverage.roc_fpr(a, b, pct / 100) for pct in coverage.TARGETS}
    return dict(
        mode=mode,
        dataset=rows[0]["ds"],
        split="test",
        calibration=cutoffs,
        summary=summary,
        rows=records,
        descriptive_roc_fpr=roc,
    )


def compare_v1(doc, previous):
    if any(doc[k] != previous[k] for k in ("mode", "dataset", "split")):
        raise ValueError("wrong seed-17 archive")
    if doc["calibration"]["threshold"] != previous["calibration"]["threshold"]:
        raise ValueError("seed-17 cutoff differs from archive")
    for record in (doc, previous):
        if len(record["rows"]) != len({v["key"] for v in record["rows"]}):
            raise ValueError("duplicate archived keys")
    original = {r["key"]: r["threshold"] for r in previous["rows"]}
    actual = {r["key"]: r["threshold"] for r in doc["rows"]}
    if original != actual:
        bad = [k for k in sorted(set(original) | set(actual)) if original.get(k) != actual.get(k)]
        raise RuntimeError(f"V1 mismatch for {doc['mode']} on {len(bad)} images: {bad[:3]}")


def run_job(dst, ds, seed, splits, device, *, demo=False, demo_cache=None):
    """Demo uses generated data only. A real run never writes to runs/main."""
    if dst.resolve().is_relative_to(OLD.resolve()):
        raise ValueError("legacy results are read-only")
    tr, val, test = splits
    if any(
        not group or any(r["ds"] != ds or r["split"] != name for r in group)
        for group, name in zip(splits, ("train", "val", "test"))
    ):
        raise ValueError("incorrect input partition")
    seed_all(seed)
    reuse = seed == 17 and not demo
    old = OLD / f"{ds}_mixer_17"
    home = old if reuse else dst
    cache = demo_cache if demo else home / "maps"
    dst.mkdir(parents=True, exist_ok=True)
    print(f"Job {ds} seed={seed} reuse_v1={reuse} device={device} demo={demo}", flush=True)
    if not (reuse or demo):
        if not (dst / "fit.json").exists():
            backbone = build("mixer", None, device)
            train(
                backbone, tr, val, dst, device, seed, 30 if ds == "crack500" else 50, "mixer", False
            )
            del backbone
            torch.cuda.empty_cache()
        net = build("mixer", dst / "best.pt", device)
        freeze(dst / "backbone.json", dict(best=sha(dst / "best.pt"), seed=seed, dataset=ds))
        cache_logits(net, tr + val, cache, device)

    heads, files = {}, {}
    for mode in HEADS:
        if reuse and mode != "local_bfps":
            path = old / (mode + ".pt")
            heads[mode] = load_head(path, mode, device)
        else:
            path = dst / (mode + ".pt")
            heads[mode] = fit_head(tr, cache, dst, device, seed, mode, epochs=1 if demo else 15)
        files[mode] = sha(path)
    heads["blocked"] = heads["full"]
    if not demo:
        files["backbone"] = sha(home / "best.pt")
    freeze(dst / "weights.json", files)
    locks = {}
    for mode in MODES:
        f = dst / "validation" / (mode + ".json")
        if not f.exists():
            shared = locks["full"]["calibration"] if mode == "blocked" else None
            rec = calibrate(val, cache, mode, heads.get(mode), device, shared)
            save(rec, f)
        q = read_json(f)
        if q["keys"] != [r["key"] for r in val] or q["split"] != "val" or q["mode"] != mode:
            raise ValueError(f"Incorrect validation records in {f}")
        if reuse and mode in ORIGINAL:
            check = read_json(old / "validation" / (mode + ".json"))["calibration"]["threshold"]
            if check != q["calibration"]["threshold"]:
                raise RuntimeError(f"V1 validation calibration changed for {mode}, {check}")
        locks[mode] = q
    if locks["blocked"]["calibration"] != locks["full"]["calibration"]:
        raise ValueError("intervention cutoff mismatch")
    freeze(dst / "locked.json", dict(dataset=ds, seed=seed, weights=files, validation=locks))
    print("All validation cutoffs locked. Evaluating test partition.", flush=True)
    if not (reuse or demo):
        cache_logits(net, test, cache, device)
        del net
        torch.cuda.empty_cache()
    for mode in MODES:
        f = dst / "test" / (mode + ".json")
        if not f.exists():
            q = evaluate(test, cache, mode, heads.get(mode), device, locks[mode])
            if reuse and mode in ORIGINAL:
                compare_v1(q, read_json(old / ds / (mode + ".json")))
            save(q, f)
        doc = read_json(f)
        if doc["calibration"] != locks[mode]["calibration"] or [r["key"] for r in doc["rows"]] != [
            r["key"] for r in test
        ]:
            raise ValueError(f"Test data or cutoffs differ from lock in {f}")
        if reuse and mode in ORIGINAL:
            compare_v1(doc, read_json(old / ds / (mode + ".json")))
            print("V1 replay matches", ds, mode, len(test), "images", flush=True)
        s = doc["summary"]["threshold"]
        print(
            f"{ds} seed={seed} {mode} Dice={s['dice']:.5f} Seam={s['seam_dice']:.5f} "
            f"FPR={s['tile_fpr']:.5f} Cov={s['tile_recall']:.5f}",
            flush=True,
        )
