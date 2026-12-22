"""One inference-only extension to the locked CDCR supplement protocol.

Each job consumes exactly one verified dataset/seed directory. Full-resolution
probabilities, including weak responses, enter the original component filter.
"""
from pathlib import Path
import time

import numpy as np

from crack.engine import save, seed_all
from crack.evaluate import hysteresis, seam
from crack.measure import calibrate as dice_cutoff, score
from supplement import batch as parent
from supplement import coverage
from supplement.experiment import (
    OLD,
    SOURCES,
    SEEDS,
    OPS,
    freeze,
    read_json,
    sha,
    probabilities,
    summarize,
)
from supplement.heads import load_head

OUT = Path("runs/cdcr_hyst")
CONTROLS = ("base", "full", "hysteresis")
METHOD = "cdcr_hyst"
ORDER = [(d, s) for s in SEEDS for d in ("deepcrack", "crack500")]


def combine(prob):
    """The project's eight-connected hysteresis, fixed low cutoff 0.1."""
    if prob.ndim != 2 or prob.dtype != np.float32 or not np.isfinite(prob).all():
        raise ValueError("Expected finite 2D float32 probabilities")
    if prob.min() < 0 or prob.max() > 1:
        raise ValueError("Refined scores must be probabilities")
    return hysteresis(prob)


def stream(rows, cache, head, device, split, prior=None):
    """Compare the parent CDCR output to its recorded result on the way through."""
    if split not in ("val", "test") or not rows or any(r["split"] != split for r in rows):
        raise ValueError("Invalid partition for scoring")
    start = time.monotonic()
    for i, r in enumerate(rows, 1):
        pred, gt = probabilities(r, cache, "full", head, device)
        if prior is not None:
            rec = prior["rows"][i - 1]
            if rec["key"] != r["key"] or prior["split"] != "test" or split != "test":
                raise ValueError("Incorrect pairing")
            pos, neg = coverage.peaks(pred, gt)
            if not (
                np.array_equal(pos, rec["positive_peaks"])
                and np.array_equal(neg, rec["negative_peaks"])
            ):
                raise RuntimeError(f"Full-head replay differs at {r['key']}")
            t = prior["calibration"]["threshold"]
            counters = score(pred, gt, t)
            counters.update(seam(pred, gt, t))
            if any(rec["threshold"][k] != v for k, v in counters.items()):
                raise RuntimeError(f"Full-head count mismatch at {r['key']}")
        yield combine(pred), gt
        if i == 1 or i % 10 == 0 or i == len(rows):
            print(f"{METHOD} {split} {i}/{len(rows)} {time.monotonic()-start:.1f}s", flush=True)


def calibrate(rows, cache, head, device):
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("Only validation images may determine thresholds")
    cells = []

    def consume():
        for prob, gt in stream(rows, cache, head, device, "val"):
            cells.append(("val", *coverage.peaks(prob, gt)))
            yield prob, gt

    opt = dice_cutoff(consume())
    if not opt["calibrated"]:
        raise RuntimeError("No validation positives")
    cov = coverage.calibrate(cells)
    cutoffs = dict(threshold=opt["threshold"], **{k: v["cutoff"] for k, v in cov.items()})
    if set(cutoffs) != set(OPS):
        raise ValueError("unexpected operating points")
    return dict(
        mode=METHOD,
        split="val",
        keys=[r["key"] for r in rows],
        calibration=cutoffs,
        coverage=cov,
        dice_search=opt,
        zero_cutoffs=[k for k, v in cutoffs.items() if v == 0],
    )


def evaluate(rows, cache, head, device, lock, full):
    if (
        lock["mode"] != METHOD
        or lock["split"] != "val"
        or set(lock["calibration"]) != set(OPS)
        or not rows
        or full["mode"] != "full"
        or full["dataset"] != rows[0]["ds"]
        or len(full["rows"]) != len(rows)
        or {r["key"] for r in rows} & set(lock["keys"])
    ):
        raise ValueError("Missing validation lock or wrong full-head control")
    records = []
    pos, neg = [], []
    cuts = lock["calibration"]
    for r, (p, y) in zip(rows, stream(rows, cache, head, device, "test", full), strict=True):
        a, b = coverage.peaks(p, y)
        pos.append(a)
        neg.append(b)
        item = dict(key=r["key"], positive_peaks=a.tolist(), negative_peaks=b.tolist())
        for op, t in cuts.items():
            m = score(p, y, t, cldice=(op == "threshold"))
            m.update(seam(p, y, t))
            if (m["tile_tp"], m["tile_fp"]) != (int((a >= t).sum()), int((b >= t).sum())):
                raise RuntimeError("Inconsistent cell thresholds")
            item[op] = m
        records.append(item)
    summary = {op: summarize([r[op] for r in records]) for op in cuts}
    a, b = np.concatenate(pos), np.concatenate(neg)
    roc = {f"cov{pct}": coverage.roc_fpr(a, b, pct / 100) for pct in coverage.TARGETS}
    return dict(
        dataset=rows[0]["ds"],
        mode=METHOD,
        split="test",
        calibration=cuts,
        summary=summary,
        rows=records,
        descriptive_roc_fpr=roc,
    )


def inventory(ds, seed):
    if (ds, seed) not in ORDER or not parent.done(ds, seed):
        raise RuntimeError("Waiting for a verified source job")
    job = parent.name(ds, seed)
    src = parent.OUT / job
    model = (OLD / job) if seed == 17 else src
    locked = read_json(src / "locked.json")
    if (locked["dataset"], locked["seed"]) != (ds, seed):
        raise RuntimeError("Wrong parent dataset/seed")
    for key, file in [("full", "full.pt"), ("backbone", "best.pt")]:
        if sha(model / file) != locked["weights"][key]:
            raise RuntimeError("Wrong weights: " + str(model / file))
    _, val, test = parent.get_splits(ds)
    meta = []
    for r in val + test:
        path = model / "maps" / (r["key"] + ".npy")
        st = path.stat()
        if not st.st_size:
            raise ValueError("Missing cached map")
        meta.append([r["key"], st.st_size, st.st_mtime_ns])
    info = dict(
        dataset=ds,
        seed=seed,
        done=sha(src / "done.json"),
        model_dir=str(model),
        weights={k: locked["weights"][k] for k in ("backbone", "full")},
        maps=meta,
    )
    return info, locked, model, src, val, test


def controls(src, locked, val, test, dst):
    full = None
    for m in CONTROLS:
        doc = read_json(src / "test" / (m + ".json"))
        q = locked["validation"][m]
        if (
            doc["mode"] != m
            or doc["dataset"] != locked["dataset"]
            or doc["split"] != "test"
            or q["split"] != "val"
            or doc["calibration"] != q["calibration"]
            or q["keys"] != [r["key"] for r in val]
            or [r["key"] for r in doc["rows"]] != [r["key"] for r in test]
        ):
            raise RuntimeError("Source control mismatch for " + m)
        freeze(dst / "test" / (m + ".json"), doc)
        if m == "full":
            full = doc
    return full


def outputs(dst):
    keys = ["source.json", "locked.json"] + ["test/" + m + ".json" for m in (*CONTROLS, METHOD)]
    return {k: sha(dst / k) for k in keys}


def completed(ds, seed):
    dst = OUT / parent.name(ds, seed)
    marker = dst / "done.json"
    if not marker.is_file():
        return False
    d = read_json(marker)
    if (
        d["job"] != dst.name
        or d["protocol"] != sha(OUT / "protocol.json")
        or d["files"] != outputs(dst)
        or d["source"] != sha(parent.OUT / dst.name / "done.json")
    ):
        raise RuntimeError(f"Results changed under {dst}")
    return True


def worker(ds, seed):
    import torch

    if completed(ds, seed):
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("A single idle CUDA device must be assigned to this worker")
    start = time.monotonic()
    name = parent.name(ds, seed)
    dst = OUT / name
    info, locked, model, src, val, test = inventory(ds, seed)
    freeze(dst / "source.json", info)
    seed_all(seed)
    head = load_head(model / "full.pt", "full", "cuda")
    cache = model / "maps"
    lockfile = dst / "locked.json"
    if not lockfile.exists():
        q = calibrate(val, cache, head, "cuda")
        q.update(
            dataset=ds,
            seed=seed,
            source=sha(dst / "source.json"),
            protocol=sha(OUT / "protocol.json"),
        )
        save(q, lockfile)
    lock = read_json(lockfile)
    if (
        lock["keys"] != [r["key"] for r in val]
        or lock["source"] != sha(dst / "source.json")
        or (lock["dataset"], lock["seed"]) != (ds, seed)
        or lock["protocol"] != sha(OUT / "protocol.json")
    ):
        raise RuntimeError("Changed validation lock")
    print("LOCKED", name, lock["calibration"], "zero cutoffs", lock["zero_cutoffs"], flush=True)
    full = controls(src, locked, val, test, dst)
    doc = evaluate(test, cache, head, "cuda", lock, full)
    save(doc, dst / "test" / (METHOD + ".json"))
    if info != inventory(ds, seed)[0]:
        raise RuntimeError("Inputs changed during inference")
    save(
        dict(
            job=name,
            files=outputs(dst),
            source=info["done"],
            protocol=sha(OUT / "protocol.json"),
            gpu=torch.cuda.get_device_name(),
            seconds=round(time.monotonic() - start, 2),
        ),
        dst / "done.json",
    )
    q = doc["summary"]["threshold"]
    print(
        f"VERIFIED {name} n={len(test)} Dice={q['dice']:.6f} Seam={q['seam_dice']:.6f}", flush=True
    )
