"""Calibrate on source validation only. Score complete images at native resolution."""
import cv2
import numpy as np
import torch
from scipy.special import expit
from .data import grid, read, TILE
from .engine import refined, cached, save
from .measure import calibrate, score, aggregate


def area_score(p, local=False):
    """Area of connected support at each provisional positive; monotone compression."""
    out = np.zeros_like(p)
    side = 128 if local else max(p.shape)
    for y in range(0, p.shape[0], side):
        for x in range(0, p.shape[1], side):
            s = p[y : y + side, x : x + side]
            if s.max() < 0.3:
                continue
            n, lab, st, _ = cv2.connectedComponentsWithStats((s >= 0.3).astype("uint8"), 8)
            size = st[:, 4].copy()
            size[0] = 0
            out[y : y + side, x : x + side] = np.log1p(size[lab]) / 20
    return out.clip(0, 1)


def hysteresis(p):
    # Rank low-threshold components by their highest probability.
    _, lab = cv2.connectedComponents((p >= 0.1).astype("uint8"), connectivity=8)
    peaks = np.zeros(lab.max() + 1, np.float32)
    mask = lab > 0
    np.maximum.at(peaks, lab[mask], p[mask])
    return peaks[lab]


def view(z, mode, head, device):
    if mode in ("area", "tilearea"):
        return area_score(expit(z), mode == "tilearea")
    if mode == "hysteresis":
        return hysteresis(expit(z))
    return expit(refined(z, head, device, inside=mode == "inside", blocked=mode == "blocked"))


def seam(prob, y, t):
    h, w = y.shape
    H, W, dy, dx = grid(h, w)
    border = np.zeros(y.shape, bool)
    for cut in range(TILE - dy, h, TILE):
        border[max(cut - 16, 0) : cut + 16, :] = True
    for cut in range(TILE - dx, w, TILE):
        border[:, max(cut - 16, 0) : cut + 16] = True
    pred = (prob >= t) & border
    g = (y > 0) & border
    return {
        "seam_tp": int((pred & g).sum()),
        "seam_fp": int((pred & ~g).sum()),
        "seam_fn": int((g & ~pred).sum()),
    }


def evaluate(mode, head, cache, rows, device, dst, locked=None, topo=False):
    def generate():
        for r in rows:
            yield view(cached(r, cache), mode, head, device), read(r, True)

    if locked is None:
        assert all(r["split"] == "val" for r in rows)
        locked = calibrate(generate())
    assert locked["calibrated"]
    n = len(rows)
    per = []
    for i, (r, (p, y)) in enumerate(zip(rows, generate()), 1):
        sample = {"key": r["key"]}
        for op in ("threshold", "lowfp"):
            t = locked[op]
            if t is not None:
                d = score(p, y, t, cldice=topo and op == "threshold")
                d.update(seam(p, y, t))
                sample[op] = d
        per.append(sample)
        if i % 100 == 0:
            print(f"{mode} {r['ds']} {r['split']} {i}/{n}", flush=True)
    summary = {}
    for op in ("threshold", "lowfp"):
        if locked[op] is None:
            continue
        records = [e[op] for e in per]
        metric = aggregate(records)
        tp, fn, fp = [sum(v["seam_" + k] for v in records) for k in ["tp", "fn", "fp"]]
        den = 2 * tp + fn + fp
        metric.update(seam_tp=tp, seam_fn=fn, seam_fp=fp, seam_dice=2 * tp / den if den else None)
        summary[op] = metric
    name = rows[0]["ds"]
    save(
        dict(
            mode=mode,
            dataset=name,
            split=rows[0]["split"],
            calibration=locked,
            summary=summary,
            rows=per,
        ),
        dst,
    )
    m = summary["threshold"]
    print(
        f"{mode} {name} {rows[0]['split']} n={n} Dice={m['dice']} IoU={m['iou']} p={locked['threshold']:.4g}",
        flush=True,
    )
    return locked
