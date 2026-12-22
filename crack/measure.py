"""Validation-only streaming calibration and full-resolution binary metrics.

Predict foreground for p >= threshold. Tiles start at the top left and include
partial tiles on the right and bottom. Tile and image presence mean at least
one positive pixel. Undefined ratios are JSON null, never an epsilon estimate.
"""

import math

import cv2
import numpy as np

TILE = 128
_BINS = 1 << 16  # k / 65536 is exactly representable in float32
_COUNTS = (
    "tp",
    "fp",
    "fn",
    "tn",
    "tile_tp",
    "tile_fp",
    "tile_fn",
    "tile_tn",
    "image_tp",
    "image_fp",
    "image_fn",
    "image_tn",
)
_TOPOLOGY = ("pred_skeleton", "pred_skeleton_hit", "gt_skeleton", "gt_skeleton_hit")


def _arrays(prob, gt):
    p, g = np.asarray(prob, dtype=np.float32), np.asarray(gt)
    if p.ndim != 2 or not p.size or p.shape != g.shape:
        raise ValueError("prob and gt must have the same nonempty 2D shape")
    if not (p.min() >= 0 and p.max() <= 1):
        raise ValueError("prob must contain finite probabilities in [0, 1]")
    if g.dtype.kind == "f" and not np.isfinite(g).all():
        raise ValueError("gt must be finite")
    return p, g.astype(bool, copy=False)


def _tile_max(a):
    # Reduce along contiguous rows first. No materialization of padded tiles.
    horizontal = np.maximum.reduceat(a, np.arange(0, a.shape[1], TILE), axis=1)
    return np.maximum.reduceat(horizontal, np.arange(0, a.shape[0], TILE), axis=0)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def calibrate(samples):
    """Consume validation pairs once. No image arrays are retained.

    Maximize pooled pixel Dice on the grid k/65536, preferring higher thresholds
    on ties. With no positive labels the Dice threshold is left at 0.5 and the
    result flagged. Store one maximum per pure-negative tile for an exact q95.
    """
    hist = np.zeros(_BINS + 1, dtype=np.int64)
    fg = np.zeros_like(hist)
    negative_peaks = []
    n = 0
    for p, y in samples:
        p, y = _arrays(p, y)
        n += 1
        peaks = _tile_max(p)[~_tile_max(y)]
        if peaks.size:
            negative_peaks.append(peaks)
        # Limit transient bin indices to about two million pixels per strip.
        rows = max(1, (1 << 21) // p.shape[1])
        for i in range(0, len(p), rows):
            bins = (p[i : i + rows] * _BINS).astype(np.int32)
            hist += np.bincount(bins.ravel(), minlength=hist.size)
            fg += np.bincount(bins[y[i : i + rows]], minlength=fg.size)
    if not n:
        raise ValueError("calibration requires a nonempty validation split")

    npos = int(fg.sum())
    threshold, dice = 0.5, None
    if npos:
        # Descending bins make argmax choose the highest tied threshold.
        dice_curve = 2.0 * fg[::-1].cumsum() / (npos + hist[::-1].cumsum())
        best = int(dice_curve.argmax())
        threshold, dice = (_BINS - best) / _BINS, float(dice_curve[best])

    q95 = lowfp = lowfp_fpr = None
    nneg = 0
    if negative_peaks:
        maxima = np.concatenate(negative_peaks)
        nneg = int(maxima.size)
        q95 = float(np.quantile(maxima, 0.95))
        # Encode p > q95 under the common >= comparison, including ties. A
        # saturated q95=1 needs the first float32 above 1 to predict no positives.
        cutoff = np.float32(q95)
        if float(cutoff) <= q95:
            cutoff = np.nextafter(cutoff, np.float32(np.inf))
        lowfp = float(cutoff)
        lowfp_fpr = float(np.count_nonzero(maxima >= cutoff) / nneg)
    return dict(
        threshold=threshold,
        dice=dice,
        calibrated=bool(npos),
        n=n,
        pixels=int(hist.sum()),
        positives=npos,
        grid_step=1 / _BINS,
        lowfp=lowfp,
        negative_tiles=nneg,
        negative_tile_q95=q95,
        lowfp_tile_fpr=lowfp_fpr,
    )


def _confusion(pred, truth, prefix=""):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(truth)) - tp
    tn = int(truth.size) - tp - fp - fn
    return {prefix + k: v for k, v in zip(("tp", "fp", "fn", "tn"), (tp, fp, fn, tn))}


def _thinning_luts():
    """Guo-Hall thinning, eight neighbors clockwise from north."""
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    cardinal, diagonal = bits[:, ::2], bits[:, 1::2]
    next_cardinal = np.roll(cardinal, -1, axis=1)
    transitions = (~cardinal & (diagonal | next_cardinal)).sum(axis=1)
    counts = np.minimum((cardinal | diagonal).sum(axis=1), (diagonal | next_cardinal).sum(axis=1))
    simple = (counts >= 2) & (counts <= 3) & (transitions == 1)
    n, ne, e, se, s, sw, w, nw = bits.T
    return (simple & ~((s | sw | ~nw) & w), simple & ~((n | ne | ~se) & e))


_DELETE = _thinning_luts()
_NEIGHBORS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def _skeleton(mask):
    x = mask.astype(np.uint8)
    while True:
        changed = False
        for lut in _DELETE:
            codes = cv2.filter2D(x, -1, _NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
            remove = lut[codes] & (x != 0)
            if remove.any():
                x[remove] = 0
                changed = True
        if not changed:
            return x.astype(bool)


def score(prob, gt, threshold, *, cldice=False):
    """Score one image at a locked threshold. All returned values are integers."""
    p, y = _arrays(prob, gt)
    if threshold is None or not math.isfinite(threshold):
        raise ValueError("provide a finite locked threshold")
    pred = p >= float(threshold)
    result = _confusion(pred, y)
    pt, yt = _tile_max(pred), _tile_max(y)
    result.update(_confusion(pt, yt, "tile_"))
    result.update(_confusion(pt.any(), yt.any(), "image_"))
    if cldice:
        for name, mask, other in (("pred", pred, y), ("gt", y, pred)):
            skeleton = _skeleton(mask)
            result[name + "_skeleton"] = int(np.count_nonzero(skeleton))
            result[name + "_skeleton_hit"] = int(np.count_nonzero(skeleton & other))
    return result


def aggregate(rows):
    """Pool counts across images. Keep one row per image for macro Dice.

    Skip empty/empty pairs for macro Dice. mIoU averages classes with nonempty
    union. Optional clDice pools centerline intersections over all images.
    """
    totals = dict.fromkeys(_COUNTS, 0)
    topology = None
    n = n_macro = 0
    dice_sum = 0.0
    for row in rows:
        has_topology = "pred_skeleton" in row
        if topology is None:
            topology = has_topology
            if topology:
                totals.update(dict.fromkeys(_TOPOLOGY, 0))
        elif topology != has_topology:
            raise ValueError("clDice must be enabled for every image or none")
        for key in totals:
            totals[key] += int(row[key])
        n += 1
        denom = 2 * row["tp"] + row["fp"] + row["fn"]
        if denom:
            dice_sum += 2 * row["tp"] / denom
            n_macro += 1

    tp, fp, fn, tn = (totals[k] for k in ("tp", "fp", "fn", "tn"))
    iou = _ratio(tp, tp + fp + fn)
    bg_iou = _ratio(tn, tn + fp + fn)
    supported = [v for v in (iou, bg_iou) if v is not None]
    totals.update(
        n=n,
        macro_n=n_macro,
        macro_dice=_ratio(dice_sum, n_macro),
        dice=_ratio(2 * tp, 2 * tp + fp + fn),
        iou=iou,
        bg_iou=bg_iou,
        miou=_ratio(sum(supported), len(supported)),
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
    )
    for prefix in ("tile_", "image_"):
        tp, fp, fn, tn = (totals[prefix + k] for k in ("tp", "fp", "fn", "tn"))
        totals[prefix + "recall"] = _ratio(tp, tp + fn)
        totals[prefix + "fpr"] = _ratio(fp, fp + tn)
    if topology:
        p, ph, g, gh = (totals[k] for k in _TOPOLOGY)
        totals["cldice"] = (
            _ratio(2 * ph * gh, ph * g + gh * p) if ph or gh else (0.0 if p or g else None)
        )
    return totals
