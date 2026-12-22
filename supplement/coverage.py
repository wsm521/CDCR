"""Validation-locked cell coverage and descriptive matched ROC comparisons."""

import numpy as np

from crack.measure import _arrays, _tile_max

TARGETS = (85, 90, 95)


def peaks(prob, gt):
    """Return positive and negative cell scores, including partial edge cells.

    A cell is labeled positive if any crack pixel is annotated in it. Its score
    is the maximum over the entire cell, including pixels outside the annotation.
    This matches the cell detection definition in crack.measure.score.
    """
    if np.asarray(prob).dtype.kind not in "buif" or np.asarray(gt).dtype.kind not in "buif":
        raise ValueError("prob and gt must be real numeric arrays")
    p, g = _arrays(prob, gt)
    scores, labels = _tile_max(p), _tile_max(g)
    return scores[labels], scores[~labels]


def _vector(values):
    v = np.asarray(values)
    if (
        v.ndim != 1
        or v.dtype.kind not in "buif"
        or not np.isfinite(v).all()
        or (v < 0).any()
        or (v > 1).any()
    ):
        raise ValueError("cell peaks must be finite 1D scores in [0, 1]")
    return v.astype(np.float32, copy=False)


def _both_classes(pos, neg):
    if not pos.size or not neg.size:
        raise ValueError("both positive and negative cells are required across images")


def calibrate(records):
    """Select the largest cutoff reaching each target on pooled validation cells.

    Include every score tied at the cutoff. Individual images may contain only
    one class. The pooled validation sample must contain both.
    """
    positives, negatives = [], []
    for split, pos, neg in records:
        if split != "val":
            raise ValueError("coverage calibration accepts only the val split")
        p, n = _vector(pos), _vector(neg)
        if not p.size and not n.size:
            raise ValueError("empty image record")
        positives.append(p)
        negatives.append(n)
    if not positives:
        raise ValueError("validation records required")
    pos, neg = np.concatenate(positives), np.concatenate(negatives)
    _both_classes(pos, neg)
    scores = np.sort(pos)[::-1]
    result = {}
    for pct in TARGETS:
        # Exact integer ceiling avoids an extra positive at a rounding boundary.
        required = (pct * pos.size + 99) // 100
        cutoff = scores[required - 1]
        result[f"cov{pct}"] = dict(
            target=pct / 100,
            cutoff=float(cutoff),
            val_coverage=float(np.mean(pos >= cutoff)),
            val_fpr=float(np.mean(neg >= cutoff)),
            val_positive_cells=int(pos.size),
            val_negative_cells=int(neg.size),
        )
    return result


def roc_fpr(pos, neg, target):
    """Descriptive FPR at a specified cell TPR, never a deployable threshold.

    Follow the empirical ROC in descending score order, entering tied scores
    as one group. Interpolate linearly within the crossing group. At an exact
    TPR choose the leftmost point (smallest FPR), including (0, 0) at TPR 0.
    This ignores lower-scoring negatives after reaching TPR 1. No cutoff or
    test-derived decision rule is returned.
    """
    pos, neg = _vector(pos), _vector(neg)
    _both_classes(pos, neg)
    t = np.asarray(target)
    if t.ndim or t.dtype.kind not in "uif" or not 0 <= float(t) <= 1:
        raise ValueError("target must be a scalar fraction in [0, 1]")
    target = float(t)
    if target == 0:
        return 0.0
    distinct, counts = np.unique(pos, return_counts=True)
    coverage = np.cumsum(counts[::-1]) / pos.size
    j = int(np.searchsorted(coverage, target, side="left"))
    score = distinct[-1 - j]
    previous = coverage[j - 1] if j else 0.0
    fraction = (target - previous) / (coverage[j] - previous)
    above = np.count_nonzero(neg > score)
    tied = np.count_nonzero(neg == score)
    return float((above + fraction * tied) / neg.size)
