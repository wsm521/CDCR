"""Content checks for saved maps and resumable stages. No model or GPU imports."""
import hashlib
import json
from pathlib import Path


def checksum(path):
    # Same-size edits on a coarse-timestamp filesystem can share all stat fields.
    # Read the bytes on every verification, including rechecks in one process.
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        if not stream.tell():
            raise ValueError(f"Empty artifact: {path}")
    return h.hexdigest()


def map_receipt(path, producer_hash, row):
    """Bind a map to its model, stride, source image and key."""
    identity = [producer_hash, row["key"], row.get("rgb"), checksum(path)]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def map_digest(folder, rows):
    """Check every map needed by this partition, including its content receipt."""
    h = hashlib.sha256()
    tag = checksum(folder / "_producer.json")
    h.update(tag.encode())
    for row in rows:
        path = folder / (row["key"] + ".npy")
        value = map_receipt(path, tag, row)
        if value != path.with_suffix(".sha256").read_text().strip():
            raise RuntimeError(f"Cached logits have changed: {path}")
        h.update(row["key"].encode())
        h.update(value.encode())
    return h.hexdigest()


def stage_files(dst, stage, source, kind, splits):
    """Collect the complete expected inventory, independent of the completion marker."""
    test = stage == "test"
    split = "test" if test else "val"
    output = dst / (source if test else "validation")
    keys = [r["key"] for r in splits[split]]
    files = []
    if test:
        files.append(dst / "fit_done.json")
    elif stage != "reference":
        files.extend([dst / "fit.json", dst / "best.pt"])
    heads = {"mixer": ("local", "direction", "full"), "unet": ("full",)}.get(kind, ())
    modes = ["base", *heads]
    if not test:
        files.extend(dst / (mode + ".pt") for mode in heads)
    if kind == "mixer":
        modes.extend(["inside", "blocked", "tilearea", "area", "hysteresis"])
        if source == "crack500":
            modes.append("overlap")

    if {f.stem for f in output.glob("*.json")} != set(modes):
        raise RuntimeError(f"Missing or unexpected prediction records: {output}")
    cuts = {}
    for mode in modes:
        path = output / (mode + ".json")
        result = json.loads(path.read_text())
        cuts[mode] = result["calibration"]
        if (
            (result["dataset"], result["split"], result["mode"]) != (source, split, mode)
            or not keys
            or [r["key"] for r in result["rows"]] != keys
            or result["summary"]["threshold"]["n"] != len(keys)
            or not cuts[mode]["calibrated"]
        ):
            raise RuntimeError(f"Inconsistent prediction records: {path}")
        if test:
            val = json.loads((dst / "validation" / path.name).read_text())
            if cuts[mode] != val["calibration"]:
                raise RuntimeError(f"Test cutoff differs from validation: {path}")
        if mode in ("inside", "blocked") and cuts[mode] != cuts["full"]:
            raise RuntimeError(f"Intervention cutoff changed: {path}")
        files.append(path)

    hashes = {str(f.relative_to(dst)): checksum(f) for f in files}
    inputs = splits["train"] + splits[split] if heads and not test else splits[split]
    hashes["maps"] = map_digest(dst / "maps", inputs)
    if "overlap" in modes:
        hashes["overlap_cache"] = map_digest(dst / "overlap_cache", splits[split])
    return hashes


def completed(dst, stage, source, kind, seed, splits=None):
    """Missing marker means unfinished. Invalid markers must never count as success."""
    marker = dst / ("fit_done.json" if stage == "fit" else stage + ".json")
    if not marker.exists():
        return False
    if splits is None:
        from .data import subset

        phases = ("test",) if stage == "test" else ("train", "val")
        splits = {s: subset(source, s, stage == "smoke") for s in phases}
    try:
        data = json.loads(marker.read_text())
        if (data["stage"], data["source"], data["backbone"], data["seed"]) != (
            stage,
            source,
            kind,
            seed,
        ) or data["files"] != stage_files(dst, stage, source, kind, splits):
            raise ValueError("unexpected metadata or changed files")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Invalid completed job at {marker}: {exc}") from exc
    return True
