"""Bounded scheduler for the two source datasets and three paired seeds."""
import hashlib
from itertools import combinations
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import scipy
import torch

from crack.batch import digest, free, gpu_lines
from crack.data import materialize, subset
from crack.engine import build, cache_logits, save, seed_all, train
from .experiment import (
    OLD,
    OUT,
    ORIGINAL,
    SOURCES,
    SEEDS,
    MODES,
    calibrate,
    fit_head,
    load_head,
    read_json,
    freeze,
    run_job,
    sha,
)
from .summary import summarize

# Prioritize the two long new CRACK500 fits and the two inexpensive seed-17 jobs.
JOBS = [
    ("crack500", 29),
    ("crack500", 43),
    ("crack500", 17),
    ("deepcrack", 17),
    ("deepcrack", 29),
    ("deepcrack", 43),
]
SIZES = {"crack500": (243, 49, 200), "deepcrack": (229, 59, 237)}
PHASES = ("train", "val", "test")


def name(ds, seed):
    return f"{ds}_mixer_{seed}"


def get_splits(ds):
    splits = tuple(subset(ds, s) for s in PHASES)
    if tuple(map(len, splits)) != SIZES[ds]:
        raise RuntimeError(f"Unexpected partition sizes for {ds}")
    for part, rows in zip(PHASES, splits):
        if len({r["key"] for r in rows}) != len(rows):
            raise ValueError("duplicate image keys")
        if any(not re.fullmatch(ds + "/" + part + "/[^/]+", r["key"]) for r in rows):
            raise ValueError("wrong source split")
    for rows, other in combinations(splits, 2):

        def groups(part):
            stems = [Path(r["key"]).name for r in part]
            return {re.sub(r"-\d+$", "", x) for x in stems} if ds == "deepcrack" else set(stems)

        if groups(rows) & groups(other) or {r["rgb"] for r in rows} & {r["rgb"] for r in other}:
            raise ValueError("source overlap")
    return splits


def fingerprint():
    old = digest()
    # Bind ablations to this checkout's main run and prepared data.
    stamp = OLD / "fingerprint"
    if not stamp.is_file() or stamp.read_text().strip() != old:
        raise RuntimeError(
            "Missing or mismatched main run. Complete ./run full with this code and data first."
        )
    files = [Path("run_supplement"), *sorted(Path("supplement").glob("*.py"))]
    manifest = dict(
        v1=old,
        versions=[
            sys.version,
            str(torch.__version__),
            np.__version__,
            cv2.__version__,
            scipy.__version__,
        ],
        code={str(f): sha(f) for f in files},
    )
    for ds in SOURCES:
        src = OLD / name(ds, 17)
        record = read_json(src / "fit_done.json")
        if (record["source"], record["seed"], record["backbone"]) != (ds, 17, "mixer"):
            raise RuntimeError(f"Wrong original experiment at {src}")
        inventory = hashlib.sha256()
        for rows in get_splits(ds):
            for r in rows:
                for f in (
                    materialize(r, src / "maps"),
                    *(Path("data/ready") / (r["key"] + ext) for ext in (".png", ".jpg")),
                ):
                    s = f.stat()
                    if s.st_size == 0:
                        raise ValueError(f"Empty source {f}")
                    inventory.update(f"{f} {s.st_size} {s.st_mtime_ns}\n".encode())
        artifacts = [
            src / n
            for n in (
                "best.pt",
                "local.pt",
                "full.pt",
                "direction.pt",
                "test.json",
                "fit_done.json",
            )
        ]
        artifacts += [src / k / (m + ".json") for k in ("validation", ds) for m in ORIGINAL]
        manifest[ds] = dict(
            inventory=inventory.hexdigest(), sha256={str(p): sha(p) for p in artifacts}
        )
    return manifest


def files_for_job(dst, seed):
    out = [dst / n for n in ("weights.json", "locked.json", "local_bfps.pt")]
    if seed != 17:
        out.extend(
            dst / n
            for n in ("backbone.json", "best.pt", "fit.json", "local.pt", "full.pt", "direction.pt")
        )
    out.extend(dst / k / (m + ".json") for k in ("validation", "test") for m in MODES)
    return {str(f.relative_to(dst)): sha(f) for f in out}


def done(ds, seed):
    dst = OUT / name(ds, seed)
    marker = dst / "done.json"
    if not marker.exists():
        return False
    data = read_json(marker)
    if (
        data["job"] != dst.name
        or data["manifest"] != sha(OUT / "inputs.json")
        or data["files"] != files_for_job(dst, seed)
    ):
        raise RuntimeError(f"Changed files in {dst}. Refusing to mix completed experiments.")
    return True


def worker(ds, seed):
    if (ds, seed) not in JOBS or not (OUT / "inputs.json").is_file():
        raise ValueError("Use ./run_supplement full auto")
    inputs = read_json(OUT / "inputs.json")
    if inputs != fingerprint():
        raise RuntimeError("Original inputs or protocol changed")
    if done(ds, seed):
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible GPU")
    dst = OUT / name(ds, seed)
    start = time.monotonic()
    run_job(dst, ds, seed, get_splits(ds), "cuda")
    if fingerprint() != inputs:
        raise RuntimeError("Inputs changed while running")
    record = dict(
        job=dst.name,
        gpu=torch.cuda.get_device_name(),
        manifest=sha(OUT / "inputs.json"),
        files=files_for_job(dst, seed),
        elapsed_this_attempt_s=round(time.monotonic() - start, 1),
    )
    save(record, dst / "done.json")
    print("VERIFIED", dst.name, flush=True)


def validate_request(spec):
    ids = {v.strip() for v in gpu_lines("--query-gpu=index")}
    if not ids or (spec != "auto" and not set(spec.split(",")) <= ids):
        raise ValueError(f"Unknown GPU list {spec!r}, available IDs: {sorted(ids)}")
    return list(free(spec))


def schedule(pending, spec, cap):
    running, failed = {}, []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        while pending or running:
            for i, (proc, job, path, handle) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                handle.close()
                del running[i]
                ok = rc == 0 and done(*job)
                print(f"GPU {i} {path.stem} exit={rc} verified={ok}", flush=True)
                if not ok:
                    print(path.read_text(errors="replace")[-1600:], flush=True)
                    failed.append(path.stem)
            if pending and len(running) < cap:
                first = free(spec)
                if first.keys() - running.keys():
                    time.sleep(2)
                    second = free(spec)
                    for i, uid in first.items():
                        if len(running) >= cap or not pending:
                            break
                        if i in running or second.get(i) != uid:
                            continue
                        ds, seed = job = pending.pop(0)
                        path = OUT / "logs" / (name(ds, seed) + ".log")
                        handle = path.open("a")
                        print("START", name(ds, seed), time.ctime(), file=handle, flush=True)
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-Bu",
                                "-m",
                                "supplement.batch",
                                "worker",
                                ds,
                                str(seed),
                            ],
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uid),
                        )
                        running[i] = (proc, job, path, handle)
                        print(f"GPU {i} START {path.stem}  log={path}", flush=True)
                elif not running:
                    print("No idle GPU, checking again in 45 s", flush=True)
                    time.sleep(45)
            if running:
                time.sleep(10)
                for i, (_, job, path, _) in running.items():
                    with path.open("rb") as f:
                        f.seek(max(0, path.stat().st_size - 1024))
                        line = f.read().decode(errors="replace").splitlines()[-1]
                    print(time.strftime("%H:%M:%S"), "GPU", i, path.stem, line[:180], flush=True)
    finally:
        for proc, job, path, handle in running.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            handle.close()
    if failed:
        raise RuntimeError(f"Failed jobs {failed}. See {OUT}/logs. Resume with the same command.")


def report():
    if read_json(OUT / "inputs.json") != fingerprint() or not all(done(*j) for j in JOBS):
        raise RuntimeError("Incomplete or changed experiment. Resume full first.")
    sizes = summarize(OUT)
    expected = dict(metrics=192, means=464, contrasts=168, coverage=192, roc_descriptive=48)
    if sizes != expected:
        raise RuntimeError(f"Wrong summary dimensions {sizes} vs {expected}")
    files = [OUT / (n + ".csv") for n in sizes] + [OUT / "overview.txt"]
    save(
        dict(
            tables=sizes,
            sha256={p.name: sha(p) for p in files},
            inputs=sha(OUT / "inputs.json"),
            jobs=[name(*j) for j in JOBS],
        ),
        OUT / "complete.json",
    )
    print("DONE supplement 6/6", sizes, "->", OUT / "overview.txt", flush=True)


def smoke(spec):
    # Never use test masks or test predictions for the real-data smoke test.
    if spec == "cpu":
        device = "cpu"
    else:
        first = free(spec)
        time.sleep(2)
        second = free(spec)
        uid = next((u for i, u in first.items() if second.get(i) == u), None)
        if uid is None:
            raise RuntimeError("No idle GPU. Try ./run_supplement smoke cpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = uid
        device = "cuda"
    with tempfile.TemporaryDirectory(prefix="cdcr-check-") as tmp:
        root = Path(tmp)
        ds = "deepcrack"
        tr, val = subset(ds, "train")[:2], subset(ds, "val")[:4]
        orig = OLD / name(ds, 17)
        seed_all(29)
        if device == "cuda":
            print("GPU smoke, temporary backbone. No paper results.", flush=True)
            model = build("mixer", None, device)
            train(model, tr, val, root, device, 29, 1, "mixer", True)
            net = build("mixer", root / "best.pt", device)
            cache_logits(net, val[:1], root / "maps", device)
        extra = fit_head(tr, orig / "maps", root, device, 17, "local_bfps", epochs=1)
        heads = {
            m: load_head(orig / (m + ".pt"), m, device) for m in ("local", "full", "direction")
        }
        heads.update(local_bfps=extra, blocked=heads["full"])
        cuts = {}
        for mode in MODES:
            rec = calibrate(
                val,
                orig / "maps",
                mode,
                heads.get(mode),
                device,
                cuts.get("full") if mode == "blocked" else None,
            )
            cuts[mode] = rec["calibration"]
        if cuts["full"] != cuts["blocked"]:
            raise RuntimeError("wrong intervention thresholds")
    print("SMOKE OK", device, "train/val only, temporary outputs removed", flush=True)


def main(stage, spec="auto", *args):
    if stage == "worker":
        return worker(spec, int(args[0]))
    if stage == "report":
        return report()
    if stage not in ("plan", "check", "smoke", "full"):
        raise ValueError(stage)
    stamp = fingerprint()
    if (OUT / "inputs.json").exists() and read_json(OUT / "inputs.json") != stamp:
        raise RuntimeError("Existing supplement uses different inputs or code")
    print(
        "V1 input fingerprint OK. 492 CRACK500 + 525 DeepCrack source images and cached maps.",
        flush=True,
    )
    if stage == "smoke":
        return smoke(spec)
    cap = int(os.environ.get("MAX_CARDS", "4"))
    if not 1 <= cap <= 4:
        raise ValueError("MAX_CARDS must be 1 to 4")
    pending = [t for t in JOBS if not done(*t)]
    space = shutil.disk_usage(".").free / 2**30
    print(f"GPU limit {cap}, currently idle {validate_request(spec)}, disk {space:.1f} GiB free")
    print("Pending", len(pending), "of", len(JOBS), [name(*j) for j in pending], flush=True)
    if stage != "full":
        return
    if pending and space < 21:
        raise RuntimeError("Less than 21 GiB free for supplement outputs")
    (OUT / "logs").mkdir(exist_ok=True, parents=True)
    freeze(OUT / "inputs.json", stamp)
    schedule(pending, spec, cap)
    report()


if __name__ == "__main__":
    main(*sys.argv[1:])
