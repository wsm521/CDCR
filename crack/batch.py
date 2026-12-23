"""Sequential stages and bounded GPU scheduling, no job preemption."""
import csv, time, os, sys, json, subprocess, hashlib, shutil, signal, tempfile
from pathlib import Path
from collections import Counter
from functools import lru_cache
from .integrity import checksum, completed

PROJECT = Path(__file__).resolve().parents[1]
SUPPORTED = ("cmc", "scseg", "mixer", "unet")
KINDS = os.environ.get("CDCR_BACKBONES", ",".join(SUPPORTED)).split(",")
if not set(KINDS) <= set(SUPPORTED) or len(set(KINDS)) != len(KINDS):
    raise ValueError("CDCR_BACKBONES must list distinct names from " + ", ".join(SUPPORTED))
SOURCES = ["crack500", "deepcrack"]


def digest():
    h = hashlib.sha256()
    paths = [Path("data/index.csv"), Path("run"), Path("requirements.txt")]
    for f in ["vendor", "crack", "baselines"]:
        paths.extend(sorted(Path(f).rglob("*.py")))
    for f in paths:
        h.update(str(f).encode())
        h.update(f.read_bytes())
    # A shifted mask can have the same foreground count as the original.
    with paths[0].open() as f:
        for row in csv.DictReader(f):
            for ext in (".jpg", ".png"):
                path = Path("data/ready") / (row["key"] + ext)
                h.update(checksum(path).encode())
    return h.hexdigest()


def gpu_lines(*opts):
    return subprocess.check_output(
        ["nvidia-smi", *opts, "--format=csv,noheader,nounits"], text=True
    ).splitlines()


@lru_cache(maxsize=8)
def _runtime_uuids(mask, order):
    # CUDA ordinals need not be nvidia-smi indices. Resolve the caller's actual
    # visible devices in a short-lived process before selecting worker UUIDs.
    code = (
        "import torch; "
        "print(*(torch.cuda.get_device_properties(i).uuid "
        "for i in range(torch.cuda.device_count())))"
    )
    return set(subprocess.check_output([sys.executable, "-c", code], text=True).split())


def free(spec):
    busy = {v.strip() for v in gpu_lines("--query-compute-apps=gpu_uuid")}
    cards = {}
    for line in gpu_lines("--query-gpu=index,uuid,memory.free,utilization.gpu"):
        a, u, m, v = [s.strip() for s in line.split(",")]
        cards[a] = (u, m, v)
    allowed = set(cards)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        if not mask.strip() or mask.strip() == "-1":
            raise ValueError("CUDA_VISIBLE_DEVICES disables GPU access")
        visible = _runtime_uuids(mask, os.environ.get("CUDA_DEVICE_ORDER"))
        allowed = {
            i
            for i, (uid, _, _) in cards.items()
            if uid in visible or uid.removeprefix("GPU-") in visible
        }
    requested = allowed if spec == "auto" else set(spec.split(","))
    if not requested or not requested <= allowed:
        raise ValueError(f"Unavailable GPU selection {spec!r}. Visible indices: {sorted(allowed)}")
    return {
        i: u
        for i, (u, memory, usage) in cards.items()
        if i in requested and u not in busy and int(memory) >= 21500 and int(usage) <= 4
    }


def check(stamp):
    names = Counter()
    with open("data/index.csv") as f:
        for r in csv.DictReader(f):
            names[(r["ds"], r["split"])] += 1
            for ext in [".png", ".jpg"]:
                q = Path("data/ready") / (r["key"] + ext)
                if not q.is_file() or q.stat().st_size == 0:
                    raise OSError(q)
    assert names == Counter(
        {
            ("crack500", "train"): 243,
            ("crack500", "val"): 49,
            ("crack500", "test"): 200,
            ("deepcrack", "train"): 229,
            ("deepcrack", "val"): 59,
            ("deepcrack", "test"): 237,
        }
    ), names
    print("Source-level inventory", names)
    print("Source fingerprint", stamp, "free GiB", round(shutil.disk_usage(".").free / 2**30, 1))


def summarize(root):
    results = []
    for path in sorted(root.glob("*_*_*/*/*.json")):
        if path.parent.name not in ["validation", "crack500", "deepcrack"]:
            continue
        r = json.loads(path.read_text())
        for key, m in r["summary"].items():
            results.append(
                dict(
                    job=path.parents[1].name,
                    split=r["split"],
                    dataset=r["dataset"],
                    method=r["mode"],
                    calibration=key,
                    t=r["calibration"][key],
                    **m,
                )
            )
    if results:
        keys = list(dict.fromkeys(k for r in results for k in r))
        tmp = root / "summary.tmp"
        with tmp.open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=keys)
            w.writeheader()
            w.writerows(results)
        tmp.replace(root / "summary.csv")
    return len(results)


def launch(root, stage, spec, seeds):
    tasks = [(d, k, s) for s in seeds for k in KINDS for d in SOURCES]
    if stage == "smoke":
        tasks = [("crack500" if k == "mixer" else "deepcrack", k, 17) for k in KINDS]
    if stage == "reference":
        tasks = [(d, k, 17) for d in SOURCES for k in ["ref_mixer", "ref_scseg"]]

    def verified(task, check_fit=True):
        source, kind, seed = task
        folder = root / ("%s_%s_%d" % task)
        if stage == "test" and check_fit and not completed(folder, "fit", source, kind, seed):
            raise RuntimeError("Complete ./run fit first")
        return completed(folder, stage, source, kind, seed)

    pending = [task for task in tasks if not verified(task)]
    active = {}
    failures = []
    cap = int(os.environ.get("MAX_CARDS", "4")) if stage != "smoke" else 1
    if cap < 1:
        raise ValueError("MAX_CARDS must be positive")
    print(f"{stage}: {len(tasks)} total, {len(pending)} pending, at most {cap} cards", flush=True)
    try:
        while active or pending:
            for a in list(active):
                proc, task, log, handle = active[a]
                rc = proc.poll()
                if rc is None:
                    continue
                handle.close()
                del active[a]
                ok = rc == 0 and verified(task, check_fit=False)
                print(f"GPU {a} finished {task} exit={rc} verified={ok}", flush=True)
                if rc or not ok:
                    print(log.read_text()[-1400:], flush=True)
                    failures.append(task)
            if pending and len(active) < cap:
                avail = free(spec)
                if any(a not in active for a in avail):
                    time.sleep(2)
                    still = free(spec)
                    for a, u in avail.items():
                        if a in active or still.get(a) != u or not pending or len(active) >= cap:
                            continue
                        d, k, s = task = pending.pop(0)
                        log = root / f"{d}_{k}_{s}_{stage}.log"
                        handle = log.open("a")
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=u)
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-B",
                                "-u",
                                "-m",
                                "crack.job",
                                str(root),
                                stage,
                                d,
                                k,
                                str(s),
                            ],
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                            env=env,
                        )
                        active[a] = (proc, task, log, handle)
                        print(f"GPU {a} start {task}, {log}", flush=True)
                elif not active:
                    print("No free card, waiting 45s", flush=True)
                    time.sleep(45)
            if active:
                time.sleep(7)
                for a, (_, _, log, _) in active.items():
                    if log.stat().st_size:
                        print(
                            "GPU", a, log.name, log.read_text().splitlines()[-1][:210], flush=True
                        )
    finally:
        for p, task, log, h in active.values():
            if p.poll() is None:
                p.terminate()
            p.wait()
            h.close()
    if failures:
        raise RuntimeError("Incomplete jobs, inspect logs before resuming: " + str(failures))
    n = summarize(root)
    if not n:
        raise RuntimeError("No metrics to summarize")
    from .report import paired

    print("Paired statistic rows", paired(root), flush=True)
    print(f"{stage} verified {len(tasks)}/{len(tasks)}  {n} metric rows", flush=True)


def main():
    os.chdir(PROJECT)
    mode, spec = sys.argv[1:3]
    if spec != "auto" and not all(i.isdigit() for i in spec.split(",")):
        raise ValueError("auto or comma-separated card indices")
    stamp = digest()
    check(stamp)
    if mode == "plan":
        print("Available cards now", list(free(spec)))
        return
    if mode == "smoke":
        Path("runs").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="smoke_", dir="runs"))
    elif mode == "reference":
        root = Path("runs/reference")
    else:
        root = Path("runs/main")
    root.mkdir(exist_ok=True, parents=True)
    lock = root / "fingerprint"
    if lock.exists() and lock.read_text() != stamp:
        raise RuntimeError("code or data changed; do not mix results in " + str(root))
    if not lock.exists():
        if any(p.is_dir() for p in root.glob("*_*_*")):
            raise RuntimeError(
                f"Missing run fingerprint under {root}. Use a fresh output directory."
            )
        lock.write_text(stamp)
    print("OUTPUT", root, flush=True)
    if shutil.disk_usage(".").free < (10 if mode == "smoke" else 100) * 2**30:
        raise RuntimeError("insufficient storage")
    seeds = [17] if mode != "repeat" else [29, 43]
    for stage in ["fit", "test"] if mode in ["full", "repeat"] else [mode]:
        launch(root, stage, spec, seeds)
    if digest() != stamp:
        raise RuntimeError("Source files or data changed during the run")
    print(mode, "completed", root / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
