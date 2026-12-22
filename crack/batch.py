"""Sequential stages and bounded GPU scheduling, no job preemption."""
import csv, time, os, sys, json, subprocess, hashlib, shutil, signal, tempfile
from pathlib import Path
from collections import Counter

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
    return h.hexdigest()


def gpu_lines(*opts):
    return subprocess.check_output(
        ["nvidia-smi", *opts, "--format=csv,noheader,nounits"], text=True
    ).splitlines()


def free(spec):
    busy = {v.strip() for v in gpu_lines("--query-compute-apps=gpu_uuid")}
    good = {}
    for line in gpu_lines("--query-gpu=index,uuid,memory.free,utilization.gpu"):
        a, u, m, v = [s.strip() for s in line.split(",")]
        if (
            (spec == "auto" or a in spec.split(","))
            and u not in busy
            and int(m) >= 21500
            and int(v) <= 4
        ):
            good[a] = u
    return good


def check():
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
    print(
        "Source fingerprint", digest(), "free GiB", round(shutil.disk_usage(".").free / 2**30, 1)
    )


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
    if stage == "test":
        for d, k, s in tasks:
            if not (root / f"{d}_{k}_{s}/fit_done.json").is_file():
                raise RuntimeError("Complete ./run fit first")
    flag = "fit_done.json" if stage == "fit" else stage + ".json"
    pending = [t for t in tasks if not (root / ("%s_%s_%d" % t) / flag).exists()]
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
                ok = (root / ("%s_%s_%d" % task) / flag).is_file()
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
    n = summarize(root)
    from .report import paired

    print("Paired statistic rows", paired(root), flush=True)
    if failures:
        raise RuntimeError("Failed jobs, inspect logs then resume: " + str(failures))
    for task in tasks:
        assert (root / ("%s_%s_%d" % task) / flag).exists()
    print(f"{stage} verified {len(tasks)}/{len(tasks)}  {n} metric rows", flush=True)


def main():
    os.chdir(PROJECT)
    mode, spec = sys.argv[1:3]
    if spec != "auto" and not all(i.isdigit() for i in spec.split(",")):
        raise ValueError("auto or comma-separated card indices")
    check()
    if mode == "plan":
        print("Available cards now", list(free(spec)))
        return
    stamp = digest()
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
    lock.write_text(stamp)
    print("OUTPUT", root, flush=True)
    if shutil.disk_usage(".").free < (10 if mode == "smoke" else 100) * 2**30:
        raise RuntimeError("insufficient storage")
    seeds = [17] if mode != "repeat" else [29, 43]
    for stage in ["fit", "test"] if mode in ["full", "repeat"] else [mode]:
        launch(root, stage, spec, seeds)
    assert digest() == stamp
    print(mode, "completed", root / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
