"""Wait for completed parent jobs and run one inference-only worker at a time."""
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from crack.batch import free
from crack.engine import seed_all, save
from supplement import batch as parent
from supplement.experiment import OLD, SOURCES, SEEDS, read_json, sha, freeze
from supplement.heads import load_head
from .experiment import OUT, ORDER, METHOD, completed, inventory, worker, calibrate
from .report import generate


def protocol():
    source = parent.OUT / "inputs.json"
    if not source.is_file():
        raise RuntimeError("Missing parent input manifest. Run ./run_supplement full first.")
    if read_json(source) != parent.fingerprint():
        raise RuntimeError("Parent input manifest has changed")
    files = sorted(Path("cdcr_hyst").glob("*.py")) + [Path("run_hyst")]
    return dict(
        algorithm="hysteresis(expit(refined(frozen_scores)))",
        connectivity=8,
        low=0.1,
        primary="cdcr_hyst-hysteresis",
        op="validation_dice",
        seeds=list(SEEDS),
        datasets=list(SOURCES),
        source=sha(source),
        files={str(p): sha(p) for p in files},
    )


def list_jobs():
    ready, waiting, finished = [], [], []
    for j in ORDER:
        if completed(*j):
            finished.append(j)
        elif (parent.OUT / parent.name(*j) / "done.json").exists():
            ready.append(j)
        else:
            waiting.append(j)
    return ready, waiting, finished


def choose(spec):
    available = free(spec)
    if not available:
        return None
    time.sleep(2)
    still = free(spec)
    return next(((i, uid) for i, uid in available.items() if still.get(i) == uid), None)


def check(spec):
    print("CDCR + hysteresis, one idle GPU at most. No models trained.", flush=True)
    stamp = protocol()
    if (OUT / "protocol.json").exists() and read_json(OUT / "protocol.json") != stamp:
        raise RuntimeError("CDCR+hysteresis code or input mismatch. Keep old results separate.")
    if OLD.resolve() in OUT.resolve().parents or parent.OUT.resolve() in OUT.resolve().parents:
        raise RuntimeError("Unsafe output directory")
    ready, waiting, finished = list_jobs()
    for job in ready + finished:
        _, _, _, _, va, te = inventory(*job)
        if (
            job in finished
            and read_json(OUT / parent.name(*job) / "source.json") != inventory(*job)[0]
        ):
            raise RuntimeError("Post-run source change")
        print(
            "Verified parent", parent.name(*job), "validation", len(va), "test", len(te), flush=True
        )
    print("Ready", ready, "waiting", waiting, "completed", finished, flush=True)
    if spec != "cpu":
        print("Idle candidates", parent.validate_request(spec), flush=True)
    return stamp


def smoke(spec):
    jobs = [job for job in ORDER if (parent.OUT / parent.name(*job) / "done.json").is_file()]
    if not jobs:
        raise RuntimeError("No completed parent jobs for smoke. Run ./run_supplement full first.")
    if spec == "cpu":
        device = "cpu"
    else:
        card = choose(spec)
        if not card:
            raise RuntimeError("No idle GPU for smoke. Try ./run_hyst smoke cpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = card[1]
        print("Smoke GPU", card[0], flush=True)
        device = "cuda"
    # This consumes only validation logits and labels. Nothing is saved.
    for ds, seed in jobs:
        _, _, folder, _, val, _ = inventory(ds, seed)
        seed_all(seed)
        model = load_head(folder / "full.pt", "full", device)
        q = calibrate(val[:4], folder / "maps", model, device)
        if len(q["keys"]) != 4 or not q["dice_search"]["calibrated"]:
            raise RuntimeError("Validation calibration failed")
        print("Temporary validation check OK", ds, seed, flush=True)
    print("SMOKE OK", device, "validation only, no formal output", flush=True)


def previous_stopped():
    status = parent.OUT / "current"
    if not status.is_file():
        return True
    last = status.read_text(errors="replace").strip().splitlines()
    if last and last[-1].startswith("full exit="):
        return True
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=cdcr_supplement"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        != 0
    )


def schedule(spec):
    def stop(*args):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    while True:
        ready, waiting, finished = list_jobs()
        print(
            time.strftime("%H:%M:%S"),
            f"Completed {len(finished)}/6. Ready {ready}. Waiting {waiting}.",
            flush=True,
        )
        if not ready and not waiting:
            break
        if not ready:
            if previous_stopped():
                # An upstream completion may have arrived between checks.
                if list_jobs()[1] == waiting:
                    raise RuntimeError(
                        "Source jobs missing. Check ./run_supplement status, resume it, then rerun ./run_hyst full auto."
                    )
                continue
            print("Waiting for source jobs. No GPU held.", flush=True)
            time.sleep(45)
            continue
        ds, seed = ready[0]
        if not parent.done(ds, seed):
            raise RuntimeError("Parent not verified")
        card = choose(spec)
        if card is None:
            print("No idle card, waiting 45 s.", flush=True)
            time.sleep(45)
            continue
        idx, uid = card
        print("GPU", idx, "START", ds, seed, time.ctime(), flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid)
        with subprocess.Popen(
            [sys.executable, "-Bu", "-m", "cdcr_hyst.batch", "worker", ds, str(seed)], env=env
        ) as p:
            try:
                code = p.wait()
            except BaseException:
                if p.poll() is None:
                    p.terminate()
                p.wait()
                raise
        if code or not completed(ds, seed):
            raise RuntimeError(f"Failure {ds} seed={seed} exit={code}. Inspect log then resume.")
    report()


def report():
    if not (OUT / "protocol.json").exists() or protocol() != read_json(OUT / "protocol.json"):
        raise RuntimeError("No matching protocol")
    for job in ORDER:
        if not completed(*job) or inventory(*job)[0] != read_json(
            OUT / parent.name(*job) / "source.json"
        ):
            raise RuntimeError("Incomplete job or changed source: " + str(job))
    sizes = generate(OUT, SOURCES, SEEDS)
    if sizes != dict(metrics=96, means=232, contrasts=128, roc_descriptive=24):
        raise RuntimeError(f"Wrong table sizes {sizes}")
    files = [OUT / (n + ".csv") for n in sizes] + [OUT / "overview.txt"]
    save(
        dict(
            tables=sizes, protocol=sha(OUT / "protocol.json"), files={f.name: sha(f) for f in files}
        ),
        OUT / "complete.json",
    )
    print("DONE cdcr_hyst 6/6", sizes, OUT / "overview.txt", flush=True)


def main(action, spec="auto", *more):
    if action == "worker":
        if read_json(OUT / "protocol.json") != protocol():
            raise RuntimeError("Changed experiment")
        return worker(spec, int(more[0]))
    if action == "report":
        return report()
    if action not in ("check", "plan", "full", "smoke"):
        raise ValueError(action)
    stamp = check(spec)
    if action == "smoke":
        return smoke(spec)
    if action == "full":
        if spec == "cpu":
            raise ValueError("Use a GPU for formal evaluation")
        if shutil.disk_usage(".").free < 2**30:
            raise OSError("At least 1 GiB free requested for outputs")
        freeze(OUT / "protocol.json", stamp)
        schedule(spec)


if __name__ == "__main__":
    main(*sys.argv[1:])
