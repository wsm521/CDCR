"""Isolated jobs. A finished source model is immutable for validation/test."""
from pathlib import Path
import argparse, time, json
import torch
from .engine import build, train, seed_all, save, cache_logits, fit_head, weight
from .data import subset
from .integrity import completed, stage_files
from .evaluate import evaluate


def launch(root, stage, source, kind, seed):
    smoke = stage == "smoke"
    device = "cuda"
    seed_all(seed)
    dst = root / f"{source}_{kind}_{seed}"
    dst.mkdir(exist_ok=True, parents=True)
    flag = dst / ("fit_done.json" if stage == "fit" else stage + ".json")
    start = time.time()
    tr = subset(source, "train", smoke)
    va = subset(source, "val", smoke)
    splits = {"train": tr, "val": va}
    if stage == "test":
        if not completed(dst, "fit", source, kind, seed, splits):
            raise RuntimeError("Complete ./run fit before testing")
        splits["test"] = subset(source, "test")
    if completed(dst, stage, source, kind, seed, splits):
        return
    target = kind.removeprefix("ref_")
    epochs = 1 if smoke else (30 if source == "crack500" else 50)
    print("stage", stage, source, kind, seed, "training/val", len(tr), len(va), flush=True)
    if kind.startswith("ref_"):
        assert stage == "reference"
        net = build(target, weight(kind, source), device)
    else:
        if stage in ("fit", "smoke"):
            net = build(kind, None, device)
            train(net, tr, va, dst, device, seed, epochs, kind, smoke)
            del net
            torch.cuda.empty_cache()
        assert (dst / "fit.json").exists()
        net = build(kind, dst / "best.pt", device)
    net.eval()
    cache = dst / "maps"
    heads = {"base": None}
    if kind == "mixer":
        if stage in ("fit", "smoke"):
            cache_logits(net, tr, cache, device)
        for mode in ("local", "direction", "full"):
            if stage == "test" and not (dst / (mode + ".pt")).exists():
                raise RuntimeError("missing trained head")
            heads[mode] = fit_head(tr, cache, dst, device, seed, mode, 1 if smoke else 15, smoke)
        heads["inside"] = heads["full"]
        heads["blocked"] = heads["full"]
        for mode in ["tilearea", "area", "hysteresis"]:
            heads[mode] = None
    elif kind == "unet":
        if stage in ("fit", "smoke"):
            cache_logits(net, tr, cache, device)
        if stage == "test" and not (dst / "full.pt").exists():
            raise RuntimeError("missing UNet head")
        heads["full"] = fit_head(tr, cache, dst, device, seed, "full", 1 if smoke else 15, smoke)

    def run_rows(which, rows, is_test=False):
        out = dst / which
        cache_logits(net, rows, cache, device)
        table = {}
        for mode, head in heads.items():
            file = out / (mode + ".json")
            if file.exists():
                table[mode] = json.loads(file.read_text())["calibration"]
                continue
            # Lock the same weights and the same validation threshold for seam ablation.
            if is_test:
                locked = json.loads((dst / "validation" / (mode + ".json")).read_text())[
                    "calibration"
                ]
            elif mode in ("inside", "blocked"):
                locked = table["full"]
            else:
                locked = None
            table[mode] = evaluate(
                mode, head, cache, rows, device, file, locked, topo=(which == source)
            )
        if kind == "mixer" and which in ("validation", source) and source == "crack500":
            folder = dst / "overlap_cache"
            file = out / "overlap.json"
            if not file.exists():
                cache_logits(net, rows, folder, device, stride=256)
                lock = (
                    json.loads((dst / "validation" / "overlap.json").read_text())["calibration"]
                    if is_test
                    else None
                )
                evaluate("overlap", None, folder, rows, device, file, lock, topo=(which == source))

    if stage == "test":
        run_rows(source, splits["test"], True)
    else:
        run_rows("validation", va)
    record = dict(
        stage=stage,
        source=source,
        backbone=kind,
        seed=seed,
        elapsed=time.time() - start,
        max_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in net.parameters()),
        head_parameters=sum(p.numel() for p in heads["full"].parameters())
        if "full" in heads
        else 0,
    )
    record["files"] = stage_files(dst, stage, source, kind, splits)
    save(record, flag)
    print("DONE", record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "stage", "source", "kind"):
        p.add_argument(arg)
    p.add_argument("seed", type=int)
    a = p.parse_args()
    launch(Path(a.root), a.stage, a.source, a.kind, a.seed)
