"""Time backbone, refinement and overlap inference, one idle GPU, no optimization or stored test images."""
from pathlib import Path
import json, time, os, statistics, random
from crack.batch import free, digest
import numpy as np
import torch
from crack.engine import seed_all, build, refined
from crack.structure import Refiner
from crack.data import predict, subset, read

root = Path("runs/main")
assert (root / "fingerprint").read_text().strip() == digest()
spec = os.environ.get("CDCR_GPU", "auto")
avail = free(spec)
time.sleep(2)
other = free(spec)
gpu = next((uid for number, uid in avail.items() if other.get(number) == uid), None)
if gpu is None:
    raise RuntimeError("No idle GPU available for this request")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu
seed_all(17)
job = root / "crack500_mixer_17"
device = "cuda"
net = build("mixer", job / "best.pt", device).eval()
head = Refiner("full")
head.load_state_dict(torch.load(job / "full.pt", map_location="cpu", weights_only=True)["model"])
head = head.to(device).eval()
rows = [r for r in subset("crack500", "val") if r["h"] == "1440" and r["w"] == "2560"][:12]
assert len(rows) == 12
rng = random.Random(17)
results = []
for i, r in enumerate([rows[0], *rows]):
    im = read(r)[0]
    modes = ["base", "full", "hann"]
    if i:
        rng.shuffle(modes)
    for mode in modes:
        torch.cuda.synchronize()
        start = time.perf_counter()
        p = predict(net, im, device, 256 if mode == "hann" else 512)
        if mode == "full":
            p = refined(p, head, device)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        if i:
            results.append(dict(key=r["key"], mode=mode, ms=ms))
    print(i, "done", flush=True)
data = dict(
    gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), rows=results, median={}
)
for mode in modes:
    a = [q["ms"] for q in results if q["mode"] == mode]
    data["median"][mode] = statistics.median(a)
    print(mode, np.percentile(a, [25, 50, 75]), flush=True)
(root / "profile.json").write_text(json.dumps(data, indent=1))
