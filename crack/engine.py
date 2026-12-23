"""Training, full-resolution inference and feature caches."""
import hashlib, importlib, json, random, os, time
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from .integrity import checksum, map_receipt
from .data import read, TrainImages, grid, augment, crop_pair, predict, materialize, TILE
from .structure import Refiner, HALO, features, refine_loss, segment_loss


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False))
    os.replace(tmp, path)


def build(model, weights, device):
    return importlib.import_module("baselines." + model).build(weights, device)


def weight(tag, source):
    if tag not in ("ref_mixer", "ref_scseg"):
        return None
    return (
        Path("weights")
        / ("mixer" if tag == "ref_mixer" else "scsegamba")
        / ("checkpoint_" + {"crack500": "Crack500", "deepcrack": "DeepCrack"}[source] + ".pth")
    )


def train(net, train_rows, val_rows, dst, device, seed, epochs, kind, smoke):
    last = dst / "last.pt"
    best = dst / "best.pt"
    stop = dst / "fit.json"
    if stop.exists() and best.exists():
        return
    optim = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-5)
    first = 0
    score = -1.0
    if last.exists():
        q = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(q["model"])
        optim.load_state_dict(q["opt"])
        schedule.load_state_dict(q["schedule"])
        first = q["epoch"]
        score = q["score"]
        del q
    # Fixed native-resolution crops across epochs for model selection.
    validation = TrainImages(val_rows, 177301, 0, 1 if smoke else 2, validation=True)
    val = DataLoader(validation, 1, num_workers=0)
    for ep in range(first, epochs):
        seed_all(seed + ep)
        net.train()
        t = time.time()
        reps = 1 if smoke else (4 if train_rows[0]["ds"] == "crack500" else 2)
        ds = TrainImages(train_rows, seed, ep, reps)
        loader = DataLoader(ds, 1, shuffle=True, num_workers=0)
        optim.zero_grad(set_to_none=True)
        total = 0
        for j, (x, y) in enumerate(loader, 1):
            output = net(x.to(device))
            loss = segment_loss(output, y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("train loss")
            accum = 2
            (loss / (1 if len(loader) % 2 and j == len(loader) else accum)).backward()
            if j % accum == 0 or j == len(loader):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optim.step()
                optim.zero_grad(set_to_none=True)
            total += loss.item()
            if j % 100 == 0:
                print(f"  train {ep+1}/{epochs}  {j}/{len(loader)}  loss {total/j:.4f}", flush=True)
        schedule.step()
        net.eval()
        hit = den = 0
        with torch.inference_mode():
            for x, y in val:
                p = net(x.to(device)).cpu() >= 0
                hit += int((p & y.bool()).sum())
                den += int(p.sum() + y.sum())
        f = 2 * hit / max(1, den)
        if f > score:
            score = f
            save(dict(model=net.state_dict(), epoch=ep + 1, val=f), best)
        print(
            f"{kind} epoch {ep+1}/{epochs}  loss {total/len(loader):.5f}  val_crop_dice {f:.5f}  best {score:.5f}  {time.time()-t:.1f}s",
            flush=True,
        )
        save(
            dict(
                model=net.state_dict(),
                epoch=ep + 1,
                score=score,
                opt=optim.state_dict(),
                schedule=schedule.state_dict(),
            ),
            last,
        )
    save(
        {"epochs": epochs, "selection": "fixed validation crops at p>=0.5", "best_val": score}, stop
    )


def cached(r, cache):
    z = np.load(materialize(r, cache), allow_pickle=False)
    if z.shape != (int(r["h"]), int(r["w"])) or not np.isfinite(z).all():
        raise RuntimeError(r["key"])
    return z.astype("float32", copy=False)


def producer(net, stride):
    """Include learned tensors and buffers, not a mutable checkpoint filename."""
    h = hashlib.sha256()
    name = type(net).__module__ + "." + type(net).__qualname__
    for key, tensor in net.state_dict().items():
        h.update(repr((key, tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return dict(model=name, weights=h.hexdigest(), stride=stride, tile=TILE)


def cache_logits(net, rows, cache, device, stride=TILE):
    if net.training:
        raise ValueError("Use eval() before caching backbone predictions")
    tag = cache / "_producer.json"
    current = producer(net, stride)
    if tag.exists():
        if json.loads(tag.read_text()) != current:
            raise RuntimeError(f"Different model or stride for {cache}. Use a fresh cache.")
    elif any(cache.rglob("*.npy")):
        raise RuntimeError(f"Unverified legacy maps in {cache}. Use a fresh cache.")
    else:
        save(current, tag)
    producer_hash = checksum(tag)
    t = time.time()
    for i, r in enumerate(rows, 1):
        dst = materialize(r, cache)
        receipt = dst.with_suffix(".sha256")
        if dst.is_file() and receipt.is_file():
            if map_receipt(dst, producer_hash, r) != receipt.read_text().strip():
                raise RuntimeError(f"Cached logits have changed: {dst}")
        else:
            dst.parent.mkdir(exist_ok=True, parents=True)
            z = predict(net, read(r)[0], device, stride)
            tmp = dst.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f, z, allow_pickle=False)
            tmp.replace(dst)
            tmp.write_text(map_receipt(dst, producer_hash, r) + "\n")
            tmp.replace(receipt)
        if i == 1 or not i % 25 or i == len(rows):
            print(
                f"{cache.name} {r['ds']} {r['split']} logits {i}/{len(rows)}  {time.time()-t:.1f}s",
                flush=True,
            )


@torch.inference_mode()
def refined(z, head, device, inside=False, blocked=False):
    if head is None:
        return z
    h, w = z.shape
    H, W, dy, dx = grid(h, w)
    out = np.empty_like(z)
    if blocked:
        # Compute only the four directional channels without neighbouring
        # tiles. The local features and convolutions keep their full halo.
        dirs = np.empty((4, h, w), np.float32)
        for yy in range(-dy, h, TILE):
            for xx in range(-dx, w, TILE):
                a, b = max(0, yy), max(0, xx)
                x1, y1 = min(w, xx + TILE), min(h, yy + TILE)
                cut = torch.from_numpy(z[a:y1, b:x1])[None, None].to(device)
                dirs[:, a:y1, b:x1] = features(cut, "full")[0, 4:].cpu().numpy()
    for a in range(-dy, h, TILE):
        for b in range(-dx, w, TILE):
            y, x = max(a, 0), max(b, 0)
            u, v = min(h, a + TILE), min(w, b + TILE)
            margin = 0 if inside else HALO
            t, l = max(y - margin, 0), max(x - margin, 0)
            p = z[t : u + margin, l : v + margin]
            inputs = torch.from_numpy(p)[None, None].to(device)
            if blocked:
                local = features(inputs, "local")[:, :4]
                d = torch.from_numpy(dirs[:, t : u + margin, l : v + margin])[None].to(device)
                val = (inputs + 6 * torch.tanh(head.net(torch.cat([local, d], 1)) / 6))[0, 0]
            else:
                val = head(inputs)[0, 0]
            out[y:u, x:v] = val[y - t : u - t, x - l : v - l].cpu().numpy()
    return out


def fit_head(rows, cache, dst, device, seed, mode, epochs, smoke=False):
    seed_all(seed)
    model = Refiner(mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    fin = dst / (mode + ".pt")
    last = dst / (mode + "_last.pt")
    if fin.exists():
        model.load_state_dict(torch.load(fin, map_location="cpu", weights_only=True)["model"])
        return model.eval()
    start = 0
    if last.exists():
        q = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(q["model"])
        opt.load_state_dict(q["opt"])
        start = q["epoch"]
    # Matched sampling for all heads. Oversample grid lines in half of the crops.
    for ep in range(start, epochs):
        rng = np.random.default_rng(seed + ep)
        loss_sum = 0.0
        t = time.time()
        for i, j in enumerate(rng.permutation(len(rows)), 1):
            r = rows[j]
            assert r["split"] == "train"
            z, y = cached(r, cache), read(r, True)
            h, w = z.shape
            pairs = []
            for rep in range(2):
                if not rep and min(h, w) >= 256 and max(h, w) > TILE:
                    H, W, dy, dx = grid(h, w)
                    ys = list(range(TILE - dy, h, TILE))
                    xs = list(range(TILE - dx, w, TILE))
                    yy, xx = rng.integers(h), rng.integers(w)
                    if ys and (not xs or rng.random() < 0.5):
                        yy = rng.choice(ys)
                    else:
                        xx = rng.choice(xs)
                    a = int(np.clip(yy - 128, 0, h - 256))
                    b = int(np.clip(xx - 128, 0, w - 256))
                    p, m = z[a : a + 256, b : b + 256], y[a : a + 256, b : b + 256]
                else:
                    p, m = crop_pair(z, y, rng, 256)
                pairs.append(augment(p, m, rng))
            x, target = [
                torch.from_numpy(np.stack(q)).float()[:, None].to(device) for q in zip(*pairs)
            ]
            loss = refine_loss(model(x), target, mode)
            if not torch.isfinite(loss):
                raise FloatingPointError("head loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item()
        print(
            f"{mode} epoch {ep+1}/{epochs}  train {loss_sum/len(rows):.5f}  {time.time()-t:.1f}s",
            flush=True,
        )
        save(dict(epoch=ep + 1, model=model.state_dict(), opt=opt.state_dict()), last)
    save(dict(model=model.state_dict(), epoch=epochs), fin)
    return model.eval()
