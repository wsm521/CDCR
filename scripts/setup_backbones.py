#!/usr/bin/env python3
"""Fetch verified upstream model sources and adapt them for the CDCR baselines.

Run without arguments for all three, or select mixer, scseg and/or cmc.
The latter two share MixerCSeg's scan implementation. No weights are fetched.
"""

import argparse
import hashlib
import io
import tarfile
import tempfile
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
import textwrap
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
PINS = {
    "mixer": ("spiderforest/MixerCSeg", "7ad3fd6fd0e9bc60d1eb9c3b50292d876485dd1d"),
    "scseg": ("Karl1109/SCSegamba", "cc74c4606f03bc308b1ef1c07ef6229f9123c519"),
    "cmc": ("DJ-hjk/CMCNet", "535b02d0c04d695522feb41525e1c5417922806c"),
}
ARCHIVES = {
    "mixer": "7e2804988970a5216519d6638f773d12f1def1ded964efc3b66978250e36dd48",
    "scseg": "d0d1f93fd9a99a005e89f36913194d356f731bfe9e1362588f9097e2b5027b4b",
}
# Download only the necessary CMC-Net source files. Its archive includes images.
CMC_FILES = {
    "src/CNN.py": "be3420c8ef16e28095b6f39e50cee6ce31c6ba377fdfdf96d6bc361ac15ffec3",
    "src/Decoder_Mamba.py": "e784508c8632c092dcdc15193658d4b120449567075c78c5e3fb3f73f3b9ddb3",
    "src/Doconv.py": "2498b1add1ebfd3316a9438495baac9860fdf6cb5d7e648240e13412cf51b2ef",
    "src/EEM.py": "da643b8f0cf935d0342eff6b4378bf243959b6dd8fbaa2da3f33763b526923e1",
    "src/Fusion.py": "37a436848b7aa87922f036d5289535805bcdcb8d3c781887810fc86a13206fa1",
    "src/HWD.py": "19f0d3af6abd11d78f61e41f58bc03441fccc274169175633da43288eee32905",
    "src/Net.py": "bb36a78ae0004ae16ad55bf6d1f1d72330ced39e29b88d63faf4778d8c1218e1",
    "src/SwinUMamba.py": "1bd241677173cd9b3b2daf13f1b0a9b2e6ffa01f595502b21101c497b1675c66",
    "src/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}
SAVSS = "mmcls/SAVSS_dev/models"
MODEL_FILES = {
    "mixer": (
        "models/__init__.py", "models/utils.py",
        "models/decoder/__init__.py", "models/decoder/SRF.py",
        "models/encoder/__init__.py", "models/encoder/vss_block.py",
        "models/layers/__init__.py", "models/layers/hog_edge.py",
        "models/segmentor/__init__.py", "models/segmentor/MixerCSeg.py",
        "VMamba/models/__init__.py", "VMamba/models/utils.py",
        "VMamba/models/csm_triton.py", "VMamba/models/csms6s.py", "VMamba/models/vmamba.py",
    ),
    "scseg": (
        "models/__init__.py", "models/decoder.py", "models/MFS.py",
        "models/PAF.py", "models/GBC.py", "models/DySample.py",
        f"{SAVSS}/SAVSS/SAVSS.py", f"{SAVSS}/SAVSS/SAVSS_layer.py",
        f"{SAVSS}/modules/patch_embed.py",
    ),
}


def download(url, expected):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            break
        except (HTTPError, URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return data


def sources(key):
    repo, revision = PINS[key]
    if key == "cmc":
        base = f"https://raw.githubusercontent.com/{repo}/{revision}"
        return {path: download(f"{base}/{path}", digest).decode()
                for path, digest in CMC_FILES.items()}

    url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
    data = download(url, ARCHIVES[key])
    prefix = f"{repo.split('/')[-1]}-{revision}"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        return {path: archive.extractfile(f"{prefix}/{path}").read().decode()
                for path in (*MODEL_FILES[key], "LICENSE")}


def edit(source, *changes):
    """Replace inclusive, one-based line ranges in a hash-verified upstream file.

    A range (n, n-1) inserts before line n. Apply edits in reverse to preserve
    upstream line numbers and avoid embedding removed third-party code.
    """
    lines = source.splitlines()
    for start, end, new in reversed(changes):
        lines[start - 1:end] = new.splitlines()
    return "\n".join(lines) + "\n"


def adapt_mixer(files):
    # Triton's decorator and CUDA context both require guards on CPU.
    path = "VMamba/models/csm_triton.py"
    kernel = "\n".join(files[path].splitlines()[277:400])
    files[path] = edit(
        files[path],
        (1, 0, "from contextlib import nullcontext"),
        (11, 11, ""),
        (278, 400, "if WITH_TRITON:\n" + textwrap.indent(kernel, "    ")),
        (506, 506, "    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():"),
        (516, 516, "    with torch.cuda.device(y.device) if y.is_cuda else nullcontext():"),
    )
    path = "VMamba/models/csms6s.py"
    files[path] = edit(
        files[path].replace("except ImportError:", "except (ImportError, OSError):"),
        (3, 3, "from functools import partial"),
        (14, 15, ""),
        (18, 17, "    WITH_SELECTIVESCAN_CORE = True"),
        (73, 72, PARALLEL_SCAN),
        (75, 75, "    @_custom_fwd"),
        (99, 99, "    @_custom_bwd"),
        (134, 136, SCAN_DISPATCH),
    )
    path = "VMamba/models/vmamba.py"
    files[path] = edit(
        files[path],
        (13, 14, "from torch.nn.init import trunc_normal_"),
        (19, 19, ""),
        (25, 39, "from .csm_triton import cross_scan_fn, cross_merge_fn\n"
                 "from .csms6s import selective_scan_fn, selective_scan_flop_jit"),
        (545, 546, "                batch_idx = torch.arange(B, device=ys.device)[:, None, None]\n"
                   "                token_idx = torch.arange(L, device=ys.device)[None, :, None]"),
        (999, 998, "        from .mamba2.ssd_minimal import selective_scan_chunk_fn"),
        (1163, 1163, "        if drop_path:\n"
                     "            from timm.models.layers import DropPath\n"
                     "            self.drop_path = DropPath(drop_path)\n"
                     "        else:\n"
                     "            self.drop_path = nn.Identity()"),
        (1472, 1471, "        from fvcore.nn import flop_count, parameter_count"),
    )
    # Expose the HoG bin count used by the adapter and vectorize cell histograms.
    path = "models/encoder/vss_block.py"
    files[path] = edit(
        files[path].replace("state_dim=64):", "state_dim=64, nbins=36):"),
        (1, 4, "from torch.nn.init import trunc_normal_"),
        (7, 8, ""),
        (11, 14, "from ..utils import LayerNorm2D, Stem, PatchMerging\n"
                 "from ..layers import HoGEdgeGateConv\n"
                 "from ...VMamba.models.vmamba import TransMixer"),
        (28, 28, "                            nbins=nbins"),
        (46, 45, "                 nbins=36,"),
        (62, 62, "                      state_dim=state_dim[i_layer], nbins=nbins)"),
        (88, 87, "        from mmseg.utils import get_root_logger\n"
                 "        from mmcv.runner import _load_checkpoint"),
    )
    path = "models/segmentor/MixerCSeg.py"
    files[path] = edit(files[path].replace("from models.", "from .."),
                       (65, 64, '        nbins=getattr(args, "nbins", 36),'))
    path = "models/__init__.py"
    files[path] = files[path].replace("from models.", "from .")
    path = "models/layers/hog_edge.py"
    files[path] = edit(files[path], (146, 152, HOG_HISTOGRAM))
    path = "models/utils.py"
    files[path] = edit(files[path], (3, 3, SE_GATE))


def adapt_scseg(files):
    # Use torch.nn in place of the standalone MMCV registry and training stack.
    for path in ("models/MFS.py", "models/PAF.py", "models/decoder.py"):
        files[path] = files[path].replace("from models.", "from .").replace("from mmcls.", "from ..mmcls.")
    path = "models/DySample.py"
    files[path] = (files[path].replace(".view(", ".reshape(")
                   .replace("meshgrid([h, h])", 'meshgrid([h, h], indexing="ij")')
                   .replace("meshgrid([coords_w, coords_h])", 'meshgrid([coords_w, coords_h], indexing="ij")'))
    path = f"{SAVSS}/SAVSS/SAVSS.py"
    files[path] = edit(
        files[path],
        (12, 24, "from torch.nn import ModuleList, Module as BaseBackbone\n"
                 "from torch.nn.init import trunc_normal_\n"
                 "from torch.nn.modules.utils import _pair as to_2tuple\n"
                 "from .....models.compat import build_norm_layer, resize_pos_embed\n"
                 "from .....models.GBC import BottConv\n"
                 "from ..modules.patch_embed import ConvPatchEmbed\n"
                 "from .SAVSS_layer import SAVSS_Layer\n\n"),
        (70, 70, "        super().__init__()\n        self.init_cfg = init_cfg"),
        (175, 175, ""),
    )
    path = f"{SAVSS}/SAVSS/SAVSS_layer.py"
    files[path] = edit(
        files[path],
        (11, 16, "from torch.nn.init import trunc_normal_\n"
                 "from .....models.compat import DropPath, selective_scan_fn\n"
                 "from .....models.GBC import GBC, BottConv\n"
                 "from .....models.PAF import PAF"),
        (268, 268, "            self.norm = nn.RMSNorm(embed_dims)"),
        (288, 288, "        self.drop_path = DropPath(drop_path_rate)"),
    )
    path = f"{SAVSS}/modules/patch_embed.py"
    files[path] = edit(
        files[path],
        (6, 9, "from torch.nn.modules.utils import _pair as to_2tuple\n"
               "from .....models.compat import AdaptivePadding, build_norm_layer\n"
               "BaseModule = torch.nn.Module"),
        (53, 53, "        super().__init__()"),
    )
    files["models/compat.py"] = SCSEG_OPS


def adapt_cmc(files):
    for path in files:
        files[path] = files[path].replace("from src.", "from .")
    path = "src/Doconv.py"
    files[path] = files[path].replace("torch._jit_internal", "typing")
    path = "src/HWD.py"
    files[path] = edit(files[path], (3, 3, "from .compat import HaarDWT"),
                       (9, 9, "        self.wt = HaarDWT()"))
    path = "src/EEM.py"
    files[path] = edit(files[path], (24, 26, MEMBERSHIP))
    imports = "from torch.nn.init import trunc_normal_\nfrom .compat import DropPath, selective_scan_fn"
    path = "src/Decoder_Mamba.py"
    files[path] = edit(files[path], (13, 21, imports))
    # Net_final uses the four feature scales, without the extra pool or MONAI decoder.
    path = "src/SwinUMamba.py"
    files[path] = edit(
        files[path],
        (13, 20, imports),
        (398, 398, "            if i_layer < self.num_layers - 1:"),
        (443, 448, ""),
        (481, 602, ""),
        (605, 683, "        return self.vssm_encoder(self.stem(x_in))"),
    )
    files["src/compat.py"] = CMC_OPS


def install(key):
    repo, revision = PINS[key]
    target = VENDOR / repo.split("/")[-1]
    marker = ".cdcr-revision"
    if target.exists():
        if (target / marker).is_file() and (target / marker).read_text().strip() == revision:
            print(f"{repo} already installed at {revision}")
            return
        raise FileExistsError(f"Move the existing {target} aside before installing {repo}.")

    print(f"Fetching {repo} at {revision}", flush=True)
    files = sources(key)
    upstream = files.copy()
    {"mixer": adapt_mixer, "scseg": adapt_scseg, "cmc": adapt_cmc}[key](files)
    VENDOR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=VENDOR) as tmp:
        stage = Path(tmp) / target.name
        for name, source in files.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".py":
                if name in upstream and source != upstream[name]:
                    source = "# Modified for CDCR. See scripts/setup_backbones.py.\n" + source
                compile(source, name, "exec")
            path.write_text(source, encoding="utf-8")
        (stage / marker).write_text(revision + "\n")
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", metavar="MODEL", help="mixer, scseg or cmc")
    requested = parser.parse_args().models or list(PINS)
    for key in requested:
        if key not in PINS:
            parser.error(f"Unknown backbone {key!r}. Choose from {', '.join(PINS)}.")
    for key in dict.fromkeys(["mixer", *requested]):
        install(key)


# CDCR's PyTorch operators and small replacement blocks for the pinned backbones.
PARALLEL_SCAN = '''def _affine_scan(a, b):
    """Inclusive x[t] = a[t] * x[t-1] + b[t], x[-1] = 0, time on the last axis."""
    if a.size(-1) == 1:
        return b
    if a.size(-1) % 2:
        x = _affine_scan(a[..., :-1], b[..., :-1])
        return torch.cat((x, a[..., -1:] * x[..., -1:] + b[..., -1:]), -1)
    # Compose adjacent pairs, then recover even positions from preceding odd ones.
    a0, a1 = a[..., ::2], a[..., 1::2]
    b0, b1 = b[..., ::2], b[..., 1::2]
    odd = _affine_scan(a1 * a0, a1 * b0 + b1)
    even = torch.cat((b0[..., :1], a0[..., 1:] * odd[..., :-1] + b0[..., 1:]), -1)
    return torch.stack((even, odd), dim=-1).flatten(-2)


def selective_scan_parallel(u, delta, A, B, C, D, delta_bias, delta_softplus, oflex):
    """Same recurrence as selective_scan_torch, using O(log L) parallel stages."""
    batch, groups, states, length = B.shape
    if delta_bias is not None:
        delta = delta + delta_bias[:, None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    dt = delta.float().reshape(batch, groups, -1, 1, length)
    a = (dt * A.float().reshape(1, groups, -1, states, 1)).exp()
    b = dt * u.float().reshape_as(dt) * B.float().unsqueeze(2)
    x = _affine_scan(a, b)
    y = (x * C.float().unsqueeze(2)).sum(3).reshape_as(u)
    if D is not None:
        y = y + u.float() * D.float()[:, None]
    return y if oflex else y.to(dtype=u.dtype)


if hasattr(torch.amp, "custom_fwd"):
    _custom_fwd = partial(torch.amp.custom_fwd, device_type="cuda")
    _custom_bwd = partial(torch.amp.custom_bwd, device_type="cuda")
else:
    _custom_fwd, _custom_bwd = torch.cuda.amp.custom_fwd, torch.cuda.amp.custom_bwd


'''

SCAN_DISPATCH = '''    available = {"oflex": WITH_SELECTIVESCAN_OFLEX, "core": WITH_SELECTIVESCAN_CORE,
                 "mamba": WITH_SELECTIVESCAN_MAMBA}
    inputs = (u, delta, A, B, C, D, delta_bias, delta_softplus, oflex)
    if backend == "torch":
        return selective_scan_torch(*inputs)
    if u.is_cuda and (any(available.values()) if backend is None else available.get(backend)):
        return SelectiveScanCuda.apply(*inputs, backend)
    return selective_scan_parallel(*inputs)
'''

HOG_HISTOGRAM = '''        weight = bin_indices_flat.new_zeros(bin_indices_flat.size(0), self.nbins)
        weight.scatter_add_(1, bin_indices_flat, torch.ones_like(bin_indices_flat))
        weight = weight.view(B, H_cells, W_cells, -1) / 64
'''

SE_GATE = '''

class SqueezeExcite(nn.Module):
    """The two-layer SE gate used by PatchMerging (timm 0.4.12 defaults)."""
    def __init__(self, channels, ratio):
        super().__init__()
        inner = int(channels * ratio)
        self.fc1 = nn.Conv2d(channels, inner, 1)
        self.fc2 = nn.Conv2d(inner, channels, 1)

    def forward(self, x):
        pooled = x.mean((2, 3), keepdim=True)
        return x * self.fc2(self.fc1(pooled).relu()).sigmoid()
'''

MEMBERSHIP = '''        # Prevent division by zero when a learned width crosses zero.
        member = torch.exp(-((member - self.mu) / self.sigma.abs().clamp_min(1e-4)) ** 2)

        if self.training:
            noise = torch.randn_like(member)
        else:
            # Upstream also samples at evaluation. Keep Gaussian noise but use
            # an isolated, repeatable stream for each of the three branches.
            try:
                generator = torch.Generator(device=member.device).manual_seed(42 + self.n)
                noise = torch.empty_like(member).normal_(generator=generator)
            except RuntimeError:
                # MPS and older torch builds do not expose a device generator.
                generator = torch.Generator(device="cpu").manual_seed(42 + self.n)
                noise = torch.empty(member.shape, dtype=member.dtype, device="cpu").normal_(generator=generator).to(member.device)
        sample = noise * self.sigma + self.mu
'''

SCSEG_OPS = '''"""Portable equivalents of the operators used by the published SCSegamba 'Crack' config."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...MixerCSeg.VMamba.models import csms6s as scan


def build_norm_layer(cfg, width, postfix=""):
    if cfg["type"] != "LN":
        raise ValueError("The SCSegamba backbone uses LayerNorm")
    return f"ln{postfix}", nn.LayerNorm(width, eps=cfg.get("eps", 1e-5))


def resize_pos_embed(pos_embed, src_shape, dst_shape, mode, num_extra_tokens):
    if num_extra_tokens != 0:
        raise ValueError("The SCSegamba backbone has no class token")
    if tuple(src_shape) == tuple(dst_shape):
        return pos_embed
    grid = pos_embed.reshape(1, *src_shape, -1).permute(0, 3, 1, 2)
    resized = F.interpolate(grid, size=dst_shape, mode=mode, align_corners=False)
    return resized.flatten(2).transpose(1, 2)


class AdaptivePadding(nn.Module):
    def __init__(self, kernel_size, stride, dilation, padding):
        super().__init__()
        if padding != "corner":
            raise ValueError("The SCSegamba backbone expects corner padding")
        self.kernel_size, self.stride, self.dilation = kernel_size, stride, dilation

    def get_pad_shape(self, shape):
        return tuple(max(0, ((n - 1) // s) * s + (k - 1) * d + 1 - n)
                     for n, s, k, d in zip(shape, self.stride, self.kernel_size, self.dilation))

    def forward(self, x):
        h, w = self.get_pad_shape(x.shape[-2:])
        return F.pad(x, (0, w, 0, h)) if h or w else x


class DropPath(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * x.new_empty(shape).bernoulli_(keep) / keep


def selective_scan_fn(u, delta, A, B, C, D, *, z, delta_bias, delta_softplus, return_last_state):
    """Convert SCSegamba's shared B and C to the grouped VMamba layout with one group."""
    if z is not None or return_last_state:
        raise ValueError("SCSegamba uses ungated scans without a returned state")
    B, C = B.unsqueeze(1), C.unsqueeze(1)
    if u.is_cuda and (scan.WITH_SELECTIVESCAN_MAMBA or scan.WITH_SELECTIVESCAN_OFLEX):
        backend = "mamba" if scan.WITH_SELECTIVESCAN_MAMBA else "oflex"
        return scan.selective_scan_fn(u, delta, A, B, C, D, delta_bias,
                                      delta_softplus, oflex=False, backend=backend)
    # A scan has no cross-channel dependencies. Limit each state tensor to
    # about 32 MiB without splitting the sequence or dropping context.
    step = max(1, (1 << 23) // (u.shape[0] * B.shape[2] * u.shape[2]))
    output = []
    for start in range(0, u.shape[1], step):
        sl = slice(start, start + step)
        args = (u[:, sl], delta[:, sl], A[sl], B, C, D[sl], delta_bias[sl], delta_softplus, False)
        if torch.is_grad_enabled():
            y = checkpoint(scan.selective_scan_parallel, *args, use_reentrant=False)
        else:
            y = scan.selective_scan_parallel(*args)
        output.append(y)
    return torch.cat(output, dim=1)
'''

CMC_OPS = '''"""Portable operators for the CMC-Net forward path."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...MixerCSeg.VMamba.models import csms6s as scan


class DropPath(nn.Module):
    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * x.new_empty(shape).bernoulli_(keep) / keep


class HaarDWT(nn.Module):
    """Single level, zero extension, same band ordering as pytorch_wavelets."""

    def __init__(self):
        super().__init__()
        filters = torch.tensor([[1, 1, 1, 1], [1, 1, -1, -1],
                                [1, -1, 1, -1], [1, -1, -1, 1]]) * 0.5
        self.register_buffer("filters", filters.reshape(4, 1, 2, 2), persistent=False)

    def forward(self, x):
        batch, channels, h, w = x.shape
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2))
        bands = F.conv2d(x.flatten(0, 1).unsqueeze(1), self.filters, stride=2)
        bands = bands.unflatten(0, (batch, channels))
        return bands[:, :, 0], [bands[:, :, 1:]]


def selective_scan_fn(u, delta, A, B, C, D, *, z, delta_bias, delta_softplus, return_last_state):
    """Route the grouped real-valued CMC-Net scan to CUDA or chunked PyTorch."""
    if z is not None or return_last_state:
        raise ValueError("Only the ungated CMC-Net scan is supported")
    if u.is_cuda and (scan.WITH_SELECTIVESCAN_MAMBA or scan.WITH_SELECTIVESCAN_OFLEX):
        backend = "mamba" if scan.WITH_SELECTIVESCAN_MAMBA else "oflex"
        return scan.selective_scan_fn(u, delta, A, B.contiguous(), C.contiguous(), D,
                                      delta_bias, delta_softplus, backend=backend)
    # Keep the recurrent state of a chunk near 64 MiB. Each channel has an
    # independent state, so no sequence boundary or context is lost.
    batch, groups, states, length = B.shape
    width = u.shape[1] // groups
    step = max(1, (1 << 24) // (batch * groups * states * length))
    out = []
    for i in range(0, width, step):
        sl = slice(i, i + step)
        x = u.unflatten(1, (groups, width))[:, :, sl].flatten(1, 2)
        dt = delta.unflatten(1, (groups, width))[:, :, sl].flatten(1, 2)
        a = A.unflatten(0, (groups, width))[:, sl].flatten(0, 1)
        d = D.view(groups, width)[:, sl].flatten()
        bias = delta_bias.view(groups, width)[:, sl].flatten()
        args = (x, dt, a, B, C, d, bias, delta_softplus, True)
        if torch.is_grad_enabled():
            y = checkpoint(scan.selective_scan_parallel, *args, use_reentrant=False)
        else:
            y = scan.selective_scan_parallel(*args)
        out.append(y.unflatten(1, (groups, -1)))
    return torch.cat(out, dim=2).flatten(1, 2)
'''


if __name__ == "__main__":
    main()
