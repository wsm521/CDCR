# CDCR

**CDCR: Lightweight Cross-Tile Directional Consistency Refinement for Native-Resolution Crack Segmentation**

CDCR refines a crack segmentation map after non-overlapping inference. It checks whether high scores continue on both sides of a pixel and drop along the perpendicular direction. A 3,505-parameter residual head combines these cues with local scores. During training, background false-positive suppression (BFPS) penalizes the highest-scoring pixels in each crack-free cell.

## Try the refinement head

With PyTorch installed, run this example from the repository root. It uses synthetic logits and a mask, so no images or backbone weights are needed. The final convolution starts at zero. Before training, the refined logits equal the input.

```python
import torch
from crack.structure import Refiner, refine_loss

head = Refiner("full")
logits = torch.randn(1, 1, 256, 256)
mask = torch.zeros_like(logits)
mask[:, :, 60:63, 40:210] = 1
refined = head(logits)
assert torch.equal(logits, refined)
assert sum(p.numel() for p in head.parameters()) == 3505
loss = refine_loss(refined, mask, "full")
loss.backward()
```

For a trained head, use [crack.engine.refined](crack/engine.py) to process a full 2-D logit map in windows with a 56-pixel margin. The head consumes logits, so apply the sigmoid and the validation threshold **after** refinement.

## Native-resolution inference

The backbone processes non-overlapping **512 × 512 input tiles**. Tile size is independent of the original image dimensions. For a 2560 × 1440 image, reflection padding adds 48 rows at the top and bottom. The backbone runs on 15 tiles (five columns by three rows). We stitch the logits at the original pixel coordinates and discard the extra rows. CDCR can then read scores across seams without running the backbone again. Use `crack.data.predict` for full images. Calling a fixed-size backbone adapter directly on an arbitrary image may resize it.

During backbone training, we average the gradients of two single-crop losses. Each crop contributes binary cross-entropy and an additional soft Dice term if it contains a crack. During refinement training, the head receives both 256 × 256 crops in one batch. Only foreground-containing crops contribute to the mean Dice term. Features are computed within the crops. The local 5 × 5 mean includes zeros beyond the boundary and uses a divisor of 25. The 56-pixel margin is used at inference.

## Set up the experiments

Use Linux, Python 3.10, a CUDA 12.4 compatible driver, `nvidia-smi`, `tmux` (3.2+), and `flock`. The scheduler waits for a GPU with at least 21,500 MiB free, no active compute process, and at most 4% utilization. The main batch checks for 100 GiB of free disk space before starting. Reserve additional space for raw data and subsequent runs.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_backbones.py
```

The setup script retrieves and verifies pinned upstream sources, then applies the model adaptations locally in `vendor/`. The U-Net implementation is included. For a MixerCSeg-only run, use `python scripts/setup_backbones.py mixer` and `export CDCR_BACKBONES=mixer` before starting the main batch. Install all required models before training, since resume checks include the model code.

## Prepare the data

Obtain [CRACK500](https://github.com/fyangneil/pavement-crack-detection) full images and masks from the [full-resolution mirror](https://www.kaggle.com/datasets/pauldavid22/crack50020220509t090436z001/versions/1) and [DeepCrack](https://github.com/yhlleo/DeepCrack) from the dataset authors. The simplest layout uses the full Kaggle v1 archive and the original DeepCrack ZIP.

```text
data/raw/
├── crack500/
│   └── archive.zip
└── deepcrack/
    └── DeepCrack.zip
```

Use one of the following CRACK500 layouts in `data/raw/crack500/`. For each split, replace `{split}` with `train`, `val` or `test`.

- A single mirror ZIP with any filename. It must contain `CRACK500/{split}data/{split}data/`. No extraction or repacking is needed.
- An extracted tree with the same `CRACK500/{split}data/{split}data/` structure.
- Three separate archives named `traindata.zip`, `valdata.zip` and `testdata.zip`, each containing the matching `{split}data/` directory.

Each full-image folder must contain 250, 50 or 200 JPEG and `_mask.png` pairs for train, validation or test, respectively. The preparation script ignores the official crop folders and applies the exclusions after checking these counts.

The DeepCrack archive contains `train_img/`, `train_lab/`, `test_img/` and `test_lab/` at its root.

```bash
python -m crack.prepare
for suite in tests tests_supplement tests_hyst; do
    python -m unittest discover -s "$suite" || exit 1
done
```

[Preparation](crack/prepare.py) excludes eight overlapping CRACK500 examples and corrects five training masks. For DeepCrack it reserves test groups and splits the remaining training groups deterministically. The generated index is `data/index.csv`.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| CRACK500 | 243 | 49 | 200 |
| DeepCrack | 229 | 59 | 237 |

## Train and evaluate

Run these stages in order from the same checkout and environment. The numbers below refer to physical indices as shown by `nvidia-smi`. Replace `0` with an allowed index, a comma-separated list, or `auto`. The automatic scheduler respects the devices exposed by `CUDA_VISIBLE_DEVICES`. An empty mask disables GPU jobs. A busy but eligible device remains queued. The hysteresis stage uses at most one GPU.

```bash
./run plan 0
./run smoke 0
./run full 0
./run_supplement full 0
./run_hyst full 0
```

- **Main experiment** — `./run full` trains the backbones from scratch, caches logits, fits the refinement heads and selects thresholds on the validation set. Results are written to `runs/main/summary.csv`.
- **Paired experiments** — `./run_supplement full` reuses the first MixerCSeg run, trains two additional runs and evaluates the four combinations of directional features and BFPS. It compares CDCR and Blocked at identical weights and thresholds. See `runs/cdcr_supplement/` for means, contrasts and coverage. The paired analysis resamples images on CRACK500 and groups on DeepCrack.
- **Hysteresis** — `./run_hyst full` evaluates hysteresis on the refined scores without retraining the networks. See `runs/cdcr_hyst/`.

Each full stage starts a tmux session. Ctrl+C detaches the log viewer. Use the corresponding launcher with `status` or `follow` to inspect it. Wait for the previous stage to complete before starting the next. Repeating a completed command checks existing outputs. Keep the source, prepared data and software environment unchanged when resuming.

After the main experiment, measure the seam effect and inference cost with the following commands. The last two require an idle GPU.

```bash
python -m scripts.seam_effects
CDCR_GPU=0 python -m scripts.seam_distance
CDCR_GPU=0 python -m scripts.profile_inference
```

## Reading results and resuming

The validation Dice search considers 65,537 cutoffs at intervals of 1/65,536 from zero to one, choosing the highest cutoff among ties. Predictions use `probability >= cutoff`. The matched test-coverage calculation in `roc_descriptive.csv` interpolates points on a curve. Tied scores can prevent a single threshold from attaining the interpolated coverage. A cutoff of zero selects all pixels, including those with zero score.

The single-run `runs/main/paired.csv` reports differences and confidence limits in fractions. Multiply them by 100 for percentage points. The column `n` counts images and `groups` counts independent resampling units. The DeepCrack test set has 237 images in 60 source groups. For the three-run analysis, use `runs/cdcr_supplement/contrasts.csv`, where the `_pp` columns are already in percentage points.

**Resume within the same version.** The scheduler verifies input files, model weights, cached logits, calibration records and expected outputs. A missing or inconsistent completion record cannot certify success. If a validation check fails, keep the affected run for inspection and start from a clean output directory. Use a separate checkout for older runs without the new integrity metadata. Never mix older caches or checkpoints into a new run.

## Implementation and upstream code

| File | Purpose |
|---|---|
| [crack/structure.py](crack/structure.py) | Directional sampling, residual head and BFPS |
| [crack/data.py](crack/data.py) | Native-resolution tiling and overlap inference |
| [crack/engine.py](crack/engine.py) | Backbone training, caching and blocked sampling |
| [crack/evaluate.py](crack/evaluate.py) | Thresholding, connected components and seam evaluation |
| [supplement/heads.py](supplement/heads.py) | Independent feature and loss switches |
| [supplement/report.py](supplement/report.py) | Paired bootstrap and factorial contrasts |

The upstream implementations are [MixerCSeg](https://github.com/spiderforest/MixerCSeg) (CVPR 2026), [SCSegamba](https://github.com/Karl1109/SCSegamba) (CVPR 2025) and [CMC-Net](https://github.com/DJ-hjk/CMCNet) (The Visual Computer, 2026). See [setup_backbones.py](scripts/setup_backbones.py) for revisions, integrity checks and compatibility changes. The upstream authors' terms apply to their respective code and datasets. This repository contains the training and evaluation code. Datasets, checkpoints and experiment outputs are excluded.
