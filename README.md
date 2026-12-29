# Vision-SmolMamba

[Model Weights (Hugging Face)](https://huggingface.co/addls/Vision-SmolMamba) · [License](LICENSE)

Vision-SmolMamba is a spiking state-space vision model for image classification, event-based vision, and dense prediction. Each block propagates an analog membrane potential along its residual path while executing spiking projections with binary spikes. Spike-Guided Token Pruning (SST-TP) retains active tokens based on early-step spike activity, paired with masked batch normalization and valid-prefix reversal to keep padded tokens out of normalization statistics and bidirectional scans.

## Main Results

### ImageNet-1K

Evaluated on ImageNet-1K val (50,000 images, 224×224 center crop at 0.875) with `T = 4` time steps and `26.4M` parameters. Energy is estimated under the 45 nm model (4.6 pJ/MAC, 0.9 pJ/AC).

| Model | Top-1 (%) | Top-5 (%) | Est. Energy (mJ) |
|---|---:|---:|---:|
| Vision-SmolMamba-8-512 (w/o SST-TP) | **75.3** | 92.5 | 8.8 |
| **Vision-SmolMamba-8-512** | 75.0 | 92.1 | **5.3 (−39.5%)** |

### Small-Image and Event Classification

Vision-SmolMamba-2-512 (64 initial tokens), evaluated across 3 seeds (0, 1, 2).

| Dataset | T | Top-1 (Mean ± Std) | Peak (%) | Mean Ret. (%) | Est. Energy (mJ) |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 4 | 95.99 ± 0.04 | 96.0 | 60.2 ± 0.5 | 0.57 ± 0.01 |
| CIFAR-100 | 4 | 79.58 ± 0.12 | 79.7 | 61.4 ± 2.9 | 0.66 ± 0.02 |
| CIFAR10-DVS | 16 | 81.63 ± 0.83 | 82.3 | 63.2 ± 2.3 | 2.70 ± 0.05 |
| DVS128 Gesture | 16 | 98.38 ± 0.20 | 98.6 | 47.7 ± 1.3 | 2.56 ± 0.02 |

### COCO 2017 Dense Prediction

8-block backbone with a scatter-back FPN at 512×512 (12 epochs). Accuracy reports `AP / AP50 / AP75` (detection) and `mIoU / fg-mIoU / pAcc` (segmentation).

| Task (Head) | Variant | Accuracy (%) | Ret. (B1→B8) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|
| Detection (FCOS, 80 cls) | w/o SST-TP | **32.2** / 50.5 / 34.1 | 100.0% | 12,717 |
| Detection (FCOS, 80 cls) | SST-TP | 30.1 / 48.3 / 31.6 | 43.9% (85.7→17.4) | **10,287** |
| Segmentation (Sem. FPN, 21) | w/o SST-TP | **63.4** / 62.1 / 91.7 | 100.0% | 13,017 |
| Segmentation (Sem. FPN, 21) | SST-TP | 62.3 / 60.8 / 91.8 | 44.3% (85.7→18.1) | **10,655** |

### Single-A100 FP16 Inference Profiling

Matched single-A100 FP16 inference at batches 16 and 64. Peak incremental memory excludes persistent model weights; throughput is measured with warmed CUDA Graphs and BN folding disabled (`max |logit diff| = 0.0` vs. eager FP16 across all 10,000 CIFAR-10 and 50,000 ImageNet-1K validation images).

#### CIFAR-10 (2-512)

| Model | Acc. (%) | Mean Ret. (%) | Batch | Peak inc. mem. (MiB) | Throughput (img/s) |
|---|---:|---:|---:|---:|---:|
| Spikformer (SSA) | 95.8 | 100.0 | 16 / 64 | 173.5 / 641.5 | 5,182.4 / 6,280.7 |
| SparseSpikformer | 95.7 | 85.9 | 16 / 64 | 153.4 / **560.7** | 4,496.0 / 5,620.4 |
| Vision-SmolMamba w/o SST-TP | **96.1** | 100.0 | 16 / 64 | 169.5 / 665.5 | 5,785.8 / 7,309.6 |
| **Vision-SmolMamba** | 96.0 | **60.7** | 16 / 64 | **140.7** / 561.2 | **7,877.2 / 10,048.3** |

At batch 16 / 64, Vision-SmolMamba improves throughput by **+36.1% / +37.5%** over w/o SST-TP, **+52.0% / +60.0%** over Spikformer, and **+75.2% / +78.8%** over SparseSpikformer.

#### ImageNet-1K (8-512)

| Model | Acc. (%) | Mean Ret. (%) | Batch | Peak inc. mem. (MiB) | Throughput (img/s) |
|---|---:|---:|---:|---:|---:|
| Vision-SmolMamba w/o SST-TP | **75.3** | 100.0 | 16 / 64 | 1,470.0 / 5,880.0 | 1,175.1 / 1,095.5 |
| **Vision-SmolMamba** | 75.0 | **46.4** | 16 / 64 | 1,470.0 / 5,880.0 | **1,487.3 / 1,524.1** |

At batch 16 / 64, SST-TP improves throughput by **+26.6% / +39.1%** (p50 latency `10.73` vs. `13.61` ms and `41.98` vs. `58.34` ms) over the unpruned 75.3% w/o SST-TP model.

The [inference engine](evaluation/) packs valid tokens, fuses depthwise convolution, BN and spiking activation in Triton, and scans each sequence in both directions.

### 1D Spiking SSM Baselines

200-epoch Top-1 accuracy (%).

| Model | CIFAR-10 | CIFAR-100 | CIFAR10-DVS | DVS128 Gesture |
|---|---:|---:|---:|---:|
| P-SpikeSSM | 78.3 | 51.7 | 53.9 | 85.1 |
| SpikingSSM | 84.5 | 60.6 | 54.8 | 91.3 |

## Installation

For CPU inference with Python 3.11:

```bash
python -m pip install torch torchvision huggingface_hub
```

For GPU training and timing (Linux, CUDA 12), install CUDA-matched PyTorch and torchvision builds first, then install dependencies and build the selective-scan extension on the target device:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./kernels/selective_scan
```

## Quick Start

```python
import torch
from huggingface_hub import hf_hub_download
from models import create_model

path = hf_hub_download(
    repo_id="addls/Vision-SmolMamba",
    filename="checkpoints/imagenet_1k/vision_smolmamba_8_512/best_ema.pth",
)
model = create_model("imagenet_1k").eval()
weights = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(weights, strict=True)
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 224, 224))
assert logits.shape == (1, 1000)
```

For the unpruned variant, load `checkpoints/imagenet_1k/vision_smolmamba_8_512_wo_ssttp/best_ema.pth` with `create_model("imagenet_1k", prune=False)`. Static images `[B, 3, H, W]` use bicubic resize (shorter edge 256), 224×224 center crop, and standard ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). Event inputs `[B, 16, 2, 128, 128]` use raw frame counts.

## Training and Evaluation

### ImageNet-1K

Expects standard `train/<class>` and `val/<class>` directories and an SDT-8-512 initialization checkpoint (`$SDT`) for training from scratch:

```bash
torchrun --standalone --nproc-per-node=8 -m train.imagenet --root "$IMAGENET" --stem "$SDT"
python -m train.imagenet --root "$IMAGENET" --eval "$CKPT" --crop 0.875
python -m train.imagenet --root "$IMAGENET" --eval "$UNPRUNED_CKPT" --unpruned --crop 0.875
python -m evaluation.sweep --root "$IMAGENET" --checkpoint "$CKPT"
python -m evaluation.visualize imagenet_1k --root "$IMAGENET" --checkpoint "$CKPT" --out imagenet.pdf
```

The reference runs used a single A100 PCIe 40 GB with PyTorch 2.5.1, CUDA 12.1 and Triton 3.1.0. For matched timing, dedicate one A100 to the process and set `$CKPT` and `$UNPRUNED_CKPT` to the Vision-SmolMamba-8-512 checkpoints (with and without SST-TP). Each run warms up on 15 batches and times 40 with seed 20261207. Add `--full-validation` to check every validation logit and selected token after timing.

```bash
for b in 16 64; do
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$CKPT" --batch "$b"
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$UNPRUNED_CKPT" --batch "$b" --unpruned
done
```

### CIFAR and Event Datasets

Expected directory layout under `$DATA`:

```text
DATA/
  cifar-10-batches-py/
  cifar-100-python/
  CIFAR10DVS/frames_number_16_split_by_number/<class>/*.npz
  DVS128Gesture/frames_number_16_split_by_number/{train,test}/<class>/*.npz
```

```bash
for dataset in cifar10 cifar100 cifar10_dvs dvs128_gesture; do
    for seed in 0 1 2; do
        python -m train.small "$dataset" --root "$DATA" --seed "$seed"
    done
done
python -m train.small cifar100 --root "$DATA" --eval "$CIFAR100"
python -m evaluation.gesture --root "$DATA" --checkpoint "$GESTURE"
python -m evaluation.visualize cifar10_dvs --root "$DATA" --checkpoint "$DVS" --out events.pdf
```

For CIFAR-10 timing, set `$WEIGHTS` to the downloaded `checkpoints/cifar_dvs/vision_smolmamba_2_512` directory. The profiler checks the entire test split, warms up on 10 batches, then times cohorts with seed 11.

```bash
for b in 16 64; do
    python -m evaluation.profile --task cifar10 --batch "$b" --root "$DATA" \
        --checkpoint "$WEIGHTS/cifar10/seed_0/best_eval.pth"
done
```

Use `--architecture spikformer` or `--architecture sparse-spikformer` with the corresponding attention checkpoint to time the controls. All classification timings include input copies and dispatch, with graph capture and data loading outside the timed interval.

### COCO 2017

Set `COCO_ROOT` (`train2017`, `val2017`, `annotations/instances_{train,val}2017.json`) and `COCO_CACHE`, then choose `detection` or `segmentation` and `ssttp` or `unpruned`:

```bash
python -m train.prepare_coco
torchrun --standalone --nproc-per-node=2 -m train.coco detection ssttp --imagenet "$CKPT"
python -m train.coco detection ssttp --eval "$DETECTOR"
python -m evaluation.profile --task detection --checkpoint "$DETECTOR" --batch 1
```

## Repository Layout

* `models/`: Vision-SmolMamba backbone, valid-token operations, and dense prediction heads.
* `train/`, `config/`: Supervised training recipes and data loaders.
* `evaluation/`: Energy, threshold sweep, latency/throughput profiling, equivalence checks, and visualization tools.
* `kernels/selective_scan/`: Selective-scan CUDA extension (retains upstream notices).

## License and Acknowledgements

Released under the [Apache License 2.0](LICENSE). We thank the authors of SmolMamba, VMamba, Mamba, mamba-mini, SpikingJelly, Spike-driven Transformer, and torchvision. Third-party components and datasets retain their respective licenses.
