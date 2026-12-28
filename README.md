# Vision-SmolMamba

[Model Weights (Hugging Face)](https://huggingface.co/addls/Vision-SmolMamba) · [License](LICENSE)

Vision-SmolMamba is a spiking state-space vision model for image classification, event-based vision, and dense prediction. Each block propagates an analog membrane potential along its residual path while executing spiking projections with binary spikes. Spike-Guided Token Pruning (SST-TP) retains active tokens based on early-step spike activity, paired with masked batch normalization and valid-prefix reversal to keep padded tokens out of normalization statistics and bidirectional scans.

## Main Results

### ImageNet-1K

Evaluated on ImageNet-1K val (50,000 images, 224×224 center crop at 0.875) with `T = 4` time steps and `26.4M` parameters. Energy is estimated under the 45 nm model (4.6 pJ/MAC, 0.9 pJ/AC).

| Model | Top-1 (%) | Top-5 (%) | Energy (mJ/img) |
|---|---:|---:|---:|
| Vision-SmolMamba-8-512 (w/o SST-TP) | 75.3 | 92.5 | 8.8 |
| **Vision-SmolMamba-8-512 (SST-TP)** | **75.0** | **92.1** | **5.3 (−39.5%)** |

Exact values: `74.96%` / `92.05%` / `5.30 mJ` (SST-TP) and `75.30%` / `92.47%` / `8.76 mJ` (w/o SST-TP).

### Small-Image and Event Classification

Vision-SmolMamba-2-512 (64 initial tokens), evaluated across 3 seeds (0, 1, 2).

| Dataset | T | Epochs | Top-1 (Mean ± Std) | Best |
|---|---:|---:|---:|---:|
| CIFAR-10 | 4 | 300 | 95.99 ± 0.04 | 96.03 |
| CIFAR-100 | 4 | 300 | 79.58 ± 0.12 | 79.71 |
| CIFAR10-DVS | 16 | 200 | 81.63 ± 0.83 | 82.30 |
| DVS128 Gesture | 16 | 200 | 98.38 ± 0.20 | 98.61 |

### COCO 2017 Dense Prediction

8-block backbone at 512×512 (12 epochs), with batch-1 latency measured in FP16 on a single A100.

| Task | Token Selection | Metric | Latency (ms) |
|---|---|---:|---:|
| FCOS Detection | w/o SST-TP | 32.22 AP | 12.20 |
| FCOS Detection | SST-TP | 30.14 AP | 12.89 |
| Semantic FPN | w/o SST-TP | 63.41 mIoU | 7.10 |
| Semantic FPN | SST-TP | 62.25 mIoU | 7.52 |

### A100 Inference Throughput

ImageNet-1K throughput using FP16 CUDA Graphs on a single A100. SST-TP improves throughput by **15.6%–19.4%** at batch sizes 16–64.

| Batch | w/o SST-TP (img/s) | SST-TP (img/s) | Speedup |
|---:|---:|---:|---:|
| 1 | 376.6 | 216.8 | 0.58× |
| 16 | 791.7 | 915.4 | 1.16× |
| 32 | 805.4 | 951.8 | 1.18× |
| 64 | 803.1 | 958.9 | 1.19× |

### 1D Spiking SSM Baselines

200-epoch Top-1 accuracy (%).

| Model | CIFAR-100 | CIFAR10-DVS | DVS128 Gesture |
|---|---:|---:|---:|
| P-SpikeSSM | 51.69 | 53.90 | 85.07 |
| SpikingSSM | 60.61 | 54.80 | 91.32 |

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

Single-A100 CUDA Graph timing:

```bash
for b in 1 16 32 64; do
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$CKPT" --batch "$b"
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$CKPT" --batch "$b" --unpruned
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
