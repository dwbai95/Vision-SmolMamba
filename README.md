# Vision-SmolMamba

[Checkpoints, logs and measurements](https://huggingface.co/dwbai95/Vision-SmolMamba) · [License](LICENSE)

Vision SmolMamba is a spiking state space model for images and event streams. Each block passes an analog membrane potential along a residual path and uses binary spikes for the spiking projections. The SST-TP selector keeps tokens that exceed the per-sample activity threshold during the first three time steps. A masked batch normalization and a reversal of the valid prefix keep padding out of the statistics and the backward scan.

## Quick start

Use Python 3.11. A CPU inference check requires PyTorch, torchvision and the Hub client. Run the examples from the repository root.

```bash
python -m pip install torch torchvision huggingface_hub
```

```python
import torch
from huggingface_hub import hf_hub_download
from models import create_model

path = hf_hub_download(
    repo_id="dwbai95/Vision-SmolMamba",
    filename="checkpoints/imagenet_1k/vision_smolmamba_8_512/best_ema.pth",
)
model = create_model("imagenet_1k").eval()
weights = torch.load(path, map_location="cpu", weights_only=True)
model.load_state_dict(weights, strict=True)
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 224, 224))  # Shape check
assert logits.shape == (1, 1000)
```

To evaluate the unpruned winner, use `checkpoints/imagenet_1k/vision_smolmamba_8_512_wo_ssttp/best_ema.pth` and construct `create_model("imagenet_1k", prune=False)`. The pruning mode is a runtime setting. Both variants accept the same parameter names, so a strict load alone cannot select the correct mode.

For real images, resize the shorter edge to 256 with bicubic interpolation, take the 224 × 224 center crop and scale RGB values to [0, 1]. Normalize with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). Use raw counts for event frames. Static inputs have shape [B, 3, H, W] and event inputs have shape [B, 16, 2, 128, 128].

The released COCO models, the unpruned ImageNet EMA and the SpikingSSM CIFAR10-DVS weights are standalone PyTorch `state_dict` files. Load the dictionary directly with `model.load_state_dict(weights, strict=True)`. These files contain model parameters and buffers only, with the original tensor names, shapes, dtypes and bit patterns. The other five one-dimensional baseline files are training snapshots. Their weights are under `snapshot["model"]`.

## GPU setup

For training or timing, install matching PyTorch and torchvision builds for your CUDA toolkit first. The requirements target Linux with CUDA 12. The extension is compiled for the build device. Build on the same architecture you plan to use.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./kernels/selective_scan
```

## Reproduce the measurements

Use extracted ImageNet folders `train/<class>` and `val/<class>` with the same 1,000 sorted class IDs. Provide the SDT-8-512 initialization checkpoint with its original `patch_embed` keys to train from scratch. The training entrypoint uses standard ImageFolder sampling and the published two-stage schedule. Its sample order and data loader differ from the original archive reader. The logs document the measured trajectory.

```bash
torchrun --standalone --nproc-per-node=8 -m train.imagenet --root "$IMAGENET" --stem "$SDT"
python -m train.imagenet --root "$IMAGENET" --eval "$EMA" --crop 0.875
python -m train.imagenet --root "$IMAGENET" --eval "$UNPRUNED_EMA" --unpruned --crop 0.875
python -m evaluation.sweep --root "$IMAGENET" --checkpoint "$EMA"
python -m evaluation.visualize imagenet_1k --root "$IMAGENET" --checkpoint "$EMA" --out imagenet.pdf
```

The evaluation command checks the full validation set, layer-wise energy and FP32 batch invariance. The sweep evaluates ten threshold pairs and a separate unpruned reference. To time the lossless path, reserve one A100 exclusively and run each case in a fresh process. Each case checks graph replay against eager evaluation before reporting timing.

```bash
for b in 1 16 32 64; do
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$EMA" --batch "$b"
    python -m evaluation.profile --root "$IMAGENET" --checkpoint "$EMA" --batch "$b" --unpruned
done
```

### CIFAR and event data

Place the official CIFAR Python distributions in `DATA`. Supply SpikingJelly number-split frame archives containing a `frames` array, preserving the original file names and class directories.

```text
DATA/
  cifar-10-batches-py/
  cifar-100-python/
  CIFAR10DVS/frames_number_16_split_by_number/<class>/*.npz
  DVS128Gesture/frames_number_16_split_by_number/{train,test}/<class>/*.npz
```

CIFAR10-DVS uses the first 900 sorted clips per class for training and the remaining 100 for testing. Gesture uses the official subject-disjoint split of 1,176 and 288 clips. The small-model training command stages frames in device memory and targets a 40 GB GPU. The Gesture equivalence check uses FP32 on the CPU.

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

Use the Gesture seed 2 best EMA for the threshold comparison and CIFAR10-DVS seed 1 best EMA for the percentile visualization. The selector trace preserves original grid indices across compaction.

### Dense prediction

Set `COCO_ROOT` to the directory containing `train2017`, `val2017` and `annotations/instances_{train,val}2017.json`. Set `COCO_CACHE` to a writable directory for metadata and semantic masks. Select `detection` or `segmentation` and `unpruned` or `ssttp`.

```bash
python -m train.prepare_coco
torchrun --standalone --nproc-per-node=2 -m train.coco detection ssttp --imagenet "$EMA"
python -m train.coco detection ssttp --eval "$DETECTOR"
python -m evaluation.profile --task detection --checkpoint "$DETECTOR" --batch 1
```

## ImageNet-1K

**Vision-SmolMamba-8-512 with SST-TP** reaches **75.0%** Top-1 at **5.3 mJ** per image. **Without SST-TP**, the fine-tuned EMA reaches **75.3%** at **8.8 mJ** (8.762 mJ to three decimals). SST-TP reduces estimated energy by **39.5%** for a **−0.35 percentage point** change in Top-1 (−0.346 pp before rounding).

| Checkpoint | Selected epoch | Top-1 | Top-5 | mJ/image |
|---|---:|---:|---:|---:|
| Full SST-TP, best EMA | 235 | 74.956% | 92.050% | 5.299521 |
| Full SST-TP, best raw model | 282 | 74.790% | 91.730% | 5.374265 |
| Without SST-TP, best EMA (`vision_smolmamba_8_512_wo_ssttp`) | 1 of 10 | 75.302% | 92.472% | 8.761597 |

Both variants have 26,428,968 parameters and use four time steps. The full run includes 10 epochs with the stem frozen and 300 epochs of joint training. The unpruned run starts from the full model's best EMA and fine-tunes all parameters for 10 epochs, keeping 196/196 spatial tokens in all eight blocks. The comparison uses the best EMA from each training schedule. Disabling pruning on the original EMA before fine-tuning scored 74.712% Top-1.

Scores use a single center crop at fraction 0.875 on all 50,000 validation images. The full model also has a 0.95 reference evaluation. Energy is a layer-wise 45 nm estimate using 4.6 pJ per MAC and 0.9 pJ per accumulation. It excludes device overhead. All audited spiking inputs were binary. The input projection, membrane shortcuts and continuous state computations have separate roles in the model.

## Small-image and event classification

Vision-SmolMamba-2-512 starts with 64 spatial tokens. The three independent seeds are 0, 1 and 2. Results below are Top-1 percentages with sample standard deviations. The final EMA is the fixed endpoint. Best EMA is the first maximum on the test set across epochs, so it is a retrospective statistic. Test scores never control training or stopping.

| Dataset | Steps | Epochs | Final EMA | Best EMA | Highest single run |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 4 | 300 | 95.71 ± 0.10 | 95.99 ± 0.04 | 96.03 |
| CIFAR-100 | 4 | 300 | 78.76 ± 0.19 | 79.58 ± 0.12 | 79.71 |
| CIFAR10-DVS | 16 | 200 | 79.63 ± 1.70 | 81.63 ± 0.83 | 82.30 |
| DVS128 Gesture | 16 | 200 | 98.15 ± 0.20 | 98.38 ± 0.20 | 98.61 |

## COCO 2017

The 8-block backbone feeds a spatial feature pyramid after scattering compacted tokens back into their original coordinates. Each pair shares its initialization and schedule. Scores use the epoch-12 endpoint on 5,000 validation images at 512 × 512. Segmentation uses 20 VOC categories and background. Latency includes the prediction head at batch size one on a single A100 in FP16.

| Task | Token selection | Metric | Latency |
|---|---|---:|---:|
| FCOS detection | Off | 32.216 AP | 12.198 ms |
| FCOS detection | SST-TP | 30.141 AP | 12.886 ms |
| Semantic FPN | Off | 63.414 mIoU | 7.098 ms |
| Semantic FPN | SST-TP | 62.245 mIoU | 7.521 ms |

## ImageNet inference on one A100

The timing rows use the original ImageNet EMA with pruning switched on or off at inference. They precede the unpruned fine-tune. The warmed FP16 CUDA Graph implementation reproduced eager outputs and per-block token counts in the recorded parity checks. In these paired measurements, SST-TP increased throughput by **15.6% to 19.4% at batches 16–64**. At batch one the dynamic scheduling cost outweighed the saved work. Timing excludes loading data and capturing new graph shapes.

| Batch | Pruning off, images/s | SST-TP, images/s |
|---:|---:|---:|
| 1 | 376.62 | 216.75 |
| 16 | 791.73 | 915.36 |
| 32 | 805.39 | 951.80 |
| 64 | 803.11 | 958.92 |

## One-dimensional spiking SSM comparisons

These separate single-seed adaptations report final Top-1 percentages after 200 epochs. Differences in architecture, tokenization and optimization limit direct comparisons to the three-seed results above.

| Baseline | CIFAR-100 | CIFAR10-DVS | DVS128 Gesture |
|---|---:|---:|---:|
| P-SpikeSSM | 51.69 | 53.90 | 85.07 |
| SpikingSSM | 60.61 | 54.80 | 91.32 |

## Code and attribution

* `models/` implements Vision-SmolMamba, the valid-token operations and the spatial prediction heads.
* `train/` and `config/` contain the supervised recipes and data loaders. The separate one-dimensional baseline recipes and artifacts are in the model bundle.
* `evaluation/` contains the energy, equivalence, threshold, timing and visualization tools.
* `kernels/selective_scan/` contains the selective-scan extension. Its sources retain their upstream notices.

The repository uses the [Apache License 2.0](LICENSE). We acknowledge the authors of SmolMamba, VMamba, Mamba, mamba-mini, SpikingJelly, Spike-driven Transformer and torchvision. Third-party components and datasets retain their respective terms.
