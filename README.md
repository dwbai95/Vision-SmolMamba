# Vision SmolMamba

Official code for **Vision SmolMamba: Latency-Aware Spike-Guided Token Compaction for Efficient Spiking State-Space Vision Models**. The main model implementation follows the paper naming: `VisionSmolMamba`, `SmolMambaBlock`, `SpikeGuidedSpatioTemporalTokenPruner` (`SST-TP`), `SpikingBidirectionalSSM`, `SpikingMLP`, and `SPS` patch splitting.

## Environment Setup
> `main.py` initializes `torch.distributed` with the NCCL backend, so run on Linux or WSL2 with CUDA. For native Windows or CPU-only debugging, change the backend in the script, for example to `gloo`.

1. **Create the environment (Python 3.10+, CUDA 12.x recommended)**
   ```bash
   conda create -n smolmamba python=3.10 -y
   conda activate smolmamba
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install cupy-cuda12x  # or cupy-cuda11x
   ```

2. **Optional selective-scan extension**
   ```bash
   cd kernels/selective_scan
   pip install -e .
   pytest test_selective_scan.py
   ```

3. **CuPy note**: install the wheel that matches your local CUDA toolkit; the rest of the Python dependencies are listed in `requirements.txt`.

## Dataset Preparation
### ImageNet or IN-22K
```text
/your/path/imagenet
  train/
    n01440764/
    ...
  val/
    n01440764/
    ...
```
Point `--data-path` or `DATA.DATA_PATH` in YAML to the folder above. Zipped datasets can be enabled via `--zip` and `--cache-mode full|part`.

### CIFAR-10 / CIFAR-100
TorchVision downloads the dataset automatically to `DATA.DATA_PATH`. Make sure the directory exists and is writable.

### CIFAR10-DVS
`dvs/train.py` defaults to CIFAR10-DVS with `T=16`:
```bash
python dvs/train.py --dataset cifar10-dvs --data-path /path/to/CIFAR10DVS
```

## Quick Start
### ImageNet: SmolMamba-8-512
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  main.py \
  --cfg config/imagenet.yaml \
  --data-path /datasets/imagenet \
  --batch-size 128 \
  --output work_dirs \
  --tag exp_v1 \
  --opts TRAIN.ACCUMULATION_STEPS 2 MODEL.SMOLMAMBA.SSM_FORWARDTYPE v05
```

### CIFAR
```bash
torchrun --standalone --nproc_per_node=1 main.py --cfg config/cifar10.yaml --batch-size 256
torchrun --standalone --nproc_per_node=1 main.py --cfg config/cifar100.yaml --batch-size 256
```

- `--cfg` loads a template; `--opts` overrides nested keys via `KEY VALUE` pairs.
- `DATA.BATCH_SIZE` is per GPU. The global batch equals batch size times world size times accumulation steps.
- `MODEL.VSSM.*` overrides are still accepted as a legacy alias and are mapped to `MODEL.SMOLMAMBA.*`.

## Code Layout
- `models/smolmamba.py`: Vision SmolMamba backbone, SmolMamba block, SST-TP, spiking SSM, SPS, and SMLP.
- `main.py`: ImageNet/CIFAR training and evaluation entry.
- `dvs/train.py`: CIFAR10-DVS training entry.
- `kernels/selective_scan/`: optional selective-scan CUDA extension and tests.

## License and Credits
- The repo inherits the MIT license from the original SmolMamba implementation. Keep those notices when adding new code.
- The selective-scan kernels under `kernels/selective_scan` adapt the `mamba-mini` project and ship with pytest benchmarks.
- Cite Vision Mamba / State Space Models and SpikingJelly works when publishing results that rely on this codebase.

_Last updated: 11 June 2026._
