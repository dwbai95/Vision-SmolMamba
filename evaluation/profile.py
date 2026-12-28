"""Synchronized, warmed FP16 CUDA Graph timing on a single dedicated A100."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import ImageFolder
from models import create_model
from models.dense import dense_model
from train.imagenet import transform
from .energy_audit import track_tokens
from .graph_engine import Runner


def measure(fn, inputs, warmup):
    times = []
    for x in inputs:
        torch.cuda.synchronize()
        start = time.perf_counter()
        y = fn(x)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        del y
    ms = times[warmup:]
    return dict(
        mean_ms=float(np.mean(ms)),
        p50_ms=float(np.median(ms)),
        p95_ms=float(np.quantile(ms, 0.95)),
        images_per_s=float(len(inputs[0]) * 1000 / np.mean(ms)),
    )


def samples(args, n):
    if args.task == "imagenet":
        val = ImageFolder(args.root / "val", transform(0.875))
        assert len(val) == 50000
        indices = np.random.default_rng(args.seed).permutation(len(val))[:n]
        return torch.stack([val[i][0] for i in indices]).cuda()
    from train.coco import DenseCOCO, gpu_images

    dataset = DenseCOCO("val2017", args.task)
    indices = np.random.default_rng(args.seed).permutation(len(dataset))[:n]
    return gpu_images(torch.stack([dataset[i][0] for i in indices]))


@torch.no_grad()
def run(args):
    im = args.task == "imagenet"
    det = args.task == "detection"
    prune = not args.unpruned
    b = args.batch
    if not im and b != 1:
        raise ValueError("Dense profiling requires batch size 1")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = not im
    torch.manual_seed(args.seed)
    warm, total = (15, 55) if im else (20, 120)
    n = max(b * total, 256 if im else 120)
    batches = samples(args, n).split(b)
    timed = batches[:total]
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)

    def build():
        model = create_model(prune=prune) if im else dense_model(args.task, None, None, prune, 512)
        model.load_state_dict(weights.get("model", weights), strict=True)
        return model.eval().cuda()

    model = build()

    def eager(x):
        with torch.autocast("cuda", torch.float16):
            return model(list(x) if det else x)

    eager(timed[0])
    fast_model = build()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    runner = Runner(fast_model, args.task, prune, timed[0])
    runner(timed[0])
    torch.cuda.synchronize()
    runner.warm = False
    measure(runner, timed, warm)
    graphs = runner.misses
    fast = measure(runner, timed, warm)
    assert graphs == runner.misses == len(runner.cache)
    peak = torch.cuda.max_memory_allocated() / 2**20
    slow = measure(eager, timed, warm)
    for i, x in enumerate(batches):
        with track_tokens(model) if im else nullcontext() as lengths:
            y = eager(x)
        counts = torch.stack(lengths) if im else model.backbone.retention.T
        if i >= total:
            runner(x)
        before = runner.misses
        z = runner(x)
        assert before == runner.misses and torch.equal(counts, runner.ks)
        if det:
            assert set(y[0]) == set(z[0]) == {"boxes", "scores", "labels"}
        for a, c in [(y[0][k], z[0][k]) for k in y[0]] if det else [(y, z)]:
            assert a.dtype == c.dtype and torch.isfinite(a).all() and torch.equal(a, c)
    return dict(
        task=args.task,
        pruned=prune,
        batch=b,
        seed=args.seed,
        parity_samples=n,
        exact_outputs=True,
        exact_lengths=True,
        fast=fast,
        eager=slow,
        graphs=graphs,
        mean_timed_batches=total - warm,
        peak_allocated_mib_including_reference=peak,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--task", choices=["imagenet", "detection", "segmentation"], default="imagenet"
    )
    cli.add_argument("--batch", type=int, choices=[1, 16, 32, 64], default=1)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--unpruned", action="store_true")
    cli.add_argument("--seed", type=int, default=20261207)
    print(json.dumps(run(cli.parse_args()), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
