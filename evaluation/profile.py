"""Single-device FP16 CUDA Graph benchmarks with strict eager output checks."""

import argparse
import gc
import json
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from models import create_model


def measure(fn, batches, warmup):
    """Include input copies, dispatch and synchronization. Reject any new capture."""
    cache = getattr(fn, "cache", {})
    graphs = len(cache)
    times = []
    for x in batches:
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = fn(x)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        del output
    if len(cache) != graphs:
        raise RuntimeError("Graph capture during replay")
    ms = times[warmup:]
    return {
        "warmup": warmup,
        "repetitions": len(ms),
        "timed_images": len(ms) * len(batches[0]),
        "mean_ms": float(np.mean(ms)),
        "p50_ms": float(np.median(ms)),
        "p95_ms": float(np.quantile(ms, 0.95)),
        "images_per_second": float(len(batches[0]) * 1000 / np.mean(ms)),
        "graph_count": graphs,
        "captures_during_timing": 0,
    }


def permutation(size, seed):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))


def imagenet_data(root):
    from torchvision import transforms as T
    from torchvision.datasets import ImageFolder

    transform = T.Compose(
        [
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.PILToTensor(),
        ]
    )
    val = ImageFolder(root / "val", transform)
    if len(val) != 50000:
        raise ValueError("Expected 50,000 ImageNet validation images")
    return val


def images(dataset, indices):
    x, y = zip(*(dataset[i] for i in indices))
    x = torch.stack(x).cuda().float()
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return x.div_(255).sub_(mean).div_(std), torch.tensor(y, device="cuda")


def validation_groups():
    """Recreate eight interleaved evaluation shards with their partial final batches."""
    for start in range(0, 6250, 64):
        for rank in range(8):
            yield range(rank, 50000, 8)[start : start + 64]


def classifier(args, weights):
    dataset = "imagenet_1k" if args.task == "imagenet" else args.task
    model = create_model(dataset, prune=not args.unpruned)
    if args.architecture != "vision-smolmamba":
        from .attention import attention_layers

        model.layers = attention_layers(args.architecture == "sparse-spikformer")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def eager(model, x):
    with torch.autocast("cuda", torch.float16):
        return model(x)


def verify(model, runner, batches):
    """Check actual replays, including ordered local indices and sequence boundaries."""
    total = correct = correct5 = agreement = 0
    max_diff = 0.0
    kept = torch.zeros_like(runner.ks[:, 0])
    selections = []

    def record(module, inputs, output):
        selections.append(output[1:])

    hooks = [layer.pathfinder.register_forward_hook(record) for layer in model.layers]
    try:
        for x, y in batches:
            selections.clear()
            ref = eager(model, x)
            graphs = len(runner.cache)
            pred = runner(x)
            if len(runner.cache) != graphs:
                graphs = len(runner.cache)
                pred = runner(x)
                if len(runner.cache) != graphs:
                    raise RuntimeError("Unstable replay")
            diff = (ref.float() - pred.float()).abs().max().item()
            max_diff = max(max_diff, diff)
            agreement += int((ref.argmax(1) == pred.argmax(1)).sum())
            if (
                pred.dtype != torch.float16
                or ref.dtype != pred.dtype
                or not torch.isfinite(pred).all()
                or not torch.equal(ref, pred)
            ):
                raise ValueError(f"FP16 logit mismatch at image {total}, max absolute error {diff}")
            counts = torch.stack([valid.sum(1) for valid, _ in selections])
            if not torch.equal(counts, runner.ks):
                raise ValueError(f"Token count mismatch at image {total}")
            if not runner.attention:
                if runner.cu[:, 0].any() or not torch.equal(counts.cumsum(1), runner.cu[:, 1:]):
                    raise ValueError(f"Segment boundary mismatch at image {total}")
                for i, (valid, indices) in enumerate(selections):
                    if ((runner.ids[i, :, : indices.size(1)] != indices) & valid).any():
                        raise ValueError(f"Token order mismatch in block {i + 1} at image {total}")
            kept += counts.sum(1)
            hits = pred.topk(5, dim=1).indices.eq(y[:, None])
            correct += int(hits[:, 0].sum())
            correct5 += int(hits.sum())
            total += len(x)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        "n": total,
        "correct": correct,
        "correct5": correct5,
        "top1": 100 * correct / total,
        "top5": 100 * correct5 / total,
        "prediction_agreement": agreement,
        "max_abs_logit_diff": max_diff,
        "kept_counts": kept.tolist(),
        "exact_counts": True,
        "exact_indices_and_offsets": True if not runner.attention else None,
    }


def combine(parts):
    """Combine validation batches that require different fixed-batch graphs."""
    result = {
        key: sum(p[key] for p in parts)
        for key in ("n", "correct", "correct5", "prediction_agreement")
    }
    result.update(
        kept_counts=[sum(layer) for layer in zip(*(p["kept_counts"] for p in parts))],
        max_abs_logit_diff=max(p["max_abs_logit_diff"] for p in parts),
        top1=100 * result["correct"] / result["n"],
        top5=100 * result["correct5"] / result["n"],
        exact_counts=all(p["exact_counts"] for p in parts),
        exact_indices_and_offsets=parts[0]["exact_indices_and_offsets"],
    )
    return result


def reset_memory():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def imagenet(args, model, fast_model):
    from .packed import PackedClassifier

    val = imagenet_data(args.root)
    b = args.batch
    n = max(256, 55 * b)
    order = permutation(len(val), args.seed)[:3520].tolist()
    x, y = images(val, order)
    inputs = x[:n].split(b)
    timed = inputs[:55]
    eager(model, inputs[0])
    reset_memory()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    runner = PackedClassifier(fast_model, inputs[0])
    for image in timed:
        runner(image)
        torch.cuda.synchronize()
    stats = measure(runner, timed, 15)
    stats["peak_incremental_memory_mib"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    stats["parity"] = verify(model, runner, zip(inputs, y[:n].split(b)))
    if args.full_validation:
        del runner, timed, inputs, x, y
        reset_memory()
        groups = list(validation_groups())
        checks = []
        for size in (64, 42):
            batches = (images(val, group) for group in groups if len(group) == size)
            first = next(batches)
            runner = PackedClassifier(fast_model, first[0])

            checks.append(verify(model, runner, chain([first], batches)))
            del runner
            reset_memory()
        stats["validation"] = combine(checks)
    return stats


def cifar(args, model, fast_model):
    from train.data import Images, split

    from .packed import PackedClassifier

    cfg = {"dataset": args.task, "event": False}
    raw, labels, _ = split(cfg, args.root, False)
    x = Images(cfg)(raw)
    ids = permutation(len(x), args.seed).cuda()
    cohort = torch.cat([ids[-1280:], ids[:3200]])
    inputs = x[cohort].split(128)
    attention = args.architecture != "vision-smolmamba"
    runner = PackedClassifier(fast_model, inputs[10], attention=attention)
    tail = PackedClassifier(fast_model, x[-16:], attention=attention)
    full = verify(model, runner, zip(x[:-16].split(128), labels[:-16].split(128)))
    end = verify(model, tail, [(x[-16:], labels[-16:])])
    full = combine([full, end])
    parity = verify(model, runner, zip(inputs, labels[cohort].split(128)))
    return dict(**measure(runner, inputs, 10), validation=full, parity=parity)


def dense(args, weights):
    """Batch-one COCO detection and segmentation using the spatial graph engine."""
    from models.dense import dense_model
    from train.coco import DenseCOCO, gpu_images

    from .graph_engine import Runner

    dataset = DenseCOCO("val2017", args.task)
    order = np.random.default_rng(args.seed).permutation(len(dataset))[:120]
    inputs = gpu_images(torch.stack([dataset[i][0] for i in order])).split(1)
    prune = not args.unpruned

    def build():
        model = dense_model(args.task, None, None, prune, 512)
        model.load_state_dict(weights, strict=True)
        return model.eval().cuda()

    model, fast_model = build(), build()
    det = args.task == "detection"

    def predict(x):
        return eager(model, list(x) if det else x)

    predict(inputs[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    runner = Runner(fast_model, args.task, prune, inputs[0])
    runner(inputs[0])
    torch.cuda.synchronize()
    runner.warm = False
    for x in inputs:
        runner(x)
        torch.cuda.synchronize()
    fast = measure(runner, inputs, 20)
    peak = torch.cuda.max_memory_allocated() / 2**20
    slow = measure(predict, inputs, 20)
    for x in inputs:
        y, z = predict(x), runner(x)
        assert torch.equal(model.backbone.retention.T, runner.ks)
        if det:
            assert set(y[0]) == set(z[0]) == {"boxes", "scores", "labels"}
        for a, c in [(y[0][k], z[0][k]) for k in y[0]] if det else [(y, z)]:
            assert a.dtype == c.dtype and torch.isfinite(a).all() and torch.equal(a, c)
    return {
        "parity_samples": len(inputs),
        "exact_outputs": True,
        "exact_lengths": True,
        "fast": fast,
        "eager": slow,
        "graphs": fast["graph_count"],
        "mean_timed_batches": fast["repetitions"],
        "peak_allocated_mib_including_reference": peak,
    }


@torch.no_grad()
def run(args):
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = args.task in ("detection", "segmentation")
    torch.manual_seed(args.seed)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("model", weights)
    if args.architecture == "vision-smolmamba":
        from models.csms6s import WITH_SELECTIVESCAN_CORE

        if not WITH_SELECTIVESCAN_CORE:
            raise RuntimeError("Build kernels/selective_scan for the eager CUDA reference")
    if args.task in ("detection", "segmentation"):
        result = dense(args, weights)
    else:
        from .packed import prepare_classifier

        model = classifier(args, weights).cuda()
        fast_model = prepare_classifier(classifier(args, weights).cuda())
        result = (imagenet if args.task == "imagenet" else cifar)(args, model, fast_model)
    return dict(
        task=args.task,
        architecture=args.architecture,
        batch=args.batch,
        seed=args.seed,
        gpu=torch.cuda.get_device_name(),
        pruned=not args.unpruned and args.architecture != "spikformer",
        **result,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--task",
        choices=["imagenet", "cifar10", "cifar100", "detection", "segmentation"],
        default="imagenet",
    )
    cli.add_argument(
        "--architecture",
        choices=["vision-smolmamba", "spikformer", "sparse-spikformer"],
        default="vision-smolmamba",
    )
    cli.add_argument("--batch", type=int)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument(
        "--unpruned",
        action="store_true",
        help="Disable ImageNet SST-TP or load an unpruned COCO model",
    )
    cli.add_argument(
        "--full-validation", action="store_true", help="Also check all 50,000 ImageNet images"
    )
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    small = args.task in ("cifar10", "cifar100")
    batches = (128,) if small else (1, 16, 32, 64) if args.task == "imagenet" else (1,)
    if args.batch is None:
        args.batch = batches[0]
    if args.seed is None:
        args.seed = 11 if small else 20261207
    if args.batch not in batches:
        cli.error(f"{args.task} requires a batch size in {batches}")
    if small and args.unpruned:
        cli.error("For CIFAR choose the architecture directly")
    if not small and args.architecture != "vision-smolmamba":
        cli.error("Attention controls are available for CIFAR only")
    if args.task != "imagenet" and args.full_validation:
        cli.error(
            "--full-validation applies to ImageNet only. CIFAR always checks the full test split."
        )
    print(json.dumps(run(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
