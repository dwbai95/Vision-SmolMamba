"""Two-stage supervised training and ImageNet-1K validation from ImageFolder trees."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms as T

from models import create_model
from evaluation.energy_audit import score, batch_invariance
from .recipe import RECIPE as R, EMA, learning_rates, optimizer

BICUBIC = T.InterpolationMode.BICUBIC
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def transform(crop):
    return T.Compose(
        [
            T.Resize(int(224 / crop), interpolation=BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


class Validation:
    def __init__(self, root, workers=4, rank=0, world=1):
        self.root, self.workers, self.rank, self.world = root, workers, rank, world

    def val(self, n=50000, crop=0.875):
        dataset = ImageFolder(self.root / "val", transform(crop))
        assert len(dataset) == 50000 and len(dataset.classes) == 1000
        # Replay the same eight strided validation shards even on one device.
        # Preserve each short tail batch because convolution arithmetic can depend on shape.
        ids = np.arange(n, dtype="int64") * 50000 // n
        groups = []
        for shard in range(8):
            part = ids[shard::8]
            groups.extend(part[i : i + 64].tolist() for i in range(0, len(part), 64))
        batches = DataLoader(
            dataset,
            batch_sampler=groups[self.rank :: self.world],
            num_workers=self.workers,
            pin_memory=True,
        )
        for pixels, target in batches:
            yield pixels.cuda(non_blocking=True), target.cuda(non_blocking=True)


def train(args, model, data):
    from timm.data import create_transform, Mixup

    rank, world = data.rank, data.world
    assert model.load_sdt_stem(args.stem) == 30
    model.patch_embed = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model.patch_embed)
    model.cuda()
    # Keep the stem in the optimizer throughout both stages.
    opt = optimizer(model)
    ema = EMA(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=R["init_scale"])
    mix = Mixup(
        mixup_alpha=R["mixup"],
        cutmix_alpha=R["cutmix"],
        prob=R["mix_probability"],
        label_smoothing=R["label_smoothing"],
        num_classes=1000,
    )
    peak = {"ema": -1, "model": -1}
    seen = 0
    ddp = None
    strong = create_transform(
        input_size=224,
        is_training=True,
        interpolation="bicubic",
        auto_augment=R["randaugment"],
        scale=(0.12, 1.0),
        re_prob=R["erasing"],
    )
    light = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.2, 1.0), interpolation=BICUBIC),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )
    trainset = ImageFolder(args.root / "train", strong)
    assert len(trainset) == 1281167 and len(trainset.classes) == 1000
    sampler = DistributedSampler(
        trainset, num_replicas=world, rank=rank, shuffle=True, seed=R["seed"]
    )
    batches = DataLoader(
        trainset,
        batch_size=R["stage_batches"][0],
        sampler=sampler,
        pin_memory=True,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers else None,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, R["epochs"] + 1):
        if epoch in (1, 1 + R["frozen_epochs"]):
            del ddp
            model.set_stem_frozen(epoch == 1)
            ddp = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[rank],
                gradient_as_bucket_view=True,
                broadcast_buffers=False,
                bucket_cap_mb=R["bucket_cap_mb"],
            )
        ddp.train()
        sampler.set_epoch(epoch)
        cooldown = epoch > R["epochs"] - R["cooldown_epochs"]
        trainset.transform = light if cooldown else strong
        for idx, (x, y) in enumerate(batches):
            lr, stem = learning_rates(epoch, idx / len(batches), world)
            for group in opt.param_groups:
                group["lr"] = stem if group["stem"] else lr
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            smooth = R["label_smoothing"]
            if not cooldown and len(x) % 2 == 0:
                x, y = mix(x, y)
                smooth = 0.0
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(ddp(x), y, label_smoothing=smooth)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            seen += len(x) * world
            if torch.isfinite(norm):
                ema.update(seen, len(x) * world)
            if rank == 0 and idx % 120 == 0:
                print(
                    json.dumps(dict(epoch=epoch, step=idx, loss=float(loss), lr=lr, stem_lr=stem)),
                    flush=True,
                )
        if epoch % R["full_eval_interval"] == 0 or epoch >= R["full_eval_from"]:
            for tag, net in [("model", model), ("ema", ema.model)]:
                result = score(net, data, tag, epoch)
                if rank == 0 and result["top1"] > peak[tag]:
                    peak[tag] = result["top1"]
                    torch.save(net.state_dict(), args.out / f"best_{tag}.pth")
        if rank == 0:
            torch.save(
                dict(
                    epoch=epoch,
                    model=model.state_dict(),
                    ema=ema.model.state_dict(),
                    opt=opt.state_dict(),
                    scaler=scaler.state_dict(),
                ),
                args.out / "last.tmp",
            )
            (args.out / "last.tmp").replace(args.out / "last.pth")
        dist.barrier()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("outputs/imagenet_1k"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--crop", type=float, default=0.875, choices=[0.875, 0.95])
    cli.add_argument("--unpruned", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--eval", type=Path)
    mode.add_argument("--stem", type=Path)
    args = cli.parse_args()
    rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = False
    if world > 1 or args.stem:
        dist.init_process_group("nccl")
        assert rank == dist.get_rank()
    random.seed(R["seed"])
    np.random.seed(R["seed"])
    torch.manual_seed(R["seed"])
    model = create_model(prune=not args.unpruned)
    data = Validation(args.root, args.workers, rank, world)
    if args.eval:
        model.load_state_dict(
            torch.load(args.eval, map_location="cpu", weights_only=True), strict=True
        )
        model.cuda().eval()
        row = score(model, data, "eval", None, crop=args.crop, audit=True)
        row["batch_invariance"] = batch_invariance(model, next(data.val(crop=args.crop))[0][:8])
        if rank == 0:
            print(json.dumps(row, allow_nan=False))
    else:
        train(args, model, data)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
