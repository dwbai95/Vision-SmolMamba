"""Train one seed or evaluate a published two-block classifier."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models import create_model
from evaluation.energy_audit import track_tokens, batch_invariance
from evaluation.small_energy import Energy
from .recipe import EMA
from .data import split, Images, mix

CONFIG = Path(__file__).resolve().parents[1] / "config"


def rate(cfg, frac):
    if frac < cfg["warmup"]:
        return cfg["initial_lr"] + (cfg["lr"] - cfg["initial_lr"]) * frac / cfg["warmup"]
    u = min(1, (frac - cfg["warmup"]) / (cfg["epochs"] - cfg["cosine_cooldown"] - cfg["warmup"]))
    return cfg["min_lr"] + (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(u * math.pi)) * 0.5


def make_opt(model, cfg):
    decay, exclude = [], []
    for name, p in model.named_parameters():
        exempt = (
            p.ndim <= 1
            or name.endswith((".bias", ".A_logs", ".Ds", ".dt_projs_bias"))
            or getattr(p, "_no_weight_decay", False)
        )
        (exclude if exempt else decay).append(p)
    return torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg["weight_decay"]),
            dict(params=exclude, weight_decay=0.0),
        ],
        lr=cfg["lr"],
        fused=True,
    )


@torch.no_grad()
def ema_step(ema, cfg, step):
    decay = min(cfg["ema_decay"], (1 + step) / (10 + step))
    torch._foreach_lerp_(ema.shadow, ema.live, 1 - decay)
    torch._foreach_copy_(ema.counters, ema.sources)


def bn_snapshot(m):
    return torch.cat(
        [
            b.flatten().float()
            for k, b in m.named_buffers()
            if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ]
    )


@torch.no_grad()
def evaluate(m, cfg, images, test, counter=None):
    m.eval()
    assert all(not mod.training for mod in m.modules())
    before = bn_snapshot(m)
    x, y, _ = test
    totals = torch.zeros(6, dtype=torch.int64, device="cuda")
    with track_tokens(m) as kept:
        for i in range(0, len(x), cfg["batch"]):
            kept.clear()
            b = images(x[i : i + cfg["batch"]])
            target = y[i : i + cfg["batch"]]
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(b)
            hit = out.topk(5, dim=1).indices.eq(target[:, None])
            totals[0] += len(b)
            totals[1] += hit[:, 0].sum()
            totals[2] += hit.sum()
            totals[3] += (~torch.isfinite(out)).sum()
            totals[4:] += torch.stack(kept).sum(dim=1)
    n, top1, top5, bad, k1, k2 = totals.tolist()
    assert n == len(x) and bad == 0 and n <= k2 <= k1 <= 64 * n
    assert torch.isfinite(before).all() and torch.equal(before, bn_snapshot(m))
    result = dict(
        n=n,
        correct=top1,
        correct5=top5,
        top1=100 * top1 / n,
        top5=100 * top5 / n,
        kept_counts=[k1, k2],
        mean_kept_tokens=[k1 / n, k2 / n, (k1 + k2) / (2 * n)],
        retention_pct=[100 * k1 / (64 * n), 100 * k2 / (64 * n), 100 * (k1 + k2) / (128 * n)],
        bn_unchanged=True,
    )
    if counter is not None:
        result["energy"] = counter.finish(n, [k1, k2])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["cifar10", "cifar100", "cifar10_dvs", "dvs128_gesture"])
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    cli.add_argument("--eval", type=Path)
    cli.add_argument("--out", type=Path, default=Path("outputs"))
    args = cli.parse_args()
    cfg = json.loads((CONFIG / (args.dataset + ".json")).read_text())
    cfg["seed"] = args.seed
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = create_model(args.dataset).cuda()
    images = Images(cfg)
    test = split(cfg, args.root, False)
    if args.eval:
        model.load_state_dict(
            torch.load(args.eval, map_location="cpu", weights_only=True), strict=True
        )
        model.eval()
        counter = Energy(model, cfg)
        try:
            metrics = evaluate(model, cfg, images, test, counter)
        finally:
            counter.close()
        metrics["fp32_batch_invariance"] = batch_invariance(model, images(test[0][:8]).float())
        print(json.dumps(metrics, allow_nan=False))
        return
    folder = args.out / args.dataset / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    ema = EMA(model)
    opt = make_opt(model, cfg)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=4000)
    train_x, train_y, _ = split(cfg, args.root, True)
    best, updates = -1, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        torch.manual_seed(args.seed * 10000 + epoch)
        np.random.seed(args.seed * 10000 + epoch)
        batches = torch.randperm(len(train_x), device="cuda").split(cfg["batch"])
        for i, idx in enumerate(batches):
            lr = rate(cfg, epoch - 1 + i / len(batches))
            for group in opt.param_groups:
                group["lr"] = lr
            x, target = mix(cfg, epoch, images(train_x.index_select(0, idx), True), train_y[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), target, label_smoothing=cfg["label_smoothing"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], foreach=True
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            if not torch.isfinite(norm):
                scaler.update(new_scale=scaler.get_scale() / 2)
                continue
            scaler.step(opt)
            scaler.update()
            updates += 1
            ema_step(ema, cfg, updates)
        row = evaluate(ema.model, cfg, images, test)
        print(json.dumps(dict(epoch=epoch, updates=updates, **row)), flush=True)
        if row["correct"] > best:
            best = row["correct"]
            torch.save(ema.model.state_dict(), folder / "best_eval.pth")
    torch.save(ema.model.state_dict(), folder / "final.pth")
    torch.save(model.state_dict(), folder / "final_raw.pth")


if __name__ == "__main__":
    main()
