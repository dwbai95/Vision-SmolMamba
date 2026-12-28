"""Pure supervised optimization. Preserve optimizer group order across both stages."""

import math
import torch

ARCH = dict(
    num_classes=1000,
    embed_dim=512,
    depth=8,
    d_state=16,
    d_conv=3,
    mlp_ratio=4.0,
    drop_path_rate=0.1,
    time_threshold=3,
    activity_ratio=0.0,
    T=4,
    tau=2.0,
    stem_ckpt_stages=0,
)
RECIPE = dict(
    epochs=310,
    frozen_epochs=10,
    stage_batches=[128, 128],
    base_lr=0.0006,
    initial_lr=1e-5,
    min_lr=1e-6,
    stage2_lr_scale="sqrt(stage2_batch / 64)",
    stem_fraction=0.4,
    stem_warmup=10,
    lr_multiplier="sqrt(world_size / 6)",
    optimizer="fused AdamW",
    betas=[0.9, 0.999],
    weight_decay=0.05,
    grad_clip=1.0,
    amp="fp16",
    init_scale=128.0,
    ema=0.9998,
    ema_reference_samples=512,
    ema_warmup="min(0.9998,(1+s/512)/(10+s/512))",
    cooldown_epochs=20,
    mixup=0.4,
    cutmix=1.0,
    mix_probability=0.8,
    randaugment="rand-m7-mstd0.5-inc1",
    erasing=0.1,
    label_smoothing=0.1,
    sync_stem_bn=True,
    seed=7482,
    distillation=False,
    crop_pct=0.875,
    interpolation="bicubic",
    full_eval_interval=5,
    full_eval_from=281,
    train_root="train",
    eval_root="val",
    allocator="expandable_segments:True",
    max_gpus=8,
    bucket_cap_mb=25,
    checkpoint_steps=480,
)


def stage(epoch):
    return 1 if epoch <= 10 else 2


def learning_rates(epoch, pos, world):
    t = (epoch - 1) + pos
    peak = RECIPE["base_lr"] * math.sqrt(world / 6)
    if epoch <= 10:
        return RECIPE["initial_lr"] + (peak - RECIPE["initial_lr"]) * t / 10, 0.0
    peak *= math.sqrt(RECIPE["stage_batches"][1] / 64)
    floor = RECIPE["min_lr"]
    lr = floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (t - 10) / 300))
    return lr, lr * RECIPE["stem_fraction"] * min(1.0, (t - 10) / RECIPE["stem_warmup"])


def optimizer(model):
    groups = {
        (stem, wd): dict(params=[], stem=stem, weight_decay=wd)
        for stem in [False, True]
        for wd in [0.0, RECIPE["weight_decay"]]
    }
    for name, p in model.named_parameters():
        exclude = (
            p.ndim <= 1
            or name.endswith((".bias", ".A_logs", ".Ds", ".dt_projs_bias"))
            or getattr(p, "_no_weight_decay", False)
        )
        groups[name.startswith("patch_embed."), 0.0 if exclude else RECIPE["weight_decay"]][
            "params"
        ].append(p)
    return torch.optim.AdamW(
        list(groups.values()), lr=RECIPE["initial_lr"], betas=tuple(RECIPE["betas"]), fused=True
    )


class EMA:
    def __init__(self, model):
        import copy

        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.live, self.shadow, self.counters, self.sources = [], [], [], []
        src = model.state_dict()
        for name, dst in self.model.state_dict().items():
            if dst.is_floating_point():
                self.shadow.append(dst)
                self.live.append(src[name])
            else:
                self.counters.append(dst)
                self.sources.append(src[name])

    @torch.no_grad()
    def update(self, seen, images):
        t = seen / RECIPE["ema_reference_samples"]
        decay = min(RECIPE["ema"], (1 + t) / (10 + t)) ** (images / RECIPE["ema_reference_samples"])
        torch._foreach_lerp_(self.shadow, self.live, 1 - decay)
        torch._foreach_copy_(self.counters, self.sources)
        return decay
