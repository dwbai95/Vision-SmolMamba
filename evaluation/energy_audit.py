"""Read-only center-crop scoring, deterministic sample comparison, and unified 45 nm audit."""

from contextlib import contextmanager
import torch
import torch.distributed as dist


def reset_net(model):
    """Voltage is reset inside each FastLIF call."""
    return None


def event(kind, **fields):
    if kind != "retention_diagnostic":
        print(kind, fields, flush=True)


MAC = 4.6e-9  # mJ
AC = 0.9e-9
SDT_TOP1 = 74.484
SDT_MJ = 6.6946
SPIKE_CONVS = ("in_proj_conv", "conv2d_conv", "conv2d_b_conv", "mlp_fc1_conv", "mlp_fc2_conv")
STEM_CONVS = ("proj_conv1", "proj_conv2", "proj_conv3", "rpe_conv")


def reduce(x, op=dist.ReduceOp.SUM):
    if dist.is_initialized():
        dist.all_reduce(x, op=op)
    return x


def primary():
    return not dist.is_initialized() or dist.get_rank() == 0


def counts(x):
    if x.is_cuda:
        from ._counts import counts as fast_counts

        return fast_counts(x)
    return torch.stack([(x == 1).sum(), ((x != 0) & (x != 1)).sum(), (x > 1).sum()])


class SpikeAudit:
    def __init__(self, model):
        self.names = ["patch_embed." + name for name in STEM_CONVS]
        self.names.extend(f"layers.{i}.{op}" for i in range(8) for op in SPIKE_CONVS)
        self.names.append("head")
        self.stats = torch.zeros(
            len(self.names), 5, device=next(model.parameters()).device, dtype=torch.long
        )
        self.handles = []
        self.model = model
        self.spatial = {}
        modules = {
            name
            for name, m in model.named_modules()
            if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear))
        }
        assert modules - set(self.names) == {"patch_embed.proj_conv"} | {
            f"layers.{i}.out_proj_conv" for i in range(8)
        }
        for i, name in enumerate(self.names):
            self.handles.append(model.get_submodule(name).register_forward_hook(self.hook(i, name)))

    def hook(self, i, name):
        def add(m, inputs, y):
            x = inputs[0]
            self.stats[i, :3].add_(counts(x))
            self.stats[i, 3].add_(x.numel())
            self.stats[i, 4].add_(x.shape[1] if name == "head" else x.shape[0] // 4)
            if name.startswith("patch_embed."):
                self.spatial[name] = y.size(-2) * y.size(-1)

        return add

    def close(self):
        for h in self.handles:
            h.remove()

    def finish(self, n, kept):
        rows = reduce(self.stats).tolist()
        events = dict(zip(self.names, rows))
        layers = {}

        def analog(name, mac):
            layers[name] = dict(mac_per_image=mac, mj=mac * MAC)
            return mac * MAC

        def sop(name, positions):
            m = self.model.get_submodule(name)
            channels = m.in_features if name == "head" else m.in_channels
            ones, bad, gt1, checked, images = events[name]
            sites = 4 * positions * channels
            assert images == n and 0 <= ones <= sites <= checked and sites > 0, (
                name,
                images,
                n,
                ones,
                sites,
                checked,
            )
            # rate * T * mean logical positions * dense MACs per position
            ops = ones * m.weight.numel() / channels / n
            layers[name] = dict(
                images=images,
                events=ones,
                logical_sites=sites,
                checked_elements=checked,
                non_binary=bad,
                gt1=gt1,
                input_rate=ones / sites,
                sop_per_image=ops,
                mj=ops * AC,
            )
            return ops * AC

        stem = analog(
            "patch_embed.proj_conv", 224 * 224 * self.model.patch_embed.proj_conv.weight.numel()
        )
        stem_spikes = sum(sop(k, n * s) for k, s in self.spatial.items())
        assert len(self.spatial) == 4
        blocks_ac = blocks_mac = 0.0
        for i, b in enumerate(self.model.layers):
            prefix = f"layers.{i}."
            before = 196 * n if i == 0 else kept[i - 1]
            for op in SPIKE_CONVS:
                blocks_ac += sop(prefix + op, before if op == "in_proj_conv" else kept[i])
            channels = b.k_group * b.dim
            for op, cost in [
                ("x_proj", b.x_proj_weight.numel()),
                ("dt_proj", b.dt_projs_weight.numel()),
                ("bidirectional_scan_with_D", (9 * channels * b.d_state + channels) / 2),
                ("out_proj_conv", b.out_proj_conv.weight.numel()),
            ]:
                blocks_mac += analog(prefix + op, kept[i] * cost / n)
        head = sop("head", n)
        total = stem + stem_spikes + blocks_ac + blocks_mac + head
        bad = sum(r[1] for r in rows)
        gt1 = sum(r[2] for r in rows)
        assert not bad and not gt1, [(k, r) for k, r in events.items() if r[1] or r[2]]
        return dict(
            images=n,
            technology_nm=45,
            MAC_pJ=4.6,
            AC_pJ=0.9,
            spike_layers=len(events),
            checked_elements=sum(r[3] for r in rows),
            non_binary=bad,
            gt1=gt1,
            stem_proj_conv_mac_mj=stem,
            stem_sop_mj=stem_spikes,
            stem_mj=stem + stem_spikes,
            blocks_ac_mj=blocks_ac,
            blocks_analog_mac_mj=blocks_mac,
            head_sop_mj=head,
            total_mj=total,
            sdt_mj=SDT_MJ,
            savings_pct=(1 - total / SDT_MJ) * 100,
            layers=layers,
        )


@contextmanager
def track_tokens(model):
    out = []

    def observe(m, inputs, result):
        out.append(result[1].sum(1))

    handles = [block.pathfinder.register_forward_hook(observe) for block in model.layers]
    try:
        yield out
    finally:
        for handle in handles:
            handle.remove()


def retention(kept, n):
    means = [v / n for v in kept]
    assert len(means) == 8
    issues = []
    for i, t in enumerate(means):
        prev = 196 if i == 0 else means[i - 1]
        if t > prev or t < 1:
            issues.append(f"block {i + 1} violates monotonic prefix, {prev} to {t}")
        if t == prev or t <= 1:
            issues.append(f"block {i + 1} saturated, {prev} to {t}")
    if issues and primary():
        event("retention_diagnostic", issues=issues, mean_kept_tokens=means)
    assert all(1 <= v <= u for u, v in zip([196] + means, means)), means
    avg = sum(means) / 8
    return dict(
        mean_kept_tokens=avg,
        retention_pct=avg * 100 / 196,
        block_mean_kept_tokens=means,
        block_retention_pct=[100 * m / 196 for m in means],
    )


@torch.no_grad()
def score(model, data, tag, epoch, n=50000, crop=0.875, audit=False):
    model.eval()
    reset_net(model)
    assert all(not m.training for m in model.modules())
    buffers = list(model.buffers())
    before = torch.cat([b.reshape(-1).double() for b in buffers])
    totals = torch.zeros(12, device=next(model.parameters()).device, dtype=torch.long)
    counter = SpikeAudit(model) if audit else None
    try:
        with track_tokens(model) as tokens:
            for x, y in data.val(n, crop):
                tokens.clear()
                with torch.autocast("cuda", torch.float16, enabled=x.is_cuda):
                    logits = model(x)
                reset_net(model)
                hit = logits.topk(5, dim=1).indices.eq(y[:, None])
                totals[0] += len(y)
                totals[1] += hit[:, 0].sum()
                totals[2] += hit.sum()
                totals[3] += (~torch.isfinite(logits)).sum()
                totals[4:] += torch.stack(tokens).sum(1)
    finally:
        if counter:
            counter.close()
    seen, c1, c5, bad, *kept = reduce(totals).tolist()
    assert seen == n and bad == 0, (seen, n, bad)
    assert torch.isfinite(before).all() and torch.equal(
        before, torch.cat([b.reshape(-1).double() for b in buffers])
    )
    result = dict(
        tag=tag,
        epoch=epoch,
        images=n,
        crop_pct=crop,
        correct=c1,
        correct5=c5,
        top1=100 * c1 / n,
        top5=100 * c5 / n,
        bn_unchanged=True,
        kept_counts=kept,
        **retention(kept, n),
    )
    if primary():
        event("validation", **result)
    if counter:
        result["energy"] = counter.finish(n, kept)
    return result


@torch.no_grad()
def batch_invariance(model, x):
    assert len(x) == 8 and x.dtype == torch.float32
    model.eval()
    reset_net(model)
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cuda", enabled=False), track_tokens(model) as tokens:

            def run(inp):
                tokens.clear()
                logits = model(inp)
                reset_net(model)
                return logits, torch.stack(tokens, dim=1)

            a, lens = run(x)
            each = [run(row[None]) for row in x]
            b = torch.cat([r[0] for r in each])
            one = torch.cat([r[1] for r in each])
            diff = (a - b).abs().max().item()
            exact = torch.equal(lens, one)
            result = dict(
                passed=exact and diff <= 1e-5,
                lengths_exact_match=exact,
                max_abs_logit_diff=diff,
                lengths_b8=lens.tolist(),
                lengths_b1=one.tolist(),
            )
            assert result["passed"], result
            return result
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev
