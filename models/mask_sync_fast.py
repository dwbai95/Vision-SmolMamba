"""Zero-sync Triton Masked SyncBN on standard nn.BatchNorm1d parameters and buffers.

Safe for both single-GPU and multi-GPU DDP (no host reads of mask sizes).
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _partials(
    X,
    Mask,
    G,
    Center,
    P,
    R,
    L,
    C: tl.constexpr,
    LAST: tl.constexpr,
    BWD: tl.constexpr,
    RB: tl.constexpr,
    CB: tl.constexpr,
):
    r = tl.program_id(0) * RB + tl.arange(0, RB)
    c = tl.program_id(1) * CB + tl.arange(0, CB)
    valid = tl.load(Mask + r, r < R, 0).to(tl.int1)
    i = ((r // L) * C * L + r % L)[:, None] + c[None, :] * L
    ix = (r[:, None] * C + c[None, :]) if LAST else i
    x = tl.load(X + ix, r[:, None] < R, 0.0).to(tl.float32)
    z = tl.load(Center + c).to(tl.float32)
    d = tl.where(valid[:, None], x - z[None, :], 0.0)
    if BWD:
        u = tl.load(G + i, r[:, None] < R, 0.0).to(tl.float32)
        u = tl.where(valid[:, None], u, 0.0)
    else:
        u = d
    dst = tl.program_id(0) * 2 * C + c
    tl.store(P + dst, tl.sum(u, axis=0))
    tl.store(P + dst + C, tl.sum(u * d, axis=0))


@triton.jit
def _normalize(
    X,
    Mask,
    Mean,
    Inv,
    W,
    Bias,
    Y,
    G,
    Sums,
    Count,
    N,
    L,
    C: tl.constexpr,
    LAST: tl.constexpr,
    BWD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = (i // L) % C
    r = (i // (C * L)) * L + (i % L)
    valid = tl.load(Mask + r, i < N, 0).to(tl.int1)
    ix = (r * C + c) if LAST else i
    x = tl.load(X + ix, i < N, 0.0).to(tl.float32)
    inv = tl.load(Inv + c)
    h = (x - tl.load(Mean + c)) * inv
    w = tl.load(W + c)
    if BWD:
        u = tl.load(G + i, i < N, 0.0).to(tl.float32)
        n = tl.load(Count)
        correction = (tl.load(Sums + c) + h * tl.load(Sums + c + C) * inv) / tl.maximum(n, 1.0)
        y = (u - tl.where(n > 1, correction, 0.0)) * w * inv
    else:
        y = h * w + tl.load(Bias + c)
    tl.store(Y + i, tl.where(valid, y, 0.0), i < N)


def _partials_sum(
    x: torch.Tensor, mask: torch.Tensor, center: torch.Tensor, grad: torch.Tensor = None
):
    b, c, l = x.shape
    last = x.stride(1) == 1
    rb, cb = (128, 32) if last else (512, 8)
    p = x.new_empty((triton.cdiv(b * l, rb), 2, c), dtype=torch.float32)
    _partials[(p.shape[0], c // cb)](
        x, mask, grad, center, p, b * l, l, c, last, grad is not None, rb, cb
    )
    return p.sum(0)


def _transform(x, mask, mean, inv, w, bias, grad=None, sums=None, n=None):
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _normalize[(triton.cdiv(x.numel(), 1024),)](
        x,
        mask,
        mean,
        inv,
        w,
        bias,
        out,
        grad,
        sums,
        n,
        x.numel(),
        x.size(2),
        x.size(1),
        x.stride(1) == 1,
        grad is not None,
        1024,
    )
    return out


class _MaskedSyncBNFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, w, bias, layer):
        c = x.size(1)
        assert c % 32 == 0 and (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
        mask = mask.contiguous()
        pivot = layer.running_mean
        packed = torch.cat(
            (_partials_sum(x, mask, pivot).flatten(), mask.sum(dtype=torch.float32).reshape(1))
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed)
        n = packed[-1]
        d, ss = packed[:-1].view(2, c).unbind()
        denom = n.clamp_min(1.0)
        d = d / denom
        var = (ss / denom - d.square()).clamp_min_(0.0)
        mean = torch.where(n > 1, pivot + d, pivot)
        inv = torch.rsqrt(torch.where(n > 1, var, layer.running_var) + layer.eps)
        layer.num_batches_tracked.add_(n.ne(1).to(layer.num_batches_tracked.dtype))
        mom = (
            layer.momentum
            if layer.momentum is not None
            else layer.num_batches_tracked.float().clamp_min(1.0).reciprocal()
        )
        factor = (n > 1).float() * mom
        pivot.lerp_(mean, factor)
        layer.running_var.lerp_(var * n / (n - 1).clamp_min(1.0), factor)
        ctx.save_for_backward(x, mask, w, mean, inv, n)
        return _transform(x, mask, mean, inv, w, bias)

    @staticmethod
    def backward(ctx, grad):
        x, mask, w, mean, inv, n = ctx.saved_tensors
        grad = grad.contiguous()
        sums = _partials_sum(x, mask, mean, grad)
        db = sums[0].clone()
        dw = sums[1] * inv
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
        dx = _transform(x, mask, mean, inv, w, None, grad, sums, n)
        return dx, None, dw, db, None


def masked_bn(layer: torch.nn.BatchNorm1d, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not layer.training:
        return layer(x).masked_fill(~mask[:, None, :], 0)
    return _MaskedSyncBNFunc.apply(x, mask, layer.weight, layer.bias, layer)
