import torch
import triton
import triton.language as tl


@triton.jit
def _count(X, Out, N, B: tl.constexpr):
    p = tl.program_id(0)
    i = p * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0.0).to(tl.float32)
    ones = tl.sum((x == 1.0).to(tl.int32), axis=0)
    bad = tl.sum(((x != 0.0) & (x != 1.0)).to(tl.int32), axis=0)
    gt1 = tl.sum((x > 1.0).to(tl.int32), axis=0)
    tl.store(Out + p * 3, ones)
    tl.store(Out + p * 3 + 1, bad)
    tl.store(Out + p * 3 + 2, gt1)


def counts(x):
    x = x.detach().contiguous()
    partial = torch.empty((triton.cdiv(x.numel(), 4096), 3), device=x.device, dtype=torch.int32)
    _count[(partial.size(0),)](x, partial, x.numel(), 4096)
    return partial.sum(dim=0, dtype=torch.int64)
