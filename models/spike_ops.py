"""Stateless multi-step FP16 LIF for independent images and compact 3x3 stride-2 pooling."""

from functools import lru_cache
import numpy as np
import torch
import triton
import triton.language as tl

# The SpikingJelly half2 recurrence with hard, detached zero reset, tau=2
# and Sigmoid(alpha=4). Only h is live across backward. For the first stem
# layer, stride=0 reads the same BN result without materializing T copies.
_cuda = r"""
#include <cuda_fp16.h>
extern "C" __global__ void spikes(const half2 *x, half2 *y, half2 *h,
                                  int n, int stride, float threshold, int save, int steps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    half2 z=__float2half2_rn(0.f), one=__float2half2_rn(1.f), decay=__float2half2_rn(.5f);
    half2 v=z, th=__float2half2_rn(threshold);
    #pragma unroll 4
    for (int t=0;t<steps;t++) {
        half2 a=__hadd2_rn(v,__hmul2_rn(decay,__hsub2(x[i+t*stride],v)));
        half2 s=__hgeu2(__hsub2(a,th),z);
        y[i+t*n]=s;
        if (save) h[i+t*n]=a;
        v=__hmul2(a,__hsub2(one,s));
    }
}
extern "C" __global__ void gradients(const half2 *dy, const half2 *h, half2 *dx,
                                     int n, float threshold, int steps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    half2 z=__float2half2_rn(0.f), one=__float2half2_rn(1.f), decay=__float2half2_rn(.5f);
    half2 g=z, th=__float2half2_rn(threshold), alpha=__float2half2_rn(4.f);
    #pragma unroll 4
    for (int t=steps-1;t>=0;t--) {
        int k=i+t*n;
        half2 d=__hsub2(h[k],th);
        half2 f=__h2div(one,__hadd2(one,h2exp(__hneg2(__hmul2(alpha,d)))));
        half2 sg=__hmul2(__hmul2(__hsub2(one,f),f),alpha);
        g=__hmul2(__hmul2(g,decay),__hsub2(one,__hgeu2(d,z)));
        g=__hadd2(g,__hmul2(dy[k],sg));
        dx[k]=__hmul2(g,decay);
    }
}
"""


@lru_cache(maxsize=2)
def _kernel(name):
    import cupy

    return cupy.RawKernel(_cuda, name)


def launch(name, n, *args):
    import cupy

    fn = _kernel(name)
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn(
            ((n + 255) // 256,),
            (256,),
            tuple(np.uint64(x.data_ptr()) if torch.is_tensor(x) else x for x in args),
        )


class ImageLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, save):
        assert x.size(0) > 0 and x[0].is_contiguous() and x[0].numel() % 2 == 0
        assert x.dtype == torch.float16 and x.data_ptr() % 4 == 0
        n = x[0].numel() // 2
        assert x.stride(0) % 2 == 0 and max(n, x.stride(0) // 2) * len(x) < 2**31
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        h = torch.empty_like(y) if save else y
        launch(
            "spikes",
            n,
            x,
            y,
            h,
            np.int32(n),
            np.int32(x.stride(0) // 2),
            np.float32(threshold),
            np.int32(save),
            np.int32(len(x)),
        )
        if save:
            ctx.save_for_backward(h)
            ctx.threshold = threshold
        return y

    @staticmethod
    def backward(ctx, dy):
        (h,) = ctx.saved_tensors
        n = h[0].numel() // 2
        dx = torch.empty_like(h)
        launch(
            "gradients",
            n,
            dy.contiguous(),
            h,
            dx,
            np.int32(n),
            np.float32(ctx.threshold),
            np.int32(len(h)),
        )
        return dx, None, None


@triton.jit
def _pool(X, Y, Index, N, H: tl.constexpr, W: tl.constexpr, SAVE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = (i // (W // 2)) % (H // 2) * 2
    col = i % (W // 2) * 2
    base = i // ((H // 2) * (W // 2)) * (H * W) + row * W + col
    best = tl.full((B,), -1.0, tl.float32)
    pick = tl.full((B,), 0, tl.int32)
    for k in tl.static_range(9):
        r = k // 3 - 1
        c = k % 3 - 1
        ok = (row + r >= 0) & (col + c >= 0) & (i < N)
        val = tl.load(X + base + r * W + c, ok, -1.0).to(tl.float32)
        pick = tl.where(val > best, k, pick)
        best = tl.maximum(best, val)
    tl.store(Y + i, best, i < N)
    if SAVE:
        tl.store(Index + i, pick, i < N)


@triton.jit
def _unpool(DY, Index, DX, N, H: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    r = (i // W) % H
    c = i % W
    base = i // (H * W) * ((H // 2) * (W // 2))
    grad = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(4):
        y = r // 2 + k // 2
        x = c // 2 + k % 2
        loc = base + y * (W // 2) + x
        dy = r - 2 * y + 1
        dx = c - 2 * x + 1
        ok = (i < N) & (dy >= 0) & (dx >= 0) & (y < H // 2) & (x < W // 2)
        hit = tl.load(Index + loc, ok, 255).to(tl.int32) == dy * 3 + dx
        grad += tl.load(DY + loc, ok & hit, 0.0).to(tl.float32)
    tl.store(DX + i, grad, i < N)


class SpikePool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, save):
        h, w = x.shape[-2:]
        assert x.is_contiguous() and h % 2 == w % 2 == 0 and x.numel() < 2**31
        y = x.new_empty((*x.shape[:-2], h // 2, w // 2))
        index = torch.empty_like(y, dtype=torch.uint8) if save else y
        _pool[(triton.cdiv(y.numel(), 256),)](x, y, index, y.numel(), h, w, save, 256)
        if save:
            ctx.save_for_backward(index)
            ctx.shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        (index,) = ctx.saved_tensors
        dx = dy.new_empty(ctx.shape)
        _unpool[(triton.cdiv(dx.numel(), 256),)](
            dy.contiguous(), index, dx, dx.numel(), *ctx.shape[-2:], 256
        )
        return dx, None
