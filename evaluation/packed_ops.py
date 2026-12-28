"""Stable SST-TP packing, temporal depthwise filters and packed projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _select(Act, Prev, Ids, Ks, M, FIRST: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    # At zero threshold, count * length > sum is the exact integer test.
    # The fallback uses all four steps and breaks ties by local position.
    b = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    if FIRST:
        p = b * N
        n = N
    else:
        p = tl.load(Prev + b)
        n = tl.load(Prev + b + 1) - p
    keep = tl.full((BLOCK,), 0, tl.int32)
    all4 = tl.full((BLOCK,), 0, tl.int32)
    for t in tl.static_range(4):
        a = tl.load(Act + t * M + p + j, j < n, 0.0).to(tl.int32)
        if t < 3:
            keep = keep | ((a * n > tl.sum(a, 0)) & (j < n)).to(tl.int32)
        all4 += a
    k = tl.sum(keep, 0)
    if k == 0:
        best = tl.argmax(tl.where(j < n, all4, -1), 0, tie_break_left=True)
        keep = (j == best).to(tl.int32)
        k = 1
    dst = tl.cumsum(keep, 0) - 1
    tl.store(Ids + b * N + dst, j, keep > 0)
    tl.store(Ks + b, k)


@triton.jit
def _prefix(Ks, Cu, Code, B: tl.constexpr, NB: tl.constexpr):
    b = tl.arange(0, NB)
    k = tl.load(Ks + b, b < B, 0).to(tl.int32)
    # One host read encodes total length and the maximum (always below 256).
    tl.store(Code, tl.sum(k, 0) * 256 + tl.max(k, 0))
    tl.store(Cu, 0)
    tl.store(Cu + b + 1, tl.cumsum(k, 0), b < B)


@triton.jit
def _pack(
    S,
    X,
    Prev,
    Cu,
    Ids,
    Sout,
    Xout,
    Boundary,
    M,
    B: tl.constexpr,
    FIRST: tl.constexpr,
    BUCKET: tl.constexpr,
    TILE: tl.constexpr,
    N: tl.constexpr,
):
    # Scatter in increasing local position order. Buckets have a single unused tail,
    # never inter-image gaps. Compact both the binary and analog streams together.
    b = tl.program_id(1)
    st = tl.load(Cu + b)
    k = tl.load(Cu + b + 1) - st
    z = tl.program_id(0) * TILE
    if z < k:
        cap = ((tl.load(Cu + B) + BUCKET - 1) // BUCKET) * BUCKET
        j = z + tl.arange(0, TILE)
        idx = tl.load(Ids + b * N + j, j < k, 0)
        tl.store(Boundary + st + j, (j > 0).to(tl.int32) + 2 * (j + 1 < k).to(tl.int32), j < k)
        c = tl.arange(0, 512)
        if FIRST:
            src = b * 512 * N + idx[:, None] + N * c[None, :]
        else:
            src = (tl.load(Prev + b) + idx[:, None]) * 512 + c[None, :]
        out = (st + j[:, None]) * 512 + c[None, :]
        for t in tl.static_range(4):
            s = tl.load(S + src + t * M * 512, j[:, None] < k, 0.0)
            x = tl.load(X + src + t * M * 512, j[:, None] < k, 0.0)
            tl.store(Sout + t * cap * 512 + out, s, j[:, None] < k)
            tl.store(Xout + t * cap * 512 + out, x, j[:, None] < k)
    # Zero only the final incomplete tile, not the entire capacity.
    p = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    if p * TILE < BUCKET:
        end = tl.load(Cu + B)
        cap2 = ((end + BUCKET - 1) // BUCKET) * BUCKET
        q = end + p * TILE + tl.arange(0, TILE)
        tl.store(Boundary + q, 0, q < cap2)
        o = q[:, None] * 512 + tl.arange(0, 512)[None, :]
        for t in tl.static_range(4):
            tl.store(Sout + t * cap2 * 512 + o, 0.0, q[:, None] < cap2)
            tl.store(Xout + t * cap2 * 512 + o, 0.0, q[:, None] < cap2)


def choose_and_pack(x, s, ks, prev, cu, ids, sp, res, edges, code, first, bucket):
    b = len(ks)
    assert x.is_contiguous() and s.is_contiguous()
    n = ids.shape[1]
    assert n in (64, 196)
    m = s.numel() // 2048
    a = s.sum(2, dtype=torch.float32) if first else s.sum(-1, dtype=torch.float32)
    _select[(b,)](a, prev, ids, ks, m, first, n, triton.next_power_of_2(n), num_warps=1)
    _prefix[(1,)](ks, cu, code, b, triton.next_power_of_2(b), num_warps=1)
    _pack[(n // 4, b)](s, x, prev, cu, ids, sp, res, edges, m, b, first, bucket, 4, n, num_warps=4)


@triton.jit
def _dw(
    S,
    Edge,
    W,
    Mean,
    Var,
    Gamma,
    Beta,
    Y,
    M,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    # Apply both filters in original spatial order. BN is evaluated after
    # rounding each convolution to FP16, without changing the learned weights.
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    j = tl.program_id(1) * COLS + tl.arange(0, COLS)
    k = tl.program_id(2)
    ch = j + 512 * k
    edge = tl.load(Edge + i, i < M, 0)
    a = tl.load(W + 3 * ch).to(tl.float16).to(tl.float32)
    b = tl.load(W + 3 * ch + 1).to(tl.float16).to(tl.float32)
    c = tl.load(W + 3 * ch + 2).to(tl.float16).to(tl.float32)
    mu = tl.load(Mean + ch)
    inv = tl.rsqrt(tl.load(Var + ch) + EPS)
    g = tl.load(Gamma + ch)
    beta = tl.load(Beta + ch)
    v = tl.full((ROWS, COLS), 0.0, tl.float32)
    y = tl.full((ROWS, COLS), 0.0, tl.float32)
    for t in tl.static_range(4):
        p = S + (i[:, None] + M * t) * 512 + j[None, :]
        l = tl.load(p - 512, (edge[:, None] & 1) != 0, 0.0).to(tl.float32)
        m = tl.load(p, i[:, None] < M, 0.0).to(tl.float32)
        r = tl.load(p + 512, (edge[:, None] & 2) != 0, 0.0).to(tl.float32)
        h = (l * a[None, :] + m * b[None, :] + r * c[None, :]).to(tl.float16).to(tl.float32)
        h = ((h - mu[None, :]) * inv[None, :]) * g[None, :] + beta[None, :]
        u = h.to(tl.float16).to(tl.float32)
        v = v + (u - v) * 0.5
        y += tl.where(v >= 0.5, 0.25, 0.0)
        v = tl.where(v >= 0.5, 0.0, v)
    tl.store(Y + (ch[None, :] * M + i[:, None]), y, i[:, None] < M)


def dw_params(layer):
    bs = [layer.conv2d_bn, layer.conv2d_b_bn]
    assert bs[0].eps == bs[1].eps == 1e-5 and not any(b.training for b in bs)
    return [torch.cat([layer.conv2d_conv.weight, layer.conv2d_b_conv.weight])] + [
        torch.cat([getattr(b, key) for b in bs])
        for key in ("running_mean", "running_var", "weight", "bias")
    ]


def directional(s, edges, params):
    M = s.shape[1]
    y = s.new_empty(2, 512, M)
    _dw[(triton.cdiv(M, 16), 512 // 64, 2)](s, edges, *params, y, M, 1e-5, 16, 64, num_warps=4)
    return y


@triton.jit
def _pool(X, Cu, Y, M, B: tl.constexpr, CH: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * CH + tl.arange(0, CH)
    t = tl.program_id(2)
    st = tl.load(Cu + b)
    n = tl.load(Cu + b + 1) - st
    j = tl.arange(0, BLOCK)
    x = tl.load(X + (t * M + st + j[:, None]) * 512 + c[None, :], j[:, None] < n, 0.0)
    tl.store(Y + (t * B + b) * 512 + c, tl.sum(x.to(tl.float32), 0))


def pool(x, cu, ks, tokens):
    b = len(ks)
    out = x.new_empty(4, b, 512, dtype=torch.float32)
    block = triton.next_power_of_2(tokens)
    channels = 4096 // block
    _pool[(b, 512 // channels, 4)](x, cu, out, x.shape[1], b, channels, block, num_warps=4)
    return out / ks.to(out.dtype)[None, :, None]


@triton.jit
def _gemm(
    X,
    W,
    Y,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    i = tl.program_id(0) * TM + tl.arange(0, TM)
    j = tl.program_id(1) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    acc = tl.full((TM, TN), 0.0, tl.float32)
    for r in range(K // TK):
        a = tl.load(X + i[:, None] * K + r * TK + k[None, :], i[:, None] < M, 0.0)
        b = tl.load(W + j[None, :] * K + r * TK + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(Y + i[:, None] * N + j[None, :], acc, i[:, None] < M)


def gemm(x, w):
    """Fixed FP32 accumulation avoids reduced-precision split-K projections."""
    assert x.is_contiguous() and w.is_contiguous()
    K = x.shape[-1]
    M = x.numel() // K
    N = w.shape[0]
    y = x.new_empty((*x.shape[:-1], N))
    tm = 64 if M <= 1024 else 128
    _gemm[(triton.cdiv(M, tm), N // 128)](
        x, w.half(), y, M, K, N, tm, 128, 32, num_warps=4, num_stages=3
    )
    return y
