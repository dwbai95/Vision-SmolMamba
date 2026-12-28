"""FP32 segmented selective scan for the two directions of Vision-SmolMamba."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _up(x, distance: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
        constraints="=f,f,r",
        args=[x, distance],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _input(U, DT, index, valid, bias, skip):
    u = tl.load(U + index, valid, 0.0).to(tl.float32)
    dt = tl.load(DT + index, valid, 0.0).to(tl.float32) + bias
    delta = tl.where(dt <= 20.0, libdevice.log1p(tl.exp(dt)), dt)
    return u, delta, skip * u


@triton.jit
def _coeff(p, valid, M, u, dt, log2_a):
    drive = tl.load(p, valid, 0.0).to(tl.float32) * (dt * u)
    readout = tl.load(p + 16 * M, valid, 0.0).to(tl.float32)
    return tl.exp2(log2_a * dt), drive, readout


@triton.jit
def _scan(U, DT, BC, A, D, Bias, Cu, Y, M, LANES: tl.constexpr, ITEMS: tl.constexpr):
    # One program handles one sample and one direction. A lane owns ITEMS
    # consecutive positions. Both directions write in the original token order.
    direction = tl.program_id(2)
    sample = tl.program_id(1)
    start = tl.load(Cu + sample)
    length = tl.load(Cu + sample + 1) - start
    i = tl.arange(0, 128)
    c = tl.program_id(0) * (128 // LANES) + i // LANES + 512 * direction
    lane = i % LANES
    j = lane * ITEMS
    pos = start + tl.where(direction == 0, j, length - 1 - j)
    step = 1 - 2 * direction
    bias = tl.load(Bias + c)
    skip = tl.load(D + c)
    # Keep loop-carried state in scalar registers (Triton 3.1).
    base_u = c * M + pos
    u0, d0, y0 = _input(U, DT, base_u + 0 * step, j + 0 < length, bias, skip)
    u1, d1, y1 = _input(U, DT, base_u + 1 * step, j + 1 < length, bias, skip)
    u2, d2, y2 = _input(U, DT, base_u + 2 * step, j + 2 < length, bias, skip)
    u3, d3, y3 = _input(U, DT, base_u + 3 * step, j + 3 < length, bias, skip)
    if ITEMS == 8:
        u4, d4, y4 = _input(U, DT, base_u + 4 * step, j + 4 < length, bias, skip)
        u5, d5, y5 = _input(U, DT, base_u + 5 * step, j + 5 < length, bias, skip)
        u6, d6, y6 = _input(U, DT, base_u + 6 * step, j + 6 < length, bias, skip)
        u7, d7, y7 = _input(U, DT, base_u + 7 * step, j + 7 < length, bias, skip)

    for state in tl.range(16):
        log2_a = tl.load(A + c * 16 + state) * 1.4426950408889634
        # Each direction has 32 projection channels followed by B and C (16 each).
        base = BC + (64 * direction + 32 + state) * M + pos
        a0, b0, read0 = _coeff(base + 0 * step, j + 0 < length, M, u0, d0, log2_a)
        a1, b1, read1 = _coeff(base + 1 * step, j + 1 < length, M, u1, d1, log2_a)
        a2, b2, read2 = _coeff(base + 2 * step, j + 2 < length, M, u2, d2, log2_a)
        a3, b3, read3 = _coeff(base + 3 * step, j + 3 < length, M, u3, d3, log2_a)
        if ITEMS == 8:
            a4, b4, read4 = _coeff(base + 4 * step, j + 4 < length, M, u4, d4, log2_a)
            a5, b5, read5 = _coeff(base + 5 * step, j + 5 < length, M, u5, d5, log2_a)
            a6, b6, read6 = _coeff(base + 6 * step, j + 6 < length, M, u6, d6, log2_a)
            a7, b7, read7 = _coeff(base + 7 * step, j + 7 < length, M, u7, d7, log2_a)

        # Compose the lane's affine recurrence, then scan lane prefixes.
        prod, value = a0, b0
        prod *= a1
        value = tl.fma(a1, value, b1)
        prod *= a2
        value = tl.fma(a2, value, b2)
        prod *= a3
        value = tl.fma(a3, value, b3)
        if ITEMS == 8:
            prod *= a4
            value = tl.fma(a4, value, b4)
            prod *= a5
            value = tl.fma(a5, value, b5)
            prod *= a6
            value = tl.fma(a6, value, b6)
            prod *= a7
            value = tl.fma(a7, value, b7)
        for shift in tl.static_range(5):
            if (1 << shift) < LANES:
                prev = _up(value, 1 << shift)
                factor = _up(prod, 1 << shift)
                value = tl.where(lane >= (1 << shift), tl.fma(prod, prev, value), value)
                prod = tl.where(lane >= (1 << shift), prod * factor, prod)

        # Exclusive prefix initializes the recurrence. Lane zero starts at rest.
        h = tl.where(lane > 0, _up(value, 1), 0.0)
        h = tl.fma(a0, h, b0)
        y0 = tl.fma(h, read0, y0)
        h = tl.fma(a1, h, b1)
        y1 = tl.fma(h, read1, y1)
        h = tl.fma(a2, h, b2)
        y2 = tl.fma(h, read2, y2)
        h = tl.fma(a3, h, b3)
        y3 = tl.fma(h, read3, y3)
        if ITEMS == 8:
            h = tl.fma(a4, h, b4)
            y4 = tl.fma(h, read4, y4)
            h = tl.fma(a5, h, b5)
            y5 = tl.fma(h, read5, y5)
            h = tl.fma(a6, h, b6)
            y6 = tl.fma(h, read6, y6)
            h = tl.fma(a7, h, b7)
            y7 = tl.fma(h, read7, y7)

    tl.store(Y + base_u + 0 * step, y0, j + 0 < length)
    tl.store(Y + base_u + 1 * step, y1, j + 1 < length)
    tl.store(Y + base_u + 2 * step, y2, j + 2 < length)
    tl.store(Y + base_u + 3 * step, y3, j + 3 < length)
    if ITEMS == 8:
        tl.store(Y + base_u + 4 * step, y4, j + 4 < length)
        tl.store(Y + base_u + 5 * step, y5, j + 5 < length)
        tl.store(Y + base_u + 6 * step, y6, j + 6 < length)
        tl.store(Y + base_u + 7 * step, y7, j + 7 < length)


def scan(u, dt, bc, transition, skip, bias, cu, width):
    """Match the reference parallel reduction tree for each sequence-width range."""
    assert u.is_contiguous() and dt.is_contiguous() and bc.is_contiguous()
    lanes, items = {64: (16, 4), 128: (32, 4), 256: (32, 8)}[width]
    out = torch.zeros_like(u, dtype=torch.float32)
    _scan[(512 * lanes // 128, len(cu) - 1, 2)](
        u, dt, bc, transition, skip, bias, cu, out, u.shape[-1], lanes, items, num_warps=4
    )
    return out
