import torch
from types import MethodType
from models.vision_smolmamba import FastLIF, SpikeGuidedSpatioTemporalTokenPruner
from torch import nn
import triton
import triton.language as tl


# Static broadcast needs no expanded frame storage.
@triton.jit
def _lif4_flat_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    stride_t,
    v_th: tl.constexpr,
    inv_tau: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    v = tl.zeros([BLOCK], dtype=tl.float32)
    for t in tl.static_range(4):
        x = tl.load(x_ptr + t * stride_t + offs, mask=mask, other=0.0).to(tl.float32)
        v = v + (x - v) * inv_tau
        s = (v >= v_th).to(tl.float32)
        v = tl.where(s > 0.0, 0.0, v)
        tl.store(out_ptr + t * n_elements + offs, s, mask=mask)


def stateless(b, x):
    assert x.shape[0] == 4 and b.tau == 2.0 and b.v_reset == 0.0
    if not x[0].is_contiguous():
        x = x.contiguous()
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    n = x[0].numel()
    _lif4_flat_kernel[(triton.cdiv(n, 1024),)](
        x, y, n, x.stride(0), v_th=b.v_threshold, inv_tau=0.5, BLOCK=1024
    )
    return y


def compact(p, spikes, valid):
    t, b, c, n = spikes.shape
    pos = torch.arange(n, device=spikes.device).expand(b, n)
    if p.mode == "off":
        return spikes, valid, pos
    a = spikes.sum(dim=2, dtype=torch.float32)
    keep = ((a[:3] * valid.sum(1, keepdim=True) > a[:3].sum(-1, keepdim=True)).any(0)) & valid
    fallback = a.sum(0).masked_fill(~valid, -1).argmax(-1, keepdim=True)
    keep.scatter_(1, fallback, keep.gather(1, fallback) | ~keep.any(1, keepdim=True))
    ids = pos.masked_fill(~keep, n).sort(dim=1).values
    out = ids < n
    ids = ids.clamp_max(n - 1)
    return (
        spikes.gather(3, ids[None, :, None, :].expand(t, b, c, n)).masked_fill(
            ~out[None, :, None, :], 0
        ),
        out,
        ids,
    )


def install(m, padded):
    for b in m.modules():
        if isinstance(b, FastLIF):
            b.forward = MethodType(stateless, b)
        if isinstance(b, SpikeGuidedSpatioTemporalTokenPruner) and padded:
            b.forward = MethodType(compact, b)


# Eager semantics: FP16 conv outputs are rounded *before* eval BN. The residual
# stays analog. Consume the original per-direction CUDA core in FP32 at exact width.
from collections import OrderedDict
from models.dense import scatter_grid
from torchvision.models.detection.image_list import ImageList


@triton.jit
def _select(A, Valid, Ids, Lens, N, BLOCK: tl.constexpr):
    # Stable SST-TP prefix, based on fast_infer_low_batch._ssttp_select_b1_kernel.
    # T=4, phi=3, theta=0. Integer products are exact for all grids used here.
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    v = tl.load(Valid + b * N + i, i < N, 0).to(tl.int1)
    count = tl.sum(v.to(tl.int32), 0)
    keep = tl.full([BLOCK], 0, tl.int32)
    total = tl.full([BLOCK], 0, tl.int32)
    for t in tl.static_range(4):
        a = tl.load(A + (t * tl.num_programs(0) + b) * N + i, v, 0.0).to(tl.int32)
        total += a
        if t < 3:
            keep = keep | ((a * count > tl.sum(a, 0)) & v).to(tl.int32)
    k = tl.sum(keep, 0)
    if k == 0:
        best = tl.argmax(tl.where(v, total, -1), axis=0, tie_break_left=True)
        keep = (i == best).to(tl.int32)
        k = 1
    pos = tl.cumsum(keep, axis=0) - 1
    tl.store(Ids + b * N + pos, i, keep > 0)
    tl.store(Lens + b, k)


@triton.jit
def _pack(
    X,
    S,
    Ids,
    Lens,
    W,
    Y,
    Z,
    Prev,
    Next,
    N,
    B: tl.constexpr,
    C: tl.constexpr,
    DENSE: tl.constexpr,
    BS: tl.constexpr,
):
    # Compact into contiguous T,B,C,max(valid lengths) buffers and keep original grid IDs.
    width = tl.load(W)
    b = tl.program_id(1)
    offs = tl.program_id(0) * BS + tl.arange(0, BS)
    if tl.program_id(0) * BS < C * width:
        j = offs % width
        ch = offs // width
        ok = (j < tl.load(Lens + b)) & (ch < C)
        idx = tl.load(Ids + b * N + j, ok, 0)
        if DENSE:
            parent = tl.load(Prev + idx, ok & (ch == 0), 0)
            tl.store(Next + j, parent, ok & (ch == 0))
        for t in tl.static_range(4):
            off = ((t * B + b) * C + ch) * N + idx
            dst = (t * B + b) * C * width + offs
            tl.store(Y + dst, tl.load(X + off, ok, 0.0), ch < C)
            tl.store(Z + dst, tl.load(S + off, ok, 0.0), ch < C)


@triton.jit
def _folded_pair(S, LS, F, R, Y, Z, N, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < M
    c = i // N % 512
    j = i % N
    valid_token = j < tl.load(LS + i // (512 * N), valid, 0)
    a = tl.full([BLOCK], 0.0, tl.float32)
    b = tl.full([BLOCK], 0.0, tl.float32)
    ya = tl.full([BLOCK], 0.0, tl.float32)
    yb = tl.full([BLOCK], 0.0, tl.float32)
    for t in tl.static_range(4):
        addr = S + t * M + i
        l = tl.load(addr - 1, valid & (j > 0), 0.0).to(tl.int32)
        h = tl.load(addr, valid, 0.0).to(tl.int32)
        r = tl.load(addr + 1, valid & (j + 1 < N), 0.0).to(tl.int32)
        idx = c * 8 + l + 2 * h + 4 * r
        a = a + (tl.load(F + idx, valid, 0.0).to(tl.float32) - a) * 0.5
        b = b + (tl.load(R + idx, valid, 0.0).to(tl.float32) - b) * 0.5
        ya += tl.where(a >= 0.5, 0.25, 0.0)
        yb += tl.where(b >= 0.5, 0.25, 0.0)
        a = tl.where(a >= 0.5, 0.0, a)
        b = tl.where(b >= 0.5, 0.0, b)
    tl.store(Y + i, tl.where(valid_token, ya, 0.0), valid)
    tl.store(Z + i, tl.where(valid_token, yb, 0.0), valid)


def fold_binary(block):
    # Each 3-tap depthwise input is binary, including zero padding. Fold
    # the *rounded* conv + BN function by exhaustively evaluating all 8 words.
    patterns = (torch.arange(8, device="cuda")[:, None] >> torch.arange(3, device="cuda")) & 1
    inp = patterns.half().view(1, 1, 24).expand(4, 512, 24).contiguous()

    def lookup(c, bn, lif):
        assert c.kernel_size == (3,) and c.groups == 512 and not bn.training
        assert lif.v_threshold == 0.5 and lif.tau == 2.0 and lif.v_reset == 0.0
        table = bn(c(inp))[0, :, 1::3].contiguous()
        assert table.dtype == torch.float16 and torch.isfinite(table).all()
        return table

    with torch.autocast("cuda", torch.float16):
        return (
            lookup(block.conv2d_conv, block.conv2d_bn, block.conv2d_lif),
            lookup(block.conv2d_b_conv, block.conv2d_b_bn, block.conv2d_b_lif),
        )


def prepare(net):
    install(net, False)
    for b in net.modules():
        if isinstance(b, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            b.half()
        if hasattr(b, "x_proj_weight"):
            b.x_proj_weight.data = b.x_proj_weight.data.half()
            b.dt_projs_weight.data = b.dt_projs_weight.data.half()
    return net


class Runner:
    """One graph for off, exact dynamic graphs indexed by (block, actual width) for SST-TP.
    All cross-graph tensors live outside the shared private temporary pool.
    A graph never reads an earlier graph's temporary memory. Replays are serialized.
    """

    def __init__(self, net, task, prune, sample):
        self.net = prepare(net)
        self.task = task
        self.det = task == "detection"
        self.dense = task != "imagenet"
        self.prune = prune
        self.bb = net.backbone if self.dense else net
        self.b = len(sample)
        assert self.b == 1 or not self.dense
        for layer in self.bb.layers:
            assert layer.pathfinder.mode == ("zscore" if prune else "off")
            assert layer.pathfinder.time_threshold == 3 and layer.pathfinder.activity_ratio == 0
        self.lookup = [fold_binary(b) for b in self.bb.layers]
        self.n = 1024 if self.dense else 196
        self.x = sample.clone()
        self.cache = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.is_capture = False
        self.misses = 0
        self.ks = torch.empty((8, self.b), dtype=torch.long, device="cuda")
        self.widths = torch.empty(8, device="cuda", dtype=torch.long)
        self.indices = torch.zeros(self.b, self.n, device="cuda", dtype=torch.long)
        if prune:
            self.res = torch.empty(4 * self.b * 512 * self.n, device="cuda", dtype=torch.half)
            self.sp = torch.empty_like(self.res)
        self.orig = torch.zeros(9, self.n, device="cuda", dtype=torch.long)
        self.orig[0] = torch.arange(self.n, device="cuda")
        self.keep = {}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
        self.out = None
        self.warm = True

    def save(self, k, v):
        if k not in self.keep:
            assert self.warm
            self.keep[k] = torch.empty_like(v)
        self.keep[k].copy_(v)

    def select(self, i, x, valid):
        b = self.bb.layers[i]
        n = x.size(-1)
        a = b.in_lif(x).masked_fill(~valid[None, :, None, :], 0)
        u = b.in_proj_bn(b.in_proj_conv(a.flatten(0, 1))).view_as(a)
        s = b.prune_lif(u).masked_fill(~valid[None, :, None, :], 0)
        activity = s.sum(2, dtype=torch.float32)
        _select[(self.b,)](
            activity, valid, self.indices, self.ks[i], n, BLOCK=triton.next_power_of_2(n)
        )
        width = self.widths[i]
        torch.amax(self.ks[i], dim=0, out=width)
        _pack[(triton.cdiv(n * 512, 512), self.b)](
            x,
            s,
            self.indices,
            self.ks[i],
            width,
            self.res,
            self.sp,
            self.orig[i],
            self.orig[i + 1],
            n,
            B=self.b,
            C=512,
            DENSE=self.dense,
            BS=512,
        )

    def after(self, i, n, inputs=None):
        b = self.bb.layers[i]
        B = self.b
        if inputs is None:
            count = 4 * B * 512 * n
            x = self.res[:count].view(4, B, 512, n)
            flat = self.sp[:count].view(4 * B, 512, n)
            v = torch.arange(n, device="cuda")[None, :] < self.ks[i, :, None]
        else:
            x, flat, v = inputs
        bad = ~v[None, :, None, :]
        assert flat.is_contiguous()
        f = x.new_empty(B, 512, n)
        r = torch.empty_like(f)
        _folded_pair[(triton.cdiv(f.numel(), 256),)](
            flat, self.ks[i], *self.lookup[i], f, r, n, f.numel(), BLOCK=256
        )
        from models.vision_smolmamba import reverse_valid

        y = b._ssm_core(torch.stack([f, reverse_valid(r, v)], dim=1), v)
        x = x + b.out_proj_bn(b.out_proj_conv(y))[None]
        if B > 1:
            x = x.masked_fill(bad, 0)
        y = b.mlp_fc1_bn(b.mlp_fc1_conv(b.mlp_fc1_lif(x).flatten(0, 1))).view(4, B, -1, n)
        s2 = b.mlp_fc2_lif(y)
        if B > 1:
            s2 = s2.masked_fill(bad, 0)
        x = x + b.mlp_fc2_bn(b.mlp_fc2_conv(s2.flatten(0, 1))).view_as(x)
        if B > 1:
            x = x.masked_fill(bad, 0)
        return x, v

    def prefix(self):
        im = self.x
        if self.dense:
            im = (im - self.mean) / self.std
            if self.det:
                im = im.contiguous()
        x = self.bb.patch_embed(im, T=4)
        if self.dense:
            for k, z in self.bb.skips.items():
                if not self.det or k != "c2":
                    self.save(k, z)
            self.bb.skips.clear()
            self.save("stem", x.mean(0).reshape(1, 512, 32, 32))
        return x, torch.ones((self.b, self.n), device="cuda", dtype=torch.bool)

    def grid(self, i, x, v):
        if self.prune:
            canvas, mask = scatter_grid(x.mean(0), self.orig[i + 1, : x.size(-1)][None], v, 32, 32)
        else:
            canvas = x.mean(0).reshape(1, 512, 32, 32)
            mask = x.new_ones((1, 1, 32, 32))
        self.save(f"x{i}", canvas)
        self.save(f"m{i}", mask.to(canvas.dtype))

    def finish(self, x, v):
        if not self.dense:
            denom = v.sum(1, keepdim=True).clamp_min(1).to(x.dtype)
            y = self.net.head_lif(x.sum(dim=-1) / denom[None])
            self.save("logits", self.net.head(y).mean(0))
            return
        q = self.keep
        fusion = torch.cat([q[k] for k in ["stem", "x3", "m3", "x7", "m7"]], 1)
        c4 = self.bb.fuse(fusion)
        c5 = self.bb.down(c4)
        feat = OrderedDict()
        if not self.det:
            feat["p2"] = q["c2"]
        feat.update(p3=q["c3"], p4=c4, p5=c5)
        pyramid = self.bb.fpn(feat)
        if self.det:
            fs = list(pyramid.values())
            head = self.net.head(fs)
            if not hasattr(self, "anchors"):
                assert self.warm
                self.nlevels = [f.size(2) * f.size(3) for f in fs]
                self.sizes = [(512, 512)]
                anchors = self.net.anchor_generator(ImageList(self.x, self.sizes), fs)
                self.anchors = [list(a.split(self.nlevels)) for a in anchors]
                self.keys = list(head)
            for k, h in head.items():
                self.save(k, h)
        else:
            a, *higher = [head(f) for head, f in zip(self.net.scale_heads, pyramid.values())]
            y = self.net.classifier(a + sum(higher))
            self.save(
                "logits",
                torch.nn.functional.interpolate(
                    y, size=(512, 512), mode="bilinear", align_corners=False
                ),
            )

    def segment(self, i, n):
        with torch.autocast("cuda", torch.float16, cache_enabled=False):
            if i == -1:
                x, v = self.prefix()
                if self.prune:
                    self.select(0, x, v)
                else:
                    self.ks.fill_(self.n)
                    for idx, b in enumerate(self.bb.layers):
                        a = b.in_lif(x)
                        s = b.prune_lif(b.in_proj_bn(b.in_proj_conv(a.flatten(0, 1))).view_as(a))
                        x, v = self.after(idx, self.n, (x, s.flatten(0, 1), v))
                        if self.dense:
                            self.bb.local = None
                            if idx in (3, 7):
                                self.grid(idx, x, v)
                    self.ks.fill_(self.n)
                    self.finish(x, v)
            else:
                x, v = self.after(i, n)
                if self.dense and i in (3, 7):
                    self.grid(i, x, v)
                if i == 7:
                    self.finish(x, v)
                else:
                    self.select(i + 1, x, v)

    def launch(self, i, n):
        if self.warm:
            self.segment(i, n)
            return
        key = (i, n)
        g = self.cache.get(key)
        if g is None:
            self.misses += 1
            # A cache miss compiles against the dimensions alone. No data-dependent
            # indices or counts are baked into the graph.
            self.segment(i, n)  # load width-specialized Triton/CUDA code before capture
            g = torch.cuda.CUDAGraph()
            g.capture_begin(pool=self.pool)
            self.segment(i, n)
            g.capture_end()
            self.cache[key] = g
            return  # pre-capture pass produced the result, replays start on next use
        g.replay()

    def __call__(self, x):
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.x.copy_(x)
            self.launch(-1, self.n)
            if self.prune:
                for i in range(8):
                    self.launch(i, int(self.widths[i]))
            if self.det:
                with torch.autocast("cuda", torch.float16):
                    split = {k: list(self.keep[k].split(self.nlevels, dim=1)) for k in self.keys}
                    y = self.net.postprocess_detections(split, self.anchors, self.sizes)
                    out = self.net.transform.postprocess(y, self.sizes, self.sizes)
            else:
                out = self.keep["logits"]
        current.wait_stream(self.stream)
        return out
