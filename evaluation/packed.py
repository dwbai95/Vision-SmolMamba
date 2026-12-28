"""Fixed-batch FP16 CUDA Graph replay for static Vision-SmolMamba classifiers."""

import torch
import torch.nn.functional as F


def projection_plan(batch, width):
    """Match A100 eager reduction order without padding images to the batch maximum.

    For certain aligned lengths cuDNN changes the reduction tree. Replay those
    pointwise projections as groups of 64 successive packed rows. A 1x1 filter
    never reads a neighbour, so groups may cross image boundaries.
    """
    scan_width = 256 if width > 128 else 128
    convs = []
    if batch > 1 and width % 8 == 0 and 24 <= width <= 64:
        if batch != 42 or width not in (48, 56):
            convs.append("out_proj")
        if batch != 64 or width != 32:
            convs.append("mlp_fc1")
        if batch in (16, 64) or (batch == 32 and width == 64):
            convs.append("in_proj")
        if batch == 16 or (batch == 32 and width == 64):
            convs.append("mlp_fc2")
    return scan_width, tuple(convs)


def prepare_classifier(model):
    """Apply to a dedicated eval copy. Keep all BN parameters and statistics intact."""
    from .graph_engine import install, prepare

    if model.training or model.T != 4:
        raise ValueError("Expected an eval-mode four-step classifier")
    if len(model.layers) == 8:
        prepare(model)
    else:
        install(model, False)
    return model


class PackedClassifier:
    """Replay a prepared classifier on a serialized side stream.

    Graphs share a scratch pool. Only persistent buffers cross segment boundaries.
    The returned logits are overwritten on the next call.
    """

    def __init__(self, model, sample, *, attention=False):
        from . import packed_ops, segmented_scan

        self.ops = packed_ops
        self.scan = segmented_scan.scan
        self.model = model
        self.batch = b = len(sample)
        self.depth = depth = len(model.layers)
        self.tokens = n = 196 if depth == 8 else 64
        self.attention = attention
        if b not in ((1, 16, 32, 42, 64) if n == 196 else (16, 128)):
            raise ValueError("Unsupported fixed batch size")
        self.prune = not attention and model.layers[0].pathfinder.mode == "zscore"
        self.bucket = 1 if b == 1 else 128
        self.input = sample.clone()
        self.out = sample.new_empty((b, model.head.out_features), dtype=torch.half)
        self.ks = torch.full((depth, b), n, device="cuda", dtype=torch.long)
        self.stream = torch.cuda.Stream()
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.cache = {}

        if attention:
            for counts, layer in zip(self.ks, model.layers):
                counts.fill_(layer.pathfinder.k or n)
        else:
            self._allocate_segments()

        # Initialize libraries and compile kernels before attempting capture.
        self(sample, capture=False)
        torch.cuda.synchronize()

    def _allocate_segments(self):
        layers = self.model.layers
        for layer in layers:
            p = layer.pathfinder
            if (p.mode, p.time_threshold, p.activity_ratio) != (
                "zscore" if self.prune else "off",
                3,
                0.0,
            ):
                raise ValueError("Packed SST-TP expects phi=3 and theta=0 at every layer")
        b, n = self.batch, self.tokens
        self.dw = [self.ops.dw_params(layer) for layer in layers]
        self.transition = [-layer.A_logs.float().exp() for layer in layers]
        offsets = torch.arange(b + 1, device="cuda", dtype=torch.int32) * n
        pos = torch.arange(n, device="cuda", dtype=torch.int32)
        self.cu = offsets.repeat(self.depth, 1)
        self.ids = pos.repeat(self.depth, b, 1)
        if self.prune:
            cap = self._round(b * n)
            self.residual = self.out.new_empty(4 * cap * 512)
            self.spikes = torch.empty_like(self.residual)
            self.edges = pos.new_empty(cap)
            self.code = pos.new_empty(self.depth)
        else:
            self.edges = ((pos > 0).int() + 2 * (pos < n - 1).int()).repeat(b)

    def _round(self, total):
        return (total + self.bucket - 1) // self.bucket * self.bucket

    def _project(self, i, name, x, convs):
        layer = self.model.layers[i]
        conv = getattr(layer, name + "_conv")
        bn = getattr(layer, name + "_bn")
        cifar = self.tokens == 64
        if self.batch == 1 or name in convs or (cifar and self.batch == 16):
            if cifar:  # Last 16 CIFAR test images
                tile = 32 if i == 1 and name in ("mlp_fc1", "out_proj") else 16
            else:
                tile = x.shape[-2] if self.batch == 1 else 64
            rows = x.reshape(-1, tile, conv.in_channels).transpose(1, 2).contiguous()
            if not cifar and self.batch > 1 and name == "mlp_fc2" and len(rows) > 80:
                y = torch.cat([conv(part) for part in rows.chunk(2)])
            else:
                y = conv(rows)
            if not cifar:
                y = bn(y)
            y = y.transpose(1, 2).reshape(*x.shape[:-1], conv.out_channels).contiguous()
            if not cifar:
                return y
        elif cifar and conv.in_channels == 512:
            y = F.linear(x, conv.weight[:, :, 0])
        else:
            y = self.ops.gemm(x, conv.weight)
        return bn(y.flatten(0, -2)).view_as(y)

    def _input_spikes(self, i, x, convs):
        layer = self.model.layers[i]
        z = layer.in_lif(x)
        if i == 0:  # Stem output is still [T, B, C, N].
            h = layer.in_proj_bn(layer.in_proj_conv(z.flatten(0, 1))).view_as(x)
        else:
            h = self._project(i, "in_proj", z, convs)
        return layer.prune_lif(h)

    def _choose(self, i, x, convs):
        s = self._input_spikes(i, x, convs)
        self.ops.choose_and_pack(
            x,
            s,
            self.ks[i],
            self.cu[max(0, i - 1)],
            self.cu[i],
            self.ids[i],
            self.spikes,
            self.residual,
            self.edges,
            self.code[i],
            i == 0,
            self.bucket,
        )

    def _block(self, i, x, s, width, convs):
        layer = self.model.layers[i]
        rows = x.shape[1]
        u = self.ops.directional(s, self.edges, self.dw[i])
        bc = F.conv1d(u.view(1, 1024, rows), layer.x_proj_weight.view(128, 512, 1), groups=2).view(
            2, 64, rows
        )
        dt = F.conv1d(
            bc[:, :32].reshape(1, 64, rows), layer.dt_projs_weight.view(1024, 32, 1), groups=2
        ).view(2, 512, rows)
        a = self.scan(
            u, dt, bc, self.transition[i], layer.Ds, layer.dt_projs_bias, self.cu[i], width
        )
        y = (a[0] + a[1]).half().T
        if self.tokens == 196:
            y = y.contiguous()
        x = x + self._project(i, "out_proj", y, convs)[None]
        h = self._project(i, "mlp_fc1", layer.mlp_fc1_lif(x), convs)
        return x + self._project(i, "mlp_fc2", layer.mlp_fc2_lif(h), convs)

    def _segment(self, i, rows, width, convs):
        if self.attention:
            self.out.copy_(self.model(self.input))
            return
        if i == -1:
            x = self.model.patch_embed(self.input, T=4)
            if self.prune:
                self._choose(0, x, ())
                return
            # Pruning off uses the same blocks and one graph, with fixed boundaries.
            for j in range(self.depth):
                s = self._input_spikes(j, x, convs)
                if j == 0:
                    x = x.transpose(2, 3).reshape(4, rows, 512).contiguous()
                    s = s.transpose(2, 3).reshape_as(x).contiguous()
                x = self._block(j, x, s, width, convs)
        else:
            x = self.residual[: 4 * rows * 512].view(4, rows, 512)
            s = self.spikes[: 4 * rows * 512].view_as(x)
            x = self._block(i, x, s, width, convs)
            if i + 1 < self.depth:
                self._choose(i + 1, x, convs)
                return
        z = self.ops.pool(x, self.cu[-1], self.ks[-1], self.tokens)
        self.out.copy_(self.model.head(self.model.head_lif(z)).mean(0))

    def _launch(self, key, capture):
        if key in self.cache:
            self.cache[key].replay()
            return
        with torch.autocast("cuda", torch.float16, cache_enabled=False):
            # The warm call produces this batch's output. Capture records work
            # without replay, as the next selector may overwrite the input buffers.
            self._segment(*key)
            if capture:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=self.graph_pool)
                self._segment(*key)
                graph.capture_end()
                self.cache[key] = graph

    def __call__(self, x, *, capture=True):
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.input.copy_(x)
            self._launch(
                (-1, self.tokens * self.batch, 256 if self.tokens == 196 else 64, ()), capture
            )
            if self.prune:
                for i in range(self.depth):
                    total, longest = divmod(int(self.code[i]), 256)
                    plan = projection_plan(self.batch, longest) if self.tokens == 196 else (64, ())
                    self._launch((i, self._round(total), *plan), capture)
        current.wait_stream(self.stream)
        return self.out
