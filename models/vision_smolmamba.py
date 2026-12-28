"""Vision-SmolMamba. Static images use BCHW. Event clips use BTCHW."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.nn.init import trunc_normal_
from .csms6s import selective_scan_fn


def masked_bn(layer, x, valid):
    if not layer.training:
        return layer(x).masked_fill(~valid[:, None, :], 0)
    if not x.is_cuda:
        raise RuntimeError("Masked synchronized training requires a CUDA device")
    from .mask_sync_fast import masked_bn as sync

    return sync(layer, x, valid)


class BinaryPool(nn.MaxPool2d):
    optimized = False

    def forward(self, x):
        if (
            self.optimized
            and x.is_cuda
            and x.dtype == torch.float16
            and all(d % 2 == 0 for d in x.shape[-2:])
        ):
            from .spike_ops import SpikePool

            return SpikePool.apply(x, torch.is_grad_enabled() and x.requires_grad)
        return super().forward(x)


class FastLIF(nn.Module):
    """Independent sequences, leaky input, hard zero reset, sigmoid surrogate."""

    optimized = False

    def __init__(self, tau=2.0, v_threshold=1.0, detach_reset=True):
        super().__init__()
        self.tau = tau
        self.v_threshold = v_threshold
        self.v_reset = 0.0
        self.detach_reset = detach_reset

    def reset(self):
        # The voltage is local to each call.
        pass

    def forward(self, x):
        if (
            self.optimized
            and self.training
            and x.is_cuda
            and x.dtype == torch.float16
            and x.shape[0] > 0
            and x[0].is_contiguous()
            and x[0].numel() % 2 == 0
            and x.stride(0) % 2 == 0
            and self.tau == 2.0
            and self.detach_reset
        ):
            from .spike_ops import ImageLIF

            return ImageLIF.apply(x, self.v_threshold, torch.is_grad_enabled() and x.requires_grad)
        # Match the hard-reset multi-step LIF recurrence, including tie handling.
        # Retain the FP32 membrane between FP16 inference steps, as in the
        # four-step Triton kernel. Spikes retain the input dtype.
        fp32_state = not self.training and x.shape[0] == 4 and x.dtype == torch.float16
        dtype = torch.float32 if fp32_state else x.dtype
        voltage = torch.zeros_like(x[0], dtype=dtype)
        spikes = []
        for frame in x.unbind(0):
            voltage = voltage + (frame - voltage) / self.tau
            spike = (voltage >= self.v_threshold).to(x.dtype)
            if self.training and torch.is_grad_enabled():
                surrogate = torch.sigmoid(4.0 * (voltage - self.v_threshold))
                spike = spike + (surrogate - surrogate.detach())
            gate = spike.detach() if self.detach_reset else spike
            voltage = (1.0 - gate) * voltage
            spikes.append(spike)
        return torch.stack(spikes)


class SampleDropPath(nn.Module):
    """DropPath shared across the T dimension of [T, B, C, L] tensors."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # x shape: [T, B, C, L]
        shape = (1, x.shape[1], 1, 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


def reverse_valid(features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(valid.size(1), device=valid.device).expand_as(valid)
    reverse = valid.sum(dim=1, keepdim=True) - 1 - positions
    indices = torch.where(valid, reverse, positions)
    return features.gather(-1, indices[:, None, :].expand_as(features))


class SpikeGuidedSpatioTemporalTokenPruner(nn.Module):
    """Exact mask-aware SST-TP z-score pruner with stable compaction."""

    def __init__(self, time_threshold: int = 3, T: int = 4, activity_ratio: float = 0.0):
        super().__init__()
        self.time_threshold = time_threshold
        self.activity_ratio = activity_ratio
        self.mode = "zscore"

    def forward(self, spikes: torch.Tensor, valid: torch.Tensor):
        steps, batch, channels, length = spikes.shape
        positions = torch.arange(length, device=spikes.device).expand(batch, length)
        if self.mode == "off":
            return spikes, valid, positions
        activity = spikes.sum(dim=2, dtype=torch.float32)
        if self.mode == "zscore":
            activity = activity / channels
        count = valid.sum(dim=1, keepdim=True)
        centered = activity - (activity * valid).sum(dim=-1, keepdim=True) / count
        # At threshold zero the strictly positive normalization cannot change the sign.
        if self.mode == "zscore" and self.activity_ratio != 0.0:
            variance = (centered.square() * valid).sum(dim=-1, keepdim=True) / count
            centered = centered / (variance.sqrt() + 1e-6)
        elif self.activity_ratio:
            variance = (centered.square() * valid).sum(dim=-1, keepdim=True) / count
            centered = centered / variance.sqrt().clamp_min(1e-6)
        window = min(self.time_threshold, steps)
        keep = (centered[:window] > self.activity_ratio).any(dim=0) & valid
        fallback = activity.sum(0).masked_fill(~valid, -1).argmax(dim=-1, keepdim=True)
        keep.scatter_(1, fallback, keep.gather(1, fallback) | ~keep.any(dim=1, keepdim=True))
        lengths = keep.sum(dim=1)
        padded = int(lengths.max())
        indices = positions.masked_fill(~keep, length).sort(dim=1).values[:, :padded]
        output_valid = indices < length
        indices = indices.clamp_max(length - 1)
        gather = indices[None, :, None, :].expand(steps, batch, channels, padded)
        return (
            spikes.gather(3, gather).masked_fill(~output_valid[None, :, None, :], 0),
            output_valid,
            indices,
        )


class SpikingPatchStem(nn.Module):
    """Parameter- and math-identical to SDT-8-512 SpikingPatchStem (v_threshold=1.0, analog output).

    Supports stem_ckpt_stages in {0, 1, 2, 3} with explicit LIF reset inside checkpointed stages.
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dims: int = 512,
        tau: float = 2.0,
        stem_ckpt_stages: int = 2,
        num_pools: int = 4,
    ):
        super().__init__()
        if num_pools not in (2, 4):
            raise ValueError("num_pools must be 2 or 4")
        self.num_pools = num_pools
        self.embed_dims = embed_dims
        self.stem_ckpt_stages = stem_ckpt_stages

        self.proj_conv = nn.Conv2d(
            in_channels, embed_dims // 8, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.proj_bn = nn.BatchNorm2d(embed_dims // 8)
        self.proj_lif = FastLIF(tau=tau, v_threshold=1.0)
        self.maxpool = BinaryPool(3, 2, 1) if num_pools == 4 else nn.Identity()

        self.proj_conv1 = nn.Conv2d(
            embed_dims // 8, embed_dims // 4, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.proj_bn1 = nn.BatchNorm2d(embed_dims // 4)
        self.proj_lif1 = FastLIF(tau=tau, v_threshold=1.0)
        self.maxpool1 = BinaryPool(3, 2, 1) if num_pools == 4 else nn.Identity()

        self.proj_conv2 = nn.Conv2d(
            embed_dims // 4, embed_dims // 2, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.proj_bn2 = nn.BatchNorm2d(embed_dims // 2)
        self.proj_lif2 = FastLIF(tau=tau, v_threshold=1.0)
        self.maxpool2 = BinaryPool(kernel_size=3, stride=2, padding=1)

        self.proj_conv3 = nn.Conv2d(
            embed_dims // 2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.proj_bn3 = nn.BatchNorm2d(embed_dims)
        self.proj_lif3 = FastLIF(tau=tau, v_threshold=1.0)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.rpe_conv = nn.Conv2d(
            embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.rpe_bn = nn.BatchNorm2d(embed_dims)

    def _stage0(self, x_img: torch.Tensor, T: int) -> torch.Tensor:
        self.proj_lif.reset()
        # Static RGB needs only one projection. Event frames must all contribute
        # to the convolution and to the shared BN statistics in time-major order.
        static = x_img.ndim == 4
        if static:
            x = self.proj_bn(self.proj_conv(x_img))
            x = x.unsqueeze(0).expand(T, -1, -1, -1, -1)
        else:
            x = x_img.transpose(0, 1).flatten(0, 1)
            x = self.proj_bn(self.proj_conv(x)).unflatten(0, (T, x_img.shape[0]))
        return self.maxpool(self.proj_lif(x).flatten(0, 1))

    def _stage1(self, x: torch.Tensor, T: int, B: int) -> torch.Tensor:
        self.proj_lif1.reset()
        x = self.proj_conv1(x)
        x = self.proj_bn1(x)
        _, C, H, W = x.shape
        x = self.proj_lif1(x.view(T, B, C, H, W)).flatten(0, 1)
        x = self.maxpool1(x)
        return x

    def _stage2(self, x: torch.Tensor, T: int, B: int) -> torch.Tensor:
        self.proj_lif2.reset()
        x = self.proj_conv2(x)
        x = self.proj_bn2(x)
        _, C, H, W = x.shape
        x = self.proj_lif2(x.view(T, B, C, H, W)).flatten(0, 1)
        x = self.maxpool2(x)
        return x

    def forward(self, x_img: torch.Tensor, T: int = 4) -> torch.Tensor:
        if x_img.ndim not in (4, 5) or (x_img.ndim == 5 and x_img.size(1) != T):
            raise ValueError(f"Expected BCHW or B,T,C,H,W with T={T}, got {x_img.shape}")
        B = x_img.size(0)
        x_cl = x_img.contiguous()
        use_ckpt = (
            self.stem_ckpt_stages > 0
            and self.training
            and torch.is_grad_enabled()
            and any(p.requires_grad for p in self.parameters())
        )

        if use_ckpt and self.stem_ckpt_stages >= 1:
            x = checkpoint.checkpoint(lambda inp: self._stage0(inp, T), x_cl, use_reentrant=False)
        else:
            x = self._stage0(x_cl, T)

        if use_ckpt and self.stem_ckpt_stages >= 2:
            x = checkpoint.checkpoint(lambda inp: self._stage1(inp, T, B), x, use_reentrant=False)
        else:
            x = self._stage1(x, T, B)

        if use_ckpt and self.stem_ckpt_stages >= 3:
            x = checkpoint.checkpoint(lambda inp: self._stage2(inp, T, B), x, use_reentrant=False)
        else:
            x = self._stage2(x, T, B)

        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.maxpool3(x)
        x_feat = x
        _, C, H, W = x.shape
        x = self.proj_lif3(x.view(T, B, C, H, W)).flatten(0, 1)
        x = self.rpe_conv(x)
        x = self.rpe_bn(x)
        x = (x + x_feat).view(T, B, C, H * W)
        return x  # Analog membrane-potential tensor [T, B, C, N]


class SmolMambaBlock(nn.Module):
    """Membrane-Shortcut Spiking Bidirectional Selective SSM + Conv1d SMLP Block."""

    def __init__(
        self,
        dim: int = 512,
        d_state: int = 16,
        d_conv: int = 3,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        time_threshold: int = 3,
        activity_ratio: float = 0.0,
        T: int = 4,
        tau: float = 2.0,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.dt_rank = math.ceil(dim / 16)
        self.k_group = 2
        self.T = T

        # SSM Branch (MS shortcut: LIF precedes in_proj, analog output returns to residual highway)
        self.in_lif = FastLIF(tau=tau, v_threshold=1.0)
        self.in_proj_conv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.in_proj_bn = nn.BatchNorm1d(dim)
        self.prune_lif = FastLIF(tau=tau, v_threshold=0.5)
        self.pathfinder = SpikeGuidedSpatioTemporalTokenPruner(
            time_threshold=time_threshold, T=T, activity_ratio=activity_ratio
        )

        self.conv2d_conv = nn.Conv1d(
            dim, dim, kernel_size=d_conv, padding=(d_conv - 1) // 2, groups=dim, bias=False
        )
        self.conv2d_bn = nn.BatchNorm1d(dim)
        self.conv2d_lif = FastLIF(tau=tau, v_threshold=0.5)

        self.conv2d_b_conv = nn.Conv1d(
            dim, dim, kernel_size=d_conv, padding=(d_conv - 1) // 2, groups=dim, bias=False
        )
        self.conv2d_b_bn = nn.BatchNorm1d(dim)
        self.conv2d_b_lif = FastLIF(tau=tau, v_threshold=0.5)

        self.x_proj_weight = nn.Parameter(
            torch.empty(self.k_group, self.dt_rank + 2 * d_state, dim)
        )
        nn.init.kaiming_uniform_(self.x_proj_weight, a=math.sqrt(5))

        dt_init_std = self.dt_rank**-0.5
        dt_w = torch.empty(self.k_group, dim, self.dt_rank)
        nn.init.uniform_(dt_w, -dt_init_std, dt_init_std)
        self.dt_projs_weight = nn.Parameter(dt_w)

        dt = torch.exp(
            torch.rand(self.k_group, dim) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_projs_bias = nn.Parameter(inv_dt)
        self.dt_projs_bias._no_weight_decay = True

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(dim, 1)
        A_log = torch.log(A)[None].repeat(self.k_group, 1, 1).flatten(0, 1)
        self.A_logs = nn.Parameter(A_log)
        self.A_logs._no_weight_decay = True

        self.Ds = nn.Parameter(torch.ones(self.k_group * dim))
        self.Ds._no_weight_decay = True

        self.out_proj_conv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.out_proj_bn = nn.BatchNorm1d(dim)

        # SMLP Branch (MS shortcut + zero-permute Conv1d(k=1))
        hidden = int(dim * mlp_ratio)
        self.mlp_fc1_lif = FastLIF(tau=tau, v_threshold=1.0)
        self.mlp_fc1_conv = nn.Conv1d(dim, hidden, kernel_size=1, bias=False)
        self.mlp_fc1_bn = nn.BatchNorm1d(hidden)
        self.mlp_fc2_lif = FastLIF(tau=tau, v_threshold=1.0)
        self.mlp_fc2_conv = nn.Conv1d(hidden, dim, kernel_size=1, bias=False)
        self.mlp_fc2_bn = nn.BatchNorm1d(dim)

        self.drop_path = SampleDropPath(drop_path)

    @staticmethod
    def _pointwise(conv, x, width):
        # FP32 GEMM reduction order can depend on the compacted token width.
        # Each projection is independent per token. Crop before BN and LIF.
        if width is None or width == x.size(-1):
            return conv(x)
        n = x.size(-1)
        return conv(F.pad(x, (0, width - n)))[..., :n].contiguous()

    def _ssm_core(self, xs: torch.Tensor, mask: torch.Tensor, fp32_width=None) -> torch.Tensor:
        # Keep the same parallel scan tree on both sides of the 128-token
        # dispatch boundary. Both directions are already in causal order.
        n = xs.size(-1)
        if fp32_width is not None and n < fp32_width:
            xs = F.pad(xs, (0, fp32_width - n))
        # xs: [B, K=2, D, L]
        B, K, D, L = xs.shape
        R, N = self.dt_rank, self.d_state
        x_dbl = F.conv1d(xs.reshape(B, -1, L), self.x_proj_weight.view(-1, D, 1), groups=K)
        dts, Bs, Cs = torch.split(x_dbl.view(B, K, -1, L), [R, N, N], dim=2)
        dts = F.conv1d(
            dts.contiguous().view(B, -1, L), self.dt_projs_weight.view(K * D, -1, 1), groups=K
        )

        u = xs.reshape(B, -1, L).float()
        dts = dts.contiguous().view(B, -1, L).float()
        As = -self.A_logs.float().exp()
        Ds = self.Ds.float()
        Bs = Bs.contiguous().view(B, K, N, L).float()
        Cs = Cs.contiguous().view(B, K, N, L).float()
        delta_bias = self.dt_projs_bias.view(-1).float()

        ys = selective_scan_fn(u, dts, As, Bs, Cs, Ds, delta_bias, True, True).view(B, K, D, L)
        if L != n:
            ys = ys[..., :n]
        y = (ys[:, 0] + reverse_valid(ys[:, 1], mask)) * mask[:, None, :]
        return y.to(xs.dtype)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, *, fp32_width=None):
        if fp32_width is not None:
            assert (
                not self.training and x.dtype == torch.float32 and not torch.is_autocast_enabled()
            )
            assert fp32_width >= x.size(-1)
        # x: analog membrane-potential highway [T, B, C, L], valid: [B, L]
        T, B, C, L = x.shape
        rep_in = valid.repeat(T, 1)

        # --- SSM Branch (MS) ---
        s_in = self.in_lif(x).masked_fill(~valid[None, :, None, :], 0)
        h_in = masked_bn(
            self.in_proj_bn,
            self._pointwise(self.in_proj_conv, s_in.flatten(0, 1), fp32_width),
            rep_in,
        ).view(T, B, C, L)
        s_p = self.prune_lif(h_in).masked_fill(~valid[None, :, None, :], 0)
        compact, mask, indices = self.pathfinder(s_p, valid)

        L_c = compact.size(-1)
        gather = indices[None, :, None, :].expand(T, B, C, L_c)
        x_c = x.gather(3, gather).masked_fill(~mask[None, :, None, :], 0)

        flat_c = compact.flatten(0, 1)
        rep_c = mask.repeat(T, 1)
        fwd = masked_bn(self.conv2d_bn, self.conv2d_conv(flat_c), rep_c).view(T, B, C, L_c)
        bwd = masked_bn(self.conv2d_b_bn, self.conv2d_b_conv(flat_c), rep_c).view(T, B, C, L_c)
        fwd_s = self.conv2d_lif(fwd).masked_fill(~mask[None, :, None, :], 0).mean(0)
        bwd_s = self.conv2d_b_lif(bwd).masked_fill(~mask[None, :, None, :], 0).mean(0)

        y = self._ssm_core(
            torch.stack([fwd_s, reverse_valid(bwd_s, mask)], dim=1), mask, fp32_width
        )
        out = masked_bn(self.out_proj_bn, self._pointwise(self.out_proj_conv, y, fp32_width), mask)
        x = (x_c + self.drop_path(out.unsqueeze(0))).masked_fill(~mask[None, :, None, :], 0)

        # --- SMLP Branch (MS, zero-permute Conv1d) ---
        s1 = self.mlp_fc1_lif(x).masked_fill(~mask[None, :, None, :], 0)
        h1 = masked_bn(
            self.mlp_fc1_bn, self._pointwise(self.mlp_fc1_conv, s1.flatten(0, 1), fp32_width), rep_c
        ).view(T, B, -1, L_c)
        s2 = self.mlp_fc2_lif(h1).masked_fill(~mask[None, :, None, :], 0)
        h2 = masked_bn(
            self.mlp_fc2_bn, self._pointwise(self.mlp_fc2_conv, s2.flatten(0, 1), fp32_width), rep_c
        ).view(T, B, C, L_c)
        x = (x + self.drop_path(h2)).masked_fill(~mask[None, :, None, :], 0)
        return x, mask


class VisionSmolMamba(nn.Module):
    """MS Vision SmolMamba-8-512 with SDT-compatible SpikingPatchStem stem and MGAP."""

    def __init__(
        self,
        in_chans: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 512,
        depth: int = 8,
        d_state: int = 16,
        d_conv: int = 3,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        time_threshold: int = 3,
        activity_ratio: float = 0.0,
        T: int = 4,
        tau: float = 2.0,
        stem_ckpt_stages: int = 2,
        num_pools: int = 4,
    ):
        super().__init__()
        self.T = T
        self.embed_dim = embed_dim
        self.depth = depth
        self.stem_frozen = False

        self.patch_embed = SpikingPatchStem(
            in_channels=in_chans,
            embed_dims=embed_dim,
            tau=tau,
            stem_ckpt_stages=stem_ckpt_stages,
            num_pools=num_pools,
        )
        dpr = torch.linspace(0.0, drop_path_rate, depth).tolist()
        self.layers = nn.ModuleList(
            [
                SmolMambaBlock(
                    dim=embed_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[i],
                    time_threshold=time_threshold,
                    activity_ratio=activity_ratio,
                    T=T,
                    tau=tau,
                )
                for i in range(depth)
            ]
        )
        self.head_lif = FastLIF(tau=tau, v_threshold=1.0)
        self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

    def optimize_images(self, lif=True, pool=True):
        """Enable only for independent images, with a network reset after each batch."""
        for layer in self.modules():
            if isinstance(layer, FastLIF):
                layer.optimized = lif
            if isinstance(layer, BinaryPool):
                layer.optimized = pool
        return self

    def set_stem_frozen(self, frozen: bool):
        self.stem_frozen = bool(frozen)
        for p in self.patch_embed.parameters():
            p.requires_grad_(not self.stem_frozen)
        if self.stem_frozen:
            self.patch_embed.eval()
        elif self.training:
            self.patch_embed.train()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stem_frozen:
            self.patch_embed.eval()
        return self

    def load_sdt_stem(self, ckpt_path: str) -> int:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ck.get("state_dict", ck.get("model", ck))
        stem_sd = {
            k.removeprefix("module.").removeprefix("patch_embed."): v
            for k, v in sd.items()
            if k.removeprefix("module.").startswith("patch_embed.")
        }
        # Match memory format implicitly; load_state_dict preserves tensor values identically
        self.patch_embed.load_state_dict(stem_sd, strict=True)
        return len(stem_sd)

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        # cuDNN changes its FP32 accumulation order with batch shape, enough to
        # flip hard threshold events in proj_lif1. Native convolutions keep the
        # per-image reduction order stable. AMP training and validation stay fast.
        if (
            x_img.is_cuda
            and x_img.dtype == torch.float32
            and not self.training
            and not torch.is_autocast_enabled()
        ):
            with torch.backends.cudnn.flags(enabled=False, benchmark=False, allow_tf32=False):
                return self._forward_images(x_img, fixed_fp32=True)
        return self._forward_images(x_img)

    def _forward_images(self, x_img: torch.Tensor, fixed_fp32=False) -> torch.Tensor:
        if self.stem_frozen:
            with torch.no_grad():
                x = self.patch_embed(x_img, T=self.T)
        else:
            x = self.patch_embed(x_img, T=self.T)
        valid = torch.ones((x.size(1), x.size(3)), dtype=torch.bool, device=x.device)
        width = x.size(3) if fixed_fp32 else None
        for layer in self.layers:
            x, valid = layer(x, valid, fp32_width=width)
        # Mask-aware Global Average Pooling over valid tokens
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
        feat = x.sum(dim=-1) / denom[None, :, :]  # [T, B, C]
        feat_s = self.head_lif(feat)
        logits = self.head(feat_s).mean(dim=0)
        return logits
