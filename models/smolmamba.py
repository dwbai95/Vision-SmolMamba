import math
import copy
from functools import partial
from typing import Any
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import flop_count
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
import random

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
try:
    from .csms6s import selective_scan_fn, selective_scan_flop_jit
except:
    from csms6s import selective_scan_fn, selective_scan_flop_jit
    

class Linear2d(nn.Linear):
    def forward(self, x: torch.Tensor):
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        state_dict[prefix + "weight"] = state_dict[prefix + "weight"].view(self.weight.shape)
        return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 3, 1)
        x = nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, out_dim=-1, norm_layer=nn.LayerNorm, channel_first=False):
        super().__init__()
        self.dim = dim
        Linear = Linear2d if channel_first else nn.Linear
        self._patch_merging_pad = self._patch_merging_pad_channel_first if channel_first else self._patch_merging_pad_channel_last
        self.reduction = Linear(4 * dim, (2 * dim) if out_dim < 0 else out_dim, bias=False)
        self.norm = norm_layer(4 * dim)

    @staticmethod
    def _patch_merging_pad_channel_last(x: torch.Tensor):
        H, W, _ = x.shape[-3:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2, :]
        x1 = x[..., 1::2, 0::2, :]
        x2 = x[..., 0::2, 1::2, :]
        x3 = x[..., 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        return x

    @staticmethod
    def _patch_merging_pad_channel_first(x: torch.Tensor):
        H, W = x.shape[-2:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2]
        x1 = x[..., 1::2, 0::2]
        x2 = x[..., 0::2, 1::2]
        x3 = x[..., 1::2, 1::2]
        x = torch.cat([x0, x1, x2, x3], 1)
        return x

    def forward(self, x):
        x = self._patch_merging_pad(x)
        x = self.norm(x)
        x = self.reduction(x)

        return x


class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class SpikingMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,drop=0.,channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1_linear = nn.Linear(in_features, hidden_features)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.fc2_linear = nn.Linear(hidden_features, out_features)
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.c_hidden = hidden_features
        self.c_output = out_features
        

    def forward(self, x, mask):
        T, B, C, L = x.shape
        
        x_permuted = x.permute(0, 1, 3, 2)
        x = self.fc1_linear(x_permuted)
        
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(0, 1)
        
        x = self.fc1_bn(x)
        
        _, C_hidden, _ = x.shape
        x = x.view(T, B, C_hidden, L)
        x = self.fc1_lif(x)

        x_permuted = x.permute(0, 1, 3, 2)
        x = self.fc2_linear(x_permuted)
        
        x = x.permute(0, 1, 3, 2)
        x = x.flatten(0, 1)
        
        x = self.fc2_bn(x)

        _, C_out, _ = x.shape
        x = x.view(T, B, C_out, L)
        x = self.fc2_lif(x)
        x = x * mask.view(1, B, 1, L)
        
        return x

class gMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.,channels_first=False):
        super().__init__()
        self.channel_first = channels_first
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        Linear = Linear2d if channels_first else nn.Linear
        self.fc1 = Linear(in_features, 2 * hidden_features)
        self.act = act_layer()
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x, z = x.chunk(2, dim=(1 if self.channel_first else -1))
        x = self.fc2(x * self.act(z))
        x = self.drop(x)
        return x


class SoftmaxSpatial(nn.Softmax):
    def forward(self, x: torch.Tensor):
        if self.dim == -1:
            B, C, H, W = x.shape
            return super().forward(x.view(B, C, -1)).view(B, C, H, W)
        elif self.dim == 1:
            B, H, W, C = x.shape
            return super().forward(x.view(B, -1, C)).view(B, H, W, C)
        else:
            raise NotImplementedError


class mamba_init:
    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).view(1, -1).repeat(d_inner, 1).contiguous()
        A_log = torch.log(A)
        if copies > 0:
            A_log = A_log[None].repeat(copies, 1, 1).contiguous()
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = D[None].repeat(copies, 1).contiguous()
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    @classmethod
    def init_dt_A_D(cls, d_state, dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, k_group=4):
        dt_projs = [
            cls.dt_init(dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor)
            for _ in range(k_group)
        ]
        dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))
        dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))
        del dt_projs
            
        A_logs = cls.A_log_init(d_state, d_inner, copies=k_group, merge=True)
        Ds = cls.D_init(d_inner, copies=k_group, merge=True)
        return A_logs, Ds, dt_projs_weight, dt_projs_bias


class SpikeGuidedSpatioTemporalTokenPruner(nn.Module):
    def __init__(self, time_threshold, T, activity_ratio=0.02,
                 selection_mode: str = "threshold", topk_ratio: float = 0.5,
                 zscore_threshold: float = 0.0):
        super().__init__()
        self.time_threshold = time_threshold
        self.T = T
        self.activity_ratio = activity_ratio
        self.last_avg_kept_tokens = 0.0
        self.selection_mode = selection_mode
        self.topk_ratio = topk_ratio
        self.zscore_threshold = zscore_threshold

    def forward(self, x: torch.Tensor):
        T, B, C, L = x.shape
        activity_threshold = 0
        activity_count = torch.sum(x, dim=2)
        

        if self.selection_mode == "threshold":
            token_mean = activity_count.mean(dim=2, keepdim=True)
            token_std = activity_count.std(dim=2, keepdim=True, unbiased=False).clamp(min=1e-6)
            activity_count_norm = (activity_count - token_mean) / token_std
            significant_mask = activity_count_norm > activity_threshold
            first_significant_spike_time = torch.argmax(significant_mask.int(), dim=0)
            has_significant_spike = torch.any(significant_mask, dim=0)
            keep_mask = (has_significant_spike) & (first_significant_spike_time < self.time_threshold)

        elif self.selection_mode == "topk":
            k = max(1, int(L * self.topk_ratio))
            k = min(k, L)
            if k == L:
                keep_mask = torch.ones(B, L, dtype=torch.bool, device=x.device)
            else:
                spike_scores = activity_count.mean(dim=0)
                _, topk_indices = torch.topk(spike_scores, k, dim=1)
                keep_mask = torch.zeros(B, L, dtype=torch.bool, device=x.device)
                keep_mask.scatter_(1, topk_indices, True)
        else:
            raise ValueError(f"Unsupported selection_mode: {self.selection_mode}")

        original_lengths = keep_mask.sum(dim=1)
        self.last_avg_kept_tokens = original_lengths.float().mean().item()

        num_kept_tokens = torch.clamp(original_lengths, min=1)
        max_len = num_kept_tokens.max().item()

        masked_indices = torch.where(
            keep_mask,
            torch.arange(L, device=x.device).unsqueeze(0),
            L + 1
        )
        sorted_indices, _ = torch.sort(masked_indices, dim=1)

        empty_samples_mask = (original_lengths == 0)
        if empty_samples_mask.any():
            fallback_indices = torch.argmax(activity_count_norm.sum(0), dim=1)
            sorted_indices[empty_samples_mask, 0] = fallback_indices[empty_samples_mask]

        padded_indices = sorted_indices[:, :max_len]
        safe_indices = torch.clamp(padded_indices, 0, L - 1)

        expanded_indices = safe_indices.unsqueeze(0).unsqueeze(2).expand(T, -1, C, -1)
        pruned_data_batch = torch.gather(x, 3, expanded_indices)
        mask = torch.arange(max_len, device=x.device).unsqueeze(0) < num_kept_tokens.unsqueeze(1)
        final_sequence = pruned_data_batch
        mask_expanded = mask.unsqueeze(0).unsqueeze(2)

        final_sequence = torch.where(mask_expanded, final_sequence, 0.0)

        return final_sequence, mask, padded_indices, num_kept_tokens.tolist()


class SmolMambaSSMCore:
    def __initv2__(
        self,
        d_model=96,
        d_state=16,
        ssm_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.SiLU,
        d_conv=3,
        conv_bias=True,
        dropout=0.0,
        bias=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        initialize="v0",
        forward_type="v2",
        channel_first=False,
        tau=2.0, detach_reset=True, backend='cupy',
        T: int = 4,
        time_threshold: int = 2,
        activity_ratio: float = 0.02,
        **kwargs,    
    ):
        super().__init__()
        self.k_group = 2
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(ssm_ratio * d_model)
        self.dt_rank = int(math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank)
        self.channel_first = channel_first
        self.with_dconv = d_conv > 1
        self.forward = self.forwardv2

        checkpostfix = self.checkpostfix
        self.disable_force32, forward_type = checkpostfix("_no32", forward_type)
        self.oact, forward_type = checkpostfix("_oact", forward_type)
        self.disable_z, forward_type = checkpostfix("_noz", forward_type)
        self.disable_z_act, forward_type = checkpostfix("_nozact", forward_type)
        self.out_norm, forward_type = self.get_outnorm(forward_type, self.d_inner, channel_first)

        FORWARD_TYPES = dict(
            v01=partial(self.forward_corev2, force_fp32=(not self.disable_force32), selective_scan_backend="mamba", scan_force_torch=True),
            v02=partial(self.forward_corev2, force_fp32=(not self.disable_force32), selective_scan_backend="mamba"),
            v03=partial(self.forward_corev2, force_fp32=(not self.disable_force32), selective_scan_backend="oflex"),
            v04=partial(self.forward_corev2, force_fp32=False),
            v05=partial(self.forward_corev2, force_fp32=False, no_einsum=True),
            v051d=partial(self.forward_corev2, force_fp32=False, no_einsum=True, scan_mode="unidi"),
            v052d=partial(self.forward_corev2, force_fp32=False, no_einsum=True, scan_mode="bidi"),
            v052dc=partial(self.forward_corev2, force_fp32=False, no_einsum=True, scan_mode="cascade2d"),
            v052d3=partial(self.forward_corev2, force_fp32=False, no_einsum=True, scan_mode=3),
            v2=partial(self.forward_corev2, force_fp32=(not self.disable_force32), selective_scan_backend="core"),
            v3=partial(self.forward_corev2, force_fp32=False, selective_scan_backend="oflex"),
        )
        self.forward_core = FORWARD_TYPES.get(forward_type, None)
        
        self.token_pruner = SpikeGuidedSpatioTemporalTokenPruner(
            time_threshold=time_threshold,
            T=T,
            activity_ratio=activity_ratio,
        )
        self.pathfinder = self.token_pruner

        d_proj = self.d_inner if self.disable_z else (self.d_inner * 2)
        self.in_proj = nn.Module()
        self.in_proj.conv = nn.Conv1d(d_model, d_proj, kernel_size=1, bias=False)
        self.in_proj.bn = nn.BatchNorm1d(d_proj)
        self.in_proj.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        
        self.act = nn.Identity()
        
        if self.with_dconv:
            self.conv2d = nn.Module()
            self.conv2d.conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner, bias=False)
            self.conv2d.bn = nn.BatchNorm1d(self.d_inner)
            self.conv2d.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

            self.conv2d_b = nn.Module()
            self.conv2d_b.conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner, bias=False)
            self.conv2d_b.bn = nn.BatchNorm1d(self.d_inner)
            self.conv2d_b.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

        self.x_proj = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False)
            for _ in range(self.k_group)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj
        
        self.z_proj = nn.Module()
        self.z_proj.conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=1, bias=False)
        self.z_proj.bn = nn.BatchNorm1d(self.d_inner)
        self.z_proj.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

        self.ssm_out = nn.Module()
        self.ssm_out.lif1 = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        self.ssm_out.lif2 = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        
        self.out_proj = nn.Module()
        self.out_proj.conv = nn.Conv1d(self.d_inner, d_model, kernel_size=1, bias=False)
        self.out_proj.bn = nn.BatchNorm1d(d_model)
        self.out_proj.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        if initialize in ["v0"]:
            self.A_logs, self.Ds, self.dt_projs_weight, self.dt_projs_bias = mamba_init.init_dt_A_D(
                self.d_state, self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, k_group=self.k_group,
            )
        elif initialize in ["v1"]:
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(torch.randn((self.k_group * self.d_inner, self.d_state)))
            self.dt_projs_weight = nn.Parameter(0.1 * torch.randn((self.k_group, self.d_inner, self.dt_rank)))
            self.dt_projs_bias = nn.Parameter(0.1 * torch.randn((self.k_group, self.d_inner)))
        elif initialize in ["v2"]:
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(torch.zeros((self.k_group * self.d_inner, self.d_state)))
            self.dt_projs_weight = nn.Parameter(0.1 * torch.rand((self.k_group, self.d_inner, self.dt_rank)))
            self.dt_projs_bias = nn.Parameter(0.1 * torch.rand((self.k_group, self.d_inner)))

    def forward_corev2(
        self,
        x: torch.Tensor=None, 
        mask: torch.Tensor=None,
        force_fp32=False,
        ssoflex=True,
        no_einsum=False,
        selective_scan_backend = None,
        scan_mode = "cross2d",
        scan_force_torch = False,
        **kwargs,
    ):
        assert selective_scan_backend in [None, "oflex", "core", "mamba", "torch"]
        _scan_mode = dict(cross2d=0, unidi=1, bidi=2, cascade2d=-1).get(scan_mode, None) if isinstance(scan_mode, str) else scan_mode
        assert isinstance(_scan_mode, int)
        delta_softplus = True
        to_fp32 = lambda *args: (_a.to(torch.float32) for _a in args)

        B, K, D, L = x.shape
        N = self.d_state
        K, D, R = self.k_group, self.d_inner, self.dt_rank

        def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
            return selective_scan_fn(u, delta, A, B, C, D, delta_bias, delta_softplus, ssoflex, backend=selective_scan_backend)
        
        x_proj_bias = getattr(self, "x_proj_bias", None)
        xs = x
        L_short = xs.shape[-1]
        
        if no_einsum:
            x_dbl = F.conv1d(xs.view(B, -1, L_short), self.x_proj_weight.view(-1, D, 1), bias=(x_proj_bias.view(-1) if x_proj_bias is not None else None), groups=K)
            dts, Bs, Cs = torch.split(x_dbl.view(B, K, -1, L_short), [R, N, N], dim=2)
            if hasattr(self, "dt_projs_weight"):
                dts = F.conv1d(dts.contiguous().view(B, -1, L_short), self.dt_projs_weight.view(K * D, -1, 1), groups=K)
        else:
            x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
            if x_proj_bias is not None:
                x_dbl = x_dbl + x_proj_bias.view(1, K, -1, 1)
            dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
            if hasattr(self, "dt_projs_weight"):
                dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs = xs.view(B, -1, L_short)
        dts = dts.contiguous().view(B, -1, L_short)
        As = -self.A_logs.to(torch.float).exp()
        Ds = self.Ds.to(torch.float)
        Bs = Bs.contiguous().view(B, K, N, L_short)
        Cs = Cs.contiguous().view(B, K, N, L_short)
        delta_bias = self.dt_projs_bias.view(-1).to(torch.float)

        xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)

        ys: torch.Tensor = selective_scan(
            xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus
        ).view(B, K, -1, L_short)
        
        y = ys[:, 0] + torch.flip(ys[:, 1], dims=[-1])
        y = y * mask.unsqueeze(1)
        return y.to(x.dtype)

    def forwardv2(self, x: torch.Tensor, **kwargs):
        T, B, C, L = x.shape
        
        x_flat = x.flatten(0, 1)
        x_in_conv = self.in_proj.conv(x_flat)
        x_in_bn = self.in_proj.bn(x_in_conv)
        x_in_reshaped = x_in_bn.reshape(T, B, *x_in_bn.shape[1:])
        x_in_spike = self.in_proj.lif(x_in_reshaped)
        
        xs, mask, padded_indices, original_lengths = self.token_pruner(x_in_spike)
        if not self.disable_z:
            x_spike, z = xs.chunk(2, dim=2)
        else:
            x_spike = xs
            z = None
        if not self.channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        if self.with_dconv:
            T_xs, B_xs, C_xs, L_xs = x_spike.shape
            xs_flat = x_spike.flatten(0, 1)
            x_fwd_conv = self.conv2d.conv(xs_flat)
            x_fwd_bn = self.conv2d.bn(x_fwd_conv)
            x_fwd_bn_4d = x_fwd_bn.view(T_xs, B_xs, C_xs, L_xs)
            x_fwd_lif = self.conv2d.lif(x_fwd_bn_4d).mean(0)

            x_bwd_conv = self.conv2d_b.conv(xs_flat)
            x_bwd_bn = self.conv2d_b.bn(x_bwd_conv)
            x_bwd_bn_4d = x_bwd_bn.view(T_xs, B_xs, C_xs, L_xs)
            x_bwd_lif = self.conv2d_b.lif(x_bwd_bn_4d).mean(0)
            
            x_dwconv_spike = torch.stack([x_fwd_lif, torch.flip(x_bwd_lif, dims=[-1])], dim=1)

        x_analog_in = x_dwconv_spike
        y = self.forward_core(x_analog_in, mask=mask)
        if not self.disable_z:
            z = z.flatten(0,1)
            z = self.z_proj.conv(z)
            z = self.z_proj.bn(z)
            z = z.reshape(T, B, *z.shape[1:])
            z = self.z_proj.lif(z)
            y = y * z
        y = self.out_proj.conv(y)
        y = self.out_proj.bn(y)
        y = y.unsqueeze(0).repeat(T,1,1,1)
        out = self.out_proj.lif(y)

        return out, padded_indices, original_lengths


    @staticmethod
    def get_outnorm(forward_type="", d_inner=192, channel_first=True):
        def checkpostfix(tag, value):
            ret = value[-len(tag):] == tag
            if ret:
                value = value[:-len(tag)]
            return ret, value

        LayerNorm = LayerNorm2d if channel_first else nn.LayerNorm

        out_norm_none, forward_type = checkpostfix("_onnone", forward_type)
        out_norm_dwconv3, forward_type = checkpostfix("_ondwconv3", forward_type)
        out_norm_cnorm, forward_type = checkpostfix("_oncnorm", forward_type)
        out_norm_softmax, forward_type = checkpostfix("_onsoftmax", forward_type)
        out_norm_sigmoid, forward_type = checkpostfix("_onsigmoid", forward_type)

        out_norm = nn.Identity()
        if out_norm_none:
            out_norm = nn.Identity()
        elif out_norm_cnorm:
            out_norm = nn.Sequential(
                LayerNorm(d_inner),
                (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
                nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner, bias=False),
                (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            )
        elif out_norm_dwconv3:
            out_norm = nn.Sequential(
                (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
                nn.Conv2d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner, bias=False),
                (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            )
        elif out_norm_softmax:
            out_norm = SoftmaxSpatial(dim=(-1 if channel_first else 1))
        elif out_norm_sigmoid:
            out_norm = nn.Sigmoid()
        else:
            out_norm = LayerNorm(d_inner)

        return out_norm, forward_type

    @staticmethod
    def checkpostfix(tag, value):
        ret = value[-len(tag):] == tag
        if ret:
            value = value[:-len(tag)]
        return ret, value


class SpikingBidirectionalSSM(nn.Module, SmolMambaSSMCore):
    def __init__(
        self,
        d_model=96,
        d_state=16,
        ssm_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.SiLU,
        d_conv=3,
        conv_bias=True,
        dropout=0.0,
        bias=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        initialize="v0",
        forward_type="v2",
        channel_first=False,
        **kwargs,
    ):
        nn.Module.__init__(self)
        kwargs.update(
            d_model=d_model, d_state=d_state, ssm_ratio=ssm_ratio, dt_rank=dt_rank,
            act_layer=act_layer, d_conv=d_conv, conv_bias=conv_bias, dropout=dropout, bias=bias,
            dt_min=dt_min, dt_max=dt_max, dt_init=dt_init, dt_scale=dt_scale, dt_init_floor=dt_init_floor,
            initialize=initialize, forward_type=forward_type, channel_first=channel_first,
        )
        self.__initv2__(**kwargs)
class _SpikingPatchEmbedV1Module(nn.Module):
    def __init__(self, in_chans, embed_dim, patch_size, tau, detach_reset, backend):
        super().__init__()
        self.conv = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        self.lif = MultiStepLIFNode(tau=tau, v_threshold=0.30, detach_reset=detach_reset, backend=backend)

    def forward(self, x):
        T, B, C, H, W = x.shape
        x_flat = x.flatten(0, 1)
        x_conv = self.conv(x_flat)
        x_bn = self.bn(x_conv)
        x_reshaped = x_bn.reshape(T, B, *x_bn.shape[1:])
        x_lif = self.lif(x_reshaped)
        return x_lif

class _SpikingPatchEmbedV2Module(nn.Module):
    """
    Spiking Patch Embedding module based on the SPS architecture.
    This version is deeper, uses MaxPool2d for downsampling, and includes a 
    final residual connection. It is designed to replace the original v2 patch embed.
    """
    def __init__(self, in_chans, embed_dim, patch_size, tau=2.0, detach_reset=True, backend='cupy'):
        super().__init__()
        
        self.proj_conv = nn.Conv2d(in_chans, embed_dim // 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dim // 8)
        self.proj_lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

        self.proj_conv1 = nn.Conv2d(embed_dim // 8, embed_dim // 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn1 = nn.BatchNorm2d(embed_dim // 4)
        self.proj_lif1 = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

        self.proj_conv2 = nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn2 = nn.BatchNorm2d(embed_dim // 2)
        self.proj_lif2 = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.proj_conv3 = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn3 = nn.BatchNorm2d(embed_dim)
        self.proj_lif3 = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.rpe_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = nn.BatchNorm2d(embed_dim)
        self.rpe_lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

    def forward(self, x):
        T, B, C, H, W = x.shape
        
        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()

        x = self.proj_conv1(x)
        x = self.proj_bn1(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif1(x).flatten(0, 1).contiguous()

        x = self.proj_conv2(x)
        x = self.proj_bn2(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif2(x).flatten(0, 1).contiguous()
        x = self.maxpool2(x)

        x = self.proj_conv3(x)
        x = self.proj_bn3(x)
        x = self.maxpool3(x)
        
        x_feat = x
        
        x = self.proj_lif3(x_feat.reshape(T, B, -1, H // 4, W // 4).contiguous())
        
        x = x.flatten(0, 1).contiguous()
        x = self.rpe_conv(x)
        x = self.rpe_bn(x)
        
        x = x + x_feat
        
        x = self.rpe_lif(x.reshape(T, B, -1, H // 4, W // 4).contiguous())
        
        
        x = x.flatten(-2)
        return x
class _SpikingDownsampleModule(nn.Module):
    def __init__(self, in_channels, out_channels, norm_layer, tau=2.0, detach_reset=True, backend='cupy'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=detach_reset, backend=backend)

    def forward(self, x):
        T, B, C, H, W = x.shape
        
        x_flat = x.flatten(0, 1)
        
        x_conv = self.conv(x_flat)
        x_bn = self.bn(x_conv)
        
        x_reshaped = x_bn.reshape(T, B, *x_bn.shape[1:])
        x_lif = self.lif(x_reshaped)
        
        return x_lif
class SmolMambaBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: nn.Module = nn.LayerNorm,
        channel_first=False,
        ssm_d_state: int = 16,
        ssm_ratio=2.0,
        ssm_dt_rank: Any = "auto",
        ssm_act_layer=nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias=True,
        ssm_drop_rate: float = 0,
        ssm_init="v0",
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer=nn.GELU,
        mlp_drop_rate: float = 0.0,
        gmlp=False,
        use_checkpoint: bool = False,
        post_norm: bool = False,
        ssm_time_threshold: int = 2,
        ssm_activity_ratio: float = 0.02,
        T: int = 4,
        _spiking_ssm_cls: type = SpikingBidirectionalSSM,
        **kwargs,
    ):
        super().__init__()
        self.ssm_branch = ssm_ratio > 0
        self.mlp_branch = mlp_ratio > 0
        self.use_checkpoint = use_checkpoint
        self.post_norm = post_norm

        if self.ssm_branch:
            self.norm = norm_layer(hidden_dim)
            self.op = _spiking_ssm_cls(
                d_model=hidden_dim, 
                d_state=ssm_d_state, 
                ssm_ratio=ssm_ratio,
                dt_rank=ssm_dt_rank,
                act_layer=ssm_act_layer,
                d_conv=ssm_conv,
                conv_bias=ssm_conv_bias,
                dropout=ssm_drop_rate,
                initialize=ssm_init,
                forward_type=forward_type,
                channel_first=channel_first,
                T=T,
                time_threshold=ssm_time_threshold,
                activity_ratio=ssm_activity_ratio,
            )
            self.ssm = self.op
        
        self.drop_path = DropPath(drop_path)
        
        if self.mlp_branch:
            _MLP = SpikingMLP if not gmlp else gMlp
            self.norm2 = norm_layer(hidden_dim)
            mlp_hidden_dim = int(hidden_dim * mlp_ratio)
            self.mlp = _MLP(in_features=hidden_dim, hidden_features=mlp_hidden_dim, drop=mlp_drop_rate, channels_first=channel_first)

    def _forward(self, input: torch.Tensor):
        x = input
        mask_mlp = None
        if self.ssm_branch:
            y_short, padded_indices, original_lengths = self.op(x)
            T, B, C, L_full = x.shape
            L_short = y_short.shape[-1]
            safe_padded_indices = torch.clamp(padded_indices, 0, L_full - 1)

            expanded_indices = safe_padded_indices.unsqueeze(0).unsqueeze(2).expand(T, -1, C, -1)
            pruned_residual = torch.gather(x, 3, expanded_indices)

            mask = torch.arange(L_short, device=x.device).unsqueeze(0) < torch.tensor(original_lengths, device=x.device).unsqueeze(1)
            mask_mlp = mask.unsqueeze(1)
            pruned_residual = pruned_residual * mask.view(1, B, 1, L_short)

            x = pruned_residual + y_short
        if self.mlp_branch:
            if mask_mlp is None:
                T, B, C, L = x.shape
                mask_mlp = torch.ones(B, 1, L, device=x.device, dtype=torch.bool)
            x = x + self.mlp(x, mask=mask_mlp)
        return x

    def forward(self, input: torch.Tensor):
        if self.use_checkpoint:
            return checkpoint.checkpoint(self._forward, input)
        else:
            return self._forward(input)


class VisionSmolMamba(nn.Module):
    def __init__(
        self, 
        patch_size=4, 
        in_chans=3, 
        num_classes=1000, 
        depths=4, 
        dims=384, 
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",       
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0, 
        ssm_init="v0",
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        gmlp=False,
        drop_path_rate=0.1, 
        patch_norm=True, 
        norm_layer="LN",
        patchembed_version: str = "v1",
        use_checkpoint=False,  
        posembed=False,
        use_cls_token: bool = False,
        random_token_rank_enabled: bool = False,
        flip_sequences_ratio: float = 0.0,
        imgsize=224,
        _spiking_ssm_cls=SpikingBidirectionalSSM,
        T = 4,
        **kwargs,
    ):
        super().__init__()
        self.channel_first = (norm_layer.lower() in ["bn", "ln2d"])
        self.num_classes = num_classes
        self.num_features = dims
        self.depth = sum(depths) if isinstance(depths, list) else depths
        self.T = T
        self.channel_first = (isinstance(norm_layer, str) and norm_layer.lower() in ["bn", "ln2d"])
        self.random_token_rank_enabled = random_token_rank_enabled
        self.flip_sequences_ratio = flip_sequences_ratio
        self.use_cls_token = use_cls_token
        self.num_tokens = 1 if use_cls_token else 0
        
        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            ln2d=LayerNorm2d,
            bn=nn.BatchNorm2d,
        )

        _ACTLAYERS = dict(
            silu=nn.SiLU, 
            gelu=nn.GELU, 
            relu=nn.ReLU, 
            sigmoid=nn.Sigmoid,
        )

        if isinstance(norm_layer, str):
            norm_layer_class = _NORMLAYERS.get(norm_layer.lower())
            if norm_layer_class is None:
                raise ValueError(f"Unsupported norm_layer type: {norm_layer}")
        else:
            norm_layer_class = norm_layer

        if isinstance(ssm_act_layer, str):
            ssm_act_layer_class = _ACTLAYERS.get(ssm_act_layer.lower())
        else:
            ssm_act_layer_class = ssm_act_layer
        
        if isinstance(mlp_act_layer, str):
            mlp_act_layer_class = _ACTLAYERS.get(mlp_act_layer.lower())
        else:
            mlp_act_layer_class = mlp_act_layer

        self.pos_embed = self._pos_embed(dims, patch_size, imgsize) if posembed else None

        _make_patch_embed = dict(
            v1=self._make_patch_embed, 
            v2=self._make_patch_embed_v2,
        ).get(patchembed_version, None)
        
        _make_spiking_patch_embed = dict(
            v1=self._make_spiking_patch_embed_v1, 
            v2=self._make_spiking_patch_embed_v2,
        ).get(patchembed_version, None)
        
        self.patch_embed = _make_spiking_patch_embed(
            in_chans=in_chans, 
            embed_dim=dims, 
            patch_size=patch_size,
            tau=2.0,
            detach_reset=True,
            backend='cupy',
        )
        self.num_patches = (imgsize // patch_size) * (imgsize // patch_size)
        
        pruning_cfg = [(3, 0.0) for _ in range(self.depth)]
        
        
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dims))
        else:
            self.cls_token = None

        num_total_tokens = self.num_patches + self.num_tokens
        if posembed:
              self.pos_embed = nn.Parameter(torch.zeros(1, dims, num_total_tokens))
        else:
              self.pos_embed = None
        self.pos_drop = nn.Dropout(p=kwargs.get('drop_rate', 0.))
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depth)]

        self.layers = nn.ModuleList()
        for i in range(self.depth):
            current_time_threshold, current_activity_ratio = pruning_cfg[i]
            self.layers.append(
                SmolMambaBlock(
                    hidden_dim=dims,
                    drop_path=dpr[i],
                    norm_layer=norm_layer_class,
                    channel_first=self.channel_first,
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer_class,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_init=ssm_init,
                    forward_type=forward_type,
                    mlp_ratio=mlp_ratio,
                    mlp_act_layer=mlp_act_layer_class,
                    mlp_drop_rate=mlp_drop_rate,
                    gmlp=gmlp,
                    use_checkpoint=use_checkpoint,
                    T=T,
                    ssm_time_threshold=current_time_threshold,
                    ssm_activity_ratio=current_activity_ratio,
                    _spiking_ssm_cls=_spiking_ssm_cls,
                )
            )

        self.norm_f = nn.LayerNorm(dims, eps=kwargs.get('norm_epsilon', 1e-5))

        self.head = nn.Linear(self.num_features, num_classes)

        self.apply(self._init_weights)
        
        self._no_weight_decay = {"pos_embed"}
        if self.use_cls_token:
            self._no_weight_decay.add("cls_token")

    @staticmethod
    def _pos_embed(embed_dims, patch_size, img_size):
        patch_height, patch_width = (img_size // patch_size, img_size // patch_size)
        pos_embed = nn.Parameter(torch.zeros(1, embed_dims, patch_height, patch_width))
        trunc_normal_(pos_embed, std=0.02)
        return pos_embed

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Parameter):
              if m.requires_grad:
                  trunc_normal_(m, std=.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        return self._no_weight_decay

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {}

    @staticmethod
    def _make_patch_embed(in_chans=3, embed_dim=96, patch_size=4, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )

    @staticmethod
    def _make_patch_embed_v2(in_chans=3, embed_dim=96, patch_size=4, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):
        stride = patch_size // 2
        kernel_size = stride + 1
        padding = 1
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, kernel_size=kernel_size, stride=stride, padding=padding),
            (nn.Identity() if (channel_first or (not patch_norm)) else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim // 2) if patch_norm else nn.Identity()),
            (nn.Identity() if (channel_first or (not patch_norm)) else Permute(0, 3, 1, 2)),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )
    
    @staticmethod
    def _make_spiking_patch_embed_v1(in_chans, embed_dim, patch_size, **lif_kwargs):
        return _SpikingPatchEmbedV1Module(
            in_chans=in_chans, 
            embed_dim=embed_dim, 
            patch_size=patch_size, 
            **lif_kwargs
        )

    @staticmethod
    def _make_spiking_patch_embed_v2(in_chans, embed_dim, patch_size, **lif_kwargs):
        return _SpikingPatchEmbedV2Module(
            in_chans=in_chans, 
            embed_dim=embed_dim, 
            patch_size=patch_size, 
            **lif_kwargs
        )
        
    @staticmethod
    def _make_downsample(dim=96, out_dim=192, norm_layer=nn.LayerNorm, channel_first=False):
        return nn.Sequential(
            (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
            nn.Conv2d(dim, out_dim, kernel_size=2, stride=2),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            norm_layer(out_dim),
        )

    @staticmethod
    def _make_downsample_v3(dim=96, out_dim=192, norm_layer=nn.LayerNorm, channel_first=False):
        return nn.Sequential(
            (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
            nn.Conv2d(dim, out_dim, kernel_size=3, stride=2, padding=1),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            norm_layer(out_dim),
        )
    
    @staticmethod
    def _make_spiking_downsample(dim, out_dim, norm_layer, **lif_kwargs):
        return _SpikingDownsampleModule(
            in_channels=dim,
            out_channels=out_dim,
            norm_layer=norm_layer,
            **lif_kwargs
        )

    @staticmethod
    def _make_layer(
        dim=96, 
        drop_path=[0.1, 0.1], 
        use_checkpoint=False, 
        norm_layer=nn.LayerNorm,
        downsample=nn.Identity(),
        channel_first=False,
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",       
        ssm_act_layer=nn.SiLU,
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0, 
        ssm_init="v0",
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer=nn.GELU,
        mlp_drop_rate=0.0,
        gmlp=False,
        _spiking_ssm_cls=SpikingBidirectionalSSM,
        **kwargs,
    ):
        depth = len(drop_path)
        blocks = []
        for d in range(depth):
            blocks.append(SmolMambaBlock(
                hidden_dim=dim, 
                drop_path=drop_path[d],
                norm_layer=norm_layer,
                channel_first=channel_first,
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_init=ssm_init,
                forward_type=forward_type,
                mlp_ratio=mlp_ratio,
                mlp_act_layer=mlp_act_layer,
                mlp_drop_rate=mlp_drop_rate,
                gmlp=gmlp,
                use_checkpoint=use_checkpoint,
                _spiking_ssm_cls=_spiking_ssm_cls,
            ))
        
        return nn.Sequential(OrderedDict(
            blocks=nn.Sequential(*blocks,),
            downsample=downsample,
        ))

    def forward(self, x: torch.Tensor):
        x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)
        x = self.patch_embed(x)
        T, B, C, L_patches = x.shape
        cls_token_pos_runtime = -1
        if self.cls_token is not None:
            cls_token_expanded = self.cls_token.permute(0, 2, 1).unsqueeze(0).expand(T, B, -1, 1)
            cls_token_pos_runtime = 0
            x = torch.cat((cls_token_expanded, x), dim=3)
            L = x.shape[3]
        else:
            L = L_patches
        if self.pos_embed is not None:
            x = x + self.pos_embed.unsqueeze(1)
            x = self.pos_drop(x)
        
        
        shuffled = False
        if self.random_token_rank_enabled and L > 0:
            shuffle_indices = torch.randperm(L, device=x.device)
            x = x[:, :, :, shuffle_indices]
            shuffled = True

        flipped = False
        if self.flip_sequences_ratio > 0 and random.random() < self.flip_sequences_ratio and L > 0:
            x = x.flip([3])
            flipped = True
            
        for layer in self.layers:
            x = layer(x)
        
        if self.use_cls_token:
            x_out = x[:, :, :, cls_token_pos_runtime]
            x_final = x_out.mean(dim=0)
            x_final = self.norm_f(x_final)
            x = self.head(x_final)
        else:
            x_time_avg = x.mean(0)

            x_permuted = x_time_avg.permute(0, 2, 1)

            mask = torch.abs(x_permuted).sum(dim=2) > 0

            valid_tokens_count = mask.sum(dim=1, keepdim=True)
            
            valid_tokens_count = valid_tokens_count.clamp(min=1)

            x_sum = x_permuted.sum(dim=1)

            x_decoded = x_sum / valid_tokens_count

            x = self.head(x_decoded)
        return x

    def flops(self, shape=(3, 224, 224), verbose=True):
        supported_ops={
            "aten::silu": None,
            "aten::neg": None,
            "aten::exp": None,
            "aten::flip": None,
            "prim::PythonOp.SelectiveScanCuda": partial(selective_scan_flop_jit, backend="prefixsum", verbose=verbose),
        }

        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        Gflops, _ = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)

        del model, input
        return sum(Gflops.values()) * 1e9

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):

        def check_name(src, state_dict: dict = state_dict, strict=False):
            if strict:
                if prefix + src in list(state_dict.keys()):
                    return True
            else:
                key = prefix + src
                for k in list(state_dict.keys()):
                    if k.startswith(key):
                        return True
            return False

        def change_name(src, dst, state_dict: dict = state_dict, strict=False):
            if strict:
                if prefix + src in list(state_dict.keys()):
                    state_dict[prefix + dst] = state_dict[prefix + src]
                    state_dict.pop(prefix + src)
            else:
                key = prefix + src
                for k in list(state_dict.keys()):
                    if k.startswith(key):
                        new_k = prefix + dst + k[len(key):]
                        state_dict[new_k] = state_dict[k]
                        state_dict.pop(k)

        if check_name("pos_embed", strict=True):
            srcEmb: torch.Tensor = state_dict[prefix + "pos_embed"]
            state_dict[prefix + "pos_embed"] = F.interpolate(srcEmb.float(), size=self.pos_embed.shape[2:4], align_corners=False, mode="bicubic").to(srcEmb.device)

        change_name("patch_embed.0_conv", "patch_embed.proj_conv")
        change_name("patch_embed.0_bn", "patch_embed.proj_bn")
        change_name("patch_embed.0_conv1", "patch_embed.proj_conv1")
        change_name("patch_embed.0_bn1", "patch_embed.proj_bn1")
        change_name("patch_embed.0_conv2", "patch_embed.proj_conv2")
        change_name("patch_embed.0_bn2", "patch_embed.proj_bn2")
        change_name("patch_embed.0_conv3", "patch_embed.proj_conv3")
        change_name("patch_embed.0_bn3", "patch_embed.proj_bn3")
        change_name("patch_embed.0_rpe_conv", "patch_embed.rpe_conv")
        change_name("patch_embed.0_rpe_bn", "patch_embed.rpe_bn")


        for i in range(100):
            for j in range(100):
                change_name(f"layers.{i}.blocks.{j}.ln_1", f"layers.{i}.blocks.{j}.norm")
                change_name(f"layers.{i}.blocks.{j}.self_attention", f"layers.{i}.blocks.{j}.op")

        change_name("classifier.norm", "norm")
        change_name("classifier.head", "head")

        return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


# Compatibility aliases for older checkpoints, configs, and external scripts.
SSTTP = SpikeGuidedSpatioTemporalTokenPruner
SSPTP = SpikeGuidedSpatioTemporalTokenPruner
Mlp = SpikingMLP
SS2D = SpikingBidirectionalSSM
VSSBlock = SmolMambaBlock
VSSM = VisionSmolMamba


def smolmamba_8_512(**kwargs):
    return VisionSmolMamba(
        depths=[8],
        dims=512,
        ssm_d_state=8,
        ssm_ratio=1.0,
        ssm_conv_bias=False,
        forward_type="v05_noz",
        mlp_ratio=4.0,
        patchembed_version="v2",
        norm_layer="bn",
        drop_path_rate=0.2,
        imgsize=224,
        **kwargs,
    )


def smolmamba_2_256(**kwargs):
    return VisionSmolMamba(
        depths=[2],
        dims=256,
        ssm_d_state=16,
        ssm_ratio=1.0,
        ssm_conv_bias=False,
        forward_type="v05_noz",
        mlp_ratio=4.0,
        patchembed_version="v2",
        norm_layer="bn",
        drop_path_rate=0.1,
        imgsize=32,
        **kwargs,
    )
