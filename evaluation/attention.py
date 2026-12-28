"""CIFAR attention controls with the same four-step stem, residual path and head."""

import torch
from models.vision_smolmamba import FastLIF
from torch import nn


class TokenSelector(nn.Module):
    """Select by the learned keep probability, preserving the original spatial order."""

    def __init__(self, k):
        super().__init__()
        self.k = k
        if k:
            self.predictor = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2))

    def forward(self, spikes, valid):
        steps, batch, channels, n = spikes.shape
        if not self.k:
            return spikes, valid, torch.arange(n, device=spikes.device).expand(batch, n)
        logits = self.predictor(spikes.mean(0).transpose(1, 2)).float()
        score = logits.softmax(-1)[..., 0]
        ranked = score.argsort(dim=1, descending=True, stable=True)
        ids = ranked[:, : self.k].sort(1).values
        selected = spikes.gather(-1, ids[None, :, None].expand(steps, batch, channels, self.k))
        return selected, valid[:, : self.k], ids


class SpikingAttention(nn.Module):
    """Eight attention heads of width 64. Optional selection precedes Q, K and V."""

    def __init__(self, k):
        super().__init__()
        self.pathfinder = TokenSelector(k)
        self.in_lif = FastLIF()
        self.mlp_lif = FastLIF()
        self.attn_lif = FastLIF(v_threshold=0.5)
        for op in ("q", "k", "v", "proj", "fc1", "fc2"):
            inputs = 2048 if op == "fc2" else 512
            outputs = 2048 if op == "fc1" else 512
            setattr(self, op, nn.Linear(inputs, outputs))
            setattr(self, op + "_bn", nn.BatchNorm1d(outputs))
            setattr(self, op + "_lif", FastLIF())

    def project(self, key, spikes):
        t, b, _, n = spikes.shape
        y = getattr(self, key)(spikes.transpose(2, 3).flatten(0, 1))
        y = getattr(self, key + "_bn")(y.transpose(1, 2)).contiguous()
        return getattr(self, key + "_lif")(y.view(t, b, -1, n))

    def forward(self, x, valid, *, fp32_width=None):
        s, valid, ids = self.pathfinder(self.in_lif(x), valid)
        t, b, c, n = s.shape
        if self.pathfinder.k:
            x = x.gather(-1, ids[None, :, None].expand(t, b, c, n))
        q, k, v = [self.project(op, s).reshape(t, b, 8, 64, n).transpose(-1, -2) for op in "qkv"]
        y = ((q @ k.transpose(-1, -2)) * 0.125) @ v
        y = self.attn_lif(y.transpose(-1, -2).reshape(t, b, c, n).contiguous())
        x = x + self.project("proj", y)
        return x + self.project("fc2", self.project("fc1", self.mlp_lif(x))), valid


def attention_layers(sparse):
    return nn.ModuleList(SpikingAttention(round(64 * 0.9**i) if sparse else None) for i in (1, 2))
