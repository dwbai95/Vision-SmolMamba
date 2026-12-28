"""Mask-aware Vision SmolMamba-8-512 with a spatial scatter-back FPN."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FCOS
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from . import create_model
import hashlib

DEPTH, WIDTH, STEPS = 8, 512, 4
FPN_WIDTH = 128
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_backbone(path, key, prune):
    if path is None:
        return create_model("imagenet_1k", prune=prune)
    with open(path, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == key
    model = create_model("imagenet_1k", prune=prune)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    assert len(model.layers) == DEPTH and len(model.patch_embed.state_dict()) == 30
    for block in model.layers:
        block.pathfinder.mode = "zscore" if prune else "off"
        assert block.pathfinder.time_threshold == 3 and block.pathfinder.activity_ratio == 0
    return model.optimize_images()


def scatter_grid(tokens, original, valid, height, width):
    batch, channels, _ = tokens.shape
    sentinel = height * width
    slots = original.masked_fill(~valid, sentinel)
    canvas = tokens.new_zeros((batch, channels, sentinel + 1))
    canvas.scatter_add_(2, slots[:, None].expand_as(tokens), tokens.masked_fill(~valid[:, None], 0))
    kept = torch.zeros(batch, sentinel + 1, dtype=torch.bool, device=tokens.device)
    kept.scatter_(1, slots, True)
    return (
        canvas[:, :, :sentinel].reshape(batch, channels, height, width),
        kept[:, None, :sentinel].reshape(batch, 1, height, width),
    )


def conv_norm(in_channels, out_channels, kernel, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, bias=False
        ),
        nn.GroupNorm(32, out_channels),
        nn.ReLU(inplace=True),
    )


class SpatialFPN(nn.Module):
    out_channels = FPN_WIDTH

    def __init__(self, path, key, prune, detection):
        super().__init__()
        model = load_backbone(path, key, prune)
        self.patch_embed = model.patch_embed
        self.layers = model.layers
        self.checking = False
        self.local = None
        # The original block owns compaction, reverse_valid, both residuals and masked BN.
        # Its pruner returns the child->parent map before any padding is scattered.
        for block in self.layers:
            block.pathfinder.register_forward_hook(self.remember)
        self.prune = prune
        self.detection = detection
        self.fuse = conv_norm(3 * WIDTH + 2, 256, 1)
        self.down = conv_norm(256, 256, 3, stride=2)
        channels = [256, 256, 256] if detection else [128, 256, 256, 256]
        extra = LastLevelP6P7(FPN_WIDTH, FPN_WIDTH) if detection else None
        self.fpn = FeaturePyramidNetwork(channels, FPN_WIDTH, extra_blocks=extra)
        self.skips = {}
        self.patch_embed.maxpool1.register_forward_hook(self.capture("c2"))
        self.patch_embed.maxpool2.register_forward_hook(self.capture("c3"))
        self.retention = None

    def remember(self, module, args, result):
        self.local = result[2].detach()

    def capture(self, name):
        def capture_skip(_module, _inputs, output):
            self.skips[name] = output.unflatten(0, (STEPS, -1)).mean(0)

        return capture_skip

    def spatial_features(self, images):
        # Mirror the original VisionSmolMamba.forward FP32 convolution policy.
        if (
            images.is_cuda
            and images.dtype == torch.float32
            and not self.training
            and not torch.is_autocast_enabled()
        ):
            with torch.backends.cudnn.flags(enabled=False, benchmark=False, allow_tf32=False):
                return self._spatial_features(images, fixed_fp32=True)
        return self._spatial_features(images)

    def _spatial_features(self, images, fixed_fp32=False):
        height, width = (side // 16 for side in images.shape[-2:])
        x = self.patch_embed(images, T=STEPS)
        batch, channels, length = x.shape[1:]
        assert channels == WIDTH and length == height * width
        features = OrderedDict(self.skips)
        self.skips.clear()
        stem = x.mean(0).reshape(batch, WIDTH, height, width)
        if self.checking:
            self.snapshots = {}
            assert features["c2"].shape == (batch, 128, 128, 128)
            assert features["c3"].shape == (batch, 256, 64, 64)
            assert stem.shape == (batch, 512, 32, 32)
        original = torch.arange(length, device=x.device).expand(batch, -1)
        valid = torch.ones_like(original, dtype=torch.bool)
        retained = []
        fusion_inputs = [stem]
        for index, block in enumerate(self.layers, 1):
            x, valid = block(x, valid, fp32_width=length if fixed_fp32 else None)
            if self.prune:
                original = original.gather(1, self.local)
            self.local = None
            retained.append(valid.sum(1))
            if index in (4, DEPTH):
                if self.prune:
                    canvas, occupied = scatter_grid(x.mean(0), original, valid, height, width)
                else:
                    canvas = x.mean(0).reshape_as(stem)
                    occupied = stem.new_ones((batch, 1, height, width))
                if self.checking:
                    assert canvas.shape == (batch, 512, 32, 32) and occupied.shape == (
                        batch,
                        1,
                        32,
                        32,
                    )
                    assert ((occupied == 0) | (occupied == 1)).all()
                    assert torch.equal(occupied.flatten(1).sum(1), valid.sum(1))
                    pos = original.masked_fill(~valid, 1024)
                    assert ((pos[:, 1:] > pos[:, :-1]) | ~valid[:, 1:]).all()
                    assert not canvas.masked_select(~occupied.bool()).count_nonzero()
                    gathered = canvas.flatten(2).gather(
                        2, original[:, None].expand(batch, WIDTH, -1)
                    )
                    assert torch.equal(gathered.masked_fill(~valid[:, None], 0), x.mean(0))
                    self.snapshots[index] = (canvas.detach(), occupied.bool().detach())
                fusion_inputs.extend((canvas, occupied.to(stem.dtype)))
        self.retention = torch.stack(retained, dim=1)
        features["c4"] = self.fuse(torch.cat(fusion_inputs, dim=1))
        features["c5"] = self.down(features["c4"])
        return features

    def forward(self, images):
        features = self.spatial_features(images)
        if self.detection:
            features.pop("c2")
        return self.fpn(
            OrderedDict(("p" + level[1:], feature) for level, feature in features.items())
        )


class FPNSegmentation(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.scale_heads = nn.ModuleList()
        for level in range(4):
            layers = []
            for index in range(max(level, 1)):
                layers.append(conv_norm(FPN_WIDTH, FPN_WIDTH, 3))
                if level:
                    layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.scale_heads.append(nn.Sequential(*layers))
        self.classifier = nn.Conv2d(FPN_WIDTH, 21, 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images):
        pyramid = self.backbone((images - self.mean) / self.std)
        base, *higher = [head(feature) for head, feature in zip(self.scale_heads, pyramid.values())]
        logits = self.classifier(base + sum(higher))
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def dense_model(task, path, key, prune, size):
    detection = task == "detection"
    backbone = SpatialFPN(path, key, prune, detection)
    if detection:
        return FCOS(
            backbone,
            num_classes=80,
            min_size=size,
            max_size=size,
            image_mean=MEAN,
            image_std=STD,
            score_thresh=0.05,
            detections_per_img=100,
        )
    return FPNSegmentation(backbone)
