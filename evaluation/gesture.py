"""CPU-only FP32 threshold sweep and direct mean-centering equivalence test."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from models import create_model, SpikeGuidedSpatioTemporalTokenPruner
from train.data import split

Z, MEAN = "zscore", "mean_centered"


class ExplicitSelector(SpikeGuidedSpatioTemporalTokenPruner):
    """Two actual selection rules. Keep production masking, fallback and order."""

    def forward(self, spikes, valid):
        t, b, c, n = spikes.shape
        assert (t, c) == (16, 512) and spikes.dtype == torch.float32
        count = valid.sum(1, keepdim=True)
        assert (count > 0).all()
        a = spikes.sum(2, dtype=torch.float32) / c
        mu = (a * valid).sum(-1, keepdim=True) / count
        phi = self.time_threshold
        if self.rule == Z:
            d = a - mu
            sigma = ((d.square() * valid).sum(-1, keepdim=True) / count).sqrt()
            denom = sigma + 1.0e-6
            assert torch.isfinite(denom).all() and (denom > 0).all()
            z = d / denom  # Always execute the division, including theta=0.
            above = z[:phi] > self.activity_ratio
        else:
            assert self.rule == MEAN and self.activity_ratio == 0.0 and phi == 3
            above = a[:phi] > mu[:phi]
        keep = above.any(0) & valid
        missing = ~keep.any(1)
        idx_fallback = a.sum(0).masked_fill(~valid, -1).argmax(-1)
        keep[missing, idx_fallback[missing]] = True
        assert not (keep & ~valid).any()
        num = keep.sum(1)
        width = int(num.max())
        pos = torch.arange(n).expand(b, n)
        idx = pos.masked_fill(~keep, n).sort(1).values[:, :width]
        outmask = idx < n
        idx = idx.clamp_max(n - 1)
        out = spikes.gather(3, idx[None, :, None, :].expand(t, b, c, width)).masked_fill(
            ~outmask[None, :, None, :], 0
        )
        if self.rule == Z:
            # Production uses the sign shortcut at zero. Validate compacted
            # spikes, padded validity and indices against it for every clip.
            original = super().forward(spikes, valid)
            assert all(torch.equal(a, b) for a, b in zip(original, (out, outmask, idx)))
        self.chosen = [row[m].tolist() for row, m in zip(idx, outmask)]
        self.fallback = missing.tolist()
        return out, outmask, idx


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("gesture.json"))
    cli.add_argument("--batch", type=int, default=4)
    args = cli.parse_args()
    torch.backends.cudnn.benchmark = False
    model = create_model("dvs128_gesture").eval()
    model.load_state_dict(
        torch.load(args.checkpoint, weights_only=True, map_location="cpu"), strict=True
    )
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    clips, labels, _ = split(dict(dataset="dvs128_gesture", event=True), args.root, False, "cpu")
    assert len(clips) == 288
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    rows = []
    for rule, phi, theta in [(Z, p, 0.0) for p in [1, 2, 3, 4, 6]] + [
        (Z, 3, -0.5),
        (Z, 3, 0.5),
        (MEAN, 3, 0.0),
    ]:
        for layer in model.layers:
            selector = ExplicitSelector(time_threshold=phi, T=16, activity_ratio=theta).eval()
            selector.mode = "zscore"
            selector.rule = rule
            layer.pathfinder = selector
        logits, kept = [], [[], []]
        for x in clips.split(args.batch):
            logits.append(model(x.float()))
            for i, layer in enumerate(model.layers):
                kept[i].extend(layer.pathfinder.chosen)
        out = torch.cat(logits)
        assert torch.isfinite(out).all()
        pred = out.argmax(1)
        correct = int((pred == labels).sum())
        rows.append(
            dict(
                rule=rule,
                phi=phi,
                theta=theta,
                correct=correct,
                n=len(labels),
                top1_pct=100 * correct / len(labels),
                mean_kept_tokens=[sum(map(len, k)) / len(labels) for k in kept],
            )
        )
        if rule == Z and phi == 3 and theta == 0.0:
            baseline, original = out, kept
    diff = dict(
        prediction_mismatches=int((baseline.argmax(1) != pred).sum()),
        count_mismatches=[
            sum(len(p) != len(q) for p, q in zip(a, b)) for a, b in zip(original, kept)
        ],
        identical_indices=original == kept,
        max_abs_logit_diff=float((baseline - out).abs().max()),
    )
    assert diff["identical_indices"] and diff["max_abs_logit_diff"] == 0.0
    assert all(torch.equal(buffers[k], v) for k, v in model.named_buffers())
    result = dict(
        checkpoint_sha256=digest,
        bn_unchanged=True,
        sweep=rows[:-1],
        mean_centering=rows[-1],
        comparison=diff,
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
