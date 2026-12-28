"""Plot true retained patches after composing the compacted indices of successive blocks."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from models import create_model
from train.data import split
from train.imagenet import transform, MEAN, STD


@torch.no_grad()
def trace(model, inputs, side):
    positions = torch.arange(side**2, device=inputs.device).expand(len(inputs), -1)
    traces = []

    def hook(module, args, output):
        nonlocal positions
        _, valid, idx = output
        positions = positions.gather(1, idx)
        traces.append([ids[mask].tolist() for ids, mask in zip(positions, valid)])

    handles = [layer.pathfinder.register_forward_hook(hook) for layer in model.layers]
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            scores = model(inputs)
        assert torch.isfinite(scores).all()
    finally:
        for h in handles:
            h.remove()
    rows = []
    for i in range(len(inputs)):
        masks = [block[i] for block in traces]
        assert all(m and m == sorted(set(m)) for m in masks)
        assert all(set(b) <= set(a) for a, b in zip(masks, masks[1:]))
        rows.append(
            dict(prediction=int(scores[i].argmax()), indices=masks, kept=list(map(len, masks)))
        )
    return rows


def event_examples(model, root):
    x, y, paths = split(dict(dataset="cifar10_dvs", event=True), root, False)
    rows = []
    for j in range(0, len(x), 16):
        clip = x[j : j + 16].float()
        for i, row in enumerate(trace(model, clip, 8)):
            k = j + i
            rows.append(
                dict(
                    index=k,
                    label=paths[k].parent.name,
                    correct=row["prediction"] == int(y[k]),
                    events=int(clip[i].sum()),
                    **row,
                )
            )
    ranked = sorted(rows, key=lambda r: (r["events"], r["index"]))
    chosen = [ranked[math.ceil(q * len(rows)) - 1] for q in (0.1, 0.9)]
    if not all(r["correct"] for r in chosen):
        raise ValueError(
            "A selected all-clip percentile was misclassified. Check data and weights."
        )
    panels = []
    for r in chosen:
        counts = x[r["index"]].float().sum(0).cpu().numpy()
        total = np.log1p(counts.sum(0))
        panels.append([np.log1p(counts[0]), np.log1p(counts[1]), total, total])
    return (
        chosen,
        panels,
        dict(
            n=len(rows),
            correct=sum(r["correct"] for r in rows),
            mean_kept_tokens=np.mean([r["kept"] for r in rows], axis=0).tolist(),
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["imagenet_1k", "cifar10_dvs"])
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument(
        "--indices", type=int, nargs="+", default=[571, 14091, 16181, 38968, 42487, 49030]
    )
    cli.add_argument("--out", type=Path, default=Path("retention.pdf"))
    cli.add_argument("--font", type=Path, help="Optional local font file")
    args = cli.parse_args()
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "text.color": "black",
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
        }
    )
    if args.font:
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    torch.backends.cudnn.benchmark = False
    model = create_model(args.dataset)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    model.cuda().eval()
    events = args.dataset == "cifar10_dvs"
    if events:
        rows, panels, stats = event_examples(model, args.root)
        side = 8
        blocks = [None, None, 0, 1]
        titles = ["Polarity ch. 0", "Polarity ch. 1", "Block 1", "Block 2"]
        options = dict(cmap="magma", vmin=0, vmax=float(np.max(panels)))
    else:
        dataset = ImageFolder(args.root / "val", transform(0.875))
        x = torch.stack([dataset[i][0] for i in args.indices])
        rows = trace(model, x.cuda(), 14)
        for i, row in zip(args.indices, rows):
            row.update(index=i, label=dataset.classes[dataset.targets[i]])
        panels = [
            [im.numpy()] * 4
            for im in (x.permute(0, 2, 3, 1) * torch.tensor(STD) + torch.tensor(MEAN)).clamp(0, 1)
        ]
        stats, side, options = {}, 14, {}
        blocks = [None, 0, 3, 7]
        titles = ["Input", "Block 1", "Block 4", "Block 8"]
    fig, axes = plt.subplots(
        len(rows), 4, figsize=(8, 2.15 * len(rows)), squeeze=False, layout="constrained"
    )
    for i, row in enumerate(rows):
        for j, block in enumerate(blocks):
            ax = axes[i, j]
            image = ax.imshow(
                panels[i][j], extent=(0, side, side, 0), interpolation="none", **options
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j])
            if j == 0:
                ax.set_ylabel(row["label"])
            if block is not None:
                keep = row["indices"][block]
                for k in sorted(set(range(side**2)) - set(keep)):
                    ax.add_patch(
                        Rectangle(
                            (k % side, k // side),
                            1,
                            1,
                            facecolor=(1, 1, 1, 0.65),
                            edgecolor=(0, 0, 0, 0.15),
                            lw=0.25,
                        )
                    )
                ax.set_xlabel(f"{len(keep)} / {side**2}")
    if events:
        fig.colorbar(image, ax=axes.ravel().tolist(), label="log(1 + events per pixel)", shrink=0.8)
    fig.savefig(args.out, dpi=300, facecolor="white")
    args.out.with_suffix(".json").write_text(
        json.dumps(dict(examples=rows, **stats), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
