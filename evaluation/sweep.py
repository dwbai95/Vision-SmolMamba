"""Ten fixed thresholds and an unpruned reference, with the same 50k energy audit."""

import argparse
import json
from pathlib import Path
import torch
from models import create_model
from train.imagenet import Validation
from .energy_audit import score

POINTS = [(p, 0.0) for p in (1, 2, 3, 4)] + [(3, t) for t in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("sweep.json"))
    args = cli.parse_args()
    torch.backends.cudnn.benchmark = False
    data = Validation(args.root)
    model = create_model()
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    model.cuda().eval()
    rows = []
    for phi, theta in POINTS + [(None, 0.0)]:
        for layer in model.layers:
            p = layer.pathfinder
            p.mode = "off" if phi is None else "zscore"
            p.time_threshold = phi or 3
            p.activity_ratio = theta
        row = score(model, data, "unpruned" if phi is None else "ssttp", None, audit=True)
        rows.append(dict(phi=phi, theta=theta, **row))
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
