"""Public model factory. Checkpoints are plain PyTorch state dictionaries."""

from .vision_smolmamba import VisionSmolMamba, SmolMambaBlock, SpikeGuidedSpatioTemporalTokenPruner

__all__ = [
    "create_model",
    "VisionSmolMamba",
    "SmolMambaBlock",
    "SpikeGuidedSpatioTemporalTokenPruner",
    "DATASETS",
]

DATASETS = {
    "imagenet_1k": (8, 1000, 3, 4, 4),
    "cifar10": (2, 10, 3, 4, 2),
    "cifar100": (2, 100, 3, 4, 2),
    "cifar10_dvs": (2, 10, 2, 16, 4),
    "dvs128_gesture": (2, 11, 2, 16, 4),
}


def create_model(dataset="imagenet_1k", *, phi=3, theta=0.0, prune=True):
    depth, classes, channels, steps, pools = DATASETS[dataset]
    if not 1 <= phi <= steps:
        raise ValueError("phi must lie within the input time window")
    model = VisionSmolMamba(
        depth=depth,
        num_classes=classes,
        in_chans=channels,
        T=steps,
        num_pools=pools,
        time_threshold=phi,
        activity_ratio=theta,
        stem_ckpt_stages=0,
    )
    for layer in model.layers:
        layer.pathfinder.mode = "zscore" if prune else "off"
    return model.optimize_images()
