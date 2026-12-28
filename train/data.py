"""Image and event data. Each temporal sample is transformed as a single clip."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets


def event_paths(root, dataset, train):
    gesture = dataset == "dvs128_gesture"
    directory = "DVS128Gesture" if gesture else "CIFAR10DVS"
    base = Path(root) / directory / "frames_number_16_split_by_number"
    if gesture:
        a, b = (sorted((base / s).glob("*/*.npz")) for s in ("train", "test"))
        sa, sb = ({p.name.split("_")[0] for p in group} for group in (a, b))
        assert (len(a), len(b), len(sa), len(sb)) == (1176, 288, 23, 6) and sa.isdisjoint(sb)
        labels = {str(i): i for i in range(11)}
    else:
        folders = sorted(p for p in base.iterdir() if p.is_dir())
        assert len(folders) == 10
        labels = {p.name: i for i, p in enumerate(folders)}
        a, b = [], []
        for folder in folders:
            items = sorted(folder.glob("*.npz"))
            assert len(items) == 1000
            a.extend(items[:900])
            b.extend(items[900:])
    assert set(a).isdisjoint(b)
    paths = a if train else b
    return paths, [labels[path.parent.name] for path in paths]


def frame(path):
    with np.load(path, allow_pickle=False) as z:
        raw = z["frames"]
    x = raw.astype(np.float16)
    assert (
        x.shape == (16, 2, 128, 128)
        and np.array_equal(x, raw)
        and np.isfinite(x).all()
        and x.min() >= 0
    )
    return x


def split(cfg, root, train, device="cuda"):
    key = cfg["dataset"]
    if cfg["event"]:
        paths, labels = event_paths(root, key, train)
        x = torch.empty((len(paths), 16, 2, 128, 128), dtype=torch.float16, device=device)
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(paths), 64):
                pack = np.stack(list(pool.map(frame, paths[i : i + 64])))
                x[i : i + len(pack)].copy_(torch.from_numpy(pack))
        return x, torch.tensor(labels, device=device), paths
    source = (datasets.CIFAR10 if key == "cifar10" else datasets.CIFAR100)(
        root, train=train, download=False
    )
    assert len(source) == (50000 if train else 10000)
    x = torch.from_numpy(source.data).permute(0, 3, 1, 2).contiguous().to(device)
    return x, torch.tensor(source.targets, device=device), None


def grids(x, theta, mode, padding="zeros"):
    shape = x.shape
    flat = x.flatten(1, 2) if x.ndim == 5 else x
    grid = F.affine_grid(theta, flat.size(), align_corners=False)
    return F.grid_sample(flat, grid, mode=mode, padding_mode=padding, align_corners=False).view(
        shape
    )


def matrix(angle, shear, tx, ty, sign):
    c, s = angle.cos(), angle.sin()
    return torch.stack([c * sign, shear - s, tx, s * sign, c, ty], dim=1).view(-1, 2, 3)


def cutout(x, side):
    b, _, h, w = x.shape
    pos = (torch.rand(2, b, device=x.device) * (h - side + 1)).floor()
    coord = torch.arange(h, device=x.device)
    outside = (coord[None, None, :] < pos[:, :, None]) | (
        coord[None, None, :] >= pos[:, :, None] + side[None, :, None]
    )
    return x * (outside[0, :, None, :, None] | outside[1, :, None, None, :])


def events(x):
    # Coherent across time and polarity, matching the six operations in SNNAugmentWide.
    b, t = x.shape[:2]
    op = torch.randint(0, 6, (b,), device="cuda")
    m = torch.randint(-30, 31, (b,), device="cuda") / 30
    flip = torch.randint(0, 2, (b,), device="cuda") * 2.0 - 1.0
    shift = (m * 5).trunc() / 64
    theta = matrix(
        (op == 4) * m * 0.523599,
        (op == 1) * torch.tan(m * 0.3),
        (op == 2) * shift,
        (op == 3) * shift,
        flip,
    )
    out = grids(x.float(), theta, "nearest")
    side = (128 * (0.001 + 0.109 * torch.rand(b, device="cuda")).sqrt()).round() * (op == 5)
    return cutout(out.flatten(1, 2), side).view_as(out)


class Images:
    def __init__(self, cfg):
        self.cfg = cfg
        cifar10 = cfg["dataset"] == "cifar10"
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465] if cifar10 else [0.5071, 0.4867, 0.4408], device="cuda"
        )[None, :, None, None]
        self.std = torch.tensor(
            [0.247, 0.2435, 0.2616] if cifar10 else [0.2675, 0.2565, 0.2761], device="cuda"
        )[None, :, None, None]

    def __call__(self, x, train=False):
        if self.cfg["event"]:
            return events(x) if train else x.float()
        x = x.float() / 255.0
        if train:
            b = x.size(0)
            shift = torch.randint(-4, 5, (2, b), device="cuda") / 16.0
            flip = torch.randint(0, 2, (b,), device="cuda") * 2.0 - 1.0
            z = torch.zeros(b, device="cuda")
            x = grids(x, matrix(z, z, *shift, flip), "nearest", "reflection")
            for _ in range(2):
                op = torch.randint(0, 9, (b,), device="cuda")
                m = torch.rand(b, device="cuda") * 2 - 1
                theta = matrix(
                    (op == 1) * m * 0.35,
                    (op == 2) * m * 0.22,
                    (op == 3) * m * 0.25,
                    (op == 4) * m * 0.25,
                    torch.ones_like(z),
                )
                x = grids(x, theta, "bilinear", "reflection")
                op = op[:, None, None, None]
                v = m[:, None, None, None] * 0.55
                x = x * (1 + (op == 5) * v)
                x = x + (op == 6) * v * (x - x.mean((2, 3), keepdim=True))
                x = x + (op == 7) * v * (x - x.mean(1, keepdim=True))
                x = torch.where((op == 8) & (x > 0.8), 1 - x, x).clamp_(0, 1)
        x = (x - self.mean) / self.std
        if train:
            side = 12 * (torch.rand(len(x), device="cuda") < 0.5)
            x = cutout(x, side)
        return x


def mix(cfg, epoch, x, y):
    target = F.one_hot(y, cfg["architecture"]["num_classes"]).float()
    if epoch > cfg["mix_through"] or np.random.rand() >= cfg["mix_prob"]:
        return x, target
    cut = cfg["cut_alpha"] and np.random.rand() < 0.5
    a = cfg["cut_alpha"] if cut else cfg["mix_alpha"]
    lam = float(np.random.beta(a, a))
    if cut:
        side = x.size(-1)
        r = int(side * (1.0 - lam) ** 0.5 * 0.5)
        cx, cy = np.random.randint(side, size=2)
        l, u = max(0, cx - r), max(0, cy - r)
        h, v = min(side, cx + r), min(side, cy + r)
        patch = x[..., l:h, u:v]
        patch.copy_(patch.flip(0))
        lam = 1 - (h - l) * (v - u) / side**2
    else:
        x = x.lerp(x.flip(0), 1 - lam)
    return x, target.lerp(target.flip(0), 1 - lam)
