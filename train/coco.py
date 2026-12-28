"""Train and evaluate one full, paired COCO dense-prediction run."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import random
import time

import numpy as np

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .prepare_coco import CACHE, ROOT, SIZE, COUNTS, write_json
from pathlib import Path
from models.dense import dense_model
from torch import distributed as dist
import os

SEED, EPOCHS, EFFECTIVE_BATCH = 20261207, 12, 16
from concurrent.futures import ThreadPoolExecutor
import itertools
from collections import deque

DEPTH = 8
DET_METRICS = ("AP", "AP50", "AP75", "APs", "APm", "APl")


class DenseCOCO(Dataset):
    def __init__(self, split, task):
        self.split = split
        self.training = split == "train2017"
        self.detection = task == "detection"
        data = json.loads((CACHE / f"{split}.json").read_text())
        self.records = data["records"]
        self.categories = data["category_ids"]
        self.classes = ["background", *data["voc_labels"]]
        self.epoch = 0
        assert len(self.records) == COUNTS[split] and len(self.categories) == 80
        if not self.detection:
            self.indices = data["semantic_indices"]
            self.masks = np.load(CACHE / f"{split}_masks.npy", mmap_mode="r")
            assert len(self.indices) == len(self.masks)
            assert len(self.indices) == (
                data["voc_containing_count"] if self.training else COUNTS[split]
            )

    def __len__(self):
        return len(self.records) if self.detection else len(self.indices)

    def __getitem__(self, index):
        import cv2

        row = self.records[index if self.detection else self.indices[index]]
        image_id, filename, height, width, annotations = row
        path = ROOT / self.split / filename
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if pixels is None or pixels.shape[:2] != (height, width):
            raise ValueError(f"Image dimensions differ from the official annotations for {path}")
        pixels = cv2.cvtColor(
            cv2.resize(pixels, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
        )
        flip = self.training and random.Random(SEED + self.epoch * 1000000 + index).random() < 0.5
        if flip:
            pixels = pixels[:, ::-1].copy()
        if not self.detection:
            mask = self.masks[index, :, ::-1] if flip else self.masks[index]
            return (
                torch.from_numpy(pixels),
                torch.from_numpy(mask.copy()),
                (image_id, height, width),
            )
        target = torch.tensor(annotations, dtype=torch.float32).reshape(-1, 5)
        boxes = target[:, :4] * torch.tensor([SIZE / width, SIZE / height] * 2)
        boxes.clamp_(0, SIZE)
        keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes = boxes[keep]
        if flip:
            boxes[:, [0, 2]] = SIZE - boxes[:, [2, 0]]
        return (
            torch.from_numpy(pixels),
            {"boxes": boxes, "labels": target[keep, 4].long()},
            (image_id, height, width),
        )


def collate(batch):
    images, targets, metadata = zip(*batch)
    targets = torch.stack(targets) if isinstance(targets[0], torch.Tensor) else targets
    return torch.stack(images), targets, metadata


def epoch_order(n, epoch):
    # DataLoader draws a base seed before its RandomSampler.
    g = torch.Generator().manual_seed(SEED + epoch)
    torch.empty((), dtype=torch.int64).random_(generator=g)
    return torch.randperm(n, generator=g).tolist()


class OrderedBatches:
    """Bounded CPU reads. Identical ordering, including the unpadded final batch."""

    def __init__(self, dataset, batch, workers, shuffle, epoch, rank, world, limit):
        self.dataset = dataset
        self.batch = batch
        self.workers = workers
        indices = epoch_order(len(dataset), epoch) if shuffle else list(range(len(dataset)))
        self.groups = [
            indices[i + rank * batch : i + (rank + 1) * batch]
            for i in range(0, len(indices), batch * world)
        ]
        if limit:
            self.groups = self.groups[:limit]
        assert all(self.groups)

    def __len__(self):
        return len(self.groups)

    def _load(self, group):
        return collate([self.dataset[i] for i in group])

    def __iter__(self):
        with ThreadPoolExecutor(self.workers) as pool:
            todo = iter(self.groups)
            submitted = deque(
                pool.submit(self._load, g) for g in itertools.islice(todo, self.workers * 2)
            )
            while submitted:
                batch = submitted.popleft().result()
                group = next(todo, None)
                if group:
                    submitted.append(pool.submit(self._load, group))
                yield batch


def loader(dataset, batch, workers, shuffle=False, epoch=0, rank=0, world=1, limit=None):
    return OrderedBatches(dataset, batch, workers, shuffle, epoch, rank, world, limit)


def gpu_images(images):
    return images.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)


def make_optimizer(model):
    groups = defaultdict(list)
    for name, parameter in model.named_parameters():
        pretrained = name.startswith(("backbone.patch_embed.", "backbone.layers."))
        lr = 6e-5 if pretrained else 2e-4
        decay = 0.0 if parameter.ndim == 1 or name.endswith((".bias", ".A_logs", ".Ds")) else 0.05
        groups[lr, decay].append(parameter)
    return torch.optim.AdamW(
        [
            {"params": params, "lr": lr, "base_lr": lr, "weight_decay": wd}
            for (lr, wd), params in groups.items()
        ],
        fused=True,
    )


def lr_multiplier(task, step, steps_per_epoch):
    if step < 500:
        return 0.001 + 0.999 * (step + 1) / 500
    if task == "detection":
        return 0.1 ** (int(step >= 8 * steps_per_epoch) + int(step >= 11 * steps_per_epoch))
    progress = (step - 500) / (EPOCHS * steps_per_epoch - 500)
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def report(output, **event):
    event["utc"] = time.strftime("%FT%TZ", time.gmtime())
    line = json.dumps(event, allow_nan=False)
    print(line, flush=True)
    with (output / "events.jsonl").open("a") as stream:
        stream.write(line + "\n")
    if event["event"] in (
        "step",
        "epoch_complete",
        "run_complete",
        "val_progress",
        "train_epoch_complete",
    ):
        write_json(output / "progress.json", event)


def coco_detection_metrics(predictions, image_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = COCO(str(ROOT / "annotations/instances_val2017.json"))
    assert sorted(image_ids) == sorted(ground_truth.getImgIds()) and len(image_ids) == 5000
    if predictions:
        detected = ground_truth.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = {
            "images": ground_truth.dataset["images"],
            "categories": ground_truth.dataset["categories"],
            "annotations": [],
        }
        detected.createIndex()
    evaluation = COCOeval(ground_truth, detected, "bbox")
    evaluation.params.imgIds = image_ids
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    return {name: 100 * float(value) for name, value in zip(DET_METRICS, evaluation.stats)}


def semantic_metrics(matrix, classes):
    matrix = matrix.to(torch.float64)
    intersection = matrix.diag()
    union = matrix.sum(dim=0) + matrix.sum(dim=1) - intersection
    assert (union > 0).all() and matrix.sum() > 0
    ious = 100 * intersection / union
    return {
        "mIoU": float(ious.mean()),
        "foreground_mIoU": float(ious[1:].mean()),
        "pixel_accuracy": float(100 * intersection.sum() / matrix.sum()),
        "class_IoU": dict(zip(classes, ious.tolist())),
        "valid_pixels": int(matrix.sum()),
    }


@torch.inference_mode()
def evaluate(model, batches, task, output, epoch):
    model.eval()
    detection = task == "detection"
    counts = torch.zeros(DEPTH, dtype=torch.long, device="cuda")
    matrix = torch.zeros(441, dtype=torch.long, device="cuda")
    total = 0
    ids, predictions = [], []
    begin = time.perf_counter()
    for i, (pixels, targets, metadata) in enumerate(batches):
        images = gpu_images(pixels)
        with torch.autocast("cuda", dtype=torch.float16):
            results = model(list(images) if detection else images)

        counts += model.backbone.retention.sum(dim=0)
        total += len(images) * (SIZE // 16) ** 2
        ids.extend(entry[0] for entry in metadata)
        if detection:
            for result, (image_id, height, width) in zip(results, metadata):
                boxes = result["boxes"].float().cpu() * torch.tensor(
                    [width / SIZE, height / SIZE] * 2
                )
                boxes[:, 2:] -= boxes[:, :2]
                scores = result["scores"].float().cpu().tolist()
                labels = result["labels"].cpu().tolist()
                for box, score, label in zip(boxes.tolist(), scores, labels):
                    predictions.append(
                        {
                            "image_id": image_id,
                            "bbox": box,
                            "score": score,
                            "category_id": batches.dataset.categories[label],
                        }
                    )
        else:
            labels = targets.cuda(non_blocking=True).long()
            predicted = results.argmax(1)
            valid = labels != 255
            indices = labels[valid] * 21 + predicted[valid]
            matrix += torch.bincount(indices, minlength=441)
        if (i + 1) % 100 == 0:
            report(
                output,
                event="val_progress",
                epoch=epoch,
                images=len(ids),
                elapsed_seconds=time.perf_counter() - begin,
            )
    assert len(set(ids)) == len(ids) == COUNTS["val2017"]
    assert (counts > 0).all() and (counts <= total).all() and (counts[1:] <= counts[:-1]).all()
    metrics = (
        coco_detection_metrics(predictions, ids)
        if detection
        else semantic_metrics(matrix.reshape(21, 21).cpu(), batches.dataset.classes)
    )
    return {
        "val_images": len(ids),
        "val_seconds": time.perf_counter() - begin,
        "per_block_mean_token_retention_percent": (100 * counts.double() / total).tolist(),
        "metrics_percent": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="COCO 2017, 12 epochs, final validation only")
    parser.add_argument("task", choices=["detection", "segmentation"])
    parser.add_argument("variant", choices=["unpruned", "ssttp"])
    parser.add_argument("--out", type=Path, default=Path("outputs/coco"))
    parser.add_argument("--workers", type=int, default=4)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--imagenet", type=Path)
    init.add_argument("--eval", type=Path)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    import cv2

    cv2.setNumThreads(0)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    folder = args.out / (args.task + "-" + args.variant)
    folder.mkdir(parents=True, exist_ok=True)
    key = None
    if args.imagenet:
        with args.imagenet.open("rb") as stream:
            key = hashlib.file_digest(stream, "sha256").hexdigest()
    net = dense_model(args.task, args.imagenet, key, args.variant == "ssttp", SIZE)
    if args.eval:
        checkpoint = torch.load(args.eval, weights_only=True, map_location="cpu", mmap=True)
        net.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
        net.cuda()
    else:
        dist.init_process_group("nccl")
        assert dist.get_world_size() == 2 and rank == dist.get_rank()
        net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net).cuda()
        ddp = torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
        )
        opt = make_optimizer(net)
        scaler = torch.amp.GradScaler("cuda", init_scale=512)
        train = DenseCOCO("train2017", args.task)
        for epoch in range(1, EPOCHS + 1):
            ddp.train()
            train.epoch = epoch
            batches = loader(train, 8, args.workers, True, epoch, rank, 2)
            for i, (pixels, target, _) in enumerate(batches):
                images = gpu_images(pixels)
                total = min(EFFECTIVE_BATCH, len(train) - EFFECTIVE_BATCH * i)
                mult = lr_multiplier(args.task, (epoch - 1) * len(batches) + i, len(batches))
                for group in opt.param_groups:
                    group["lr"] = group["base_lr"] * mult
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16):
                    if args.task == "detection":
                        labels = [{k: v.cuda() for k, v in t.items()} for t in target]
                        loss = sum(ddp(list(images), labels).values())
                    else:
                        loss = F.cross_entropy(ddp(images), target.cuda().long(), ignore_index=255)
                scaler.scale(loss * (2 * len(images) / total)).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                if rank == 0 and i % 100 == 0:
                    print(epoch, i, float(loss), float(norm), flush=True)
        dist.barrier()
        if rank == 0:
            torch.save(dict(epoch=EPOCHS, model=net.state_dict()), folder / "final.pth")
        dist.destroy_process_group()
    if rank == 0:
        validation = loader(DenseCOCO("val2017", args.task), 8, args.workers)
        result = evaluate(net, validation, args.task, folder, EPOCHS)
        print(json.dumps(result, allow_nan=False))
        write_json(folder / "metrics.json", result)


if __name__ == "__main__":
    main()
