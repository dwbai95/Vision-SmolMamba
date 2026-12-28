"""Prepare full COCO metadata and VOC-mapped semantic targets locally."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


import os

ROOT = Path(os.environ.get("COCO_ROOT", "coco"))
CACHE = Path(os.environ.get("COCO_CACHE", "outputs/coco_cache"))
SIZE = 512
VOC_NAMES = (
    "airplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "dining table",
    "dog",
    "horse",
    "motorcycle",
    "person",
    "potted plant",
    "sheep",
    "couch",
    "train",
    "tv",
)
COUNTS = {"train2017": 118287, "val2017": 5000}
VOC_ANNOTATIONS = {}


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def mask_for(ann, height, width):
    from pycocotools import mask as coco_mask

    segmentation = ann["segmentation"]
    if isinstance(segmentation, list):
        return coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    if isinstance(segmentation["counts"], list):
        return coco_mask.frPyObjects(segmentation, height, width)
    return segmentation


def paint_mask(record):
    import cv2
    from pycocotools import mask as coco_mask

    image_id, _, height, width, _ = record
    target = np.zeros((height, width), dtype=np.uint8)
    # Regular instances overwrite crowds. Smaller regular instances win overlaps.
    for ann, label in VOC_ANNOTATIONS.get(image_id, ()):
        mask = coco_mask.decode(mask_for(ann, height, width))
        target[mask != 0] = 255 if ann["iscrowd"] else label
    return cv2.resize(target, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT)


def prepare():
    import cv2

    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    for split, count in COUNTS.items():
        done = CACHE / f"{split}.json"
        if done.exists():
            continue
        path = ROOT / "annotations" / f"instances_{split}.json"
        raw = json.loads(path.read_bytes())
        category_ids = sorted(cat["id"] for cat in raw["categories"])
        assert len(category_ids) == 80 and len(raw["images"]) == count
        names = {cat["name"]: cat["id"] for cat in raw["categories"]}
        voc = {names[name]: i for i, name in enumerate(VOC_NAMES, 1)}
        labels = {category: i for i, category in enumerate(category_ids)}
        boxes = defaultdict(list)
        VOC_ANNOTATIONS.clear()
        for ann in raw["annotations"]:
            x, y, w, h = ann["bbox"]
            if ann["area"] <= 0 or min(w, h) <= 0:
                continue
            image_id, category = ann["image_id"], ann["category_id"]
            if not ann["iscrowd"]:
                boxes[image_id].append([x, y, x + w, y + h, labels[category]])
            if category in voc and ann["segmentation"]:
                VOC_ANNOTATIONS.setdefault(image_id, []).append((ann, voc[category]))
        for anns in VOC_ANNOTATIONS.values():
            anns.sort(key=lambda pair: (-pair[0]["iscrowd"], -pair[0]["area"], pair[0]["id"]))
        records = [
            [im["id"], im["file_name"], im["height"], im["width"], boxes[im["id"]]]
            for im in sorted(raw["images"], key=lambda im: im["id"])
        ]
        assert len({r[0] for r in records}) == count
        voc_indices = [i for i, record in enumerate(records) if record[0] in VOC_ANNOTATIONS]
        eligible = voc_indices if split == "train2017" else list(range(count))
        del raw, boxes
        print(
            f"{split}: {count} official, {len(voc_indices)} VOC-containing, "
            f"{len(eligible)} semantic targets",
            flush=True,
        )
        mask_path = CACHE / f"{split}_masks.npy"
        temporary = mask_path.with_suffix(".tmp")
        masks = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint8, shape=(len(eligible), SIZE, SIZE)
        )
        with ProcessPoolExecutor(max_workers=12) as executor:
            for start in range(0, len(eligible), 512):
                chunk = eligible[start : start + 512]
                for i, target in enumerate(
                    executor.map(paint_mask, (records[j] for j in chunk), chunksize=8), start
                ):
                    masks[i] = target
                if start % 8192 == 0:
                    print(f"{split}: rasterized {start + len(chunk)}/{len(eligible)}", flush=True)
        masks.flush()
        del masks
        temporary.replace(mask_path)
        write_json(
            done,
            {
                "category_ids": category_ids,
                "voc_labels": list(VOC_NAMES),
                "records": records,
                "semantic_indices": eligible,
                "voc_containing_count": len(voc_indices),
            },
        )
    VOC_ANNOTATIONS.clear()


if __name__ == "__main__":
    prepare()
