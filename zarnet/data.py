"""Image folders, transforms and the class-and-source balanced sampler."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

CLASSES = ["black_rust", "brown_rust", "healthy", "septoria", "yellow_rust"]
EXTS = {".jpg", ".jpeg", ".png"}


def load_sources(splits_csv: Path) -> dict[str, str]:
    """Image id -> source name, from splits/wheat_v2.csv."""
    with open(splits_csv, newline="") as f:
        return {r["id"]: r["source"] for r in csv.DictReader(f)}


def folder_items(root: Path, sources: dict[str, str] | None = None) -> list[dict]:
    """Images under root/<class>/, in a fixed class order (a missing class folder is allowed)."""
    items = []
    for ci, c in enumerate(CLASSES):
        d = Path(root) / c
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in EXTS:
                    src = sources.get(p.stem, "unknown") if sources else "unknown"
                    items.append({"path": p, "y": ci, "source": src})
    return items


class ImageItems:
    """Minimal torch Dataset over folder_items; returns (image tensor, class index)."""

    def __init__(self, items: list[dict], tf):
        self.items, self.tf = items, tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from PIL import Image

        it = self.items[i]
        with Image.open(it["path"]) as img:
            return self.tf(img.convert("RGB")), it["y"]


def get_transforms(cfg: dict, split: str):
    """Training or evaluation transform from the config (torchvision)."""
    from torchvision import transforms as T

    mean, std = cfg["normalization"]["mean"], cfg["normalization"]["std"]
    if split == "train":
        a = cfg["augmentation"]["train"]
        cj = a["color_jitter"]
        return T.Compose(
            [
                T.Resize(a["resize"]),
                T.RandomResizedCrop(a["random_resized_crop"], scale=(a.get("crop_scale", 0.08), 1.0)),
                T.RandomHorizontalFlip(p=a["random_horizontal_flip"]),
                T.RandomVerticalFlip(p=a["random_vertical_flip"]),
                T.RandomRotation(a["random_rotation"]),
                T.ColorJitter(
                    brightness=cj["brightness"],
                    contrast=cj["contrast"],
                    saturation=cj["saturation"],
                    hue=cj["hue"],
                ),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )
    a = cfg["augmentation"]["val_test"]
    return T.Compose(
        [
            T.Resize(a["resize"]),
            T.CenterCrop(a["center_crop"]),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def class_source_weights(items: list[dict], min_cell: int = 30) -> list[float]:
    """Sampling weight per training image: every class gets the same total weight, and within a class
    every source gets the same weight. A (class, source) cell with fewer than min_cell images is weighted
    as if it had min_cell, so a handful of images is not repeated many times."""
    cell = Counter((it["y"], it["source"]) for it in items)
    share = {k: n / max(n, min_cell) for k, n in cell.items()}
    class_total = Counter()
    for (y, _), sh in share.items():
        class_total[y] += sh
    return [
        share[(it["y"], it["source"])] / (cell[(it["y"], it["source"])] * class_total[it["y"]])
        for it in items
    ]
