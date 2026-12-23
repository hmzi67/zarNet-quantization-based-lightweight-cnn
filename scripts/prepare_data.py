"""Rebuild the paper's images and splits from the five public datasets.

1. For every row of splits/wheat_v2.csv, read the original image under --raw_root, make it upright RGB
   (transparency flattened onto white), downscale it so the long side is at most 512 px (Lanczos), and
   save it as <out>/images/<id>.jpg (JPEG quality 92). NWRD rows are 384 x 384 tiles cut from the full
   image at the position in the `crop` column (left, top, size).
2. Lay out class folders (symbolic links, or copies with --copy):
     <out>/experiments/main/{train,valid,test}/<class>/<id>.jpg
     <out>/experiments/loso_<fold>/{train,valid,heldout,nwrd}/<class>/<id>.jpg
   for the folds cgiar, kaggle, arya and ethiopia. Rows marked `excluded` in a fold are left out.

--raw_root must contain one folder per dataset, named as the first part of `dataset_path`:
    cgiar_wheat_rust/  wheat_plant_diseases/  mendeley_iari_leaf_rust/  mendeley_wheat_leaf_ethiopia/  nwrd/

    python scripts/prepare_data.py --raw_root /path/to/raw --out data
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONG_SIDE, JPEG_QUALITY = 512, 92
FOLDS = ["cgiar", "kaggle", "arya", "ethiopia"]
MAIN_DIRS = {"train": "train", "val": "valid", "test": "test"}
LOSO_DIRS = {"train": "train", "val": "valid", "test": "heldout", "nwrd": "nwrd"}


def open_rgb(path: Path):
    """Upright RGB image; transparency is flattened onto white."""
    from PIL import Image, ImageOps

    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src)
    if not (image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")


def scaled_size(width: int, height: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    if max(width, height) <= long_side:
        return width, height
    scale = long_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def export(job: tuple[str, str, str]) -> str | None:
    """Write one processed image. Returns an error message, or None."""
    from PIL import Image

    src, crop, dst = job
    try:
        if crop:  # NWRD tile: the masks match the stored pixels, so no EXIF rotation here
            left, top, size = (int(v) for v in crop.split(","))
            with Image.open(src) as full:
                image = full.convert("RGB").crop((left, top, left + size, top + size))
        else:
            image = open_rgb(Path(src))
        size = scaled_size(*image.size)
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        image.save(dst, "JPEG", quality=JPEG_QUALITY)
    except (OSError, ValueError) as e:
        return f"{src}: {e}"
    return None


def place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)


def layout(rows, column, dirs, out: Path, images: Path, copy: bool, info: dict) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; delete it first to rebuild")
    counts: dict[str, Counter] = {}
    for r in rows:
        split = r[column]
        if split not in dirs:  # 'excluded'
            continue
        place(images / f"{r['id']}.jpg", out / dirs[split] / r["label"] / f"{r['id']}.jpg", copy)
        counts.setdefault(dirs[split], Counter())[r["label"]] += 1
    (out / "fold.json").write_text(
        json.dumps({**info, "counts": {k: dict(sorted(v.items())) for k, v in counts.items()}}, indent=2)
    )
    print(out, {k: sum(v.values()) for k, v in counts.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--splits_csv", type=Path, default=ROOT / "splits/wheat_v2.csv")
    ap.add_argument("--copy", action="store_true", help="copy images into the split folders instead of linking")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    with open(args.splits_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    missing = [r["dataset_path"] for r in rows if not (args.raw_root / r["dataset_path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} original images not found under {args.raw_root}, e.g. {missing[:3]}")
    jobs = [
        (str(args.raw_root / r["dataset_path"]), r["crop"], str(images / f"{r['id']}.jpg"))
        for r in rows
        if not (images / f"{r['id']}.jpg").is_file()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        errors = [e for e in pool.map(export, jobs, chunksize=32) if e]
    if errors:
        raise SystemExit("could not read:\n" + "\n".join(errors[:20]))
    print(f"{len(rows)} images in {images} ({len(jobs)} written now)")

    exps = args.out / "experiments"
    layout(rows, "split_main", MAIN_DIRS, exps / "main", images, args.copy, {"protocol": "main"})
    for fold in FOLDS:
        layout(rows, f"loso_{fold}", LOSO_DIRS, exps / f"loso_{fold}", images, args.copy,
               {"protocol": "loso", "fold": fold})


if __name__ == "__main__":
    main()
