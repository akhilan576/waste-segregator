"""Create stratified train/val/test splits from the raw TrashNet folders.

Usage:
    python src/prepare_data.py [--force]

The raw data is TrashNet (Gary Thung & Mindy Yang), 2527 images in 6 classes:
cardboard, glass, metal, paper, plastic, trash.
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

from config import CLASS_NAMES, RAW_DIR, SEED, SPLIT_DIR, SPLIT_FRACTIONS

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recreate splits if they exist")
    args = parser.parse_args()

    if SPLIT_DIR.exists():
        if not args.force:
            print(f"{SPLIT_DIR} already exists (use --force to rebuild)")
            return
        shutil.rmtree(SPLIT_DIR)

    rng = random.Random(SEED)
    totals = Counter()

    for class_name in CLASS_NAMES:
        src = RAW_DIR / class_name
        if not src.is_dir():
            raise SystemExit(f"Missing raw class folder: {src}")

        images = list_images(src)
        rng.shuffle(images)

        n = len(images)
        n_train = int(n * SPLIT_FRACTIONS["train"])
        n_val = int(n * SPLIT_FRACTIONS["val"])
        parts = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }

        for split, files in parts.items():
            dst = SPLIT_DIR / split / class_name
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst / f.name)
            totals[split] += len(files)

        print(f"{class_name:10s} {n:4d} -> train {len(parts['train']):3d}  "
              f"val {len(parts['val']):3d}  test {len(parts['test']):3d}")

    print("\nTotals:", dict(totals), "| sum:", sum(totals.values()))


if __name__ == "__main__":
    main()
