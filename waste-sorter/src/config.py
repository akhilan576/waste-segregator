"""Shared configuration for the waste-segregation assistant."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "dataset-resized"
SPLIT_DIR = ROOT / "data" / "splits"
RUNS_DIR = ROOT / "runs" / "waste_sorter"

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# The extension head's vocabulary: the six TrashNet materials plus the three
# RealWaste-only streams. Kept here so the trainer, the router and the tests all
# read the same list.
EXTENDED_CLASSES = CLASS_NAMES + ["organic", "textile", "garden"]


def _img_size(default: str) -> tuple[int, int]:
    """Input resolution, overridable with IMG_SIZE=300x300 (width x height).

    The promoted checkpoint and this value must agree; `WasteClassifier` refuses
    to load a model whose input shape does not match.
    """
    raw = os.getenv("IMG_SIZE", default).lower().replace(",", "x")
    try:
        w, h = (int(v) for v in raw.split("x"))
    except ValueError as exc:  # pragma: no cover - misconfiguration guard
        raise ValueError(f"IMG_SIZE must look like 300x300, got {raw!r}") from exc
    return (w, h)


IMG_SIZE = _img_size("300x300")
BATCH_SIZE = 32
SEED = 42

# A prediction below this confidence is sent to a human instead of guessed.
ABSTAIN_THRESHOLD = 0.60

# Test-time augmentation: average the probabilities of N views of each image
# (1 = single pass, 2 = original + horizontal flip, 4 = + two zoomed crops).
TTA_VIEWS = int(os.getenv("TTA_VIEWS", "2"))

SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
