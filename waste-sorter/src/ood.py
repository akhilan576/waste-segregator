"""Cheap input-domain check.

TrashNet is single objects on plain backgrounds. A busy, high-detail photo (a
warehouse of metal bars, a cluttered desk) is far outside that domain, and the
classifier can still be ~99% confident. This guard flags such inputs for human
review. It is a heuristic, not a trained out-of-distribution detector -- it
exists to stop the app from presenting a confident answer it cannot support.

Thresholds were calibrated on the TrashNet test split (257 images, resized to the
serving input size of 300x300):
    edge_density p50 = 0.11, p95 = 0.33, p97 = 0.41, p99 = 0.51, max = 0.68.
BUSY_EDGE_DENSITY = 0.45 flags ~2% of the test split and does catch the
warehouse photo that first exposed the failure (edge density 0.46).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from config import IMG_SIZE

# A photo busier than ~98% of the training distribution.
BUSY_EDGE_DENSITY = 0.45
# Almost no structure at all (blank or solid-colour upload). Edge density alone
# is the signal here: saturation cannot be used, because legitimate grayscale
# photos (metal cans, clear glass) are almost colourless.
FLAT_EDGE_DENSITY = 0.01


def image_stats(image: Image.Image) -> dict[str, float]:
    """Edge density, saturation and near-white fraction for a resized RGB image."""
    a = np.asarray(image.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    gray = a.mean(axis=2)
    gx, gy = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    edge_density = float((magnitude > 8.0).mean())
    saturation = float((a.max(axis=2) - a.min(axis=2)).mean() / 255.0)
    white_fraction = float((a.min(axis=2) > 225).mean())
    return {
        "edge_density": edge_density,
        "saturation": saturation,
        "white_fraction": white_fraction,
    }


def assess(image: Image.Image) -> tuple[bool, list[str], dict[str, float]]:
    """Return (out_of_domain, reasons, stats).

    `out_of_domain` is True when the photo is much busier (or much emptier) than
    the single-object images the model was trained on.
    """
    stats = image_stats(image)
    reasons: list[str] = []

    if stats["edge_density"] > BUSY_EDGE_DENSITY:
        reasons.append(
            "this looks like a busy scene, not one item on a plain background"
        )
    elif stats["edge_density"] < FLAT_EDGE_DENSITY:
        reasons.append("this image has almost no visible detail")

    return bool(reasons), reasons, stats
