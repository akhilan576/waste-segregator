"""Classify a digit image with the CNN trained by src/cnn_mnist.py.

Usage:
    python src/predict.py path/to/digit.png [more.png ...]

The image can be any size; it is converted to grayscale, resized to 28x28 and
inverted automatically if it looks like dark ink on a light background (MNIST
digits are white on black). The top-3 class probabilities are printed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def preprocess(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype="float32")
    if arr.mean() > 127:  # light background -> invert
        arr = 255.0 - arr
    return (arr / 255.0)[None, ..., None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=Path("runs/cnn_mnist/cnn_mnist.keras"))
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}\nTrain it first: python src/cnn_mnist.py")

    model = tf.keras.models.load_model(args.model)

    for path in args.images:
        probs = model.predict(preprocess(path), verbose=0)[0]
        top = probs.argsort()[::-1][:3]
        ranking = ", ".join(f"{d} ({probs[d]:.1%})" for d in top)
        print(f"{path.name}: predicted {top[0]}  |  top-3: {ranking}")


if __name__ == "__main__":
    main()
