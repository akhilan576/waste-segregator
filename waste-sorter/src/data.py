"""tf.data pipelines for the waste images."""

from __future__ import annotations

import keras
import numpy as np

from config import BATCH_SIZE, CLASS_NAMES, IMG_SIZE, SEED, SPLIT_DIR


def _load(split: str, shuffle: bool, batch_size: int) -> keras.utils.PyDataset:
    return keras.utils.image_dataset_from_directory(
        SPLIT_DIR / split,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )


def load_datasets(batch_size: int | None = None):
    """Return (train, val, test, class_names) as batched tf.data pipelines.

    Images come out as float32 in [0, 255]; scaling and augmentation happen
    inside the model so the exact same preprocessing is used by the app and
    by Grad-CAM.
    """
    import tensorflow as tf

    batch_size = batch_size or BATCH_SIZE
    train = _load("train", shuffle=True, batch_size=batch_size)
    val = _load("val", shuffle=False, batch_size=batch_size)
    test = _load("test", shuffle=False, batch_size=batch_size)

    def cast(x, y):
        return tf.cast(x, tf.float32), y

    train = train.map(cast, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val = val.map(cast, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    test = test.map(cast, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    return train, val, test, CLASS_NAMES


def class_counts() -> np.ndarray:
    """Number of training images per class, in CLASS_NAMES order."""
    return np.array([len(list((SPLIT_DIR / "train" / c).iterdir())) for c in CLASS_NAMES])


def class_weights() -> dict[int, float]:
    """Balanced class weights for the imbalanced 'trash' class."""
    counts = class_counts().astype("float64")
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}
