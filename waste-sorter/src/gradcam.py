"""Grad-CAM: show which pixels the CNN used for its decision.

Works with the nested pretrained backbone produced by model.build_model().
"""

from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from config import IMG_SIZE
from model import get_backbone


def _last_conv_layer(base: keras.Model) -> keras.layers.Layer:
    candidates = [layer for layer in base.layers if len(layer.output.shape) == 4]
    for layer in reversed(candidates):
        if "conv" in layer.name.lower():
            return layer
    return candidates[-1]


def build_grad_model(model: keras.Model):
    """Return (grad_model, conv_layer_name) mapping an image to (conv_outputs, probs).

    Keras 3 does not let us connect the outer input to an inner tensor of a nested
    backbone, so we rebuild the head around the backbone's own graph and reuse the
    trained layers (weights are shared, nothing is copied).
    """
    base = get_backbone(model)
    conv_layer = _last_conv_layer(base)

    # Keep the backbone's real output for the head, and expose the internal
    # conv feature only for the heatmap. Feeding the head the raw conv tensor
    # (instead of the backbone output) makes the Grad-CAM path disagree with the
    # model -- exactly the kind of bug that silences a production check.
    conv_and_base = keras.Model(
        base.input, [conv_layer.output, base.output], name="conv_and_base"
    )

    inputs = keras.Input(shape=model.input.shape[1:], name="gradcam_input")
    x = model.get_layer("preprocess")(inputs)
    features, base_features = conv_and_base(x, training=False)

    h = model.get_layer("gap")(base_features)
    h = model.get_layer("dropout_1")(h, training=False)
    h = model.get_layer("head_dense")(h)
    h = model.get_layer("dropout_2")(h, training=False)
    predictions = model.get_layer("predictions")(h)

    grad_model = keras.Model(
        inputs=inputs, outputs=[features, predictions], name="gradcam"
    )
    return grad_model, conv_layer.name


def compute_heatmap(grad_model, image_batch: np.ndarray, class_index: int | None = None):
    """image_batch: float32 (1, H, W, 3) in [0, 255] at the serving resolution.

    Returns (heatmap HxW in [0,1], probabilities, class_index).
    """
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        score = predictions[:, class_index]

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM: no gradient reached the convolution output")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(weights[None, None, :] * conv_outputs, axis=-1)[0]
    heatmap = tf.maximum(heatmap, 0.0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = tf.image.resize(heatmap[..., None], IMG_SIZE)[..., 0]

    return heatmap.numpy(), predictions.numpy()[0], class_index


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(image.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    import matplotlib

    colormap = matplotlib.colormaps["jet"]
    heat_rgb = (colormap(heatmap)[..., :3] * 255.0).astype(np.float32)
    blended = (1 - alpha) * base + alpha * heat_rgb
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def prepare_image(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    return arr[None, ...]


def explain(model, grad_model, image: Image.Image, class_names: list[str]):
    """One-stop helper used by the app and evaluation scripts."""
    batch = prepare_image(image)
    heatmap, probs, class_index = compute_heatmap(grad_model, batch)

    order = np.argsort(probs)[::-1]
    top = [(class_names[i], float(probs[i])) for i in order[:3]]
    return {
        "probabilities": probs,
        "top": top,
        "class_index": class_index,
        "heatmap": heatmap,
        "overlay": overlay_heatmap(image, heatmap),
    }
