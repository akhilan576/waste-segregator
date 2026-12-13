"""Model definition: a pretrained ImageNet backbone + a small classification head."""

from __future__ import annotations

import keras

from config import IMG_SIZE, NUM_CLASSES

# Backbone -> Keras application. `mobilenetv3` is the cheap baseline; the
# EfficientNetV2 entries are the accuracy workhorses (V2B3 @300px is the model
# that reaches the accuracy target at ~50 ms per inference on CPU).
BACKBONES = {
    "mobilenetv3": keras.applications.MobileNetV3Large,
    "efficientnetb0": keras.applications.EfficientNetB0,
    "efficientnetb2": keras.applications.EfficientNetB2,
    "efficientnetb3": keras.applications.EfficientNetB3,
    "efficientnetb4": keras.applications.EfficientNetB4,
    "efficientnetv2b2": keras.applications.EfficientNetV2B2,
    "efficientnetv2b3": keras.applications.EfficientNetV2B3,
}


def build_model(
    backbone: str = "mobilenetv3",
    weights: str | None = "imagenet",
    augment: bool = True,
) -> keras.Model:
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")

    base = BACKBONES[backbone](
        include_top=False, weights=weights, input_shape=(*IMG_SIZE, 3)
    )

    # Keras 3 bakes the input normalisation into these applications (their
    # preprocess_input is a no-op and expects [0, 255]). Scaling here as well
    # would normalise twice and collapse the signal — the bug that cost us 47%.
    preprocess = keras.layers.Identity(name="preprocess")

    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = inputs
    if augment:
        # Augmentation is active only during training; at inference it is a no-op,
        # so Grad-CAM sees the untouched image. Kept deliberately strong: the
        # dataset is small (2k images) and the classes are visually close.
        x = keras.layers.RandomFlip("horizontal")(x)
        x = keras.layers.RandomRotation(0.08, fill_mode="reflect")(x)
        x = keras.layers.RandomZoom(0.15, fill_mode="reflect")(x)
        x = keras.layers.RandomTranslation(0.08, 0.08, fill_mode="reflect")(x)
        x = keras.layers.RandomContrast(0.15)(x)
        x = keras.layers.RandomBrightness(0.15)(x)

    x = preprocess(x)
    x = base(x, training=False)

    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.3, name="dropout_1")(x)
    x = keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = keras.layers.Dropout(0.2, name="dropout_2")(x)
    outputs = keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name=f"waste_{backbone}")


def get_backbone(model: keras.Model) -> keras.Model:
    """Find the nested pretrained base model inside our functional model."""
    for layer in model.layers:
        if isinstance(layer, keras.Model) and len(layer.layers) > 10:
            return layer
    raise RuntimeError("Could not find the nested backbone in the model")


def _freeze_batchnorm(base: keras.Model) -> None:
    # BatchNorm statistics are unreliable on a 2k-image dataset, keep them frozen.
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def unfreeze_for_fine_tuning(model: keras.Model, n_layers: int = 100) -> int:
    """Unfreeze the last `n_layers` layers of the backbone, keeping BatchNorm frozen.

    Returns the number of trainable layers in the backbone.
    """
    base = get_backbone(model)
    base.trainable = True

    for layer in base.layers[:-n_layers]:
        layer.trainable = False

    _freeze_batchnorm(base)

    return sum(1 for layer in base.layers if layer.trainable)


def unfreeze_fraction(model: keras.Model, fraction: float = 0.6) -> int:
    """Unfreeze the last `fraction` of the backbone layers (BatchNorm stays frozen).

    Freezing the early blocks is what makes fine-tuning a large backbone cheap on
    CPU: the expensive high-resolution stages stay forward-only.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")

    base = get_backbone(model)
    base.trainable = True

    n_frozen = int(len(base.layers) * (1.0 - fraction))
    for layer in base.layers[:n_frozen]:
        layer.trainable = False

    _freeze_batchnorm(base)

    return sum(1 for layer in base.layers if layer.trainable)


@keras.saving.register_keras_serializable(package="waste")
class SmoothedSparseCategoricalCrossentropy(keras.losses.Loss):
    """Sparse-label cross-entropy with label smoothing.

    `SparseCategoricalCrossentropy` has no `label_smoothing` argument, and
    switching the pipeline to one-hot labels would break `class_weight`. Smoothing
    the targets here keeps both and stops the head from becoming overconfident.
    """

    def __init__(self, smoothing: float = 0.0, num_classes: int = NUM_CLASSES, **kwargs):
        super().__init__(**kwargs)
        self.smoothing = smoothing
        self.num_classes = num_classes

    def call(self, y_true, y_pred):
        y = keras.ops.one_hot(keras.ops.cast(y_true, "int32"), self.num_classes)
        y = y * (1.0 - self.smoothing) + self.smoothing / self.num_classes
        return keras.losses.categorical_crossentropy(y, y_pred)

    def get_config(self):
        config = super().get_config()
        config.update({"smoothing": self.smoothing, "num_classes": self.num_classes})
        return config


def compile_model(model: keras.Model, learning_rate, label_smoothing: float = 0.0) -> None:
    loss = (
        SmoothedSparseCategoricalCrossentropy(smoothing=label_smoothing)
        if label_smoothing
        else keras.losses.SparseCategoricalCrossentropy()
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=loss,
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
