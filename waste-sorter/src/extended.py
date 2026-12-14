"""Trained extension head: nine classes on top of the frozen backbone features.

`model/extended_head.keras` is trained by `src/train_extended.py` on TrashNet +
RealWaste. It shares the backbone with the six-class checkpoint, so it costs one
extra forward pass (the features are already being computed) and no extra
weights beyond a 1,536 x 9 matrix.

The point is coverage that is *learned* rather than prompted: food organics,
textiles and garden waste come from real photographs, not from a text catalogue.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import keras
import numpy as np

from config import ROOT
from gradcam import last_conv_layer
from model import get_backbone

log = logging.getLogger(__name__)

HEAD_PATH = ROOT / "model" / "extended_head.keras"
META_PATH = ROOT / "model" / "extended_metadata.json"

# A trained head still needs an operating point: below this the answer is not
# worth showing, and the zero-shot catalogue gets a turn instead. Measured on
# the held-out splits (those features were not used for training):
#
#   threshold   TrashNet coverage/accuracy   RealWaste coverage/accuracy
#      0.60            91.4% / 94.9%              92.5% / 94.2%
#      0.65            88.7% / 95.2%              90.2% / 95.2%
#      0.75            82.5% / 98.1%              83.4% / 96.5%
#      0.90            73.2% / 99.5%              68.6% / 98.2%
#
# 0.75 is the knee: it gives up ~8 points of coverage for +3 points of accuracy
# on a stage that only ever sees images the six-class head already refused.
THRESHOLD = float(os.getenv("EXTENDED_THRESHOLD", "0.75"))


@dataclass
class HeadResult:
    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    top: list[tuple[str, float]] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.confidence >= THRESHOLD

    def to_json(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "accepted": self.accepted,
            "top": [{"label": name, "confidence": round(p, 4)} for name, p in self.top],
        }


class ExtendedHead:
    def __init__(self, base_model: keras.Model, head_path: Path = HEAD_PATH):
        if not head_path.exists():
            raise FileNotFoundError(
                f"{head_path} not found. Train it with `python src/train_extended.py`."
            )
        self.head_path = head_path
        self.classes = json.loads(META_PATH.read_text())["classes"] if META_PATH.exists() else None

        # Reuse the backbone already in memory: the GAP vector is the feature the
        # head was trained on, so no second copy of the 55 MB checkpoint is loaded.
        self.features = keras.Model(
            base_model.input, base_model.get_layer("gap").output, name="extended_features"
        )
        self.head = keras.models.load_model(head_path, compile=False)
        if self.classes is None:
            self.classes = [f"class_{i}" for i in range(self.head.output_shape[-1])]
        self.grad_model = self._build_grad_model(base_model)

    def _build_grad_model(self, base_model: keras.Model) -> keras.Model:
        """Grad-CAM for *this* head, sharing the trained backbone layers."""
        base = get_backbone(base_model)
        conv = last_conv_layer(base)
        conv_and_base = keras.Model(
            base.input, [conv.output, base.output], name="extended_conv_and_base"
        )
        inputs = keras.Input(shape=base_model.input.shape[1:], name="extended_input")
        x = base_model.get_layer("preprocess")(inputs)
        conv_features, base_features = conv_and_base(x, training=False)
        pooled = base_model.get_layer("gap")(base_features)
        predictions = self.head(pooled, training=False)
        return keras.Model(inputs, [conv_features, predictions], name="extended_gradcam")

    def predict(self, batch: np.ndarray) -> HeadResult:
        probs = self.head(self.features(batch, training=False), training=False).numpy()[0]
        order = np.argsort(probs)[::-1]
        top = [(self.classes[i], float(probs[i])) for i in order[:3]]
        return HeadResult(
            label=top[0][0],
            confidence=float(top[0][1]),
            probabilities={name: float(p) for name, p in zip(self.classes, probs)},
            top=top,
        )

    @classmethod
    def maybe(cls, base_model: keras.Model | None) -> ExtendedHead | None:
        """Load if the artifact exists; never block startup if it does not."""
        if base_model is None or not HEAD_PATH.exists():
            return None
        try:
            return cls(base_model)
        except Exception:  # pragma: no cover - bad artifact
            log.exception("extended head failed to load; continuing without it")
            return None

    def to_json(self) -> dict:
        return {
            "head": self.head_path.name,
            "classes": self.classes,
            "threshold": THRESHOLD,
        }
