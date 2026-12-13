"""Single place where a trained checkpoint becomes a reusable predictor.

Used by the Gradio UI (app.py), the FastAPI service (serve.py) and the tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from config import ABSTAIN_THRESHOLD, CLASS_NAMES, IMG_SIZE, TTA_VIEWS
from gradcam import build_grad_model, compute_heatmap, overlay_heatmap, prepare_image
from instructions import advice_markdown
from ood import assess as assess_domain


def default_model_path() -> Path:
    env = os.getenv("MODEL_PATH")
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[1]
    for candidate in (root / "model" / "model.keras", root / "runs" / "waste_sorter" / "model.keras"):
        if candidate.exists():
            return candidate
    return root / "runs" / "waste_sorter" / "model.keras"


def ensure_input_size(model: keras.Model) -> None:
    """Fail loudly when the checkpoint and the configured input size disagree."""
    model_size = tuple(int(dim) for dim in model.input.shape[1:3])
    if model_size != IMG_SIZE:
        raise ValueError(
            f"Checkpoint expects {model_size[0]}x{model_size[1]} but IMG_SIZE is "
            f"{IMG_SIZE[0]}x{IMG_SIZE[1]}. Set IMG_SIZE to match the promoted model."
        )


@dataclass
class Prediction:
    label: str
    confidence: float
    top: list[tuple[str, float]]
    probabilities: dict[str, float]
    abstain: bool
    threshold: float
    advice_markdown: str
    overlay: Image.Image
    out_of_domain: bool = False
    ood_reasons: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "abstain": self.abstain,
            "threshold": self.threshold,
            "top": [{"label": name, "confidence": round(p, 4)} for name, p in self.top],
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "out_of_domain": self.out_of_domain,
            "ood_reasons": list(self.ood_reasons),
        }


class WasteClassifier:
    def __init__(self, model_path: str | Path | None = None,
                 threshold: float | None = None, warmup: bool = True,
                 tta_views: int | None = None):
        self.model_path = Path(model_path) if model_path else default_model_path()
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train it with `python src/train.py` "
                "or set MODEL_PATH to a checkpoint."
            )

        self.threshold = float(
            threshold if threshold is not None else os.getenv("ABSTAIN_THRESHOLD", ABSTAIN_THRESHOLD)
        )
        # compile=False: the artifact is an inference graph. Loading the training
        # optimizer/loss is unnecessary and can fail on schedule serialization.
        self.model = keras.models.load_model(self.model_path, compile=False)
        ensure_input_size(self.model)

        self.grad_model, self.grad_layer = build_grad_model(self.model)
        self.class_names = CLASS_NAMES
        self.tta_views = int(tta_views if tta_views is not None
                            else os.getenv("TTA_VIEWS", TTA_VIEWS))

        if warmup:
            # Compile the predict/gradient graphs so the first real request is fast.
            self.model(np.zeros((1, *IMG_SIZE, 3), dtype="float32"), training=False)
            self.predict(Image.new("RGB", IMG_SIZE, "white"))

    def _tta_views(self, batch: np.ndarray) -> list[np.ndarray]:
        """Views of one [0, 255] image batch, averaged at prediction time."""
        views = [batch]
        if self.tta_views >= 2:
            views.append(batch[:, :, ::-1])  # horizontal flip
        if self.tta_views >= 4:
            import tensorflow as tf

            h, w = batch.shape[1:3]
            c = int(h * 0.10)
            crop = np.asarray(tf.image.resize(batch[:, c:h - c, c:w - c], (h, w)))
            views.extend([crop, crop[:, :, ::-1]])
        return views

    def probabilities(self, batch: np.ndarray) -> np.ndarray:
        """Class probabilities, averaged over the configured TTA views."""
        views = self._tta_views(batch)
        probs = np.mean(
            [self.model(view, training=False).numpy()[0] for view in views], axis=0
        )
        return probs

    def predict(self, image: Image.Image, with_gradcam: bool = True) -> Prediction:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))

        # Cheap input-domain check first: a busy scene is outside TrashNet's
        # single-object-on-a-plain-background domain, and the model can be ~99%
        # confident while being wrong. Flag it instead of trusting it.
        out_of_domain, ood_reasons, _ = assess_domain(image)

        batch = prepare_image(image)
        probs = self.probabilities(batch)

        order = np.argsort(probs)[::-1]
        top = [(self.class_names[i], float(probs[i])) for i in order[:3]]

        if with_gradcam:
            # Explain the class the user is actually shown (the TTA decision).
            heatmap, _, _ = compute_heatmap(self.grad_model, batch, class_index=int(order[0]))
            overlay = overlay_heatmap(image, heatmap)
        else:
            overlay = image.convert("RGB")

        label, confidence = top[0]
        abstain = confidence < self.threshold
        advice = advice_markdown(label, confidence, self.threshold)
        if out_of_domain:
            # Do not present a confident answer we cannot support; abstain.
            abstain = True
            advice = (
                "> ⚠️ **Outside training domain.** "
                + " ".join(reason[0].upper() + reason[1:] + "." for reason in ood_reasons)
                + " TrashNet contains one item on a plain background; this image looks "
                "much busier. The prediction below is unreliable — please verify by hand."
            )

        return Prediction(
            label=label,
            confidence=confidence,
            top=top,
            probabilities={name: float(p) for name, p in zip(self.class_names, probs)},
            abstain=abstain,
            threshold=self.threshold,
            advice_markdown=advice,
            overlay=overlay,
            out_of_domain=out_of_domain,
            ood_reasons=tuple(ood_reasons),
        )
