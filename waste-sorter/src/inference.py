"""Single place where a trained checkpoint becomes a reusable predictor.

Used by the Gradio UI (app.py), the FastAPI service (serve.py) and the tests.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from config import ABSTAIN_THRESHOLD, CLASS_NAMES, IMG_SIZE, TTA_VIEWS
from extended import ExtendedHead
from gradcam import build_grad_model, compute_heatmap, overlay_heatmap, prepare_image
from instructions import advice_markdown
from openvocab import Match, OpenVocabClassifier
from ood import assess as assess_domain

log = logging.getLogger(__name__)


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
    # Which stage produced `label`: the trained six-class head ("closed"), the
    # trained nine-class extension ("trained"), the zero-shot catalogue ("open"),
    # or neither ("none"). The UI and the API both branch on this -- an
    # open-vocabulary label must never be presented as the CNN's answer.
    source: str = "closed"
    # Set when source == "open": the zero-shot label, its score and the runners-up.
    open_vocab: dict | None = None
    # Set when source == "trained": the extension head's full distribution.
    extended: dict | None = None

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
            "source": self.source,
            "open_vocab": self.open_vocab,
            "extended": self.extended,
        }


def closed_trusted(
    label: str,
    confidence: float,
    out_of_domain: bool,
    threshold: float,
    always: bool = False,
) -> bool:
    """Is the six-class head's answer worth showing as-is?

    It has to be confident, in-domain, and *not* the catch-all: `trash` is where
    unrecognised items hide, so a confident "trash" is a request for a second
    opinion rather than an answer.
    """
    return (
        not out_of_domain
        and confidence >= threshold
        and label != "trash"
        and not always
    )


def choose_source(
    confidence: float,
    out_of_domain: bool,
    threshold: float,
    match: Match | None,
    label: str | None = None,
    always: bool = False,
) -> str:
    """Where a prediction ends up when only the zero-shot stage is available.

    Kept as the single-expression form of the fallback policy, so the routing
    rules are testable without loading a model. `WasteClassifier.predict` walks
    the same decisions in order, with the trained head in between.
    """
    closed_ok = not out_of_domain and confidence >= threshold
    if closed_ok and (label or "") != "trash" and not always:
        return "closed"
    if match is not None and match.accepted:
        return "open"
    return "closed" if closed_ok else "none"


class WasteClassifier:
    def __init__(self, model_path: str | Path | None = None,
                 threshold: float | None = None, warmup: bool = True,
                 tta_views: int | None = None,
                 open_vocab: bool | None = None):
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

        # The fallback is optional twice over: it can be switched off with
        # OPENVOCAB=0, and it degrades to None when torch/transformers are not
        # installed. Either way the six-class path keeps working untouched.
        enabled = os.getenv("OPENVOCAB", "1").strip().lower() not in {"0", "false", "no"}
        self.open_vocab: OpenVocabClassifier | None = (
            OpenVocabClassifier.maybe() if (open_vocab if open_vocab is not None else enabled)
            else None
        )
        # Ask the catalogue on every image, not only when the head is unsure.
        self.always_consult = os.getenv("OPENVOCAB_ALWAYS", "0").strip().lower() in {"1", "true", "yes"}

        # Nine-class head trained on top of this backbone's features. Optional:
        # without the artifact the cascade simply skips straight to zero-shot.
        self.extended = ExtendedHead.maybe(self.model)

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
        label, confidence = top[0]

        # Walk the cascade cheapest-first and stop at the first stage that stands
        # behind its answer. Running every stage would cost ~1.4 s on images the
        # head already handles in 0.1 s.
        always = getattr(self, "always_consult", False)
        head = getattr(self, "extended", None)
        trust_closed = closed_trusted(label, confidence, out_of_domain, self.threshold, always)

        source = "closed"
        head_result = None
        match: Match | None = None

        if not trust_closed:
            source = None
            if head is not None:
                head_result = head.predict(batch)
                if head_result.accepted:
                    source = "trained"
            if source is None and self.open_vocab is not None:
                try:
                    match = self.open_vocab.match(image)
                except Exception:  # pragma: no cover - never fail a request over the fallback
                    log.exception("open-vocabulary fallback failed")
                    match = None
                if match is not None and match.accepted:
                    source = "open"
            if source is None:
                # Nothing better than the head's own answer; keep it when it was
                # at least in-domain and confident, otherwise admit defeat.
                source = "closed" if (
                    not out_of_domain and confidence >= self.threshold
                ) else "none"

        if source == "trained" and head_result is not None:
            label, confidence = head_result.label, head_result.confidence
            # `top`/`probabilities` stay the six-class head's view; the extension's
            # distribution travels in `extended` so the two never get confused.
        elif source == "open" and match is not None:
            label, confidence = match.label, match.score
        # A trained answer is an answer; only a prompt match or silence needs a human.
        abstain = source in {"open", "none"}

        if with_gradcam and source in {"closed", "trained"}:
            # Explain the class the user is actually shown: the six-class head's
            # map for its own answer, the extension's map for its answer.
            grad_model = self.grad_model if source == "closed" else head.grad_model
            class_index = int(order[0])
            if source == "trained" and head_result is not None:
                class_index = head.classes.index(head_result.label)
            heatmap, _, _ = compute_heatmap(grad_model, batch, class_index=class_index)
            overlay = overlay_heatmap(image, heatmap)
        else:
            # A heatmap explains a trained class. When the answer came from the
            # zero-shot catalogue, showing it would explain the wrong thing.
            overlay = image.convert("RGB").resize(IMG_SIZE)

        advice = advice_markdown(label, confidence, self.threshold, source=source)
        if source == "none" and out_of_domain:
            # Do not present a confident answer we cannot support; abstain.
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
            source=source,
            open_vocab=match.to_json() if source == "open" and match is not None else None,
            extended=head_result.to_json() if source == "trained" and head_result is not None else None,
        )
