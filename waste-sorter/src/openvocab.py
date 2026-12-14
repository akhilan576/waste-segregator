"""Open-vocabulary waste recognition: zero-shot matching against a text catalogue.

The fine-tuned head knows six materials. Everything else -- batteries, textiles,
bulbs, food scraps -- used to be forced into whichever of those six looked
closest. This module runs *only* when that head is not trustworthy, and matches
the photo against a list of phrases instead.

Adding a waste type is an edit to `LABELS` (plus its advice in
`instructions.INFO`); no retraining, no new images, no new checkpoint. That is
the whole point: the classifier is closed, the catalogue is not.

Optional dependency. `torch` + `transformers` are in
`requirements-openvocab.txt`, not in the production image; without them the app
still runs and simply keeps the old "low confidence" behaviour.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from dataclasses import dataclass, field

from PIL import Image

from instructions import display_name

log = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("OPENVOCAB_MODEL", "google/siglip2-base-patch16-224")

# `Match.score` is a softmax share over the catalogue, not a raw SigLIP score.
# SigLIP's one-vs-rest sigmoids collapse unpredictably on real photographs (the
# same checkpoint scored a correct label anywhere from 0.00 to 0.43), while the
# share stays meaningful: an image that matches nothing spreads evenly
# (1/20 ~ 5% per label), a clear match concentrates.
#
# Calibrated on 14 images: the six bundled examples, six Wikipedia lead photos
# (tyre, battery, light bulb, textile, food waste, wood), a blank frame and
# noise. Junk landed at share 0.24-0.26 with margin < 0.06; every accepted
# answer sat at share >= 0.47 with margin >= 0.17. The gate sits mid-gap.
ACCEPT = float(os.getenv("OPENVOCAB_THRESHOLD", "0.45"))
MARGIN = float(os.getenv("OPENVOCAB_MARGIN", "0.15"))

# One phrase per label. Multi-prompt averaging is what the templates below do.
LABELS: dict[str, str] = {
    # the five specific materials the trained head also knows, so a confident
    # zero-shot answer can recover what the classifier was unsure about.
    "cardboard": "corrugated cardboard",
    "glass": "a glass bottle or jar",
    "metal": "a metal can or tin",
    "paper": "sheets of paper",
    "plastic": "a plastic bottle or container",
    # everything the trained head cannot name
    "battery": "a small battery",
    "e_waste": "an electronic device such as a phone or laptop",
    "textile": "clothing and fabric",
    "organic": "food scraps and vegetable peelings",
    "ceramics": "a broken ceramic mug or plate",
    "wood": "a piece of scrap wood",
    "styrofoam": "a piece of polystyrene foam packaging",
    "light_bulb": "a light bulb",
    "aerosol": "an aerosol spray can",
    "medication": "blister packs of tablets and medicine",
    "rubber": "a discarded rubber tyre",
    "garden": "grass cuttings and leaves",
    "hygiene": "a used disposable nappy",
    "composite_cup": "a disposable takeaway coffee cup",
    "paint": "a tin of paint",
}

# "trash" is deliberately absent: as a prompt it is so generic that it wins on
# everything, which is exactly the behaviour this module exists to replace.

# Prompt phrasing dominates SigLIP's scores far more than it does CLIP's: on the
# same glass bottle, "This is a photo of {}." scores 0.29 where "a photo of {}"
# scores 0.08. These are the templates the checkpoint was trained with -- change
# them only with a fresh calibration.
PROMPTS = (
    "This is a photo of {}.",
    "This is a photo of {} on a plain background.",
)

MAX_LABELS = 4


@dataclass
class Match:
    """One zero-shot classification result."""

    label: str
    score: float
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    accept: float = ACCEPT
    margin: float = MARGIN

    @property
    def runner_up(self) -> float:
        return self.alternatives[1][1] if len(self.alternatives) > 1 else 0.0

    @property
    def accepted(self) -> bool:
        return self.score >= self.accept and (self.score - self.runner_up) >= self.margin

    def to_json(self) -> dict:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "accepted": self.accepted,
            "top": [
                {"label": name, "score": round(score, 4)}
                for name, score in self.alternatives
            ],
        }


def dependencies_available() -> bool:
    """Cheap check that does not import torch (which costs seconds)."""
    return all(
        importlib.util.find_spec(module) is not None
        for module in ("torch", "transformers")
    )


class OpenVocabClassifier:
    """Zero-shot label matcher over `LABELS`."""

    def __init__(self, model_id: str = DEFAULT_MODEL, accept: float = ACCEPT,
                 margin: float = MARGIN):
        import torch
        import transformers

        self._torch = torch
        self.model_id = model_id
        self.accept = accept
        self.margin = margin

        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        self.model = transformers.AutoModel.from_pretrained(model_id).eval()

        self.labels = list(LABELS)
        # Prompt variants are laid out label-major so the logits can be reshaped
        # back to one row per label after a single forward pass.
        self.phrases = [
            prompt.format(LABELS[label])
            for label in self.labels
            for prompt in PROMPTS
        ]

    # -- construction ---------------------------------------------------------

    @classmethod
    def maybe(cls, **kwargs) -> OpenVocabClassifier | None:
        """Build one, or return None with a log line. Never raises at startup."""
        if not dependencies_available():
            log.info(
                "open-vocabulary fallback disabled: install requirements-openvocab.txt"
            )
            return None
        try:
            return cls(**kwargs)
        except Exception:  # pragma: no cover - offline / bad model id
            log.exception("open-vocabulary fallback failed to load; continuing without it")
            return None

    # -- inference ------------------------------------------------------------

    def match(self, image: Image.Image) -> Match:
        """Score one image against every label.

        Uses the model's joint forward pass rather than separate image/text
        feature calls: SigLIP's text pooling depends on the padded batch, so the
        two paths disagree. One joint call is also one pass instead of two.

        The raw SigLIP scores are one-vs-rest sigmoids whose absolute level
        collapses unpredictably on real photographs (a correct label can score
        0.00 or 0.43 on the same checkpoint), so they cannot gate a decision.
        What does gate it is how much the best label *stands out* from the rest:
        a softmax share over the catalogue. An image that matches nothing spreads
        evenly (1/20 = 5% each) and is rejected; a clear match concentrates.
        """
        torch = self._torch
        with torch.no_grad():
            inputs = self.processor(
                text=self.phrases,
                images=image.convert("RGB"),
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            logits = self.model(**inputs).logits_per_image[0]

        # Average the prompt variants of each label in logit space, then ask how
        # the catalogue divides the probability mass.
        per_label = logits.view(len(self.labels), len(PROMPTS)).mean(dim=1)
        shares = torch.softmax(per_label, dim=0).tolist()

        ranked = sorted(zip(self.labels, shares), key=lambda kv: kv[1], reverse=True)
        top = ranked[:MAX_LABELS]
        return Match(
            label=top[0][0],
            score=float(top[0][1]),
            alternatives=[(name, float(score)) for name, score in top],
            accept=self.accept,
            margin=self.margin,
        )

    def to_json(self) -> dict:
        return {
            "model": self.model_id,
            "labels": [display_name(label) for label in self.labels],
            "threshold": self.accept,
            "margin": self.margin,
        }
