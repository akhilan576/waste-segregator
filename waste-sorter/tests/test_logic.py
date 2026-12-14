"""Fast tests for the pieces that must not break in production."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from config import ABSTAIN_THRESHOLD, IMG_SIZE, NUM_CLASSES
from gradcam import build_grad_model, compute_heatmap, prepare_image
from inference import Prediction, WasteClassifier, choose_source, ensure_input_size
from instructions import INFO, advice_markdown, display_name
from model import (
    SmoothedSparseCategoricalCrossentropy,
    build_model,
    get_backbone,
    unfreeze_for_fine_tuning,
)
from ood import assess as assess_domain
from openvocab import LABELS, Match
from ui import (
    FRAME_CAPTION,
    confidence_state,
    hero_html,
    result_html,
    topbar_html,
    verdict_state,
)


@pytest.fixture(scope="module")
def tiny_model():
    # Random weights: no download, still exercises the real graph (backbone + head).
    return build_model(weights=None)


def _busy_image(size=IMG_SIZE):
    """A scene much busier than TrashNet's single-object photos."""
    rng = np.random.default_rng(0)
    return Image.fromarray((rng.integers(0, 256, (*size, 3))).astype(np.uint8))


def _clean_example(name):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    return Image.open(root / "assets" / "examples" / f"{name}.jpg").convert("RGB")


def test_ood_flags_busy_scene():
    out_of_domain, reasons, stats = assess_domain(_busy_image())
    assert out_of_domain is True
    assert reasons
    assert stats["edge_density"] > 0.45


def test_ood_accepts_clean_examples():
    for name in ("cardboard", "glass", "metal", "paper", "plastic", "trash"):
        out_of_domain, reasons, _ = assess_domain(_clean_example(name))
        assert out_of_domain is False, (name, reasons)


def test_ood_flags_blank_image():
    out_of_domain, reasons, _ = assess_domain(Image.new("RGB", (224, 224), "gray"))
    assert out_of_domain is True


def test_prediction_json_includes_domain_flag():
    pred = Prediction(
        label="paper",
        confidence=0.99,
        top=[("paper", 0.99)],
        probabilities={"paper": 0.99},
        abstain=True,
        threshold=0.6,
        advice_markdown="x",
        overlay=Image.new("RGB", (4, 4)),
        out_of_domain=True,
        ood_reasons=("busy scene",),
    )
    payload = pred.to_json()
    assert payload["out_of_domain"] is True
    assert payload["ood_reasons"] == ["busy scene"]


def test_input_size_guard_matches_checkpoint():
    import keras

    inp = keras.Input((*IMG_SIZE, 3))
    matching = keras.Model(inp, keras.layers.Dense(1)(inp))
    ensure_input_size(matching)  # must not raise

    wrong_size = (IMG_SIZE[0] + 32, IMG_SIZE[1] + 32)
    bad_inp = keras.Input((*wrong_size, 3))
    mismatched = keras.Model(bad_inp, keras.layers.Dense(1)(bad_inp))
    with pytest.raises(ValueError, match="IMG_SIZE"):
        ensure_input_size(mismatched)


def test_label_smoothing_softens_confident_predictions():
    import keras

    y_true = keras.ops.convert_to_tensor([0])
    confident = keras.ops.convert_to_tensor([[0.99] + [0.01 / (NUM_CLASSES - 1)] * (NUM_CLASSES - 1)])
    plain = SmoothedSparseCategoricalCrossentropy(smoothing=0.0)(y_true, confident)
    smooth = SmoothedSparseCategoricalCrossentropy(smoothing=0.1)(y_true, confident)
    assert float(smooth) > float(plain)


def test_tta_view_count_and_shapes():
    clf = object.__new__(WasteClassifier)
    batch = np.zeros((1, *IMG_SIZE, 3), dtype="float32")
    for views, expected in ((1, 1), (2, 2), (4, 4)):
        clf.tta_views = views
        out = clf._tta_views(batch)
        assert len(out) == expected
        assert all(v.shape == batch.shape for v in out)


def test_model_matches_config_input_size():
    model = build_model(weights=None)
    assert tuple(model.input.shape[1:3]) == IMG_SIZE


def test_prepare_image_shape_and_range():
    image = Image.new("RGB", (40, 32), "red")
    batch = prepare_image(image)
    assert batch.shape == (1, *IMG_SIZE, 3)
    assert batch.dtype == np.float32
    assert batch.min() >= 0 and batch.max() <= 255


def test_advice_flags_low_confidence():
    high = advice_markdown("glass", 0.93, ABSTAIN_THRESHOLD)
    low = advice_markdown("glass", 0.41, ABSTAIN_THRESHOLD)
    assert "Confidence 93%" in high
    assert "Low confidence" in low
    assert "Glass" in high and "Green" in high


def test_prediction_json_rounds_and_orders():
    pred = Prediction(
        label="paper",
        confidence=0.81234,
        top=[("paper", 0.81234), ("cardboard", 0.1)],
        probabilities={"paper": 0.81234, "cardboard": 0.1},
        abstain=False,
        threshold=0.6,
        advice_markdown="x",
        overlay=Image.new("RGB", (4, 4)),
    )
    payload = pred.to_json()
    assert payload["label"] == "paper"
    assert payload["confidence"] == 0.8123
    assert payload["abstain"] is False
    assert payload["top"][0] == {"label": "paper", "confidence": 0.8123}


def test_model_predicts_probabilities(tiny_model):
    batch = np.zeros((1, *IMG_SIZE, 3), dtype="float32")
    probs = tiny_model(batch, training=False).numpy()
    assert probs.shape == (1, 6)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_gradcam_predictions_match_model(tiny_model):
    # The UI uses the Grad-CAM path; the API uses the plain path. They must agree.
    grad_model, _ = build_grad_model(tiny_model)
    batch = np.full((1, *IMG_SIZE, 3), 128.0, dtype=np.float32)
    _, grad_probs, _ = compute_heatmap(grad_model, batch)
    model_probs = tiny_model(batch, training=False).numpy()[0]
    assert np.allclose(grad_probs, model_probs, atol=1e-4)


def test_gradcam_returns_normalised_heatmap(tiny_model):
    grad_model, layer_name = build_grad_model(tiny_model)
    assert layer_name
    heatmap, probs, class_index = compute_heatmap(
        grad_model, np.zeros((1, *IMG_SIZE, 3), dtype="float32")
    )
    assert heatmap.shape == IMG_SIZE
    assert 0.0 <= float(heatmap.min()) and float(heatmap.max()) <= 1.0 + 1e-6
    assert probs.shape == (6,)
    assert 0 <= class_index < 6


def test_fine_tuning_keeps_batchnorm_frozen(tiny_model):
    build_backbone = get_backbone(tiny_model)
    n = unfreeze_for_fine_tuning(tiny_model, n_layers=20)
    assert n > 0
    for layer in build_backbone.layers:
        if layer.__class__.__name__ == "BatchNormalization":
            assert layer.trainable is False


# --- the designed result band --------------------------------------------------


def test_confidence_state_covers_all_three_outcomes():
    assert confidence_state(0.91, 0.60, False) == "ready"
    assert confidence_state(0.42, 0.60, False) == "review"
    # Out of domain wins over a high confidence: a busy photo is never "ready".
    assert confidence_state(0.99, 0.60, True) == "outside"


PROBS = {
    "cardboard": 0.91,
    "paper": 0.05,
    "plastic": 0.02,
    "glass": 0.01,
    "metal": 0.01,
    "trash": 0.0,
}


def test_result_reports_state_with_text_and_icon_not_colour_alone():
    ready = result_html("cardboard", 0.91, PROBS, 0.60)
    assert 'data-tone="ready"' in ready
    assert "Ready to sort" in ready
    assert "<svg" in ready  # the state carries a glyph as well as a colour
    assert "91%" in ready
    assert 'class="card__class">Cardboard' in ready

    review = result_html("cardboard", 0.41, PROBS, 0.60)
    assert 'data-tone="review"' in review
    assert "under the 60% threshold" in review

    outside = result_html("cardboard", 0.99, PROBS, 0.60,
                          out_of_domain=True, ood_reasons=("busy scene",))
    assert 'data-tone="outside"' in outside
    assert "Busy scene." in outside
    assert "unreliable" in outside


def test_confidence_bar_matches_the_number_beside_it():
    html = result_html("glass", 0.734, PROBS, 0.60)
    assert 'style="width:73.4%"' in html
    assert 'aria-label="Confidence 73 percent"' in html


def test_result_lists_every_class_and_its_disposal_advice():
    html = result_html("glass", 0.6, PROBS, 0.60)
    for name in PROBS:
        assert name.title() in html
    assert "Green / glass bin" in html
    assert "Wrap broken glass in paper before disposal." in html
    # Ranked descending: the winning class is the first row.
    assert html.index("Glass") < html.index("Cardboard")


def test_result_escapes_untrusted_text():
    html = result_html("<script>alert(1)</script>", 0.5, {"trash": 1.0}, 0.6,
                       out_of_domain=True, ood_reasons=("<img onerror=x>",))
    assert "<script>" not in html
    assert "&lt;" in html and "&gt;" in html
    assert "<img onerror" not in html
    # An unknown label renders the prediction but never fabricates advice.
    assert "Before you drop it" not in html


def test_page_chrome_shows_only_end_user_copy():
    chrome = topbar_html("Model ready") + hero_html()
    assert "Model ready" in chrome
    assert "which bin" in chrome and 'class="hl"' in chrome
    # Developer-facing details belong in the repo docs, not the demo page.
    assert "EfficientNet" not in chrome
    assert "TrashNet" not in chrome
    assert "MIT licence" not in chrome


def test_camera_entry_points_are_present():
    from app import CAMERA_JS

    # The button script targets Gradio's own webcam source by its accessible name.
    assert 'button[aria-label="Capture from camera"]' in CAMERA_JS
    assert "camera" in hero_html().lower()
    assert "camera" in FRAME_CAPTION.lower()


# --- the open-vocabulary fallback ----------------------------------------------


def test_every_open_vocab_label_has_disposal_advice():
    # A label the fallback can emit but INFO cannot explain would render a
    # prediction with no bin for it -- the one thing the UI refuses to invent.
    missing = [label for label in LABELS if label not in INFO]
    assert not missing


def test_open_vocab_does_not_reintroduce_the_catch_all():
    # "trash" as a prompt matches everything, which defeats the whole module.
    assert "trash" not in LABELS


def test_display_names_are_human_readable():
    assert display_name("e_waste") == "E-waste"
    assert display_name("light_bulb") == "Light bulb"
    assert display_name("glass") == "Glass"


def _match(label="battery", score=0.9, runner_up=0.1):
    return Match(label=label, score=score,
                 alternatives=[(label, score), ("metal", runner_up)])


def test_choose_source_prefers_the_trained_head_when_confident():
    assert choose_source(0.91, False, 0.6, None) == "closed"
    # A confident zero-shot answer does not displace a confident trained one.
    assert choose_source(0.91, False, 0.6, _match(), label="glass") == "closed"


def test_choose_source_falls_back_when_the_head_is_unsure():
    assert choose_source(0.38, False, 0.6, _match(), label="plastic") == "open"


def test_choose_source_lets_the_fallback_rescue_an_out_of_domain_photo():
    assert choose_source(0.99, True, 0.6, _match(), label="metal") == "open"


def test_choose_source_asks_about_a_confident_trash_label():
    # The tyre case: a confident catch-all is exactly the wrong answer.
    assert choose_source(0.91, False, 0.6, _match(label="rubber"), label="trash") == "open"
    # Without a catalogue verdict, the head's answer still stands.
    assert choose_source(0.91, False, 0.6, None, label="trash") == "closed"


def test_choose_source_says_none_when_nothing_matches():
    weak = _match(score=0.30, runner_up=0.28)
    assert choose_source(0.38, False, 0.6, weak) == "none"
    assert choose_source(0.38, False, 0.6, None) == "none"


def test_choose_source_always_mode_overrides_a_confident_head():
    assert choose_source(0.91, False, 0.6, _match(label="wood"), label="wood",
                         always=True) == "open"


def test_match_requires_a_margin_over_the_runner_up():
    assert _match(score=0.50, runner_up=0.48).accepted is False
    assert _match(score=0.50, runner_up=0.10).accepted is True
    assert _match(score=0.30, runner_up=0.01).accepted is False  # under share floor


def test_match_json_is_rounded_and_ranked():
    payload = _match(score=0.87654).to_json()
    assert payload["score"] == 0.8765
    assert payload["accepted"] is True
    assert payload["top"][0] == {"label": "battery", "score": 0.8765}


def test_result_renders_a_zero_shot_match_distinctly():
    html = result_html("battery", 0.83, PROBS, 0.60, source="open",
                       alternatives=[("battery", 0.83), ("metal", 0.11)])
    assert 'data-tone="open"' in html
    assert "Outside the trained six" in html
    assert "Battery drop-off" in html          # real advice for the new label
    assert "Zero-shot matches" in html
    assert "zero-shot match" in html
    assert "Battery" in html


def test_result_refuses_to_name_a_class_when_nothing_matched():
    html = result_html("trash", 0.38, PROBS, 0.60, source="none")
    assert 'data-tone="none"' in html
    assert "No confident match" in html
    assert "Unknown item" in html
    # The runner-up must not be presented as an answer, and no advice invented.
    assert 'class="card__class">Trash' not in html
    assert "Before you drop it" not in html


def test_verdict_state_is_driven_by_provenance():
    assert verdict_state("closed", 0.91, 0.6, False) == "ready"
    assert verdict_state("trained", 0.91, 0.6, False) == "trained"
    assert verdict_state("open", 0.91, 0.6, False) == "open"
    assert verdict_state("none", 0.91, 0.6, False) == "none"


def test_closed_head_is_only_trusted_when_confident_and_specific():
    from inference import closed_trusted

    assert closed_trusted("glass", 0.91, False, 0.6) is True
    assert closed_trusted("glass", 0.41, False, 0.6) is False
    # A busy photo never gets trusted, however confident the head is.
    assert closed_trusted("glass", 0.99, True, 0.6) is False
    # The catch-all always invites a second opinion.
    assert closed_trusted("trash", 0.99, False, 0.6) is False
    assert closed_trusted("glass", 0.91, False, 0.6, always=True) is False


def test_result_renders_a_trained_extension_answer():
    html = result_html("organic", 0.94, PROBS, 0.60, source="trained",
                       alternatives=[("organic", 0.94), ("trash", 0.03)])
    assert 'data-tone="ready"' in html
    assert "Ready to sort" in html
    assert "Extended classes" in html
    assert "94%" in html
    # Disposal advice exists for every extended class.
    assert "Green / food-waste bin" in html


def test_view_caption_matches_what_the_panel_shows():
    from ui import view_caption

    assert "Grad-CAM" in view_caption("closed")
    assert "Grad-CAM" in view_caption("trained")      # the extension has its own map
    assert "no heatmap" in view_caption("open")
    assert "no heatmap" in view_caption("none")


def test_every_extended_class_has_disposal_advice():
    from config import EXTENDED_CLASSES

    missing = [label for label in EXTENDED_CLASSES if label not in INFO]
    assert not missing


def test_prediction_json_carries_the_source():
    pred = Prediction(
        label="battery", confidence=0.83, top=[("battery", 0.83)],
        probabilities={"battery": 0.83}, abstain=True, threshold=0.6,
        advice_markdown="x", overlay=Image.new("RGB", (4, 4)),
        source="open", open_vocab={"label": "battery"},
    )
    payload = pred.to_json()
    assert payload["source"] == "open"
    assert payload["open_vocab"] == {"label": "battery"}


def test_open_vocab_advice_says_it_is_not_the_trained_model():
    text = advice_markdown("battery", 0.83, ABSTAIN_THRESHOLD, source="open")
    assert "Matched outside the trained six" in text
    assert "Battery drop-off" in text
    none = advice_markdown("trash", 0.38, ABSTAIN_THRESHOLD, source="none")
    assert "No confident match" in none
