"""HTML rendering for the demo.

Pure functions from a prediction to markup: no Gradio import, so they stay
unit-testable and could be reused by another front end later.

Design rules encoded here:
  * one accent only (the lime), never carrying meaning alone -- every state has
    a word and a glyph as well;
  * the confidence bar is a graphical object, so its fill clears 3:1 against its
    track, and the number beside it repeats the value;
  * an unknown label renders the prediction but never invents disposal advice.
"""

from __future__ import annotations

from html import escape

from instructions import INFO, display_name

CHECK = (
    '<svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<path d="M2.6 8.6 6.1 12 13.4 4.4" stroke="currentColor" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
ALERT = (
    '<svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<path d="M8 2.2 14.6 13.4H1.4L8 2.2Z" stroke="currentColor" stroke-width="1.8" '
    'stroke-linejoin="round"/>'
    '<path d="M8 6.2v2.8M8 11.1v.1" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round"/></svg>'
)
SLASH = (
    '<svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
    '<circle cx="8" cy="8" r="5.4" stroke="currentColor" stroke-width="1.8"/>'
    '<path d="M4.2 11.8 11.8 4.2" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round"/></svg>'
)

BRAND_MARK = (
    '<svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">'
    '<rect x="1" y="1" width="24" height="24" rx="7" fill="#101208"/>'
    '<path d="M7.4 8.6h11.2M7.4 13h7.6M7.4 17.4h4" stroke="#C0F53F" stroke-width="2.2" '
    'stroke-linecap="round"/></svg>'
)

_STATES = {
    "ready": ("Ready to sort", CHECK, "ready"),
    "review": ("Check before sorting", ALERT, "review"),
    "outside": ("Outside the training data", SLASH, "outside"),
    # The trained six could not answer, but the trained extension could.
    "trained": ("Ready to sort", CHECK, "ready"),
    # The trained six could not answer, but the zero-shot catalogue could.
    "open": ("Outside the trained six", ALERT, "open"),
    # Nothing cleared its threshold: say so instead of naming the runner-up.
    "none": ("No confident match", SLASH, "none"),
}


def confidence_state(confidence: float, threshold: float, out_of_domain: bool) -> str:
    """Map a prediction onto one of the three interface states."""
    if out_of_domain:
        return "outside"
    return "review" if confidence < threshold else "ready"


def verdict_state(
    source: str,
    confidence: float,
    threshold: float,
    out_of_domain: bool,
) -> str:
    """Where the answer came from decides the state, not just its confidence.

    A zero-shot label is never "ready" and an empty answer is never "review":
    the provenances are visually distinct so the card cannot imply more
    certainty than the pipeline has. A trained extension answer is "ready" --
    it is a model's decision, not a prompt's.
    """
    if source == "trained":
        return "trained"
    if source == "open":
        return "open"
    if source == "none":
        return "none"
    return confidence_state(confidence, threshold, out_of_domain)


def topbar_html(status: str) -> str:
    return f"""
<div class="bar">
  <div class="bar__brand">{BRAND_MARK}<span>Waste Segregation Assistant</span></div>
  <span class="pill pill--status"><i></i>{escape(status)}</span>
</div>
"""


def hero_html() -> str:
    return """
<div class="hero__copy">
  <h1 class="hero__title">Know <span class="hl">which bin</span><br>it belongs in.</h1>
  <p class="hero__lede">
    Drop a photo anywhere, paste one, or point your camera at a discarded item.
    You get the material it is made of, the evidence behind that answer, and the
    stream it belongs in. When the model is not sure, it says so instead of
    guessing.
  </p>
</div>
"""


FRAME_CAPTION = (
    '<div class="frame__caption"><span>Specimen</span>'
    '<span class="frame__hint">drop, paste or use camera</span></div>'
)

VIEW_CAPTION = (
    '<div class="frame__caption"><span>Where it looked</span>'
    '<span class="frame__hint">Grad-CAM</span></div>'
)


def view_caption(source: str = "closed") -> str:
    """Caption for the evidence panel.

    The panel only holds a heatmap when a trained head answered; for a
    zero-shot label it holds the untouched photo, so claiming Grad-CAM there
    would misdescribe the image.
    """
    hint = "Grad-CAM" if source in {"closed", "trained"} else "no heatmap"
    return (
        '<div class="frame__caption"><span>Where it looked</span>'
        f'<span class="frame__hint">{hint}</span></div>'
    )


def _meter(value: float) -> str:
    pct = max(0.0, min(1.0, value)) * 100
    return (
        f'<div class="meter" role="img" aria-label="Confidence {pct:.0f} percent">'
        f'<span class="meter__fill" style="width:{pct:.1f}%"></span></div>'
    )


def _ranked(probabilities: dict[str, float], heading: str = "Class probabilities") -> str:
    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    rows = []
    for index, (name, prob) in enumerate(ordered):
        cls = "rank__row rank__row--top" if index == 0 else "rank__row"
        rows.append(
            f'<div class="{cls}">'
            f'<span class="rank__name">{escape(display_name(name))}</span>'
            f'<span class="rank__bar"><span style="width:{max(prob, 0) * 100:.1f}%"></span></span>'
            f'<span class="rank__pct">{prob * 100:.0f}%</span>'
            "</div>"
        )
    return (
        '<div class="rank">'
        f'<p class="rank__label">{escape(heading)}</p>'
        + "".join(rows)
        + "</div>"
    )


def _disposition(label: str) -> str:
    info = INFO.get(label)
    if info is None:
        # The label fell outside the known vocabulary, which means the checkpoint
        # and this table disagree. Show the prediction; never invent advice.
        return ""
    steps = "".join(f"<li>{escape(step)}</li>" for step in info["steps"])
    return f"""
<div class="disp">
  <div class="disp__facts">
    <div><span class="disp__key">Stream</span><span class="disp__val">{escape(info['stream'])}</span></div>
    <div><span class="disp__key">Bin</span><span class="disp__val">{escape(info['bin'])}</span></div>
  </div>
  <p class="disp__label">Before you drop it</p>
  <ol class="disp__steps">{steps}</ol>
  <p class="disp__tip">{escape(info['tip'])}</p>
</div>
"""


def _flag(state: str, confidence: float, threshold: float, reasons: tuple[str, ...]) -> str:
    if state == "none":
        return (
            '<p class="flag" data-tone="none">'
            "Neither the trained classifier nor the open-vocabulary catalogue "
            "recognises this item. Photograph one object close up, or sort it by hand.</p>"
        )
    if state == "open":
        return (
            '<p class="flag" data-tone="open">'
            f"This item is not one of the six materials the classifier was trained on. "
            f"The label comes from a zero-shot image-text match ({confidence:.0%}), not "
            "from the fine-tuned model — treat it as a hint and check by eye.</p>"
        )
    if state == "outside":
        detail = " ".join(r[0].upper() + r[1:] + "." for r in reasons)
        return (
            '<p class="flag" data-tone="outside">'
            f"{escape(detail)} This photo is much busier than the single-item images "
            "the model learned from, so the answer is unreliable. Check it by eye.</p>"
        )
    if state == "review":
        return (
            '<p class="flag" data-tone="review">'
            f"Confidence {confidence:.0%} is under the {threshold:.0%} threshold. "
            "Confirm by eye before you act on it.</p>"
        )
    return ""


def verdict_html(
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    threshold: float,
    out_of_domain: bool = False,
    ood_reasons: tuple[str, ...] = (),
    source: str = "closed",
    alternatives: list[tuple[str, float]] | None = None,
) -> str:
    """The verdict card: state, material, confidence and the full distribution."""
    state = verdict_state(source, confidence, threshold, out_of_domain)
    state_label, icon, tone = _STATES[state]

    if state == "none":
        # Never headline the runner-up: that is how "Trash" ended up on a tyre.
        title = "Unknown item"
    else:
        title = display_name(label)

    if state == "open" and alternatives:
        distribution = dict(alternatives)
        heading = "Zero-shot matches"
    elif state == "trained" and alternatives:
        distribution = dict(alternatives)
        heading = "Extended classes"
    elif state == "none":
        distribution = probabilities
        heading = "Closest trained classes"
    else:
        distribution = probabilities
        heading = "Class probabilities"

    conf_word = {
        "open": "zero-shot match",
        "none": "best guess",
    }.get(state, "confident")
    return f"""
<article class="card card--ink">
  <span class="state" data-tone="{tone}">{icon}{escape(state_label)}</span>
  <h2 class="card__class">{escape(title)}</h2>
  <div class="conf">
    <span class="conf__num">{confidence * 100:.0f}%</span>
    <span class="conf__word">{escape(conf_word)}</span>
  </div>
  {_meter(confidence)}
  {_flag(state, confidence, threshold, ood_reasons)}
  {_ranked(distribution, heading)}
</article>
"""


def disposition_html(label: str, source: str = "closed") -> str:
    """The disposition card. Empty when there is no answer to act on."""
    if source == "none":
        return ""
    body = _disposition(label)
    if not body:
        return ""
    return f'<article class="card card--paper">{body}</article>'


def result_html(
    label: str,
    confidence: float,
    probabilities: dict[str, float],
    threshold: float,
    out_of_domain: bool = False,
    ood_reasons: tuple[str, ...] = (),
    source: str = "closed",
    alternatives: list[tuple[str, float]] | None = None,
) -> str:
    """Both result cards in one band.

    The app renders the verdict and disposition as separate components so they
    can sit beside the Grad-CAM image; this combined form is what the tests
    assert against.
    """
    verdict = verdict_html(label, confidence, probabilities, threshold,
                           out_of_domain, ood_reasons, source, alternatives)
    return f'<div class="result">{verdict}{disposition_html(label, source)}</div>'



def samples_label() -> str:
    return '<p class="samples-label">Try one of these</p>'


DROPZONE_HTML = """
<div id="ws-dropzone" aria-hidden="true">
  <div class="dropzone__inner">
    <p class="dropzone__title">Drop to inspect</p>
    <p class="dropzone__hint">One photo of a single item</p>
  </div>
</div>
"""
