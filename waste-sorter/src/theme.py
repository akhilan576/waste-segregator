"""Visual system for the demo.

Direction: green-energy modern. A white canvas, heavy tight-set display type, a
single acid-lime accent used as a highlighter swipe, and near-black surfaces for
the result. Everything is rounded -- pills for actions and states, 18-24px
corners on surfaces, and no full-width rule lines standing in for structure.

The interface is a **specimen ticket**: one object arrives, it is examined, and a
ticket is issued with the material, the confidence and the disposition. That
decides the structure: the photo and the Grad-CAM are two views of the *same*
specimen, so they share one frame.

Accent rules: lime is only ever a background or a fill, never text on white
(14.7:1 with ink on top, 1.5:1 as text). Every accent carries a word or a glyph
alongside it, so nothing depends on colour alone.

Gradio 6 moved `theme`/`css`/`head` from `Blocks(...)` to `launch()`, and
`gr.mount_gradio_app(...)` takes them separately. Both entry points import the
constants below, so the UI cannot come up unstyled depending on how it started.
"""

from __future__ import annotations

import gradio as gr

FONT_LINKS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2'
    "?family=Montserrat:wght@400;500;600;700;800&display=swap\">"
)

HEAD = FONT_LINKS

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700;800&display=swap');

.gradio-container, .gradio-container * {
  --ink: #101208;
  --ink-2: #4C4F44;
  --ink-3: #6E7266;
  --lime: #C0F53F;
  --lime-deep: #9ED61F;
  --lime-wash: #EEFBC9;
  --canvas: #FFFFFF;
  --tint: #F5F6EF;
  --line: #E4E6DA;
  --card: #12140C;
  --card-2: #23261C;
  --card-text: #F6F7F1;
  --card-muted: #B9BDB0;
  --warm: #FFB020;
  --hot: #FF7A5C;
  --focus: #6FA300;

  --r-xs: 10px;
  --r-sm: 14px;
  --r-md: 18px;
  --r-lg: 24px;
  --r-xl: 30px;
  --pill: 999px;

  --font: 'Montserrat', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
}

body, .gradio-container {
  background: var(--canvas) !important;
  font-family: var(--font) !important;
  color: var(--ink) !important;
}

.gradio-container {
  /* Gradio mounts this as a flex child of <gradio-app>; without an explicit
     width it shrinks to content instead of centring at the max width. */
  width: 100% !important;
  max-width: 1680px !important;
  margin: 0 auto !important;
  flex: 1 1 auto !important;
  padding: 0 40px 72px !important;
}

/* Gradio wraps every container=False block in its own padded panel; strip that
   so the designed markup is the only thing drawing a surface. */
.gradio-container .block.hide-container {
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* ---------- top bar ---------- */

.bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 24px 0 8px;
}
.bar__brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 15.5px;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 32px;
  padding: 0 14px;
  border-radius: var(--pill);
  font-size: 12.5px;
  font-weight: 600;
  white-space: nowrap;
}
.pill--status { background: var(--card); color: var(--card-text); }
.pill--status i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--lime);
  flex: none;
}

/* ---------- hero ---------- */

.ws-hero {
  flex-wrap: nowrap !important;
  align-items: flex-start !important;
  gap: 48px !important;
  padding: 44px 0 0 !important;
}
.ws-hero > .column { min-width: 0 !important; width: auto !important; }
.ws-hero > .column.ws-hero__left { flex: 1 1 45% !important; }
.ws-hero > .column.ws-hero__right { flex: 1 1 55% !important; }

.hero__title {
  font-family: var(--font);
  font-size: clamp(32px, 3.5vw, 54px);
  font-weight: 700;
  line-height: 1.06;
  letter-spacing: -0.04em;
  margin: 0 0 22px;
  color: var(--ink);
  text-wrap: balance;
}
.hl {
  background: var(--lime);
  border-radius: 8px;
  padding: 0 0.14em;
  box-decoration-break: clone;
  -webkit-box-decoration-break: clone;
  white-space: nowrap;
}
.hero__lede {
  font-size: 16.5px;
  line-height: 1.6;
  color: var(--ink-2);
  max-width: 44ch;
  margin: 0;
}

.ws-cta { margin-top: 26px !important; gap: 10px !important; }
.ws-actions {
  margin-top: 14px !important;
  justify-content: flex-end !important;
  gap: 8px !important;
}

/* ---------- specimen frame ---------- */

.ws-frame {
  background: var(--tint);
  border-radius: var(--r-lg);
  padding: 16px;
  gap: 0 !important;
}
.frame__caption {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  padding: 2px 6px 12px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink-3);
}
.frame__hint { font-weight: 500; }

#waste-image {
  background: transparent !important;
  border: none !important;
  border-radius: var(--r-md) !important;
  min-height: 0;
  overflow: hidden;
}
#waste-image:hover { box-shadow: inset 0 0 0 2px var(--lime-deep); }
#waste-image img { object-fit: contain !important; border-radius: var(--r-xs) !important; }
#waste-image .wrap { border-radius: var(--r-md) !important; }
/* Gradio draws hairlines above the source icons and around the corner buttons,
   which reads as a second box inside the frame. The panel is the surface now. */
/* Source selector: Upload / Camera / Clipboard as a segmented pill control.
   Gradio renders these as tiny icon-only buttons; enlarge them to full-size
   labelled pills so the three input methods are obvious touch targets. */
#waste-image .source-selection {
  border-top: none !important;
  display: flex !important;
  justify-content: center !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
  padding: 14px 4px 4px !important;
}
#waste-image .source-selection button {
  flex: 1 1 0 !important;
  max-width: 176px !important;
  min-width: 108px !important;
  height: 50px !important;
  min-height: 50px !important;
  border-radius: var(--pill) !important;
  border: 2px solid var(--ink) !important;
  background: var(--canvas) !important;
  color: var(--ink) !important;
  font-family: var(--font) !important;
  font-size: 14.5px !important;
  font-weight: 700 !important;
  letter-spacing: -0.005em !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 8px !important;
  padding: 0 18px !important;
  cursor: pointer !important;
  transition: background 160ms ease, color 160ms ease, border-color 160ms ease, transform 120ms ease;
}
#waste-image .source-selection button:hover { background: var(--tint) !important; }
#waste-image .source-selection button:active { transform: translateY(1px); }
#waste-image .source-selection button svg {
  width: 20px !important;
  height: 20px !important;
  flex: none !important;
  color: inherit !important;
}
#waste-image .source-selection button[aria-label="Upload file"]::after { content: "Upload"; }
#waste-image .source-selection button[aria-label="Capture from camera"]::after { content: "Camera"; }
#waste-image .source-selection button[aria-label="Paste from clipboard"]::after { content: "Clipboard"; }
#waste-image .source-selection button.selected {
  background: var(--ink) !important;
  border-color: var(--ink) !important;
  color: #FFFFFF !important;
}
/* Gradio lays out a fixed-height block that reserves only 40px for its source
   row, which clipped the 50px pills and let the preview paint up over the frame
   caption. Size the block to its content instead, and clip the preview so it can
   never cover the caption. */
#waste-image {
  height: auto !important;
  min-height: 0 !important;
  overflow: hidden !important;
}
#waste-image .image-container { height: auto !important; overflow: hidden !important; }
#waste-image .upload-container {
  height: auto !important;
  flex: 1 1 auto !important;
  min-height: 260px !important;
}
.frame__caption { position: relative; z-index: 2; }
#waste-image .source-selection { height: auto !important; }
#waste-image .icon-button-wrapper {
  border: none !important;
  background: transparent !important;
}
#waste-image .upload-container, #waste-image .image-container {
  border: none !important;
  border-radius: var(--r-md) !important;
  background: transparent !important;
  box-shadow: none !important;
}
/* Gradio tints the upload affordance with the theme's primary hue (green); keep
   every glyph in ink so the only saturated colour on the page is the lime. */
#waste-image svg, #waste-image .icon-button, #waste-image .icon-button svg { color: var(--ink-2) !important; }

/* ---------- actions ---------- */

.ws-actions button,
.ws-cta button {
  font-family: var(--font) !important;
  font-size: 14.5px !important;
  font-weight: 700 !important;
  letter-spacing: -0.005em !important;
  height: 46px !important;
  min-height: 46px !important;
  border-radius: var(--pill) !important;
  padding: 0 24px !important;
  transition: background 160ms ease, color 160ms ease, transform 120ms ease;
}
.ws-actions button.primary,
.ws-cta button.primary {
  background: var(--ink) !important;
  border: 2px solid var(--ink) !important;
  color: #FFFFFF !important;
}
.ws-actions button.primary:hover,
.ws-cta button.primary:hover { background: #000000 !important; }
.ws-actions button.secondary,
.ws-actions button:not(.primary) {
  background: var(--canvas) !important;
  border: 2px solid var(--ink) !important;
  color: var(--ink) !important;
}
.ws-actions button:not(.primary):hover { background: var(--tint) !important; }
.ws-actions button:active,
.ws-cta button:active { transform: translateY(1px); }

.gradio-container button:focus-visible,
.gradio-container summary:focus-visible,
.gradio-container a:focus-visible {
  outline: 3px solid var(--focus);
  outline-offset: 3px;
}

/* ---------- samples ---------- */

.ws-samples-wrap { margin-top: 24px !important; }
.ws-samples { width: 100% !important; gap: 10px !important; }
.ws-samples .grid-wrap, .ws-samples .grid, .ws-samples table { gap: 10px !important; }
.ws-samples img {
  width: 68px !important;
  height: 68px !important;
  object-fit: cover !important;
  border-radius: var(--r-sm) !important;
  border: 2px solid transparent !important;
  transition: border-color 160ms ease, transform 160ms ease;
}
.ws-samples img:hover { border-color: var(--ink) !important; transform: translateY(-2px); }
.ws-samples button { border-radius: var(--r-sm) !important; padding: 0 !important; }
/* Gradio's own "Try one of these" row sits in a table cell that indents the
   thumbnails; the label is rendered above the strip by ui.samples_label(). */
.ws-samples .label { display: none !important; }
.samples-label {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink-3);
  margin: 0 0 10px;
}

/* ---------- the result band ---------- */

.result {
  display: grid;
  grid-template-columns: 0.86fr 1.14fr;
  gap: 20px;
  margin-top: 32px;
}

/* Live result band: Grad-CAM view, verdict, disposition. */
.ws-result {
  margin-top: 32px !important;
  gap: 20px !important;
  align-items: stretch !important;
  flex-wrap: nowrap !important;
}
.ws-result > .column { min-width: 0 !important; }
/* Keep a little breathing room above the band after the post-upload
   smooth scroll lands it at the top of the viewport. */
#ws-result { scroll-margin-top: 16px; }
.ws-view {
  background: var(--tint);
  border-radius: var(--r-lg);
  padding: 16px;
  gap: 0 !important;
}
#explained {
  background: transparent !important;
  border: none !important;
  border-radius: var(--r-md) !important;
  overflow: hidden;
}
#explained img { object-fit: contain !important; border-radius: var(--r-xs) !important; }

.card {
  border-radius: var(--r-lg);
  padding: 28px 30px;
}
.card--ink { background: var(--card); color: var(--card-text); }
.card--paper { background: var(--canvas); border: 2px solid var(--ink); }

.state {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  font-weight: 700;
  padding: 7px 14px 7px 11px;
  border-radius: var(--pill);
  margin-bottom: 18px;
  color: var(--ink);
}
.state svg { flex: none; }
.state[data-tone="ready"] { background: var(--lime); }
.state[data-tone="review"] { background: #FFFFFF; }
.state[data-tone="outside"] { background: var(--hot); }
/* Zero-shot match: distinct from both "ready" and "no match", because it is
   neither -- a real label, from a model that was never trained on this task. */
.state[data-tone="open"] { background: #FFFFFF; }
.state[data-tone="none"] { background: var(--hot); }

.card__class {
  font-family: var(--font);
  font-size: clamp(28px, 3.6vw, 38px);
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.04;
  margin: 0 0 16px;
  color: inherit;
}

.conf { display: flex; align-items: baseline; gap: 7px; margin-bottom: 10px; }
/* Gradio also styles a `.conf` class for its own label component; scope the
   confidence number to the ink card or it comes out black on black. */
.card--ink .conf, .card--ink .conf__num { color: var(--card-text) !important; }
.conf__num {
  font-size: 26px;
  font-weight: 700;
  letter-spacing: -0.03em;
  font-variant-numeric: tabular-nums;
}
.conf__word { font-size: 14px; color: var(--card-muted); }

.meter {
  height: 8px;
  border-radius: var(--pill);
  background: var(--card-2);
  overflow: hidden;
}
.meter__fill {
  display: block;
  height: 100%;
  border-radius: var(--pill);
  background: var(--lime);
  transform-origin: left center;
  animation: meter-in 560ms cubic-bezier(.22,.61,.36,1) both;
}
@keyframes meter-in { from { transform: scaleX(0); } to { transform: scaleX(1); } }

.flag {
  margin: 18px 0 0;
  padding: 13px 16px;
  border-radius: var(--r-sm);
  font-size: 13.5px;
  line-height: 1.55;
}
.flag[data-tone="review"] {
  background: var(--card-2);
  color: var(--card-text);
  box-shadow: inset 3px 0 0 var(--warm);
}
.flag[data-tone="outside"] {
  background: #2A1A15;
  color: #F6E9E4;
  box-shadow: inset 3px 0 0 var(--hot);
}
.flag[data-tone="open"] {
  background: var(--card-2);
  color: var(--card-text);
  box-shadow: inset 3px 0 0 var(--warm);
}
.flag[data-tone="none"] {
  background: #2A1A15;
  color: #F6E9E4;
  box-shadow: inset 3px 0 0 var(--hot);
}

/* probability rows */
.rank { margin-top: 24px; }
.rank__label {
  font-size: 12.5px;
  font-weight: 600;
  color: #8C9182;
  margin: 0 0 10px;
}
.rank__row {
  display: grid;
  grid-template-columns: 5.4rem 1fr 3rem;
  align-items: center;
  gap: 10px;
  padding: 4px 0;
}
.rank__name { font-size: 13.5px; color: #C9CDBF; }
.rank__row--top .rank__name { color: #FFFFFF; font-weight: 700; }
.rank__bar {
  height: 6px;
  border-radius: var(--pill);
  background: var(--card-2);
  overflow: hidden;
}
.rank__bar > span {
  display: block;
  height: 100%;
  border-radius: var(--pill);
  background: #4A4F3E;
}
.rank__row--top .rank__bar > span { background: var(--lime); }
.rank__pct {
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  color: #A9AE9D;
  text-align: right;
}
.rank__row--top .rank__pct { color: #FFFFFF; }

/* disposition */
.disp { color: var(--ink); }
.disp__facts {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
  margin-bottom: 26px;
}
.disp__facts > div {
  display: flex;
  flex-direction: column;
  gap: 3px;
  background: var(--tint);
  border-radius: var(--r-sm);
  padding: 12px 14px;
}
.disp__key { font-size: 12px; font-weight: 600; color: var(--ink-3); }
.disp__val { font-size: 15px; font-weight: 600; color: var(--ink); }
.disp__label {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink-3);
  margin: 0 0 14px;
}
.disp__steps { margin: 0; padding: 0; list-style: none; counter-reset: step; }
.disp__steps li {
  position: relative;
  padding-left: 34px;
  font-size: 14.5px;
  line-height: 1.55;
  color: var(--ink);
  margin-bottom: 12px;
  counter-increment: step;
}
.disp__steps li::before {
  content: counter(step);
  position: absolute;
  left: 0;
  top: 0;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: var(--lime);
  color: var(--ink);
  font-size: 11.5px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  display: grid;
  place-items: center;
}
.disp__tip {
  margin: 20px 0 0;
  padding: 14px 16px;
  border-radius: var(--r-sm);
  background: var(--tint);
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--ink-2);
}

/* ---------- page-wide drop affordance ---------- */

#ws-dropzone {
  position: fixed;
  inset: 0;
  z-index: 9000;
  display: none;
  place-items: center;
  background: rgba(255, 255, 255, 0.9);
  backdrop-filter: blur(3px);
  pointer-events: none;
}
#ws-dropzone[data-active="true"] { display: grid; }
.dropzone__inner {
  border: 3px dashed var(--ink);
  border-radius: var(--r-xl);
  padding: 44px 64px;
  text-align: center;
  background: var(--lime-wash);
}
.dropzone__title {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0 0 6px;
  color: var(--ink);
}
.dropzone__hint { font-size: 14px; color: var(--ink-2); margin: 0; }

/* Gradio's own footer carries emoji and its own type ramp. */
.gradio-container footer { display: none !important; }

/* ---------- responsive ---------- */

@media (max-width: 920px) {
  .gradio-container { padding: 0 18px 44px !important; }
  .ws-hero { flex-wrap: wrap !important; gap: 26px !important; padding-top: 30px !important; }
  .ws-hero > .column,
  .ws-hero > .column.ws-hero__left,
  .ws-hero > .column.ws-hero__right { flex: 1 1 100% !important; }
  .result { grid-template-columns: 1fr; }
  .ws-result { flex-wrap: wrap !important; }
  .ws-result > .column { flex: 1 1 100% !important; }
  .card { padding: 24px 22px; }
  #waste-image { min-height: 250px; }
  #waste-image .upload-container { min-height: 238px !important; }
  #waste-image .source-selection button { min-width: 96px !important; font-size: 13.5px !important; padding: 0 12px !important; }
}

@media (max-width: 520px) {
  .disp__facts { grid-template-columns: 1fr; }
  .rank__row { grid-template-columns: 4.6rem 1fr 2.6rem; }
}

@media (prefers-reduced-motion: reduce) {
  .meter__fill { animation: none !important; }
  .gradio-container *, .gradio-container *::before, .gradio-container *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
"""


def build_theme() -> gr.themes.Base:
    """Neutralise Gradio's defaults so the stylesheet above is not fought."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.green,
        secondary_hue=gr.themes.colors.gray,
        neutral_hue=gr.themes.colors.gray,
        font=(gr.themes.GoogleFont("Archivo"), "ui-sans-serif", "system-ui", "sans-serif"),
        font_mono=("ui-monospace", "monospace"),
    ).set(
        body_background_fill="#FFFFFF",
        body_text_color="#101208",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#F5F6EF",
        block_background_fill="transparent",
        block_border_width="0px",
        block_shadow="none",
        block_radius="18px",
        block_label_background_fill="transparent",
        block_label_text_color="#6E7266",
        block_label_border_width="0px",
        block_title_text_color="#101208",
        block_title_text_weight="600",
        input_background_fill="#FFFFFF",
        input_border_color="#E4E6DA",
        input_border_width="1px",
        panel_background_fill="transparent",
        panel_border_color="#E4E6DA",
        border_color_primary="#E4E6DA",
        color_accent_soft="#EEFBC9",
        button_primary_background_fill="#101208",
        button_primary_background_fill_hover="#000000",
        button_primary_text_color="#FFFFFF",
        button_primary_border_color="#101208",
        button_secondary_background_fill="#FFFFFF",
        button_secondary_text_color="#101208",
        button_secondary_border_color="#101208",
        body_text_size="15px",
        layout_gap="18px",
        # Gradio flips to its dark palette under prefers-color-scheme: dark. Pin
        # the same light values there too, or white text lands on the white
        # canvas and the UI looks empty.
        body_background_fill_dark="#FFFFFF",
        body_text_color_dark="#101208",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary_dark="#F5F6EF",
        block_background_fill_dark="transparent",
        block_label_text_color_dark="#6E7266",
        block_title_text_color_dark="#101208",
        input_background_fill_dark="#FFFFFF",
        input_border_color_dark="#E4E6DA",
        panel_background_fill_dark="transparent",
        border_color_primary_dark="#E4E6DA",
        color_accent_soft_dark="#EEFBC9",
        button_primary_background_fill_dark="#101208",
        button_primary_background_fill_hover_dark="#000000",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill_dark="#FFFFFF",
        button_secondary_text_color_dark="#101208",
    )
