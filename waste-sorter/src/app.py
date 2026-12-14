"""Gradio demo for the waste-segregation assistant.

Run:
    python src/app.py

The interface is designed in `theme.py` (CSS + Gradio theme) and `ui.py` (the
markup). This module only wires events.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# oneDNN's convolution kernels fall back to a ~250x slower path on this Windows
# CPU build (TF 2.22): one EfficientNetV2-B3 forward pass takes ~6 s, so every
# upload sits on Gradio's "processing" spinner for ~20 s. Eigen's kernels do the
# same conv in ~5 ms, so turn oneDNN off on Windows unless explicitly opted in.
# Must happen before TensorFlow is imported (inference -> keras).
if sys.platform == "win32":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from inference import WasteClassifier  # noqa: E402
from theme import CSS, HEAD, build_theme  # noqa: E402
from ui import (  # noqa: E402
    DROPZONE_HTML,
    FRAME_CAPTION,
    VIEW_CAPTION,
    disposition_html,
    hero_html,
    samples_label,
    topbar_html,
    verdict_html,
    view_caption,
)

_CACHED: dict[str, WasteClassifier] = {}

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "assets" / "examples"

# Opens the hidden <input type=file> that Gradio keeps inside the image block, so
# the hero's call to action works without a second uploader in the page.
PICK_JS = """
() => {
  const input = document.querySelector('#waste-image input[type="file"]');
  if (input) input.click();
}
"""

# Switches the specimen frame to Gradio's webcam source. The captured photo
# lands in the same image component, so the existing `.change` handler analyses
# it and issues the same suggestion as an uploaded photo.
CAMERA_JS = """
() => {
  const root = document.querySelector('#waste-image');
  if (!root) return;
  const btn = root.querySelector('button[aria-label="Capture from camera"]');
  if (btn) btn.click();
  root.scrollIntoView({block: 'center'});
}
"""

# After a prediction lands, glide down to the result band so the verdict is
# in view without the user hunting for it below the fold. Chained with
# `.then` on the change event, so it runs only once `classify` has unhidden
# the band; the double rAF lets that visibility/layout change settle first.
# Respects prefers-reduced-motion (instant jump instead of a glide).
SCROLL_JS = """
() => {
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const target = document.getElementById('ws-result');
    if (target) {
      target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    }
  }));
}
"""

# Page-wide drop/paste. Gradio only accepts drops on the upload box; this makes
# the whole page a target, so an image can be dragged in from Finder, another
# browser tab, or pasted with Cmd/Ctrl+V. Dragging an <img> from a web page
# (which sends a URL, not a file) is fetched and injected best-effort.
#
# The overlay is the affordance for a capability that would otherwise be
# invisible: the page silently accepted drops with no hint that it would.
DROP_JS = r"""
() => {
  if (window.__wasteDropInstalled) return;
  window.__wasteDropInstalled = true;

  const findInput = () => {
    const root = document.querySelector('#waste-image');
    return root ? root.querySelector('input[type="file"]') : null;
  };

  // The "Upload" pill is Gradio's source tab: clicking it switches source and
  // discards the current image (and, via change(None), the result band)
  // without opening a picker. Intercept it in the capture phase so it acts
  // like the hero button instead: open the picker, keep the photo until a
  // new file is actually chosen.
  document.addEventListener('click', (e) => {
    const btn = e.target.closest
      && e.target.closest('#waste-image button[aria-label="Upload file"]');
    if (!btn) return;
    const input = findInput();
    if (!input) return;
    e.preventDefault();
    e.stopPropagation();
    input.click();
  }, true);

  const zone = () => document.getElementById('ws-dropzone');
  const showZone = (on) => {
    const el = zone();
    if (el) el.dataset.active = on ? 'true' : 'false';
  };

  const putFile = (file, name) => {
    if (!file) return;
    const input = findInput();
    if (!input) return;
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
      window.__wasteDropped = name || file.name || 'dropped';
    } catch (err) {
      console.warn('drop injection failed', err);
    }
  };

  const fileFrom = (dt) => {
    if (!dt) return null;
    for (const f of dt.files || []) {
      if (f && f.type && f.type.startsWith('image/')) return f;
    }
    for (const it of dt.items || []) {
      if (it.kind === 'file' && it.type && it.type.startsWith('image/')) {
        return it.getAsFile();
      }
    }
    return null;
  };

  const urlFrom = (dt) => {
    if (!dt) return null;
    const uri = (dt.getData && dt.getData('text/uri-list')) || '';
    const first = uri.split(/\r?\n/).find((u) => u && !u.startsWith('#'));
    if (first) return first;
    const html = (dt.getData && dt.getData('text/html')) || '';
    const m = html.match(/<img[^>]+src=["']([^"']+)["']/i);
    return m ? m[1] : null;
  };

  const fromUrl = async (url) => {
    try {
      const resp = await fetch(url, { mode: 'cors' });
      if (!resp.ok) return;
      const blob = await resp.blob();
      if (!blob.type.startsWith('image/')) return;
      putFile(new File([blob], 'dropped-image', { type: blob.type }), url);
    } catch (err) {
      console.warn('could not fetch dropped image (CORS?)', url, err);
    }
  };

  const carriesImage = (e) => {
    const dt = e.dataTransfer;
    if (!dt) return false;
    const types = Array.from(dt.types || []);
    return types.includes('Files') || types.includes('text/uri-list')
           || types.includes('text/html');
  };

  let depth = 0;

  document.addEventListener('dragenter', (e) => {
    if (!carriesImage(e)) return;
    depth += 1;
    showZone(true);
  }, true);

  document.addEventListener('dragleave', () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) showZone(false);
  }, true);

  document.addEventListener('dragover', (e) => {
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    e.preventDefault();
  }, false);

  document.addEventListener('dragend', () => { depth = 0; showZone(false); }, true);

  document.addEventListener('drop', (e) => {
    depth = 0;
    showZone(false);
    const dt = e.dataTransfer;
    const file = fileFrom(dt);
    if (file) {
      e.preventDefault();
      putFile(file);
      return;
    }
    const url = urlFrom(dt);
    if (url) {
      e.preventDefault();
      fromUrl(url);
    }
  }, false);

  document.addEventListener('paste', (e) => {
    const cd = e.clipboardData;
    const file = fileFrom(cd);
    if (file) {
      e.preventDefault();
      putFile(file, 'pasted-image');
    }
  }, false);
}
"""


def get_classifier() -> WasteClassifier:
    """Load the model once per process."""
    if "clf" not in _CACHED:
        _CACHED["clf"] = WasteClassifier()
    return _CACHED["clf"]


def build_demo(clf: WasteClassifier | None = None) -> gr.Blocks:
    # `clf` may be None: the model is loaded lazily on the first prediction, so the
    # service can start (and fail its healthcheck cleanly) even if the artifact is bad.

    def classify(image: Image.Image | None):
        """One prediction: Grad-CAM, verdict and disposition in the result band."""
        if image is None:
            return None, view_caption("closed"), "", "", gr.update(visible=False)
        classifier = clf or get_classifier()
        result = classifier.predict(image)
        alternatives = None
        if result.open_vocab:
            alternatives = [(row["label"], row["score"]) for row in result.open_vocab["top"]]
        elif result.extended:
            alternatives = [(row["label"], row["confidence"]) for row in result.extended["top"]]
        return (
            result.overlay,
            view_caption(result.source),
            verdict_html(
                label=result.label,
                confidence=result.confidence,
                probabilities=result.probabilities,
                threshold=classifier.threshold,
                out_of_domain=result.out_of_domain,
                ood_reasons=result.ood_reasons,
                source=result.source,
                alternatives=alternatives,
            ),
            # No answer means no disposal advice: an empty card is the honest one.
            disposition_html(result.label, source=result.source),
            gr.update(visible=True),
        )

    def clear():
        return None, view_caption("closed"), "", "", gr.update(visible=False)

    samples = []
    if EXAMPLES_DIR.exists():
        samples = [str(p) for p in sorted(EXAMPLES_DIR.glob("*.jpg"))][:6]

    with gr.Blocks(title="Waste Segregation Assistant", elem_id="waste-app") as demo:
        gr.HTML(topbar_html("Model ready"), container=False, padding=False)
        gr.HTML(DROPZONE_HTML, container=False, padding=False)

        with gr.Row(elem_classes=["ws-hero"], equal_height=False):
            with gr.Column(scale=9, elem_classes=["ws-hero__left"]):
                gr.HTML(hero_html(), container=False, padding=False)
                with gr.Row(elem_classes=["ws-cta"]):
                    choose = gr.Button("Choose a photo", variant="primary", scale=1)
                    camera = gr.Button("Use camera", variant="secondary", scale=1)

            with gr.Column(scale=11, elem_classes=["ws-hero__right"]):
                with gr.Column(elem_classes=["ws-frame"]):
                    gr.HTML(FRAME_CAPTION, container=False, padding=False)
                    image_in = gr.Image(
                        type="pil",
                        show_label=False,
                        sources=["upload", "webcam", "clipboard"],
                        height=372,
                        container=False,
                        elem_id="waste-image",
                    )
                    with gr.Row(elem_classes=["ws-actions"]):
                        clear_btn = gr.Button("Clear", variant="secondary", scale=0, min_width=120)

        # The result band holds the explanation, not the input. Writing Grad-CAM
        # into a separate component is what lets `.change` drive every path --
        # upload, paste, drag-and-drop and samples -- without a feedback loop.
        with gr.Row(elem_classes=["ws-result"], elem_id="ws-result", visible=False) as result_row:
            with gr.Column(scale=5, elem_classes=["ws-view"]):
                caption = gr.HTML(VIEW_CAPTION, container=False, padding=False)
                explained = gr.Image(
                    type="pil",
                    show_label=False,
                    container=False,
                    interactive=False,
                    elem_id="explained",
                    height=300,
                )
            with gr.Column(scale=4):
                verdict = gr.HTML("", container=False, padding=False)
            with gr.Column(scale=4):
                disposition = gr.HTML("", container=False, padding=False)

        if samples:
            with gr.Column(elem_classes=["ws-samples"]):
                gr.HTML(samples_label(), container=False, padding=False)
                gr.Examples(examples=samples, inputs=image_in, label="")

        # Events are wired last so every output component already exists.
        outputs = [explained, caption, verdict, disposition, result_row]
        choose.click(fn=None, js=PICK_JS)
        camera.click(fn=None, js=CAMERA_JS)
        image_in.change(classify, inputs=image_in, outputs=outputs).then(fn=None, js=SCROLL_JS)
        image_in.clear(clear, outputs=outputs)
        clear_btn.click(clear, outputs=outputs)

        # Install the page-wide drop/paste handlers once the UI has loaded.
        demo.load(None, js=DROP_JS)

    return demo


if __name__ == "__main__":
    # Load the models while the page is already up. The first upload that needs
    # the zero-shot fallback would otherwise also pay its ~7 s model load.
    threading.Thread(target=get_classifier, name="warmup", daemon=True).start()

    demo = build_demo()
    demo.queue(default_concurrency_limit=2, max_size=16).launch(
        server_name=os.getenv("HOST", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=build_theme(),
        css=CSS,
        head=HEAD,
        show_error=True,
    )
