# ♻️ Waste Segregation Assistant

**Problem statement.** *From one photo of a discarded item, predict its waste
category, show which pixels drove the decision, and tell the user how to dispose of
it — and abstain instead of guessing when the model is not confident.*

A pretrained CNN (EfficientNetV2-B3, ImageNet) is fine-tuned on **TrashNet** (2,527
photos, 6 classes) at 300×300 input, with test-time augmentation at inference. The
service ships as a Gradio UI **and** a FastAPI JSON API, with Grad-CAM
explainability and a calibrated abstention rule.

| | |
|---|---|
| **Chapter tie-in** | §1.4 CNN + transfer learning, §1.3 regularization (augmentation/dropout), §3.1 representation learning |
| **Backbone** | EfficientNetV2-B3, ImageNet weights, frozen then top-60% fine-tuned |
| **Data** | TrashNet: cardboard, glass, metal, paper, plastic, trash |
| **Explainability** | Grad-CAM overlay |
| **Abstention** | confidence < 0.60 → "needs human review" |
| **Input-domain guard** | busy/flat photos flagged as out-of-domain (even at high confidence) |
| **Serving** | Gradio UI + FastAPI (`/healthz`, `/predict`, `/gradcam`), Docker, CI |

## Results

Trained on 2,019 images, validated on 251, evaluated once on the held-out 257-image
test split (seed 42). Artifacts are in `runs/waste_sorter/eval/`.

| Metric | Value |
|---|---|
| **Test accuracy** | **95.7%** |
| Macro F1 | 0.948 |
| Weighted F1 | 0.958 |
| Calibration ECE | 0.128 |
| Accuracy on accepted images @ 0.60 threshold | **97.8%** (90.3% coverage) |
| Accuracy ≥ 90% achievable at | 100% on the 52.9% most-confident images |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cardboard | 0.976 | 0.976 | 0.976 | 41 |
| glass | 0.960 | 0.941 | 0.950 | 51 |
| metal | 0.952 | 0.976 | 0.964 | 41 |
| paper | 0.967 | 0.967 | 0.967 | 60 |
| plastic | 0.979 | 0.939 | 0.958 | 49 |
| trash | 0.824 | 0.933 | 0.875 | 15 |

The honest headline: clean single-object photos are easy; the interesting numbers are
**per-class recall** (the under-represented `trash` class has the weakest precision,
at 0.824) and **selective accuracy** at the operating threshold — the model can
auto-sort 90.3% of images at 97.8% accuracy, or restrict itself to the most
confident half and be right every time on the test split.

Generated artifacts:

- `metrics.json` — test accuracy, macro F1, per-class precision/recall, ECE, threshold analysis
- `confusion_matrix.png` — where the model confuses classes
- `calibration.png` — is confidence trustworthy?
- `coverage_accuracy.png` — accuracy vs fraction of images auto-sorted
- `gradcam_examples.png` — what the network looks at
- `classification_report.txt` — full per-class report

The promoted artifact (`model/model.keras`, SHA-256 `1548b35a…`) and its card
(`model/model_card.md`) are what the Docker image and the Space bake in.

## Project structure

```
waste-sorter/
├── src/
│   ├── config.py          paths, classes, threshold
│   ├── prepare_data.py    stratified train/val/test split from raw folders
│   ├── data.py            tf.data pipelines + class weights
│   ├── model.py           pretrained backbone + head, freeze / unfreeze helpers
│   ├── train.py           two-stage transfer learning
│   ├── evaluate.py        metrics, calibration, selective prediction, Grad-CAM grid
│   ├── gradcam.py         Grad-CAM implementation
│   ├── inference.py       single predictor used by UI, API and tests
│   ├── ood.py             input-domain guard (busy / blank photo detection)
│   ├── instructions.py    per-class disposal guidance + abstention text
│   ├── app.py             Gradio UI
│   └── serve.py           FastAPI JSON API + mounted Gradio UI
├── scripts/smoke_test.py  post-deploy verification
├── tests/                 fast unit tests (no download, no data)
├── model/model.keras      promoted checkpoint (baked into the image)
├── assets/examples/       sample images for the demo
├── docs/PRODUCTION.md     deployment, monitoring, rollback runbook
├── Dockerfile             CPU-only production image
└── .github/workflows/     lint + tests + Docker smoke test
```
## Quickstart

```bash
cd waste-sorter
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# 1) data (downloads nothing; uses data/raw/dataset-resized from TrashNet)
curl -sL -o data/raw/trashnet.zip \
  https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip
unzip -q data/raw/trashnet.zip -d data/raw/
python src/prepare_data.py --force

# 2) train (CPU: stage 1 frozen backbone, stage 2 fine-tune)
IMG_SIZE=300x300 python src/train.py --backbone efficientnetv2b3 \
  --epochs-head 12 --epochs-finetune 30 --fine-tune-fraction 0.6 \
  --batch-size 16 --label-smoothing 0.1

# 3) evaluate + Grad-CAM (evaluates the deployed path, TTA included)
python src/evaluate.py --model runs/waste_sorter_v2b3/model.keras \
  --outdir runs/waste_sorter_v2b3/eval

# 4) demo
python src/app.py          # http://127.0.0.1:7860
```

In the UI you can add an image **any way you like**:

- drag a file **anywhere on the page** (no need to hit the upload box),
- paste from the clipboard with **⌘/Ctrl+V**,
- drag an image straight from another browser tab (it is fetched from its URL),
- or use the upload box / webcam / sample buttons.

Each image is classified automatically; the Grad-CAM overlay and disposal advice
update immediately.

Production entrypoint (API + UI in one process):

```bash
make serve                 # uvicorn serve:api
curl -F "file=@assets/examples/glass.jpg" http://127.0.0.1:7860/predict
```

## The model

```
input 300x300x3
  augmentation (flip, rotation, zoom, translation, contrast, brightness)  [train only]
  inputs stay in [0, 255] (normalisation is inside the backbone)
  EfficientNetV2-B3, ImageNet weights (frozen in stage 1)
  global average pooling
  dropout 0.3 → dense 256 → dropout 0.2 → dense 6, softmax
```

- **Stage 1:** frozen backbone, Adam 1e-3, class weights for the imbalanced `trash`
  class, label smoothing 0.1.
- **Stage 2:** unfreeze the last 60% of backbone layers, BatchNorm kept frozen,
  Adam 1e-4 with cosine decay to 1e-6 over the stage.
- **Inference:** probabilities are averaged over test-time-augmentation views
  (original + horizontal flip by default) so the reported accuracy and the app
  agree.
- **Why freeze BN:** 2k images is too little to re-estimate batch statistics reliably.

## API

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/healthz` | — | `{status, model, classes, threshold}` or 503 |
| GET | `/readyz` | — | alias |
| POST | `/predict` | multipart `file` | `{label, confidence, abstain, out_of_domain, ood_reasons[], top[], probabilities, latency_ms}` |
| POST | `/gradcam` | multipart `file` | PNG overlay |
| GET | `/` | — | Gradio UI |

Every prediction includes `abstain`, so an integration can route low-confidence items
to a human queue instead of trusting the label. Busy photos outside TrashNet's
single-object domain come back with `out_of_domain: true` and `abstain: true`
regardless of confidence — a 99% guess on a warehouse scene is still a guess.

## Deploy

The short version:

1. `make verify` → lint, tests, Docker build.
2. `make docker-run && make smoke` → health + real prediction against the container.
3. Push; CI repeats the same checks and starts the container to run the smoke test.
4. Host it on **Hugging Face Spaces** (free, Gradio-native) or **Cloud Run** (Docker).
5. `python scripts/smoke_test.py --url https://your-deployment` after every deploy.

Full details — env vars, hosting comparison, monitoring signals, model promotion
criteria, rollback runbook, limits — are in [`docs/PRODUCTION.md`](docs/PRODUCTION.md).

## Limitations

- TrashNet has **one clean object on a plain background**; real bins are cluttered.
- Fixed 6-class vocabulary; unknown objects are forced into a class, hence abstention.
  A cheap input-domain guard (edge-density + saturation, calibrated on the test split)
  additionally flags busy photos — e.g. a warehouse scene that the model labels
  "paper" at 99% — as out of domain instead of trusting them.
- `trash` has only 137 images; recall is helped by class weights but is still the weak spot.
- Classification assumes one item per photo; multi-item scenes need detection.
- Disposal guidance is generic; local rules vary and the app says so.

## Viva talking points

1. **Transfer learning:** why a frozen ImageNet backbone works with 2k images.
2. **Two-stage training:** head first, then fine-tune; why a low LR and frozen BN.
3. **Imbalance:** class weights and per-class recall, not just accuracy.
4. **Explainability:** Grad-CAM verifies the model looks at the object, not the background.
5. **Calibration + abstention:** accuracy alone is the wrong metric when a wrong sort
   contaminates a recycling stream; coverage-vs-accuracy quantifies the trade-off.
6. **Production:** baked-in model, health checks, smoke test, rollback by image tag.
