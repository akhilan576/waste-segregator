---
title: Waste Segregation Assistant
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: src/app.py
pinned: false
license: mit
short_description: Pretrained CNN sorts waste and explains its decision
---

# ♻️ Waste Segregation Assistant

Upload a photo of a discarded item. An EfficientNetV2-B3 backbone pretrained on
ImageNet, fine-tuned on TrashNet at 300x300, predicts the waste category, shows
**where it looked** (Grad-CAM), and prints disposal instructions. Low-confidence
predictions — and photos that look nothing like the training data — are flagged
for a human instead of being guessed.

- **Model:** EfficientNetV2-B3 (ImageNet) + fine-tuned head, 6 classes, 300x300 input
- **Inference:** test-time augmentation (original + horizontal flip)
- **Data:** TrashNet — 2,527 images (cardboard, glass, metal, paper, plastic, trash)
- **Explainability:** Grad-CAM overlay
- **Abstention:** predictions under the confidence threshold are marked "needs review"

Source layout:

```
src/app.py        Gradio UI (entrypoint for this Space)
src/serve.py      FastAPI + Gradio (used by the Docker/production image)
model/model.keras trained checkpoint
assets/examples/  sample images
```

> This is a demo and educational tool. Recycling rules vary by city — always follow
> your municipality's guidance. Full methodology, evaluation and production plan are
> in the repository README and `docs/PRODUCTION.md`.
