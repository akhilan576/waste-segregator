# Model card — Waste Segregation Assistant

| | |
|---|---|
| Artifact | `model/model.keras` |
| SHA-256 | `1548b35ac6d1021e92d983111b143c6beefa6380f66c8f5f755d5c1426555141` |
| Size | 54.8 MB |
| Promoted | 2026-12-13 |
| Backbone | efficientnetv2b3 (ImageNet weights) |
| Training | 12 frozen epochs + 5 fine-tune epochs (of 12 + 30 planned) |
| Data | TrashNet, 2,527 images, 6 classes (MIT licence) |
| Input | RGB 300×300, values in [0, 255] (normalisation is inside the backbone) |
| Inference | 2 test-time-augmentation view(s), averaged |
| Output | 6 class probabilities; `abstain` if max confidence < 0.60 |

> **Training note.** Stage 2 stopped at epoch 5 of 30: ReduceLROnPlateau tried to overwrite the cosine schedule's learning rate and raised. The best checkpoint (stage-2 epoch 4, val 0.9681) is the promoted model; the callback conflict is fixed and stage 2 now runs plateau-free.

## Test-set performance

| Metric | Value |
|---|---|
| Accuracy | 0.9572 |
| Macro F1 | 0.9483 |
| Weighted F1 | 0.9575 |
| Calibration ECE | 0.1282 |
| Accuracy on accepted images at threshold | 0.9784 |
| Coverage at threshold | 0.9027 |

### Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cardboard | 0.976 | 0.976 | 0.976 | 41 |
| glass | 0.960 | 0.941 | 0.950 | 51 |
| metal | 0.952 | 0.976 | 0.964 | 41 |
| paper | 0.967 | 0.967 | 0.967 | 60 |
| plastic | 0.979 | 0.939 | 0.958 | 49 |
| trash | 0.824 | 0.933 | 0.875 | 15 |

## Intended use

Educational demo and decision support for sorting a **single** discarded item from a
photo. The abstention flag is part of the contract: low-confidence predictions are
meant to be routed to a human.

## Out-of-scope / limitations

- Not a compliance or safety tool; recycling rules vary by municipality.
- TrashNet is clean, single-object imagery; real bins are cluttered and occluded.
- Fixed six-class vocabulary — unknown objects are forced into a class or abstained.
- No detection: one item per image.
- `trash` is under-represented in training (137 images); its recall is the weakest.

## Reproduction

See the repository README. Seeds are fixed (`SEED=42`); exact metrics can vary
slightly with hardware and TensorFlow version.
