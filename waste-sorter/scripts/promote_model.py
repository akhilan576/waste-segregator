"""Promote an evaluated checkpoint into the deployable model/ directory.

Copies the checkpoint, records its hash and writes a model card from the
evaluation metrics. This is the artifact the Docker image and Spaces app bake in.

Usage:
    python scripts/promote_model.py \
        --checkpoint runs/waste_sorter/model.keras \
        --metrics runs/waste_sorter/eval/metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/waste_sorter/model.keras")
    parser.add_argument("--metrics", type=Path, default=ROOT / "runs/waste_sorter/eval/metrics.json")
    parser.add_argument("--training-metadata", type=Path,
                        default=ROOT / "runs/waste_sorter/training_metadata.json")
    parser.add_argument("--outdir", type=Path, default=ROOT / "model")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    metrics = json.loads(args.metrics.read_text()) if args.metrics.exists() else {}
    metadata = (
        json.loads(args.training_metadata.read_text()) if args.training_metadata.exists() else {}
    )

    args.outdir.mkdir(parents=True, exist_ok=True)
    target = args.outdir / "model.keras"
    shutil.copy2(args.checkpoint, target)
    digest = sha256(target)

    per_class = metrics.get("per_class", {})
    rows = "\n".join(
        f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
        for name, v in per_class.items()
    )
    img_size = metrics.get("img_size") or metadata.get("img_size") or [224, 224]
    tta_views = metrics.get("tta_views", 1)
    notes = metadata.get("training_notes")
    notes_block = f"\n> **Training note.** {notes}\n" if notes else ""

    head_done = metadata.get("epochs_head_completed", metadata.get("epochs_head", "?"))
    ft_done = metadata.get("epochs_finetune_completed", metadata.get("epochs_finetune", "?"))
    head_planned = metadata.get("epochs_head", head_done)
    ft_planned = metadata.get("epochs_finetune", ft_done)
    training = f"{head_done} frozen epochs + {ft_done} fine-tune epochs"
    if (head_done, ft_done) != (head_planned, ft_planned):
        training += f" (of {head_planned} + {ft_planned} planned)"

    card = f"""# Model card — Waste Segregation Assistant

| | |
|---|---|
| Artifact | `model/model.keras` |
| SHA-256 | `{digest}` |
| Size | {target.stat().st_size / 1e6:.1f} MB |
| Promoted | {date.today().isoformat()} |
| Backbone | {metadata.get('backbone', 'mobilenetv3')} (ImageNet weights) |
| Training | {training} |
| Data | TrashNet, 2,527 images, 6 classes (MIT licence) |
| Input | RGB {img_size[0]}×{img_size[1]}, values in [0, 255] (normalisation is inside the backbone) |
| Inference | {tta_views} test-time-augmentation view(s), averaged |
| Output | 6 class probabilities; `abstain` if max confidence < {metrics.get('abstain_threshold', 0.6):.2f} |
{notes_block}
## Test-set performance

| Metric | Value |
|---|---|
| Accuracy | {metrics.get('test_accuracy', float('nan')):.4f} |
| Macro F1 | {metrics.get('macro_f1', float('nan')):.4f} |
| Weighted F1 | {metrics.get('weighted_f1', float('nan')):.4f} |
| Calibration ECE | {metrics.get('ece', float('nan')):.4f} |
| Accuracy on accepted images at threshold | {metrics.get('at_threshold', {}).get('selective_accuracy', float('nan')):.4f} |
| Coverage at threshold | {metrics.get('at_threshold', {}).get('coverage', float('nan')):.4f} |

### Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{rows}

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
"""
    (args.outdir / "model_card.md").write_text(card)
    (args.outdir / "model_metadata.json").write_text(
        json.dumps(
            {
                "sha256": digest,
                "size_bytes": target.stat().st_size,
                "promoted": date.today().isoformat(),
                "backbone": metadata.get("backbone"),
                "img_size": list(img_size),
                "tta_views": tta_views,
                "class_names": metrics.get("per_class", {}).keys() and list(metrics["per_class"]),
                "test_accuracy": metrics.get("test_accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "abstain_threshold": metrics.get("abstain_threshold"),
            },
            indent=2,
        )
    )
    print(f"promoted {args.checkpoint} -> {target}")
    print(f"sha256 {digest}")
    print(f"card   {args.outdir / 'model_card.md'}")


if __name__ == "__main__":
    main()
