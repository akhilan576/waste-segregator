"""Full evaluation: accuracy, per-class report, confusion matrix, calibration and
selective prediction (abstention).

Run after training:
    python src/evaluate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from config import ABSTAIN_THRESHOLD, CLASS_NAMES, IMG_SIZE, RUNS_DIR, SPLIT_DIR
from data import load_datasets
from gradcam import explain, prepare_image
from inference import WasteClassifier


def plot_confusion(cm: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        title="Confusion matrix (test set)",
        xlabel="predicted",
        ylabel="true",
        xticks=range(len(CLASS_NAMES)),
        yticks=range(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def selective_prediction(conf: np.ndarray, correct: np.ndarray):
    """Accuracy among predictions the model is confident about, as threshold varies."""
    rows = []
    for t in np.arange(0.30, 0.995, 0.01):
        keep = conf >= t
        if keep.sum() == 0:
            continue
        rows.append(
            {
                "threshold": float(t),
                "coverage": float(keep.mean()),
                "selective_accuracy": float(correct[keep].mean()),
                "auto_sorted": int(keep.sum()),
            }
        )
    return rows


def plot_selective(rows, out: Path) -> None:
    coverage = [r["coverage"] for r in rows]
    acc = [r["selective_accuracy"] for r in rows]

    chosen = min(rows, key=lambda r: abs(r["threshold"] - ABSTAIN_THRESHOLD))
    target = next((r for r in reversed(rows) if r["selective_accuracy"] >= 0.90), None)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverage, acc, marker=".", ms=3)
    ax.scatter([chosen["coverage"]], [chosen["selective_accuracy"]], s=80, color="tab:red",
               zorder=3, label=f"threshold {ABSTAIN_THRESHOLD:.2f} "
                               f"({chosen['selective_accuracy']:.1%} at {chosen['coverage']:.0%} coverage)")
    if target:
        ax.scatter([target["coverage"]], [target["selective_accuracy"]], s=80, color="tab:green",
                   zorder=3, label=f"90% accuracy at {target['coverage']:.0%} coverage")
    ax.set(
        title="Selective prediction: accuracy on confident predictions",
        xlabel="coverage (fraction of images accepted)",
        ylabel="accuracy on accepted images",
    )
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "coverage_accuracy.png", dpi=150)
    plt.close(fig)


def plot_calibration(conf: np.ndarray, correct: np.ndarray, out: Path) -> float:
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(conf, bins) - 1
    idx = np.clip(idx, 0, 9)

    bin_conf, bin_acc, bin_n = [], [], []
    ece = 0.0
    for b in range(10):
        mask = idx == b
        if mask.sum() == 0:
            continue
        c, a = conf[mask].mean(), correct[mask].mean()
        bin_conf.append(c)
        bin_acc.append(a)
        bin_n.append(int(mask.sum()))
        ece += mask.mean() * abs(a - c)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    ax.plot(bin_conf, bin_acc, "o-", label="model")
    ax.set(title=f"Calibration (ECE = {ece:.3f})",
           xlabel="predicted confidence", ylabel="observed accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)
    return float(ece)


def gradcam_grid(model, grad_model, test_ds, out: Path, n: int = 8) -> None:
    images, labels = next(iter(test_ds))
    images, labels = images.numpy(), labels.numpy()

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    for ax, img, label in zip(axes.flat, images[:n], labels[:n]):
        pil = Image.fromarray(img.astype(np.uint8))
        result = explain(model, grad_model, pil, CLASS_NAMES)
        ax.imshow(result["overlay"])
        pred_name, pred_prob = result["top"][0]
        true_name = CLASS_NAMES[int(label)]
        color = "green" if pred_name == true_name else "crimson"
        ax.set_title(f"true: {true_name}\npred: {pred_name} ({pred_prob:.0%})",
                     fontsize=9, color=color)
        ax.axis("off")
    fig.suptitle("Grad-CAM: red = influential pixels", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "gradcam_examples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RUNS_DIR / "model.keras")
    parser.add_argument("--outdir", type=Path, default=RUNS_DIR / "eval")
    parser.add_argument("--tta-views", type=int, default=None,
                        help="test-time-augmentation views (default: config.TTA_VIEWS)")
    args = parser.parse_args()

    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    # Evaluate exactly what the service serves: the classifier's probability
    # path, including test-time augmentation and the input-domain guard's input.
    clf = WasteClassifier(model_path=args.model, warmup=False, tta_views=args.tta_views)
    model = clf.model

    files, labels = [], []
    for index, name in enumerate(CLASS_NAMES):
        for path in sorted((SPLIT_DIR / "test" / name).glob("*")):
            if path.is_file():
                files.append(path)
                labels.append(index)
    y_true = np.array(labels)
    y_prob = np.stack([
        clf.probabilities(prepare_image(Image.open(path).convert("RGB"))) for path in files
    ])
    y_pred = y_prob.argmax(axis=1)
    conf = y_prob.max(axis=1)
    correct = (y_pred == y_true).astype(float)

    loss = float(-np.mean(np.log(y_prob[np.arange(len(y_true)), y_true] + 1e-9)))
    acc = float(correct.mean())
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    (out / "classification_report.txt").write_text(report_text)
    np.savetxt(out / "confusion_matrix.csv", cm, delimiter=",", fmt="%d",
               header=",".join(CLASS_NAMES))

    plot_confusion(cm, out)
    ece = plot_calibration(conf, correct, out)

    rows = selective_prediction(conf, correct)
    plot_selective(rows, out)
    (out / "selective_prediction.csv").write_text(
        "threshold,coverage,selective_accuracy,auto_sorted\n"
        + "\n".join(
            f"{r['threshold']:.2f},{r['coverage']:.4f},{r['selective_accuracy']:.4f},{r['auto_sorted']}"
            for r in rows
        )
    )

    chosen = min(rows, key=lambda r: abs(r["threshold"] - ABSTAIN_THRESHOLD))
    target90 = next((r for r in reversed(rows) if r["selective_accuracy"] >= 0.90), None)

    _, _, test_ds, _ = load_datasets()
    gradcam_grid(model, clf.grad_model, test_ds, out)

    summary = {
        "model": str(args.model),
        "img_size": list(IMG_SIZE),
        "tta_views": clf.tta_views,
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "per_class": {
            name: {
                "precision": float(report_dict[name]["precision"]),
                "recall": float(report_dict[name]["recall"]),
                "f1": float(report_dict[name]["f1-score"]),
                "support": int(report_dict[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "ece": ece,
        "abstain_threshold": ABSTAIN_THRESHOLD,
        "at_threshold": chosen,
        "threshold_for_90pct_accuracy": target90,
        "confusion_matrix": cm.tolist(),
        "gradcam_layer": clf.grad_layer,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(report_text)
    print(f"test accuracy : {acc:.4f}")
    print(f"macro F1      : {summary['macro_f1']:.4f}")
    print(f"ECE           : {ece:.4f}")
    print(f"at threshold {ABSTAIN_THRESHOLD:.2f}: {chosen['selective_accuracy']:.1%} accuracy "
          f"on {chosen['coverage']:.1%} of images")
    if target90:
        print(f"90% accuracy achievable while accepting {target90['coverage']:.1%} of images")
    print(f"\nArtifacts written to {out.resolve()}")


if __name__ == "__main__":
    main()
