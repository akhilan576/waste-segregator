"""Unit 1 exercise: a deep CNN on MNIST, built with the TensorFlow/Keras Sequential API.

This mirrors the network structure from Chapter 9, section 1.4:

    input            [batch x 28 x 28 x 1]
    conv 5x5 x32     [batch x 28 x 28 x 32]   padding="same"
    maxpool 2x2      [batch x 14 x 14 x 32]
    conv 5x5 x64     [batch x 14 x 14 x 64]   padding="same"
    maxpool 2x2      [batch x  7 x  7 x 64]
    flatten -> dense 1024
    dropout
    dense 10 + softmax

Loss: SparseCategoricalCrossentropy (labels are integers, not one-hot).

Run:
    python src/cnn_mnist.py --epochs 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42


def load_data(val_size: int = 5000):
    """Load MNIST and split the 60k training set into train/validation."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32")[..., None] / 255.0
    x_test = x_test.astype("float32")[..., None] / 255.0

    x_val, y_val = x_train[-val_size:], y_train[-val_size:]
    x_train, y_train = x_train[:-val_size], y_train[:-val_size]
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_model() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, kernel_size=5, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(pool_size=2),
            tf.keras.layers.Conv2D(64, kernel_size=5, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1024, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="mnist_cnn",
    )


def plot_history(history: tf.keras.callbacks.History, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="sparse categorical CE")
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validation")
    axes[1].set(title="Accuracy", xlabel="epoch", ylabel="accuracy")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(title="Confusion matrix (test set)", xlabel="predicted", ylabel="true")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_predictions(model, x_test, y_test, out: Path, n: int = 10) -> None:
    probs = model.predict(x_test[:n], verbose=0)
    preds = probs.argmax(axis=1)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for ax, img, true, pred, p in zip(axes.flat, x_test[:n], y_test[:n], preds, probs):
        ax.imshow(img[..., 0], cmap="gray")
        ok = true == pred
        ax.set_title(f"true {true} / pred {pred} ({p[pred]:.0%})",
                     color="green" if ok else "crimson", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "sample_predictions.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--outdir", type=Path, default=Path("runs/cnn_mnist"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data()
    print(f"train {x_train.shape}  val {x_val.shape}  test {x_test.shape}")

    model = build_model()
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(out / "cnn_mnist.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            )
        ],
        verbose=2,
    )

    best = tf.keras.models.load_model(out / "cnn_mnist.keras")
    test_loss, test_acc = best.evaluate(x_test, y_test, verbose=0)
    print(f"\ntest loss {test_loss:.4f}   test accuracy {test_acc:.4f}")

    y_pred = best.predict(x_test, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred)
    print(classification_report(y_test, y_pred, digits=4))

    plot_history(history, out)
    plot_confusion(cm, out)
    plot_predictions(best, x_test, y_test, out)

    (out / "metrics.json").write_text(
        json.dumps(
            {
                "test_loss": float(test_loss),
                "test_accuracy": float(test_acc),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": SEED,
            },
            indent=2,
        )
    )
    print(f"\nArtifacts written to {out.resolve()}")


if __name__ == "__main__":
    main()
