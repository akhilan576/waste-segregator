"""Unit 3 exercise (a): a convolutional autoencoder on MNIST.

encoder: 28x28x1 -> 14x14x32 -> 7x7x64 -> dense latent z (dim = 32)
decoder: z -> dense 7x7x64 -> 14x14x32 -> 28x28x1 (sigmoid)

The model is trained to reproduce its input, so the loss is plain MSE between
image and reconstruction. After training we plot original vs reconstructed
digits and scatter the 2-D view of the latent space via PCA.

Run:
    python src/autoencoder.py --epochs 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

SEED = 42


def load_data():
    (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32")[..., None] / 255.0
    x_test = x_test.astype("float32")[..., None] / 255.0
    return x_train, x_test


def build_autoencoder(latent_dim: int = 32):
    inputs = tf.keras.layers.Input(shape=(28, 28, 1))

    # ---- encoder ----
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.Flatten()(x)
    latent = tf.keras.layers.Dense(latent_dim, name="latent")(x)

    # ---- decoder ----
    x = tf.keras.layers.Dense(7 * 7 * 64, activation="relu")(latent)
    x = tf.keras.layers.Reshape((7, 7, 64))(x)
    x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    outputs = tf.keras.layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(x)

    autoencoder = tf.keras.Model(inputs, outputs, name="mnist_autoencoder")
    encoder = tf.keras.Model(inputs, latent, name="encoder")
    return autoencoder, encoder


def plot_reconstructions(model, x_test, out: Path, n: int = 8) -> None:
    recon = model.predict(x_test[:n], verbose=0)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    for i in range(n):
        axes[0, i].imshow(x_test[i, ..., 0], cmap="gray")
        axes[0, i].set_title("original", fontsize=9)
        axes[1, i].imshow(recon[i, ..., 0], cmap="gray")
        axes[1, i].set_title("reconstructed", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(out / "reconstructions.png", dpi=150)
    plt.close(fig)


def plot_latent(encoder, x_test, y_test, out: Path) -> None:
    z = encoder.predict(x_test[:5000], verbose=0)
    if z.shape[1] > 2:
        # project latent vectors to 2-D for visualisation only
        z = z - z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        z = z @ vt[:2].T

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(z[:, 0], z[:, 1], c=y_test[:5000], cmap="tab10", s=4, alpha=0.7)
    fig.colorbar(sc, ax=ax, ticks=range(10), label="digit")
    ax.set(title="Latent space (PCA projection)", xlabel="z[0]", ylabel="z[1]")
    fig.tight_layout()
    fig.savefig(out / "latent_space.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--outdir", type=Path, default=Path("runs/autoencoder"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    x_train, x_test = load_data()
    _, y_test = tf.keras.datasets.mnist.load_data()[1]

    autoencoder, encoder = build_autoencoder(args.latent_dim)
    autoencoder.compile(optimizer="adam", loss="mse")
    autoencoder.summary()

    history = autoencoder.fit(
        x_train,
        x_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(out / "autoencoder.keras"),
                monitor="val_loss",
                save_best_only=True,
            )
        ],
    )

    best = tf.keras.models.load_model(out / "autoencoder.keras")
    recon_mse = best.evaluate(x_test, x_test, verbose=0)
    print(f"\ntest reconstruction MSE {recon_mse:.6f}")

    plot_reconstructions(best, x_test, out)
    plot_latent(encoder, x_test, y_test, out)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.history["loss"], label="train")
    ax.plot(history.history["val_loss"], label="validation")
    ax.set(title="Reconstruction loss", xlabel="epoch", ylabel="MSE")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=150)
    plt.close(fig)

    print(f"Artifacts written to {out.resolve()}")


if __name__ == "__main__":
    main()
