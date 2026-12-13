"""Unit 3 exercise (b): a DCGAN that generates non-existent MNIST digits.

The chapter's GAN exercise is implemented here in the same shape:

    generator(z)      -> fake image
    discriminator(x)  -> scalar logit  (real vs fake)
    d_logits_real     = discriminator(real images)         label 1
    d_logits_fake     = discriminator(generator(z), trainable=False)  label 0

Both networks use binary cross-entropy *with logits*, which is the numerically
stable form emphasised in section 1.3 of the chapter.

Run:
    python src/dcgan_mnist.py --epochs 30
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

SEED = 42
NOISE_DIM = 100
CROSS_ENTROPY = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def load_data(batch_size: int) -> tf.data.Dataset:
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32")[..., None] - 127.5) / 127.5  # -> [-1, 1]
    return (
        tf.data.Dataset.from_tensor_slices(x_train)
        .shuffle(60_000, seed=SEED)
        .batch(batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )


def build_generator() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(NOISE_DIM,)),
            tf.keras.layers.Dense(7 * 7 * 128, use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Reshape((7, 7, 128)),
            tf.keras.layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh"),
        ],
        name="generator",
    )


def build_discriminator() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(64, 5, strides=2, padding="same"),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(128, 5, strides=2, padding="same"),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1),  # logit, no sigmoid
        ],
        name="discriminator",
    )


def save_grid(images, path: Path, n: int = 16) -> None:
    """images are in [-1, 1]; save a 4x4 grid."""
    images = (images[:n] + 1.0) / 2.0
    fig, axes = plt.subplots(4, 4, figsize=(4, 4))
    for ax, img in zip(axes.flat, images):
        ax.imshow(img[..., 0], cmap="gray")
        ax.axis("off")
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--outdir", type=Path, default=Path("runs/dcgan_mnist"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    dataset = load_data(args.batch_size)
    generator = build_generator()
    discriminator = build_discriminator()
    generator.summary()

    g_opt = tf.keras.optimizers.Adam(args.lr, beta_1=0.5)
    d_opt = tf.keras.optimizers.Adam(args.lr, beta_1=0.5)

    seed_noise = tf.random.normal([16, NOISE_DIM])
    g_losses, d_losses = [], []

    @tf.function
    def train_step(real_images):
        noise = tf.random.normal([tf.shape(real_images)[0], NOISE_DIM])

        # ---- discriminator: real images should be 1, fakes 0 ----
        with tf.GradientTape() as tape:
            fake_images = generator(noise, training=True)
            d_logits_real = discriminator(real_images, training=True)
            d_logits_fake = discriminator(fake_images, training=True)
            d_loss = CROSS_ENTROPY(tf.ones_like(d_logits_real), d_logits_real) + CROSS_ENTROPY(
                tf.zeros_like(d_logits_fake), d_logits_fake
            )
        d_opt.apply_gradients(zip(tape.gradient(d_loss, discriminator.trainable_variables),
                                  discriminator.trainable_variables))

        # ---- generator: fool the discriminator (its output should be 1) ----
        with tf.GradientTape() as tape:
            fake_images = generator(noise, training=True)
            d_logits_fake = discriminator(fake_images, training=False)
            g_loss = CROSS_ENTROPY(tf.ones_like(d_logits_fake), d_logits_fake)
        g_opt.apply_gradients(zip(tape.gradient(g_loss, generator.trainable_variables),
                                  generator.trainable_variables))
        return d_loss, g_loss

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        for real_images in dataset:
            d_loss, g_loss = train_step(real_images)
        g_losses.append(float(g_loss))
        d_losses.append(float(d_loss))

        save_grid(generator(seed_noise, training=False), out / f"epoch_{epoch:03d}.png")
        print(f"epoch {epoch:3d}  d_loss {float(d_loss):.4f}  g_loss {float(g_loss):.4f}"
              f"  ({time.time() - start:.1f}s)")

    generator.save(out / "generator.keras")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(d_losses, label="discriminator")
    ax.plot(g_losses, label="generator")
    ax.set(title="GAN loss", xlabel="epoch", ylabel="binary cross-entropy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=150)
    plt.close(fig)

    save_grid(generator(seed_noise, training=False), out / "final_samples.png")
    print(f"Artifacts written to {out.resolve()}")


if __name__ == "__main__":
    main()
