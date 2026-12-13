"""Two-stage transfer learning for waste segregation.

Stage 1: freeze the pretrained backbone, train the new head.
Stage 2: unfreeze the top of the backbone and fine-tune at a low learning rate
         with a cosine decay schedule.

Usage:
    python src/train.py --backbone efficientnetv2b3 --epochs-head 12 --epochs-finetune 25

The input resolution comes from config.IMG_SIZE (override with IMG_SIZE=300x300).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import IMG_SIZE, RUNS_DIR, SEED, SPLIT_DIR
from data import class_counts, class_weights, load_datasets
from model import BACKBONES, build_model, compile_model, unfreeze_for_fine_tuning, unfreeze_fraction


def plot_history(head_history: dict, ft_history: dict | None, path: Path) -> None:
    def merged(key):
        values = list(head_history.get(key, []))
        if ft_history:
            values += list(ft_history.get(key, []))
        return values

    loss, val_loss = merged("loss"), merged("val_loss")
    acc, val_acc = merged("accuracy"), merged("val_accuracy")
    epochs = range(1, len(loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, loss, label="train")
    axes[0].plot(epochs, val_loss, label="validation")
    axes[0].set(title="Loss", xlabel="epoch", ylabel="sparse categorical CE")

    axes[1].plot(epochs, acc, label="train")
    axes[1].plot(epochs, val_acc, label="validation")
    axes[1].set(title="Accuracy", xlabel="epoch", ylabel="accuracy")

    if ft_history:
        for ax in axes:
            ax.axvline(len(head_history["loss"]) + 0.5, color="grey", ls="--", lw=1)
        axes[1].annotate("fine-tuning starts", xy=(len(head_history["loss"]) + 0.5, 0.5),
                         xytext=(6, 0), textcoords="offset points", fontsize=8, color="grey")

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cosine_schedule(learning_rate: float, min_lr: float, steps_per_epoch: int, epochs: int):
    """Cosine decay from `learning_rate` down to `min_lr` across the stage."""
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=max(1, steps_per_epoch * epochs),
        alpha=min_lr / learning_rate,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="mobilenetv3", choices=sorted(BACKBONES))
    parser.add_argument("--epochs-head", type=int, default=12)
    parser.add_argument("--epochs-finetune", type=int, default=25)
    parser.add_argument("--fine-tune-layers", type=int, default=100,
                        help="unfreeze the last N backbone layers (ignored if --fine-tune-fraction)")
    parser.add_argument("--fine-tune-fraction", type=float, default=None,
                        help="unfreeze the last fraction of backbone layers, e.g. 0.6")
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--outdir", type=Path, default=RUNS_DIR)
    args = parser.parse_args()

    if not (SPLIT_DIR / "train").exists():
        raise SystemExit("Run `python src/prepare_data.py` first.")

    keras.utils.set_random_seed(SEED)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, class_names = load_datasets(batch_size=args.batch_size)
    weights = class_weights()
    n_train = int(class_counts().sum())
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    print(f"input {IMG_SIZE}, batch {args.batch_size}, {n_train} train images "
          f"({steps_per_epoch} steps/epoch)")
    print("class weights:", {class_names[k]: round(v, 2) for k, v in weights.items()})

    model = build_model(args.backbone)
    compile_model(model, args.lr_head, label_smoothing=args.label_smoothing)
    model.summary()

    def build_callbacks(with_plateau: bool) -> list[keras.callbacks.Callback]:
        callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.ModelCheckpoint(
                str(out / "best.keras"), monitor="val_accuracy", save_best_only=True, verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=args.patience, restore_best_weights=True, verbose=1
            ),
            keras.callbacks.CSVLogger(str(out / "training_log.csv"), append=True),
        ]
        if with_plateau:
            # Stage 1 runs a constant LR, so a plateau cut is safe here.
            # Stage 2's LR is owned by the cosine schedule, and an optimizer
            # built with a schedule refuses `optimizer.learning_rate = ...` --
            # exactly what this callback does. It is what killed the first run.
            callbacks.append(
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
                )
            )
        return callbacks

    print(f"\n=== Stage 1: frozen backbone, {args.epochs_head} epochs, lr {args.lr_head:g} ===")
    start = time.time()
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        class_weight=weights,
        callbacks=build_callbacks(with_plateau=True),
        verbose=2,
    )
    print(f"stage 1 took {time.time() - start:.0f}s")

    ft_history = None
    if args.epochs_finetune > 0:
        if args.fine_tune_fraction is not None:
            n_trainable = unfreeze_fraction(model, args.fine_tune_fraction)
            unfrozen_desc = f"last {args.fine_tune_fraction:.0%}"
        else:
            n_trainable = unfreeze_for_fine_tuning(model, args.fine_tune_layers)
            unfrozen_desc = f"last {args.fine_tune_layers}"

        # Cosine decay instead of a plateau: the schedule knows how long the
        # stage lasts, so the learning rate lands gently instead of being cut
        # mid-flight when the validation loss stalls.
        schedule = cosine_schedule(args.lr_finetune, args.lr_min, steps_per_epoch, args.epochs_finetune)
        compile_model(model, schedule, label_smoothing=args.label_smoothing)
        print(f"\n=== Stage 2: fine-tuning {unfrozen_desc} layers "
              f"({n_trainable} trainable), {args.epochs_finetune} epochs, "
              f"lr {args.lr_finetune:g} -> {args.lr_min:g} cosine ===")

        start = time.time()
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_finetune,
            class_weight=weights,
            callbacks=build_callbacks(with_plateau=False),
            verbose=2,
        )
        print(f"stage 2 took {time.time() - start:.0f}s")

    # Keep the best checkpoint (monitored on validation accuracy). Load without
    # the training-time compile config (cosine schedule), then recompile with a
    # plain float LR so the saved artifact round-trips cleanly.
    best = keras.models.load_model(out / "best.keras", compile=False)
    compile_model(best, args.lr_finetune, label_smoothing=args.label_smoothing)
    val_loss, val_acc = best.evaluate(val_ds, verbose=0)
    test_loss, test_acc = best.evaluate(test_ds, verbose=0)
    print(f"\nvalidation: loss {val_loss:.4f}  accuracy {val_acc:.4f}")
    print(f"test:       loss {test_loss:.4f}  accuracy {test_acc:.4f}  (quick check, "
          f"run src/evaluate.py for the full report)")

    # Export without a compile config: the deployable artifact is an inference
    # graph, and shipping Adam's moment vectors would roughly triple the file size
    # for no gain. `best.keras` keeps the full training state.
    export = keras.models.load_model(out / "best.keras", compile=False)
    export.save(out / "model.keras")
    print(f"deployable export: {(out / 'model.keras').stat().st_size / 1e6:.1f} MB")

    plot_history(head_history.history, ft_history.history if ft_history else None,
                 out / "training_curves.png")

    metadata = {
        "backbone": args.backbone,
        "img_size": list(IMG_SIZE),
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune,
        "fine_tune_layers": args.fine_tune_layers,
        "fine_tune_fraction": args.fine_tune_fraction,
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune,
        "lr_min": args.lr_min,
        "label_smoothing": args.label_smoothing,
        "batch_size": args.batch_size,
        "seed": SEED,
        "class_names": class_names,
        "class_weights": {class_names[k]: v for k, v in weights.items()},
        "best_val_accuracy": float(val_acc),
        "test_accuracy_quick": float(test_acc),
        "history_head": {k: [float(v) for v in vals] for k, vals in head_history.history.items()},
        "history_finetune": (
            {k: [float(v) for v in vals] for k, vals in ft_history.history.items()}
            if ft_history
            else None
        ),
    }
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model and artifacts to {out.resolve()}")


if __name__ == "__main__":
    main()
