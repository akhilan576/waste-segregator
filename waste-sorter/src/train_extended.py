"""Train an extended 9-class head on frozen EfficientNetV2-B3 features.

Why a head and not a fine-tune: this machine has no GPU, and the checkpoint is
already a frozen feature extractor for 2k TrashNet images. Extracting 1536-d
features once (~4 min for 7k images) and training a linear softmax on top is
minutes, versus hours for fine-tuning B3 over two datasets. The features are
the expensive part and they are already paid for.

Data: TrashNet (studio, single object) + RealWaste (real photos, 9 classes).
Both are held out 10% *per dataset*, so the report can say how the head does in
each domain instead of hiding a domain shift inside one accuracy number.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from config import EXTENDED_CLASSES, IMG_SIZE, ROOT, SEED  # noqa: E402

# Extended vocabulary. The six TrashNet materials keep their names so the UI and
# instructions.INFO tables apply unchanged; the three new ones are RealWaste's.
CLASSES = EXTENDED_CLASSES

# RealWaste folder -> our label.
REALWASTE_MAP = {
    "cardboard": "cardboard",
    "food organics": "organic",
    "glass": "glass",
    "metal": "metal",
    "miscellaneous trash": "trash",
    "paper": "paper",
    "plastic": "plastic",
    "textile trash": "textile",
    "vegetation": "garden",
}

MODEL = ROOT / "model" / "model.keras"
HEAD_OUT = ROOT / "model" / "extended_head.keras"
RUNS = ROOT / "runs" / "extended"


def collect(root: Path, mapping: dict[str, str]) -> list[tuple[Path, str]]:
    """(path, label) pairs, matching the class folders case-insensitively."""
    items: list[tuple[Path, str]] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        label = mapping.get(folder.name.lower().replace("_", " "))
        if label is None:
            print(f"  skipping unmapped folder {folder.name!r}")
            continue
        for path in folder.iterdir():
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                items.append((path, label))
    return items


def split(items: list[tuple[Path, str]], fractions=(0.8, 0.1, 0.1)):
    """Stratified split per class, deterministic."""
    rng = random.Random(SEED)
    by_label: dict[str, list] = {}
    for item in items:
        by_label.setdefault(item[1], []).append(item)
    train, val, test = [], [], []
    for label, group in sorted(by_label.items()):
        group = sorted(group)
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * fractions[0])
        n_val = int(n * fractions[1])
        train += group[:n_train]
        val += group[n_train:n_train + n_val]
        test += group[n_train + n_val:]
    return train, val, test


def load_batch(paths: list[Path]) -> np.ndarray:
    batch = np.zeros((len(paths), *IMG_SIZE, 3), dtype="float32")
    for i, path in enumerate(paths):
        with Image.open(path) as img:
            batch[i] = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")
    return batch


def extract(feature_model, items: list[tuple[Path, str]], batch_size: int = 32):
    """Frozen features for every image, plus labels.

    The forward pass is wrapped in `tf.function`: in eager mode Keras dispatches
    ~400 layers from Python per batch and the whole extraction becomes 10x
    slower than the arithmetic it is doing. Tracing removes that overhead.
    """
    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def run(batch):
        return feature_model(batch, training=False), feature_model(batch[:, :, ::-1], training=False)

    feats, labels = [], []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        batch = load_batch([p for p, _ in chunk])
        # Pad a short final batch so the traced graph keeps one shape.
        if len(batch) < batch_size:
            batch = np.concatenate(
                [batch, np.zeros((batch_size - len(batch), *IMG_SIZE, 3), dtype="float32")]
            )
        forward, flipped = run(tf.constant(batch))
        forward, flipped = forward.numpy(), flipped.numpy()
        # Horizontal flip averaged in: the head then learns flip-invariant
        # features, which is the TTA the app applies at inference.
        feats.append(((forward + flipped) / 2.0)[:len(chunk)])
        labels += [label for _, label in chunk]
        done = min(start + batch_size, len(items))
        print(f"\r  {done}/{len(items)} images", end="", flush=True)
    print()
    return np.concatenate(feats), np.array(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    args = ap.parse_args()

    keras.utils.set_random_seed(SEED)

    trashnet_dir = ROOT / "data" / "raw" / "trashnet" / "dataset-resized"
    realwaste_dir = ROOT / "data" / "raw" / "realwaste" / "RealWaste"
    if not realwaste_dir.exists():
        # The UCI zip sometimes nests one extra directory.
        candidates = list((ROOT / "data" / "raw" / "realwaste").glob("**/Cardboard"))
        if candidates:
            realwaste_dir = candidates[0].parent

    print("collecting images")
    trashnet = collect(trashnet_dir, {c: c for c in CLASSES})
    realwaste = collect(realwaste_dir, REALWASTE_MAP)
    print(f"  TrashNet  {len(trashnet):5d}  {dict(Counter(label for _, label in trashnet))}")
    print(f"  RealWaste {len(realwaste):5d}  {dict(Counter(label for _, label in realwaste))}")

    sets = {}
    for name, items in (("trashnet", trashnet), ("realwaste", realwaste)):
        tr, va, te = split(items)
        sets[name] = (tr, va, te)
        print(f"  {name}: train {len(tr)} val {len(va)} test {len(te)}")

    train_items = sets["trashnet"][0] + sets["realwaste"][0]
    val_items = sets["trashnet"][1] + sets["realwaste"][1]

    base = keras.models.load_model(MODEL, compile=False)
    feature_model = keras.Model(base.input, base.get_layer("gap").output, name="features")

    print("extracting train features")
    x_train, y_train = extract(feature_model, train_items, args.batch_size)
    print("extracting val features")
    x_val, y_val = extract(feature_model, val_items, args.batch_size)
    print(f"  train {x_train.shape} val {x_val.shape}")

    index = {name: i for i, name in enumerate(CLASSES)}
    y_train_idx = np.array([index[label] for label in y_train])
    y_val_idx = np.array([index[label] for label in y_val])

    # Class weights: RealWaste and TrashNet disagree about how much of each
    # class there is, and 'trash' is still the smallest bucket.
    counts = Counter(y_train_idx)
    total = sum(counts.values())
    class_weight = {i: total / (len(CLASSES) * counts[i]) for i in counts}
    print("  class weights:", {CLASSES[i]: round(w, 2) for i, w in class_weight.items()})

    head = keras.Sequential([
        keras.layers.Input((x_train.shape[1],), name="features"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(len(CLASSES), activation="softmax", name="extended"),
    ], name="extended_head")
    head.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    RUNS.mkdir(parents=True, exist_ok=True)
    history = head.fit(
        x_train, y_train_idx,
        validation_data=(x_val, y_val_idx),
        epochs=args.epochs, batch_size=256, class_weight=class_weight,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                          restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=4, min_lr=1e-5),
        ],
        verbose=2,
    )
    head.save(HEAD_OUT)

    # --- evaluation, per dataset so a domain shift cannot hide -----------------
    report = {"classes": CLASSES, "datasets": {}}
    for name in ("trashnet", "realwaste"):
        test_items = sets[name][2]
        print(f"extracting {name} test features")
        x_test, y_test = extract(feature_model, test_items, args.batch_size)
        y_test_idx = np.array([index[label] for label in y_test])
        probs = head.predict(x_test, batch_size=256, verbose=0)
        pred = probs.argmax(axis=1)
        acc = float((pred == y_test_idx).mean())
        labels = sorted(set(y_test_idx.tolist()))
        rep = classification_report(
            y_test_idx, pred, labels=labels,
            target_names=[CLASSES[i] for i in labels], output_dict=True, zero_division=0,
        )
        report["datasets"][name] = {
            "n": int(len(y_test_idx)),
            "accuracy": round(acc, 4),
            "per_class": {k: {m: round(v, 4) for m, v in stats.items()}
                          for k, stats in rep.items() if isinstance(stats, dict)},
        }
        print(f"  {name}: accuracy {acc:.4f} on {len(y_test_idx)} images")

        cm = confusion_matrix(y_test_idx, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Greens")
        ax.set_xticks(range(len(labels)), [CLASSES[i] for i in labels], rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), [CLASSES[i] for i in labels])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=8)
        fig.tight_layout()
        fig.savefig(RUNS / f"confusion_{name}.png", dpi=120)
        plt.close(fig)

    (RUNS / "metrics.json").write_text(json.dumps(report, indent=2))
    (ROOT / "model" / "extended_metadata.json").write_text(json.dumps({
        "classes": CLASSES,
        "backbone": "efficientnetv2b3 (frozen, TrashNet checkpoint)",
        "features": "gap, horizontal flip averaged",
        "train_images": int(len(train_items)),
        "val_images": int(len(val_items)),
        "datasets": {k: {"n": v["n"], "accuracy": v["accuracy"]}
                     for k, v in report["datasets"].items()},
        "seed": SEED,
    }, indent=2))

    for key, values in history.history.items():
        print(f"{key}: final {values[-1]:.4f} best {max(values):.4f}")
    print("saved", HEAD_OUT)
    print("report", RUNS / "metrics.json")


if __name__ == "__main__":
    main()
