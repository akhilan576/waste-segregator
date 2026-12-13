# SIC AI — Chapter 9: Deep Learning demos (TensorFlow / Keras)

Runnable code for the three practical sections of *Chapter 9 — Various Deep
Learning Topics*, plus the environment to build the final "pretrained model"
project on top.

| Script | Chapter section | What it does |
|---|---|---|
| `src/cnn_mnist.py` | 1.4 Building a CNN with TensorFlow | Trains the chapter's 2-conv-layer CNN on MNIST, saves model, curves, confusion matrix, sample predictions |
| `src/autoencoder.py` | 3.1 AutoEncoder | Convolutional autoencoder (latent dim 32), reconstruction grid + latent-space PCA plot |
| `src/dcgan_mnist.py` | 3.2 / 3.3 GAN | DCGAN that generates new MNIST digits, sample grid every epoch, loss curves |
| `src/predict.py` | — | Classifies your own digit image with the trained CNN |

## Environment

- Python 3.13 (arm64), TensorFlow **2.22** (bundles Keras 3)
- Apple M3: TensorFlow 2.22 has no `tensorflow-metal` wheel for Python 3.13, so
  training runs on CPU. That is plenty for MNIST-sized experiments; each CNN
  epoch takes ~10–15 s.

```bash
cd ~/sic-ai-ch9
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
# 1) CNN (the main exercise) — ~8 epochs gives ~99% test accuracy
.venv/bin/python src/cnn_mnist.py --epochs 8

# 2) Autoencoder
.venv/bin/python src/autoencoder.py --epochs 10

# 3) DCGAN (30 epochs ≈ 5–8 min on CPU; samples get recognisable around 15)
.venv/bin/python src/dcgan_mnist.py --epochs 30

# 4) Classify your own image
.venv/bin/python src/predict.py my_digit.png
```

## Outputs

Everything lands in `runs/<experiment>/`:

```
runs/cnn_mnist/
  cnn_mnist.keras        best checkpoint (monitored on val_accuracy)
  training_curves.png    loss + accuracy, train vs validation
  confusion_matrix.png   per-digit errors on the 10k test set
  sample_predictions.png 10 test images with predictions
  metrics.json           test loss/accuracy
runs/autoencoder/
  autoencoder.keras, reconstructions.png, latent_space.png, loss_curve.png
runs/dcgan_mnist/
  generator.keras, epoch_XXX.png, final_samples.png, loss_curve.png
```

## Network (CNN, section 1.4)

```
input 28x28x1
  Conv2D 5x5, 32 filters, padding=same, ReLU   -> 28x28x32
  MaxPool2D 2x2                                -> 14x14x32
  Conv2D 5x5, 64 filters, padding=same, ReLU   -> 14x14x64
  MaxPool2D 2x2                                ->  7x7x64
  Flatten -> Dense 1024, ReLU
  Dropout 0.5
  Dense 10, softmax
loss = SparseCategoricalCrossentropy (integer labels)
```

## Final project — Waste Segregation Assistant

The assignment's **pretrained-model** deliverable is complete in
[`waste-sorter/`](waste-sorter/): EfficientNetV2-B3 (ImageNet) fine-tuned on
TrashNet for 6-class waste sorting, served as a Gradio UI **and** a FastAPI
JSON API, with Grad-CAM explainability, confidence-based abstention, test-time
augmentation, a Docker image, CI, and a production runbook.

| | |
|---|---|
| Test accuracy | **95.7%** (macro F1 0.948, 2-view TTA) |
| Selective accuracy | **97.8%** at 90.3% coverage (0.60 threshold) |
| Artifact | `waste-sorter/model/model.keras` + `model_card.md` |
| Run the demo | `cd waste-sorter && ../.venv/bin/python src/app.py` |
| Production | `cd waste-sorter && make serve` |

See [`waste-sorter/README.md`](waste-sorter/README.md) for method, results and
the full evaluation, and [`waste-sorter/docs/PRODUCTION.md`](waste-sorter/docs/PRODUCTION.md)
for deployment, monitoring and rollback.

## Notes

- Reproducibility: every script calls `tf.keras.utils.set_random_seed(42)`.
  Exact accuracy will still vary slightly between runs (GPU/CPU kernels, Adam).
- The GAN uses `BinaryCrossentropy(from_logits=True)` and swaps the real/fake
  labels for the generator, as described in section 3.2.
- The transfer-learning utilities (plotting, confusion matrix, class weights)
  from `cnn_mnist.py` are reused by `waste-sorter/src/train.py` and
  `evaluate.py`.
