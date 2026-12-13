#!/usr/bin/env bash
# Train all three demos sequentially and print where the artifacts landed.
set -euo pipefail

cd "$(dirname "$0")"
PY=.venv/bin/python

"$PY" src/cnn_mnist.py --epochs 8
"$PY" src/autoencoder.py --epochs 10
"$PY" src/dcgan_mnist.py --epochs 30

echo "Done. See runs/ for checkpoints, plots and metrics."
