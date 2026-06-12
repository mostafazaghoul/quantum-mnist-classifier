# QCNN — Quantum Convolutional Neural Network for MNIST

A hybrid quantum-classical neural network that classifies handwritten digits
(0 vs 1) from MNIST, using a real simulated quantum circuit as the core
computational layer. Built with [PennyLane](https://pennylane.ai/) for the
quantum circuit and [PyTorch](https://pytorch.org/) for the classical layers
and training.

**Result: 100% accuracy on a held-out test set of 256 images.**

## What is this, in plain terms?

A normal neural network passes numbers through layers of weighted sums to
make a prediction. This project replaces one of those layers with a
**quantum circuit**: the image data is encoded into the rotation angles of
4 simulated qubits, the qubits are entangled and rotated by *trainable*
quantum gates, and a measurement of the first qubit produces the number the
rest of the network uses to decide "is this a 0 or a 1?".

The key idea is that the quantum gates have trainable parameters, just like
the weights in a classical layer — so the whole hybrid model (classical
layers *and* quantum gates) is trained end-to-end with ordinary
backpropagation and the Adam optimizer.

## Architecture

```
Input image (8x8 pixels, flattened to 64 values)
        │
        ▼
Classical pre-processing:  Linear(64 → 4)
        │   compresses the image to 4 features
        ▼
Scaled tanh — bounds features to [-π, π] so they are valid rotation angles
        │
        ▼
┌─────────────── Quantum circuit (4 qubits) ───────────────┐
│  1. Angle embedding: each feature → RY rotation on a qubit │
│  2. 2 variational layers:                                  │
│       • trainable RY rotation on every qubit               │
│       • ring of CNOT gates to entangle neighboring qubits  │
│  3. Measure ⟨Pauli-Z⟩ on qubit 0  →  one value in [-1, 1]  │
└────────────────────────────────────────────────────────────┘
        │
        ▼
Classical post-processing:  Linear(1 → 1) → sigmoid
        │
        ▼
Probability that the digit is a 1
```

The full model has **270 trainable parameters** — 262 classical and just
8 quantum (one rotation angle per qubit per variational layer).

## Results

| Metric | Value |
|---|---|
| Test accuracy | **100%** (256/256) |
| Training samples | 512 (256 per class) |
| Test samples | 256 (128 per class) |
| Epochs | 15 |

| Loss curve | Confusion matrix |
|---|---|
| ![Loss curve](results/loss_curve.png) | ![Confusion matrix](results/confusion_matrix.png) |

Sample predictions on test images (green = correct):

![Sample predictions](results/predictions.png)

## Project structure

```
QML/
├── main.py              # Entry point — trains and evaluates in one run
├── qcnn/
│   ├── dataset.py       # MNIST loading, 0/1 filtering, 8x8 downsampling
│   ├── circuit.py       # The 4-qubit PennyLane quantum circuit
│   ├── model.py         # Hybrid PyTorch model wrapping the circuit
│   ├── train.py         # Training loop + loss curve
│   └── evaluate.py      # Test metrics + prediction/confusion figures
├── results/             # Generated figures
├── models/              # Saved model weights (generated, not committed)
└── requirements.txt
```

## Getting started

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate (downloads MNIST automatically on first run)
python main.py
```

Each module can also be run on its own:

```bash
python -m qcnn.dataset    # sanity-check the data pipeline
python -m qcnn.circuit    # test the circuit and print its diagram
python -m qcnn.model      # test a forward pass through the hybrid model
python -m qcnn.train      # train and save weights + loss curve
python -m qcnn.evaluate   # evaluate saved weights and generate figures
```

Training takes about a minute on a laptop CPU — the quantum circuit is
simulated, and 4 qubits is small enough to be fast.

## Design notes

- **Why 8x8 images?** A 4-qubit circuit can only embed 4 numbers, so a
  classical layer compresses the image first. Downsampling MNIST from
  28x28 to 8x8 keeps that compression layer small while the digits remain
  clearly recognizable.
- **Why measure only one qubit?** Binary classification needs a single
  output. The CNOT entangling gates let information from all 4 qubits
  influence the measurement on qubit 0.
- **Why a simulator?** `default.qubit` supports native PyTorch
  backpropagation, so gradients flow straight through the quantum
  simulation. The same circuit could run on real quantum hardware by
  swapping the PennyLane device.

## Tech stack

PennyLane · PyTorch · torchvision · NumPy · Matplotlib
