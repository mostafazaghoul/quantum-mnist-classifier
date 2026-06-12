# QCNN — A Quantum Neural Network That Reads Handwritten Digits

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-0.45-2196F3)
![Accuracy](https://img.shields.io/badge/test%20accuracy-100%25-brightgreen)

A hybrid quantum-classical neural network that classifies handwritten digits
(0 vs 1) from MNIST — with a real simulated **quantum circuit** as its core
computational layer, trained end-to-end with backpropagation. Includes an
honest head-to-head benchmark against a parameter-matched classical network.

<p align="center">
  <img src="results/predictions.png" alt="Sample predictions" width="800">
</p>

## Highlights

- **A trainable quantum circuit inside a PyTorch model.** Four simulated
  qubits with angle embedding, trainable rotation gates, and CNOT
  entanglement — optimized by Adam right alongside the classical weights.
- **100% test accuracy** on a balanced held-out set of 256 MNIST images.
- **A fair quantum-vs-classical experiment.** The same architecture with the
  quantum layer swapped for a classical one (matched to within 5 parameters),
  trained under identical conditions — because a benchmark without a baseline
  is just a demo.
- **Fully reproducible.** Fixed seeds, pinned dependencies, one command.

## How it works

A normal neural network passes numbers through layers of weighted sums.
This project replaces the middle layer with a quantum circuit: the image is
compressed to 4 features, those features become rotation angles on 4 qubits,
trainable quantum gates rotate and entangle the qubits, and measuring the
first qubit yields the number the network uses to decide *"0 or 1?"*.

The quantum gate angles are trainable parameters, just like classical
weights — so the entire hybrid model trains end-to-end with ordinary
backpropagation.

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
┌─────────────── Quantum circuit (4 qubits) ────────────────┐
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

The quantum circuit, as drawn by PennyLane:

```
0: ─╭AngleEmbedding(M0)──RY(θ)─╭●───────╭X──RY(θ)─╭●───────╭X─┤  <Z>
1: ─├AngleEmbedding(M0)──RY(θ)─╰X─╭●────│───RY(θ)─╰X─╭●────│──┤
2: ─├AngleEmbedding(M0)──RY(θ)────╰X─╭●─│───RY(θ)────╰X─╭●─│──┤
3: ─╰AngleEmbedding(M0)──RY(θ)───────╰X─╰●──RY(θ)───────╰X─╰●─┤
```

The full model has **270 trainable parameters** — 262 classical and just 8
quantum (one rotation angle per qubit per variational layer).

## Results

| Metric | Value |
|---|---|
| Test accuracy | **100%** (256/256, zero misclassifications) |
| Training set | 512 images (256 per class) |
| Test set | 256 images (128 per class) |
| Epochs / optimizer | 15 / Adam, binary cross-entropy loss |

| Training loss | Test confusion matrix |
|:---:|:---:|
| ![Loss curve](results/loss_curve.png) | ![Confusion matrix](results/confusion_matrix.png) |

## Quantum vs classical — an honest benchmark

Does the quantum layer actually *help*? To find out, the same architecture
was trained with the quantum circuit swapped for a tiny classical layer,
under identical conditions: same data, same seed, same optimizer, same
training loop, and a near-identical parameter budget.

| Model | Parameters | Final training loss | Test accuracy |
|---|---:|---:|---:|
| Hybrid QCNN (quantum) | 270 | 0.1285 | **100%** |
| Classical baseline | 265 | 0.0095 | **100%** |

<p align="center">
  <img src="results/comparison.png" alt="Quantum vs classical loss curves" width="700">
</p>

**The honest takeaway:** both models solve this task perfectly, and the
classical baseline converges *faster*. Distinguishing 0 from 1 is easy
enough that quantum computing offers no advantage here — and that is the
expected, well-documented state of quantum machine learning on small
classical datasets today. The value of this project is the engineering:
embedding a differentiable quantum circuit inside a standard deep-learning
training pipeline, and measuring it honestly rather than overclaiming.

## Project structure

```
QML/
├── main.py              # Entry point — trains and evaluates in one run
├── qcnn/
│   ├── dataset.py       # MNIST loading, 0/1 filtering, 8x8 downsampling
│   ├── circuit.py       # The 4-qubit PennyLane quantum circuit
│   ├── model.py         # Hybrid PyTorch model wrapping the circuit
│   ├── baseline.py      # Parameter-matched classical comparison model
│   ├── train.py         # Shared training loop + loss curve
│   ├── evaluate.py      # Test metrics + prediction/confusion figures
│   └── compare.py       # Quantum-vs-classical benchmark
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

# 4. Optional: reproduce the quantum-vs-classical benchmark
python -m qcnn.compare
```

Training takes about a minute on a laptop CPU — the quantum circuit is
simulated, and 4 qubits is small enough to be fast.

Every module is independently runnable for inspection:

```bash
python -m qcnn.dataset    # sanity-check the data pipeline
python -m qcnn.circuit    # test the circuit and print its diagram
python -m qcnn.model      # test a forward pass through the hybrid model
python -m qcnn.baseline   # test the classical comparison model
python -m qcnn.train      # train and save weights + loss curve
python -m qcnn.evaluate   # evaluate saved weights and generate figures
```

## Design decisions

- **Why 8x8 images?** A 4-qubit circuit can only embed 4 numbers, so a
  classical layer compresses the image first. Downsampling MNIST from 28x28
  to 8x8 keeps that compression layer small while the digits remain clearly
  recognizable.
- **Why measure only one qubit?** Binary classification needs one output.
  The CNOT entangling gates let information from all 4 qubits influence the
  measurement on qubit 0.
- **Why bound the angles with tanh?** Rotation angles are periodic:
  unbounded inputs would wrap around and alias, destabilizing training.
  Scaling tanh output to [-π, π] keeps every embedding unambiguous.
- **Why a simulator?** PennyLane's `default.qubit` device supports native
  PyTorch backpropagation, so gradients flow straight through the quantum
  simulation. The same circuit could run on real quantum hardware by
  swapping the device line.
- **Why such a small dataset?** Quantum simulation cost grows quickly, and
  512 balanced training images are plenty for this task. Subset selection is
  seeded, so results are reproducible.

## Tech stack

[PennyLane](https://pennylane.ai/) · [PyTorch](https://pytorch.org/) ·
torchvision · NumPy · Matplotlib
