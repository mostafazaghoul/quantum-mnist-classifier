"""QCNN: a hybrid quantum-classical network for binary MNIST classification.

This package contains the full pipeline for training a Quantum Convolutional
Neural Network on MNIST digits 0 and 1:

- dataset:  loading and pre-processing the MNIST subset
- circuit:  the 4-qubit PennyLane quantum circuit
- model:    the hybrid PyTorch model wrapping the circuit
- train:    the training loop and loss visualization
- evaluate: test-set metrics and prediction visualizations
"""
