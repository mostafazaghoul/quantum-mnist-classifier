"""Entry point: run the full QCNN pipeline end to end.

Loads the binary MNIST subset, trains the hybrid quantum-classical model,
saves the trained weights and loss curve, then evaluates on the test set
and writes the prediction and confusion-matrix figures to results/.

Usage:
    python main.py
"""

from qcnn import evaluate, train


def main() -> None:
    """Train the QCNN, then evaluate it and generate all figures."""
    print("=== Training ===")
    train.main()
    print("\n=== Evaluation ===")
    evaluate.main()


if __name__ == "__main__":
    main()
