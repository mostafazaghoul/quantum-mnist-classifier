"""Head-to-head comparison: hybrid QCNN vs parameter-matched classical model.

Trains both models under identical conditions (same data, seed, optimizer,
epochs, and training loop), evaluates both on the held-out test set, prints
a summary table, and saves an overlaid loss-curve figure to
results/comparison.png.

Run this module directly to reproduce the comparison:
    python -m qcnn.compare
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save correctly on headless machines.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import nn

from qcnn.baseline import ClassicalBaseline
from qcnn.dataset import load_data
from qcnn.model import QCNNModel
from qcnn.train import compute_accuracy, train_model

COMPARISON_PATH: Path = Path("results/comparison.png")


def _count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in a model.

    Args:
        model: Any PyTorch model.

    Returns:
        The number of trainable scalar parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_comparison_plot(
    qcnn_losses: list[float],
    baseline_losses: list[float],
    path: Path = COMPARISON_PATH,
) -> None:
    """Overlay both training loss curves in a single figure.

    Args:
        qcnn_losses: Per-epoch training loss of the hybrid QCNN.
        baseline_losses: Per-epoch training loss of the classical baseline.
        path: Destination file for the plot.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(qcnn_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, qcnn_losses, marker="o", label="Hybrid QCNN (quantum)")
    plt.plot(epochs, baseline_losses, marker="s", label="Classical baseline")
    plt.title("Training Loss: Quantum vs Classical (matched parameters)")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {path}")


def main() -> None:
    """Train both models identically and report the comparison."""
    train_loader, test_loader = load_data()

    print("=== Training hybrid QCNN ===")
    qcnn_model, qcnn_losses = train_model(train_loader, model_factory=QCNNModel)

    print("\n=== Training classical baseline ===")
    baseline_model, baseline_losses = train_model(
        train_loader, model_factory=ClassicalBaseline
    )

    qcnn_accuracy = compute_accuracy(qcnn_model, test_loader)
    baseline_accuracy = compute_accuracy(baseline_model, test_loader)

    print("\n=== Results ===")
    print(f"{'Model':<22}{'Parameters':>12}{'Final loss':>12}{'Test acc':>10}")
    print(f"{'Hybrid QCNN':<22}{_count_parameters(qcnn_model):>12}"
          f"{qcnn_losses[-1]:>12.4f}{qcnn_accuracy:>10.2%}")
    print(f"{'Classical baseline':<22}{_count_parameters(baseline_model):>12}"
          f"{baseline_losses[-1]:>12.4f}{baseline_accuracy:>10.2%}")

    save_comparison_plot(qcnn_losses, baseline_losses)


if __name__ == "__main__":
    main()
