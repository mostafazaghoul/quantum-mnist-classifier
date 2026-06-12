"""Training loop for the hybrid QCNN.

Trains the model with binary cross-entropy loss and the Adam optimizer,
prints per-epoch progress, saves the trained weights to models/qcnn.pt,
and writes a loss curve to results/loss_curve.png.

Run this module directly to train from scratch:
    python -m qcnn.train
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save correctly on headless machines.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from qcnn.dataset import load_data
from qcnn.model import QCNNModel

# Any zero-argument callable that builds a fresh model to train.
ModelFactory = Callable[[], nn.Module]

EPOCHS: int = 15
LEARNING_RATE: float = 0.01
RANDOM_SEED: int = 42

MODEL_PATH: Path = Path("models/qcnn.pt")
LOSS_CURVE_PATH: Path = Path("results/loss_curve.png")


def compute_accuracy(model: nn.Module, loader: DataLoader) -> float:
    """Compute classification accuracy over a full DataLoader.

    Args:
        model: The model to evaluate.
        loader: DataLoader yielding (images, labels) batches.

    Returns:
        Fraction of correctly classified samples, in [0, 1].
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = (model(images) >= 0.5).float()
            correct += int((predictions == labels).sum())
            total += len(labels)
    return correct / total


def train_model(
    train_loader: DataLoader,
    epochs: int = EPOCHS,
    model_factory: ModelFactory = QCNNModel,
) -> tuple[nn.Module, list[float]]:
    """Train a fresh model and return it with its loss history.

    Args:
        train_loader: DataLoader of training batches.
        epochs: Number of full passes over the training set.
        model_factory: Callable that builds the model to train. Defaults to
            the hybrid QCNN; the classical baseline reuses this same loop so
            the quantum/classical comparison is apples-to-apples.

    Returns:
        A tuple (model, losses) where losses holds the mean training loss
        for each epoch.
    """
    torch.manual_seed(RANDOM_SEED)
    model = model_factory()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.BCELoss()

    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            probabilities = model(images)
            loss = loss_function(probabilities, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(labels)

        mean_loss = epoch_loss / len(train_loader.dataset)
        losses.append(mean_loss)
        accuracy = compute_accuracy(model, train_loader)
        print(f"Epoch {epoch:2d}/{epochs} — "
              f"loss: {mean_loss:.4f} — train accuracy: {accuracy:.2%}")

    return model, losses


def save_loss_curve(losses: list[float], path: Path = LOSS_CURVE_PATH) -> None:
    """Plot the per-epoch training loss and save it as a PNG.

    Args:
        losses: Mean training loss for each epoch, in order.
        path: Destination file for the plot.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title("QCNN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {path}")


def main() -> None:
    """Train the model, then save the weights and the loss curve."""
    train_loader, _ = load_data()
    model, losses = train_model(train_loader)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model weights saved to {MODEL_PATH}")

    save_loss_curve(losses)


if __name__ == "__main__":
    main()
