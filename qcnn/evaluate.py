"""Evaluation and visualization for the trained QCNN.

Loads the saved model weights, measures accuracy on the held-out test set,
and writes two figures to results/:

- predictions.png      — 5 sample test images with predicted vs true labels
- confusion_matrix.png — counts of correct and incorrect predictions per class

Run this module directly (after training) to evaluate:
    python -m qcnn.evaluate
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save correctly on headless machines.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from qcnn.dataset import IMAGE_SIZE, load_data
from qcnn.model import QCNNModel
from qcnn.train import MODEL_PATH

PREDICTIONS_PATH: Path = Path("results/predictions.png")
CONFUSION_MATRIX_PATH: Path = Path("results/confusion_matrix.png")
NUM_SAMPLE_PREDICTIONS: int = 5


def collect_predictions(
    model: QCNNModel, loader: DataLoader
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the model over a DataLoader and gather all results.

    Args:
        model: A trained model in eval mode.
        loader: DataLoader yielding (images, labels) batches.

    Returns:
        A tuple (images, labels, predictions), each a tensor covering the
        full dataset. Predictions are hard 0/1 class labels.
    """
    all_images = []
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for images, labels in loader:
            probabilities = model(images)
            all_images.append(images)
            all_labels.append(labels)
            all_predictions.append((probabilities >= 0.5).float())
    return (
        torch.cat(all_images),
        torch.cat(all_labels),
        torch.cat(all_predictions),
    )


def save_sample_predictions(
    images: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    path: Path = PREDICTIONS_PATH,
) -> None:
    """Plot a few test images with their predicted and true labels.

    Args:
        images: Flattened test images, shape (N, 64).
        labels: True class labels, shape (N,).
        predictions: Predicted class labels, shape (N,).
        path: Destination file for the plot.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1, NUM_SAMPLE_PREDICTIONS, figsize=(3 * NUM_SAMPLE_PREDICTIONS, 3.5)
    )
    for index, axis in enumerate(axes):
        axis.imshow(
            images[index].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray"
        )
        predicted = int(predictions[index])
        actual = int(labels[index])
        # Green title for a correct prediction, red for a mistake, so the
        # figure reads at a glance.
        color = "green" if predicted == actual else "red"
        axis.set_title(f"Predicted: {predicted}\nActual: {actual}", color=color)
        axis.axis("off")
    figure.suptitle("QCNN Sample Predictions (8x8 inputs)", y=1.0)
    # Reserve headroom so the suptitle doesn't overlap the subplot titles.
    plt.tight_layout(rect=(0, 0, 1, 0.88))
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Sample predictions saved to {path}")


def save_confusion_matrix(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Plot a 2x2 confusion matrix of test-set predictions.

    Args:
        labels: True class labels, shape (N,).
        predictions: Predicted class labels, shape (N,).
        path: Destination file for the plot.
    """
    # matrix[true][predicted] = count
    matrix = torch.zeros(2, 2, dtype=torch.int64)
    for actual, predicted in zip(labels.long(), predictions.long()):
        matrix[actual, predicted] += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image)
    for row in range(2):
        for column in range(2):
            count = int(matrix[row, column])
            # Switch text color on dark cells so counts stay readable.
            text_color = "white" if count > matrix.max() / 2 else "black"
            axis.text(column, row, str(count),
                      ha="center", va="center", color=text_color, fontsize=14)
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xlabel("Predicted digit")
    axis.set_ylabel("True digit")
    axis.set_title("QCNN Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {path}")


def main() -> None:
    """Load the trained model and produce test metrics and figures."""
    model = QCNNModel()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    _, test_loader = load_data()
    images, labels, predictions = collect_predictions(model, test_loader)

    accuracy = float((predictions == labels).float().mean())
    print(f"Test accuracy: {accuracy:.2%} "
          f"({int((predictions == labels).sum())}/{len(labels)} correct)")

    save_sample_predictions(images, labels, predictions)
    save_confusion_matrix(labels, predictions)


if __name__ == "__main__":
    main()
