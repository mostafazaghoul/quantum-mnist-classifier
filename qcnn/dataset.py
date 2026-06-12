"""MNIST data pipeline for binary (0 vs 1) classification.

Downloads MNIST via torchvision, keeps only the digits 0 and 1, downsamples
each image from 28x28 to 8x8, and exposes train/test DataLoaders. Images are
flattened to 64-value vectors because the model's first layer is a fully
connected Linear(64, 4) that feeds the 4-qubit quantum circuit.

Run this module directly to sanity-check the pipeline:
    python -m qcnn.dataset
"""

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# Image geometry: MNIST is 28x28, but a small quantum model only needs a
# coarse view of the digit, so we downsample to 8x8 (= 64 input features).
IMAGE_SIZE: int = 8
NUM_FEATURES: int = IMAGE_SIZE * IMAGE_SIZE

# The two digit classes used for binary classification.
DIGITS: tuple[int, int] = (0, 1)

# Subset sizes: full MNIST is overkill for a 4-qubit model and slows down
# quantum simulation. A balanced subset keeps training fast and accuracy high.
TRAIN_SAMPLES_PER_CLASS: int = 256
TEST_SAMPLES_PER_CLASS: int = 128

BATCH_SIZE: int = 32
DATA_DIR: str = "data"

# Fixed seed so subset selection (and therefore results) is reproducible.
RANDOM_SEED: int = 42


def _filter_and_subsample(
    dataset: datasets.MNIST, samples_per_class: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep only the target digits and take a balanced random subset.

    Args:
        dataset: A torchvision MNIST dataset (train or test split).
        samples_per_class: Number of examples to keep for each digit.

    Returns:
        A tuple (images, labels) where images has shape
        (2 * samples_per_class, NUM_FEATURES) with values in [0, 1], and
        labels has shape (2 * samples_per_class,) with values 0.0 or 1.0.
    """
    # Normalize raw uint8 pixels to [0, 1] floats before resizing.
    images = dataset.data.float() / 255.0
    labels = dataset.targets

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    selected_images = []
    selected_labels = []

    for digit in DIGITS:
        class_indices = torch.where(labels == digit)[0]
        # Shuffle within the class so the subset isn't biased by file order.
        shuffled = class_indices[
            torch.randperm(len(class_indices), generator=generator)
        ]
        chosen = shuffled[:samples_per_class]
        selected_images.append(images[chosen])
        selected_labels.append(labels[chosen])

    all_images = torch.cat(selected_images)
    all_labels = torch.cat(selected_labels).float()

    # Downsample 28x28 -> 8x8. Interpolation needs a channel dimension,
    # so unsqueeze to (N, 1, 28, 28) and squeeze back afterwards.
    resized = torch.nn.functional.interpolate(
        all_images.unsqueeze(1),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)

    # Flatten to (N, 64) for the Linear(64, 4) pre-processing layer.
    flattened = resized.reshape(-1, NUM_FEATURES)

    # Shuffle the combined set so batches mix both classes.
    order = torch.randperm(len(flattened), generator=generator)
    return flattened[order], all_labels[order]


def load_data(
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Build train and test DataLoaders for the binary MNIST subset.

    Args:
        batch_size: Number of samples per batch.

    Returns:
        A tuple (train_loader, test_loader). Each yields batches of
        (images, labels) with images of shape (batch, 64) and float labels.
    """
    transform = transforms.ToTensor()

    train_raw = datasets.MNIST(
        DATA_DIR, train=True, download=True, transform=transform
    )
    test_raw = datasets.MNIST(
        DATA_DIR, train=False, download=True, transform=transform
    )

    train_images, train_labels = _filter_and_subsample(
        train_raw, TRAIN_SAMPLES_PER_CLASS
    )
    test_images, test_labels = _filter_and_subsample(
        test_raw, TEST_SAMPLES_PER_CLASS
    )

    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader


def _sanity_check() -> None:
    """Print shapes and class balance to verify the pipeline works."""
    train_loader, test_loader = load_data()

    images, labels = next(iter(train_loader))
    print(f"Batch image shape:  {tuple(images.shape)}")
    print(f"Batch label shape:  {tuple(labels.shape)}")
    print(f"Pixel value range:  [{images.min():.3f}, {images.max():.3f}]")

    train_labels = torch.cat([batch_labels for _, batch_labels in train_loader])
    test_labels = torch.cat([batch_labels for _, batch_labels in test_loader])
    print(f"Train set: {len(train_labels)} samples "
          f"({int((train_labels == 0).sum())} zeros, "
          f"{int((train_labels == 1).sum())} ones)")
    print(f"Test set:  {len(test_labels)} samples "
          f"({int((test_labels == 0).sum())} zeros, "
          f"{int((test_labels == 1).sum())} ones)")


if __name__ == "__main__":
    _sanity_check()
