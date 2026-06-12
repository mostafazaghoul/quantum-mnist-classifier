"""Classical baseline model for a fair quantum-vs-classical comparison.

This network mirrors the hybrid QCNN exactly, except the 4-qubit quantum
circuit is replaced by a tiny classical layer:

    QCNN:     Linear(64, 4) -> tanh -> quantum circuit -> Linear(1, 1) -> sigmoid
    Baseline: Linear(64, 4) -> tanh -> Linear(4, 1)              -> sigmoid

Both models see identical data, use the same training loop, optimizer, and
random seed, and have a near-identical parameter budget (265 classical
weights vs the QCNN's 270). Whatever difference shows up in the results
comes from the quantum layer itself — not from one model being bigger.

Run this module directly to test a forward pass on random data:
    python -m qcnn.baseline
"""

import torch
from torch import nn

from qcnn.circuit import N_QUBITS
from qcnn.dataset import NUM_FEATURES


class ClassicalBaseline(nn.Module):
    """The QCNN with its quantum circuit swapped for a Linear(4, 1) layer."""

    def __init__(self) -> None:
        """Build the classical mirror of the hybrid model."""
        super().__init__()
        # Identical to the QCNN's pre-processing stage.
        self.pre_processing = nn.Linear(NUM_FEATURES, N_QUBITS)
        # Stand-in for the quantum circuit: maps the same 4 features to the
        # same single value the circuit would produce.
        self.hidden = nn.Linear(N_QUBITS, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Classify a batch of flattened images.

        Args:
            images: Tensor of shape (batch, 64) with pixel values in [0, 1].

        Returns:
            Tensor of shape (batch,) with probabilities that each image
            is the digit 1.
        """
        features = self.pre_processing(images)
        # Same bounded non-linearity the QCNN applies before its circuit,
        # so the two models differ only in the quantum layer.
        activations = torch.tanh(features)
        logits = self.hidden(activations)
        return torch.sigmoid(logits).squeeze(-1)


def _test_forward_pass() -> None:
    """Run a forward pass on a random batch to verify shapes and ranges."""
    torch.manual_seed(0)
    model = ClassicalBaseline()

    batch = torch.rand(8, NUM_FEATURES)
    probabilities = model(batch)

    print(f"Input shape:   {tuple(batch.shape)}")
    print(f"Output shape:  {tuple(probabilities.shape)}")
    assert probabilities.shape == (8,), "Unexpected output shape"
    assert torch.all((probabilities >= 0) & (probabilities <= 1)), (
        "Outputs are not valid probabilities"
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {total_params} (all classical)")


if __name__ == "__main__":
    _test_forward_pass()
