"""Hybrid quantum-classical model definition.

The model sandwiches the 4-qubit quantum circuit between two classical
layers:

    Linear(64, 4) -> scaled tanh -> quantum circuit -> Linear(1, 1) -> sigmoid

The pre-processing layer compresses the 64-pixel image down to the 4 values
the circuit can embed. The scaled tanh keeps those values inside [-pi, pi]
so they are meaningful rotation angles. The post-processing layer learns to
map the circuit's single expectation value to a class probability.

Run this module directly to test a forward pass on random data:
    python -m qcnn.model
"""

import pennylane as qml
import torch
from torch import nn

from qcnn.circuit import N_QUBITS, WEIGHT_SHAPES, quantum_circuit
from qcnn.dataset import NUM_FEATURES


class QCNNModel(nn.Module):
    """Hybrid QCNN: classical encoder, quantum core, classical head."""

    def __init__(self) -> None:
        """Build the three stages of the hybrid model."""
        super().__init__()
        # Compress the 8x8 image into one rotation angle per qubit.
        self.pre_processing = nn.Linear(NUM_FEATURES, N_QUBITS)
        # TorchLayer registers the circuit weights as ordinary PyTorch
        # parameters, so one optimizer trains both halves of the model.
        self.quantum_layer = qml.qnn.TorchLayer(quantum_circuit, WEIGHT_SHAPES)
        # Map the circuit's [-1, 1] expectation value to a logit.
        self.post_processing = nn.Linear(1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Classify a batch of flattened images.

        Args:
            images: Tensor of shape (batch, 64) with pixel values in [0, 1].

        Returns:
            Tensor of shape (batch,) with probabilities that each image
            is the digit 1.
        """
        features = self.pre_processing(images)
        # Bound the features to [-pi, pi]: angle embeddings are periodic,
        # so unbounded inputs would alias and destabilize training.
        angles = torch.tanh(features) * torch.pi
        expectations = self.quantum_layer(angles)
        logits = self.post_processing(expectations.reshape(-1, 1))
        return torch.sigmoid(logits).squeeze(-1)


def _test_forward_pass() -> None:
    """Run a forward pass on a random batch to verify shapes and ranges."""
    torch.manual_seed(0)
    model = QCNNModel()

    batch = torch.rand(8, NUM_FEATURES)
    probabilities = model(batch)

    print(f"Input shape:   {tuple(batch.shape)}")
    print(f"Output shape:  {tuple(probabilities.shape)}")
    print(f"Probabilities: {[f'{p:.4f}' for p in probabilities.tolist()]}")
    assert probabilities.shape == (8,), "Unexpected output shape"
    assert torch.all((probabilities >= 0) & (probabilities <= 1)), (
        "Outputs are not valid probabilities"
    )

    total_params = sum(p.numel() for p in model.parameters())
    quantum_params = sum(p.numel() for p in model.quantum_layer.parameters())
    print(f"Trainable parameters: {total_params} "
          f"({quantum_params} quantum, {total_params - quantum_params} classical)")


if __name__ == "__main__":
    _test_forward_pass()
