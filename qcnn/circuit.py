"""The 4-qubit quantum circuit at the core of the QCNN.

Circuit structure:
    1. Angle embedding — each of the 4 input values becomes a Y-rotation
       angle on its own qubit, encoding classical data into quantum state.
    2. Variational layers — trainable Y-rotations on every qubit followed by
       a ring of CNOT gates. The rotations are the "learnable weights" and
       the CNOTs entangle the qubits so information can flow between them
       (loosely analogous to how a convolution mixes neighboring pixels).
    3. Measurement — the expectation value of Pauli-Z on qubit 0, a single
       number in [-1, 1] that the classical head turns into a probability.

Run this module directly to test the circuit on a random input:
    python -m qcnn.circuit
"""

import pennylane as qml
import torch

N_QUBITS: int = 4

# Two variational layers is enough expressivity for a binary task this
# simple, and keeps the circuit easy to read and fast to simulate.
N_LAYERS: int = 2

# Shape PennyLane's TorchLayer uses to create the trainable weight tensor:
# one rotation angle per qubit per layer.
WEIGHT_SHAPES: dict[str, tuple[int, int]] = {"weights": (N_LAYERS, N_QUBITS)}

# default.qubit supports PyTorch backpropagation, so gradients flow through
# the simulator natively instead of via slower parameter-shift evaluations.
_device = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(_device, interface="torch")
def quantum_circuit(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Embed 4 features, apply variational layers, measure qubit 0.

    Args:
        inputs: Tensor of shape (4,) or (batch, 4) — rotation angles
            produced by the classical pre-processing layer.
        weights: Tensor of shape (N_LAYERS, N_QUBITS) — trainable
            rotation angles for the variational layers.

    Returns:
        Expectation value of Pauli-Z on qubit 0, in [-1, 1].
    """
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")

    for layer in range(N_LAYERS):
        # Trainable single-qubit rotations.
        for qubit in range(N_QUBITS):
            qml.RY(weights[layer, qubit], wires=qubit)
        # Ring of CNOTs entangles every qubit with its neighbor, including
        # a wrap-around from the last qubit back to the first.
        for qubit in range(N_QUBITS):
            qml.CNOT(wires=[qubit, (qubit + 1) % N_QUBITS])

    return qml.expval(qml.PauliZ(0))


def _test_circuit() -> None:
    """Run the circuit once on random data to verify it executes."""
    torch.manual_seed(0)
    inputs = torch.rand(N_QUBITS) * torch.pi
    weights = torch.rand(N_LAYERS, N_QUBITS) * torch.pi

    output = quantum_circuit(inputs, weights)
    print(f"Random inputs:  {inputs.tolist()}")
    print(f"Circuit output: {output.item():.6f}")
    assert -1.0 <= output.item() <= 1.0, "Expectation value out of range"
    print("Output is a valid Pauli-Z expectation value in [-1, 1].")

    # Draw the circuit so its structure is visible at a glance.
    print("\nCircuit diagram:")
    print(qml.draw(quantum_circuit)(inputs, weights))


if __name__ == "__main__":
    _test_circuit()
