"""The IQP circuits as Qiskit circuits, simulated with Aer's matrix product state method."""

import itertools

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator


def build(theta, gate_list, n: int, spin_sym: bool) -> QuantumCircuit:
    circuit = QuantumCircuit(n)
    if spin_sym:  # GHZ initial state
        circuit.h(0)
        for qubit in range(1, n):
            circuit.cx(qubit - 1, qubit)
    circuit.h(range(n))
    for angle, gate in zip(theta, gate_list):
        if angle == 0:
            continue
        if len(gate) == 1:
            circuit.rz(2 * angle, gate[0])
        elif len(gate) == 2:
            circuit.rzz(2 * angle, *gate)
        else:
            ladder = list(itertools.pairwise(gate))
            for control, target in ladder:
                circuit.cx(control, target)
            circuit.rz(2 * angle, gate[-1])
            for control, target in reversed(ladder):
                circuit.cx(control, target)
    circuit.h(range(n))
    return circuit


def _simulator(bond: int | None, seed: int) -> AerSimulator:
    options = {"method": "matrix_product_state", "seed_simulator": seed}
    if bond is not None:
        options["matrix_product_state_max_bond_dimension"] = bond
    return AerSimulator(**options)


def state(circuit: QuantumCircuit, bond: int | None = None) -> np.ndarray:
    """Full state vector of the MPS simulation (small circuits only)."""
    run = circuit.copy()
    run.save_statevector()
    result = _simulator(bond, 1).run(run, shots=1).result()
    return np.asarray(result.get_statevector())


def sample(circuit: QuantumCircuit, shots: int, bond: int | None = None, seed: int = 1):
    """Bit array of shape (shots, n) with column i = qubit i."""
    run = circuit.copy()
    run.measure_all()
    result = _simulator(bond, seed).run(run, shots=shots, memory=True).result()
    return np.array([[int(c) for c in word[::-1]] for word in result.get_memory()], np.int8)
