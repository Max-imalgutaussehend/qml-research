import numpy as np
from iqp_reproduction import exact, gates, mps
from qiskit import transpile
from qiskit.transpiler import CouplingMap

from follow_up_study import hardware


def test_isa_distribution_matches_exact_after_routing():
    """Layout, routing swaps and the measurement mapping must not change the distribution."""
    rng = np.random.default_rng(3)
    n = 5
    gate_list = [(i,) for i in range(n)] + [(0, 1), (1, 3), (0, 4), (2, 4), (3, 4)]
    theta = rng.normal(size=len(gate_list))
    circuit = mps.build(theta, gate_list, n, spin_sym=False)
    reference = exact.iqp_probs(theta, gates.masks(gate_list), n, False)
    circuit.measure_all()
    isa = transpile(circuit, coupling_map=CouplingMap.from_line(9),
                    basis_gates=["cz", "rz", "sx", "x"], initial_layout=[7, 2, 5, 0, 3],
                    optimization_level=3, seed_transpiler=4)
    assert isa.num_qubits == 9
    assert np.abs(hardware.isa_distribution(isa, n) - reference).sum() < 1e-9


def test_isa_distribution_detects_wrong_bit_order():
    n = 4
    gate_list = [(i,) for i in range(n)] + [(0, 1), (2, 3)]
    theta = np.array([0.3, -0.5, 0.2, 0.1, 0.7, -0.4])
    circuit = mps.build(theta, gate_list, n, spin_sym=False)
    reference = exact.iqp_probs(theta, gates.masks(gate_list), n, False)
    circuit.measure_all()
    isa = transpile(circuit, coupling_map=CouplingMap.from_line(6),
                    basis_gates=["cz", "rz", "sx", "x"], optimization_level=1)
    assert np.abs(hardware.isa_distribution(isa, n) - reference).sum() < 1e-9
    assert np.abs(hardware.isa_distribution(isa, n)[::-1] - reference).sum() > 1e-3
