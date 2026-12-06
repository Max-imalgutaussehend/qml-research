import pickle

import numpy as np
import pytest
from iqpopt import IqpSimulator

from iqp_reproduction import exact, gates, mps, params

N = 4
GATES = gates.local_gates(N, 3)
THETA = np.random.default_rng(0).normal(0, 0.4, len(GATES))
UPSTREAM_GATES = [[list(g)] for g in GATES]


def reorder(probs):
    """PennyLane puts wire 0 in the most significant bit."""
    return np.asarray(probs).reshape([2] * N).transpose().reshape(-1)


@pytest.mark.parametrize("spin_sym", [False, True])
def test_iqp_matches_pennylane(spin_sym):
    model = IqpSimulator(N, UPSTREAM_GATES, device="default.qubit", spin_sym=spin_sym)
    ours = exact.iqp_probs(THETA, gates.masks(GATES), N, spin_sym)
    np.testing.assert_allclose(ours, reorder(model.probs(THETA)), atol=1e-10)


@pytest.mark.parametrize("spin_sym", [False, True])
def test_mps_matches_exact(spin_sym):
    state = mps.state(mps.build(THETA, GATES, N, spin_sym))
    ours = exact.iqp_probs(THETA, gates.masks(GATES), N, spin_sym)
    np.testing.assert_allclose(np.abs(state) ** 2, ours, atol=1e-8)


@pytest.mark.parametrize("spin_sym", [False, True])
def test_bitflip_matches_sampling(spin_sym):
    np.random.seed(1)
    model = IqpSimulator(N, UPSTREAM_GATES, spin_sym=spin_sym, bitflip=True)
    samples = np.asarray(model.sample(THETA, shots=4000)).astype(int)
    frequency = np.bincount(exact.indices(samples), minlength=2**N) / len(samples)
    ours = exact.bitflip_probs(THETA, gates.masks(GATES), N, spin_sym)
    assert 0.5 * np.abs(frequency - ours).sum() < 0.05


def test_mmd_matches_kernel_definition():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 2, (50, N))
    probs = rng.dirichlet(np.ones(2**N))
    states, sigma = exact.basis(N), 0.8

    def kernel(a, b):
        return np.exp(-(a[:, None] != b[None]).sum(-1) / (2 * sigma**2))

    within = kernel(data, data)
    expected = (probs @ kernel(states, states) @ probs - 2 * (probs @ kernel(states, data)).mean()
                + (within.sum() - len(data)) / (len(data) * (len(data) - 1)))
    assert exact.mmd2(probs, data, sigma) == pytest.approx(expected, abs=1e-10)


def test_unpickler_blocks_other_globals(tmp_path):
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(print))
    with pytest.raises(pickle.UnpicklingError):
        params.read(path)
