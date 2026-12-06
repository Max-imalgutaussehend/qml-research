import numpy as np
from iqp_reproduction import gates

from follow_up_study import sparsify

GATES = gates.local_gates(8, 3)
THETA = np.random.default_rng(0).normal(size=len(GATES))
WEIGHT = gates.weights(GATES)


def test_top_keeps_largest_two_qubit_gates():
    mask = sparsify.keep_mask(THETA, GATES, 0.25, "top", "low-order")
    two = WEIGHT == 2
    assert mask[two].sum() == 7  # 25 % of 28
    assert np.abs(THETA[two & mask]).min() >= np.abs(THETA[two & ~mask]).max()
    assert mask[WEIGHT == 1].all() and not mask[WEIGHT == 3].any()


def test_two_body_mode_keeps_higher_orders():
    mask = sparsify.keep_mask(THETA, GATES, 0.0, "top", "two-body")
    assert mask[WEIGHT != 2].all() and not mask[WEIGHT == 2].any()


def test_random_selection_depends_on_seed_and_size_is_fixed():
    a, b = (sparsify.keep_mask(THETA, GATES, 0.25, "random", "low-order", s) for s in (0, 1))
    assert a.sum() == b.sum() and (a != b).any()


def test_one_percent_keeps_at_least_one_gate():
    assert sparsify.n_keep(120, 0.01) == 1
    assert sparsify.n_keep(120, 0.05) == 6
