import numpy as np

from iqp_reproduction import exact, gates, large

N = 6
GATES = gates.local_gates(N, 2)
THETA = np.random.default_rng(0).normal(0, 0.3, len(GATES))


def test_large_estimator_agrees_with_exact():
    test = np.random.default_rng(1).integers(0, 2, (400, N)).astype(np.int8)
    pairs = large.gate_matrix(GATES, N)
    for method, function in (("iqp", exact.iqp_probs), ("bitflip", exact.bitflip_probs)):
        reference = exact.mmd2(function(THETA, gates.masks(GATES), N, False), test, 0.8)
        scores = [getattr(large.Estimator(test, 0.8, 4000, 2000, seed), method)(THETA, pairs)
                  for seed in range(4)]
        assert abs(np.mean(scores) - reference) < 0.004
