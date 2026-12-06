"""Keep only a fraction of the two-qubit gates.

Single-qubit gates are always kept. Models of the 16-bit data sets also contain gates on
three or more qubits; the mode decides what happens to them:

- "two-body":  only two-qubit gates are pruned, higher-order gates stay
- "low-order": higher-order gates are removed, so the circuit has gates of weight 1 and 2
"""

import numpy as np
from iqp_reproduction import gates

MODES = ("two-body", "low-order")
SELECTIONS = ("top", "random", "covariance")


def n_keep(n_two: int, fraction: float) -> int:
    if fraction == 0:
        return 0
    return max(1, round(fraction * n_two))


def covariance_scores(gate_list, two: np.ndarray, train_data: np.ndarray) -> np.ndarray:
    cov = np.cov((2.0 * train_data - 1).T)
    pairs = np.array([gate_list[i] for i in two])
    return np.abs(cov[pairs[:, 0], pairs[:, 1]])


def keep_mask(theta, gate_list, fraction: float, selection: str, mode: str,
              seed: int = 0, train_data=None) -> np.ndarray:
    """Boolean mask over all gates of the circuit."""
    if mode not in MODES or selection not in SELECTIONS:
        raise ValueError(f"unknown mode or selection: {mode}, {selection}")
    weight = gates.weights(gate_list)
    two = np.flatnonzero(weight == 2)
    count = n_keep(len(two), fraction)
    if selection == "top":
        score = np.abs(np.asarray(theta)[two])
    elif selection == "random":
        score = np.random.default_rng(seed).random(len(two))
    else:
        score = covariance_scores(gate_list, two, train_data)
    chosen = two[np.argsort(-score, kind="stable")[:count]]
    mask = weight == 1
    if mode == "two-body":
        mask |= weight > 2
    mask[chosen] = True
    return mask
