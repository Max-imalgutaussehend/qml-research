"""Exact evaluation for up to about 20 bits: full distributions of all four models.

Bit i of a basis index is data column i.
"""

import numpy as np


def hadamard_transform(values: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform of a vector of length 2**n."""
    out = np.array(values)
    half = 1
    while half < out.size:
        pairs = out.reshape(-1, 2, half)
        low, high = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = low + high, low - high
        half *= 2
    return out


def basis(n: int) -> np.ndarray:
    index = np.arange(2**n, dtype=np.int64)
    return ((index[:, None] >> np.arange(n)) & 1).astype(np.int8)


def popcount(n: int) -> np.ndarray:
    return np.bitwise_count(np.arange(2**n, dtype=np.int64)).astype(np.int64)


def iqp_state(theta, masks, n: int, spin_sym: bool) -> np.ndarray:
    generator = np.zeros(2**n)
    np.add.at(generator, masks, theta)
    phase = hadamard_transform(generator)  # sum_g theta_g (-1)^(g.z)
    state = np.exp(-1j * phase) / 2 ** (n / 2)
    if spin_sym:  # H^n applied to (|0..0> + |1..1>)/sqrt(2)
        state = np.where(popcount(n) % 2 == 0, state * np.sqrt(2), 0)
    return hadamard_transform(state) / 2 ** (n / 2)


def iqp_probs(theta, masks, n: int, spin_sym: bool) -> np.ndarray:
    probs = np.abs(iqp_state(theta, masks, n, spin_sym)) ** 2
    return probs / probs.sum()


def bitflip_probs(theta, masks, n: int, spin_sym: bool, chunk: int = 4096) -> np.ndarray:
    cos = np.cos(2 * np.asarray(theta))
    log_abs = np.log(np.maximum(np.abs(cos), 1e-300))
    negative = (cos < 0).astype(np.float64)
    expvals = np.empty(2**n)
    for start in range(0, 2**n, chunk):
        ops = np.arange(start, min(start + chunk, 2**n), dtype=np.int64)
        odd = (np.bitwise_count(ops[:, None] & masks[None, :]) & 1).astype(np.float64)
        sign = 1 - 2 * ((odd @ negative) % 2)
        expvals[ops] = sign * np.exp(odd @ log_abs)
    if spin_sym:
        expvals[popcount(n) % 2 == 1] = 0
    probs = np.clip(hadamard_transform(expvals) / 2**n, 0, None)
    return probs / probs.sum()


def _from_energy(energy: np.ndarray) -> np.ndarray:
    logits = -energy
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()


def rbm_probs(params: dict, n: int, chunk: int = 4096) -> np.ndarray:
    states = basis(n).astype(np.float64)
    energy = np.empty(2**n)
    for start in range(0, 2**n, chunk):
        v = states[start : start + chunk]
        hidden = v @ params["weights"].T + params["hidden"]
        energy[start : start + chunk] = -v @ params["visible"] - np.logaddexp(0, hidden).sum(1)
    return _from_energy(energy)


def ebm_probs(params: dict, n: int) -> np.ndarray:
    x = basis(n).astype(np.float64)
    layers = len(params) // 2
    for index in range(layers):
        x = x @ params[f"kernel{index}"] + params[f"bias{index}"]
        if index < layers - 1:
            x = np.tanh(x)
    return _from_energy(x[:, 0])


def indices(data: np.ndarray) -> np.ndarray:
    return data.astype(np.int64) @ (1 << np.arange(data.shape[1], dtype=np.int64))


def data_moments(data: np.ndarray) -> np.ndarray:
    """<Z_a> of the empirical distribution for every operator a."""
    n = data.shape[1]
    counts = np.bincount(indices(data), minlength=2**n)
    return hadamard_transform(counts.astype(np.float64)) / len(data)


def mmd2(probs: np.ndarray, data: np.ndarray, sigma: float) -> float:
    """Squared MMD with kernel exp(-hamming / (2 sigma^2)).

    Exact in the model, unbiased in the finite data set (can be slightly negative).
    """
    n, m = data.shape[1], len(data)
    p = (1 - np.exp(-1 / (2 * sigma**2))) / 2
    count = popcount(n)
    weight = p**count * (1 - p) ** (n - count)
    model, target = hadamard_transform(probs), data_moments(data)
    return float(weight @ (model**2 - 2 * model * target + (m * target**2 - 1) / (m - 1)))


def nll(probs: np.ndarray, data: np.ndarray) -> float:
    return float(-np.log(np.maximum(probs[indices(data)], 1e-300)).mean())


def covariance(probs: np.ndarray, n: int) -> np.ndarray:
    states = 2.0 * basis(n) - 1
    mean = probs @ states
    return (states * probs[:, None]).T @ states - np.outer(mean, mean)


def model_probs(model: str, params: dict, dataset: str) -> np.ndarray:
    from . import gates

    if model.startswith("IqpSimulator"):
        gate_list, n, spin_sym = gates.for_model(model, dataset)
        function = bitflip_probs if model.endswith("Bitflip") else iqp_probs
        return function(params["theta"], gates.masks(gate_list), n, spin_sym)
    if model == "RestrictedBoltzmannMachine":
        return rbm_probs(params, params["weights"].shape[1])
    return ebm_probs(params, params["kernel0"].shape[0])
