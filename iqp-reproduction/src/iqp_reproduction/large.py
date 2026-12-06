"""Classical MMD estimator for large circuits (hundreds of qubits).

Same unbiased estimator as iqpopt, written with float32 matrix products and chunked over
gates, so that 300k gates fit into laptop memory. Operators and samples are fixed by the
seed, so different parameter vectors can be compared on identical random numbers.
"""

import numpy as np
import pandas as pd

from . import config, data, gates, train


def gate_matrix(gate_list, n: int) -> tuple[np.ndarray, np.ndarray]:
    """First and second qubit of each gate of weight 1 or 2 (weight 1: second is -1)."""
    first = np.array([g[0] for g in gate_list])
    second = np.array([g[1] if len(g) == 2 else -1 for g in gate_list])
    if max(len(g) for g in gate_list) > 2:
        raise ValueError("only gates of weight 1 and 2")
    return first, second


def _parity(bits: np.ndarray, first, second) -> np.ndarray:
    """bits: (rows, n) of 0/1. Returns (rows, gates): parity of bits on each gate."""
    padded = np.concatenate([bits, np.zeros((len(bits), 1), bits.dtype)], axis=1)
    return padded[:, first] ^ padded[:, second]


def iqp_values(theta, pairs, ops: np.ndarray, z: np.ndarray, chunk: int = 20000):
    """Per-sample estimator values, shape (len(ops), len(z))."""
    first, second = pairs
    keep = np.flatnonzero(theta)
    phase = np.zeros((len(ops), len(z)), np.float32)
    for start in range(0, len(keep), chunk):
        index = keep[start : start + chunk]
        odd = _parity(ops, first[index], second[index]).astype(np.float32)
        sign = 1 - 2 * _parity(z, first[index], second[index]).astype(np.float32)
        sign *= (2 * theta[index]).astype(np.float32)
        phase += odd @ sign.T
    return np.cos(phase, out=phase)


def bitflip_expvals(theta, pairs, ops: np.ndarray, chunk: int = 20000) -> np.ndarray:
    first, second = pairs
    cos = np.cos(2 * theta)
    log_abs = np.log(np.maximum(np.abs(cos), 1e-300))
    negative = (cos < 0).astype(np.float64)
    log_sum, flips = np.zeros(len(ops)), np.zeros(len(ops))
    for start in range(0, len(theta), chunk):
        part = slice(start, start + chunk)
        odd = _parity(ops, first[part], second[part]).astype(np.float64)
        log_sum += odd @ log_abs[part]
        flips += odd @ negative[part]
    return (1 - 2 * (flips % 2)) * np.exp(log_sum)


class Estimator:
    """Fixed operators and samples for one data set, sigma and seed."""

    def __init__(self, test: np.ndarray, sigma: float, n_ops: int, n_samples: int, seed: int):
        rng = np.random.default_rng([seed, int(sigma * 1000)])
        n = test.shape[1]
        p = (1 - np.exp(-1 / (2 * sigma**2))) / 2
        self.ops = (rng.random((n_ops, n)) < p).astype(np.int8)
        self.z = rng.integers(0, 2, (n_samples, n), dtype=np.int8)
        signs = 1 - 2 * ((test.astype(np.float32) @ self.ops.T.astype(np.float32)) % 2)
        mean, m = signs.mean(axis=0, dtype=np.float64), len(test)
        self.target, self.target_sq = mean, (m * mean**2 - 1) / (m - 1)

    def combine(self, model: np.ndarray, model_sq: np.ndarray) -> float:
        return float(np.mean(model_sq - 2 * model * self.target + self.target_sq))

    def iqp(self, theta, pairs) -> float:
        values = iqp_values(theta, pairs, self.ops, self.z)
        count = values.shape[1]
        mean = values.mean(axis=1, dtype=np.float64)
        second = np.einsum("ij,ij->i", values, values, dtype=np.float64) / count
        return self.combine(mean, (mean**2 - second / count) * count / (count - 1))

    def bitflip(self, theta, pairs) -> float:
        expvals = bitflip_expvals(theta, pairs, self.ops)
        return self.combine(expvals, expvals**2)


def estimators(dataset: str, sigma: float, n_ops=2000, n_samples=2000, repeats=3, limit=10000):
    test = data.load(dataset, "test")
    if len(test) > limit:
        test = test[np.random.default_rng(0).choice(len(test), limit, replace=False)]
    return [Estimator(test, sigma, n_ops, n_samples, seed) for seed in range(repeats)]


def _published_row(table, model, sigma):
    """The authors' value at the grid point closest to sigma (their grids differ slightly)."""
    rows = table[table.model == model]
    match = rows.iloc[(rows.sigma - sigma).abs().argmin()]
    if abs(match.sigma - sigma) > 0.02:
        raise ValueError(f"no published value near sigma={sigma} for {model}")
    return float(match.sigma), float(match.loss), float(match.loss_std)


def reproduce(datasets, **options) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        table = pd.read_csv(config.UPSTREAM / "plots" / "tables" / f"{dataset}-mmd_loss.csv")
        values = config.hyperparameters()["IqpSimulator"][dataset]["loss_config"]["sigma"]
        for trained in (min(values), max(values)):
            sigma, _, _ = _published_row(table, "IqpSimulator", trained)
            batch = estimators(dataset, sigma, **options)
            for model in ("IqpSimulator", "IqpSimulatorBitflip"):
                gate_list, n, _ = gates.for_model(model, dataset)
                pairs = gate_matrix(gate_list, n)
                theta = train.load(model, dataset, "published")["theta"]
                method = "bitflip" if model.endswith("Bitflip") else "iqp"
                scores = [getattr(e, method)(theta, pairs) for e in batch]
                _, authors, error = _published_row(table, model, sigma)
                rows.append({"dataset": dataset, "model": model, "sigma": sigma,
                             "mmd2": np.mean(scores),
                             "stderr": np.std(scores, ddof=1) / np.sqrt(len(scores)),
                             "authors_mmd2": authors, "authors_stderr": error})
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)
