"""Gate lists of the paper (all gates up to a maximum weight) in a compact form."""

from itertools import combinations

import numpy as np

from . import config


def local_gates(n_qubits: int, max_weight: int) -> list[tuple[int, ...]]:
    """Same order as iqpopt.utils.local_gates."""
    return [g for w in range(1, max_weight + 1) for g in combinations(range(n_qubits), w)]


def for_model(model: str, dataset: str):
    """Return (gates, n_qubits, spin_sym) as configured in the paper."""
    settings = config.hyperparameters()[model][dataset]
    kwargs = settings["gates_config"]["kwargs"]
    if settings["gates_config"]["name"] != "local_gates":
        raise ValueError("only local_gates is used by the datasets handled here")
    spin_sym = bool(settings["model_config"].get("spin_sym", False))
    return local_gates(kwargs["n_qubits"], kwargs["max_weight"]), kwargs["n_qubits"], spin_sym


def weights(gates) -> np.ndarray:
    return np.array([len(g) for g in gates])


def masks(gates) -> np.ndarray:
    """Bit mask per gate (qubit i is bit i). Only for at most 62 qubits."""
    return np.array([sum(1 << q for q in g) for g in gates], dtype=np.int64)
