"""Matrix product state simulation of the pruned 16-qubit circuits and their gate costs."""

import time

import networkx as nx
import numpy as np
import pandas as pd
from iqp_reproduction import config, data, exact, gates, large, mps, train
from qiskit import transpile
from qiskit.transpiler import CouplingMap

from . import sparsify
from .paths import OUTPUTS

BASIS = ["cz", "rz", "sx", "x"]


def mps_study(source: str = "published", bonds=(1, 2, 4, 8, 16, 32)) -> None:
    """For 1+2 body circuits: how large must the bond dimension be, and what does it cost?"""
    heavy_hex = CouplingMap.from_heavy_hex(5)
    target = OUTPUTS / f"mps_16bit_{source}.csv"
    rows = []
    for dataset in config.SMALL:
        gate_list, n, spin_sym = gates.for_model("IqpSimulator", dataset)
        theta = train.load("IqpSimulator", dataset, source)["theta"]
        test = data.load(dataset, "test")
        for fraction in (1.0, 0.25, 0.1, 0.05, 0.01):
            mask = sparsify.keep_mask(theta, gate_list, fraction, "top", "low-order")
            pruned = theta * mask
            reference = exact.iqp_probs(pruned, gates.masks(gate_list), n, spin_sym)
            circuit = mps.build(pruned, gate_list, n, spin_sym)
            compiled = transpile(circuit, coupling_map=heavy_hex, basis_gates=BASIS,
                                 optimization_level=3, seed_transpiler=1)
            for bond in bonds:
                started = time.time()
                probs = np.abs(mps.state(circuit, bond)) ** 2
                probs /= probs.sum()
                tvd = 0.5 * np.abs(probs - reference).sum()
                row = {"dataset": dataset, "fraction": fraction, "max_bond": bond,
                       "tvd_to_exact": tvd, "mmd2_low_sigma": exact.mmd2(probs, test, 0.6),
                       "cz_heavy_hex": compiled.count_ops().get("cz", 0),
                       "depth_heavy_hex": compiled.depth(),
                       "seconds": round(time.time() - started, 2)}
                rows.append(row)
                pd.DataFrame(rows).to_csv(target, index=False)
                print(row, flush=True)
                if tvd < 1e-6:
                    break


def _mmd_from_samples(samples, test, sigma: float) -> float:
    """Unbiased squared MMD between two bit arrays, kernel exp(-hamming / (2 sigma^2))."""
    def kernel_sum(a, b):
        a, b = a.astype(np.float32), b.astype(np.float32)
        hamming = a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * a @ b.T
        return float(np.exp(-hamming / (2 * sigma**2)).sum(dtype=np.float64))

    n, m = len(samples), len(test)
    return ((kernel_sum(samples, samples) - n) / (n * (n - 1))
            + (kernel_sum(test, test) - m) / (m * (m - 1))
            - 2 * kernel_sum(samples, test) / (n * m))


def cut_bound(gate_list, mask, n: int):
    """Qubit order (reverse Cuthill-McKee) and log2 of the largest Schmidt rank bound.

    The rank across a cut is at most 2**(maximum matching of the gates crossing it).
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(gate_list[i] for i in np.flatnonzero(mask) if len(gate_list[i]) == 2)
    order = list(nx.utils.reverse_cuthill_mckee_ordering(graph))
    position = np.empty(n, int)
    position[order] = np.arange(n)
    largest = 0
    for cut in range(n // 10, n, n // 10):
        crossing = nx.Graph()
        left = set()
        for a, b in graph.edges:
            if (position[a] < cut) != (position[b] < cut):
                crossing.add_edge(a, b)
                left.add(a if position[a] < cut else b)
        if left:
            matching = nx.bipartite.hopcroft_karp_matching(crossing, top_nodes=left)
            largest = max(largest, len(matching) // 2)
    degree = 2 * graph.number_of_edges() / n
    return position, largest, degree


def mps_large(datasets, fraction: float, bond: int, shots: int = 2000) -> None:
    """Sample a pruned large circuit with a truncated MPS and compare with the estimator."""
    for dataset in datasets:
        gate_list, n, spin_sym = gates.for_model("IqpSimulator", dataset)
        theta = train.load("IqpSimulator", dataset, "published")["theta"]
        mask = sparsify.keep_mask(theta, gate_list, fraction, "top", "low-order")
        position, bound, degree = cut_bound(gate_list, mask, n)
        base = {"dataset": dataset, "fraction": fraction, "mean_degree": round(degree, 2),
                "log2_rank_bound": bound, "max_bond": bond}
        print(base, flush=True)
        reordered = [tuple(int(position[q]) for q in g) for g in gate_list]
        circuit = mps.build(theta * mask, reordered, n, spin_sym)
        started = time.time()
        samples = mps.sample(circuit, shots, bond)[:, position]
        seconds = round(time.time() - started, 1)
        test = data.load(dataset, "test")[:5000]
        sigma = max(config.hyperparameters()["IqpSimulator"][dataset]["loss_config"]["sigma"])
        pairs = large.gate_matrix(gate_list, n)
        scores = [e.iqp(theta * mask, pairs) for e in large.estimators(dataset, sigma)]
        row = base | {"seconds": seconds, "sigma": sigma,
                      "mmd2_mps_samples": _mmd_from_samples(samples, test, sigma),
                      "mmd2_estimator": float(np.mean(scores))}
        target = OUTPUTS / "mps_large.csv"
        old = [pd.read_csv(target)] if target.exists() else []
        pd.concat([*old, pd.DataFrame([row])]).to_csv(target, index=False)
        print(row, flush=True)
