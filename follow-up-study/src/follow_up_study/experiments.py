"""The sparsification experiments."""

import time

import numpy as np
import pandas as pd
from iqp_reproduction import config, data, evaluate, exact, gates, large, train

from . import sparsify
from .paths import OUTPUTS

FRACTIONS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.01, 0.0)
RANDOM_SEEDS = 5


def variants(fractions=FRACTIONS):
    for fraction in fractions:
        if fraction in (0.0, 1.0):
            yield fraction, "top", 0
            continue
        yield fraction, "top", 0
        yield fraction, "covariance", 0
        for seed in range(RANDOM_SEEDS):
            yield fraction, "random", seed


def _theta_file(dataset, mode, fraction, selection, seed, source):
    return OUTPUTS / "checkpoints" / f"{dataset}_{mode}_{fraction}_{selection}{seed}_{source}.npz"


def _exact_metrics(dataset, theta, gate_list, spin_sym, test, test_cov) -> dict:
    probs = exact.iqp_probs(theta, gates.masks(gate_list), 16, spin_sym)
    low, high = evaluate.sigmas(dataset)
    return {
        "mmd2_low_sigma": exact.mmd2(probs, test, low),
        "mmd2_high_sigma": exact.mmd2(probs, test, high),
        "test_nll": exact.nll(probs, test),
        "cov_rmse": float(np.sqrt(np.mean((exact.covariance(probs, 16) - test_cov) ** 2))),
    }


def _append(frame_rows, row, target):
    frame_rows.append(row)
    pd.DataFrame(frame_rows).to_csv(target, index=False)
    print(row, flush=True)


def small(source: str = "published") -> None:
    """Pruning without retraining on the 16-bit data sets, exact evaluation."""
    target = OUTPUTS / f"prune_16bit_{source}.csv"
    rows = []
    for dataset in config.SMALL:
        gate_list, _, spin_sym = gates.for_model("IqpSimulator", dataset)
        theta = train.load("IqpSimulator", dataset, source)["theta"]
        train_data, test = data.load(dataset, "train"), data.load(dataset, "test")
        test_cov = np.cov((2.0 * test - 1).T, bias=True)
        n_two = int((gates.weights(gate_list) == 2).sum())
        for mode in sparsify.MODES:
            for fraction, selection, seed in variants():
                mask = sparsify.keep_mask(theta, gate_list, fraction, selection, mode,
                                          seed, train_data)
                row = {"dataset": dataset, "mode": mode, "fraction": fraction,
                       "selection": selection, "seed": seed,
                       "two_qubit_gates": sparsify.n_keep(n_two, fraction),
                       "all_gates": int(mask.sum())}
                row |= _exact_metrics(dataset, theta * mask, gate_list, spin_sym, test, test_cov)
                _append(rows, row, target)


def small_retrain(steps: int, source: str = "published", mode: str = "low-order",
                  datasets=config.SMALL, extra: bool = False) -> None:
    """Prune, retrain the kept angles, evaluate exactly."""
    from .retrain import retrain

    suffix = ("" if mode == "low-order" else f"_{mode}") + ("_extra" if extra else "")
    target = OUTPUTS / f"retrain_16bit_{source}{suffix}.csv"
    rows = []
    plan = [(1.0, "top", 0)]
    for fraction in (0.05, 0.01):
        plan += [(fraction, "top", 0), (fraction, "covariance", 0)]
        plan += [(fraction, "random", seed) for seed in range(3)]
    plan += [(0.0, "top", 0)]
    if extra:  # fractions needed for the second hardware run
        plan = [(0.1, "top", 0), (0.25, "top", 0)] + [(0.1, "random", k) for k in range(3)]
    for dataset in datasets:
        gate_list, _, spin_sym = gates.for_model("IqpSimulator", dataset)
        theta = train.load("IqpSimulator", dataset, source)["theta"]
        train_data, test = data.load(dataset, "train"), data.load(dataset, "test")
        test_cov = np.cov((2.0 * test - 1).T, bias=True)
        for fraction, selection, seed in plan:
            mask = sparsify.keep_mask(theta, gate_list, fraction, selection, mode,
                                      seed, train_data)
            started = time.time()
            new, run = retrain(dataset, gate_list, theta, mask, train_data, steps, seed)
            file = _theta_file(dataset, mode, fraction, selection, seed, source)
            file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(file, theta=new)
            row = {"dataset": dataset, "mode": mode, "fraction": fraction,
                   "selection": selection, "seed": seed, "all_gates": int(mask.sum()),
                   "steps": run, "seconds": round(time.time() - started, 1)}
            row |= _exact_metrics(dataset, new, gate_list, spin_sym, test, test_cov)
            _append(rows, row, target)


def _large_setup(dataset):
    gate_list, n, _ = gates.for_model("IqpSimulator", dataset)
    theta = train.load("IqpSimulator", dataset, "published")["theta"]
    values = config.hyperparameters()["IqpSimulator"][dataset]["loss_config"]["sigma"]
    batches = {round(float(s), 3): large.estimators(dataset, s, repeats=3) for s in values}
    return gate_list, theta, large.gate_matrix(gate_list, n), batches


def _large_metrics(theta, pairs, batches) -> list[dict]:
    out = []
    for sigma, batch in batches.items():
        scores = [estimator.iqp(theta, pairs) for estimator in batch]
        out.append({"sigma": sigma, "mmd2": float(np.mean(scores)),
                    **{f"mmd2_repeat{i}": s for i, s in enumerate(scores)}})
    return out


def big(datasets, fractions=FRACTIONS) -> None:
    """Pruning the published large models (all gates of weight 1 and 2), no retraining."""
    for dataset in datasets:
        target = OUTPUTS / f"prune_{dataset}.csv"
        rows = []
        gate_list, theta, pairs, batches = _large_setup(dataset)
        train_data = data.load(dataset, "train")
        n_two = int((gates.weights(gate_list) == 2).sum())
        for fraction, selection, seed in variants(fractions):
            if selection == "random" and seed > 1:
                continue
            mask = sparsify.keep_mask(theta, gate_list, fraction, selection, "low-order",
                                      seed, train_data)
            for metrics in _large_metrics(theta * mask, pairs, batches):
                row = {"dataset": dataset, "fraction": fraction, "selection": selection,
                       "seed": seed, "two_qubit_gates": sparsify.n_keep(n_two, fraction),
                       **metrics}
                _append(rows, row, target)


def big_retrain(datasets, steps: int, seeds=(0,), fractions=(0.01, 0.05)) -> None:
    """Retrain pruned large circuits; the seed picks the random gates and the optimiser noise."""
    from .retrain import retrain

    for dataset in datasets:
        extra = seeds != (0,) or fractions != (0.01, 0.05)
        target = OUTPUTS / (f"retrain_{dataset}_seeds.csv" if extra else f"retrain_{dataset}.csv")
        rows = []
        gate_list, theta, pairs, batches = _large_setup(dataset)
        train_data = data.load(dataset, "train")
        for seed in seeds:
            for fraction in fractions:
                for selection in ("top", "random"):
                    mask = sparsify.keep_mask(theta, gate_list, fraction, selection, "low-order",
                                              seed, train_data)
                    started = time.time()
                    new, run = retrain(dataset, gate_list, theta, mask, train_data, steps, seed)
                    file = _theta_file(dataset, "low-order", fraction, selection, seed, "published")
                    file.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(file, theta=new)
                    for metrics in _large_metrics(new, pairs, batches):
                        row = {"dataset": dataset, "fraction": fraction, "selection": selection,
                               "seed": seed, "steps": run,
                               "seconds": round(time.time() - started, 1), **metrics}
                        _append(rows, row, target)
