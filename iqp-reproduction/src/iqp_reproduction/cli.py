"""Command line entry point."""

import argparse

import numpy as np
import pandas as pd

from . import config, data, evaluate, exact, gates, large, mps, train


def mps_check(source: str, bonds: list[int], datasets: list[str]) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        stored = train.load("IqpSimulator", dataset, source)
        gate_list, n, spin_sym = gates.for_model("IqpSimulator", dataset)
        reference = exact.iqp_probs(stored["theta"], gates.masks(gate_list), n, spin_sym)
        test = data.load(dataset, "test")
        circuit = mps.build(stored["theta"], gate_list, n, spin_sym)
        for bond in bonds:
            probs = np.abs(mps.state(circuit, bond)) ** 2
            probs /= probs.sum()
            rows.append({"dataset": dataset, "source": source, "max_bond": bond,
                         "tvd_to_exact": 0.5 * np.abs(probs - reference).sum(),
                         "mmd2_sigma0.6": exact.mmd2(probs, test, 0.6),
                         "test_nll": exact.nll(probs, test)})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(prog="iqp-reproduction")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-data")
    prepare.add_argument("datasets", nargs="*", choices=[*config.LARGE, []])
    training = sub.add_parser("train")
    training.add_argument("--dataset", required=True, choices=config.SMALL)
    training.add_argument("--model", required=True, choices=config.MODELS)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--max-steps", type=int)
    tables = sub.add_parser("evaluate")
    tables.add_argument("--sources", nargs="+", default=["published"])
    big = sub.add_parser("evaluate-large")
    big.add_argument("--datasets", nargs="+", default=list(config.LARGE), choices=config.LARGE)
    check = sub.add_parser("mps-check")
    check.add_argument("--source", default="published")
    check.add_argument("--datasets", nargs="+", default=["2D_ising"], choices=config.SMALL)
    check.add_argument("--bonds", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 256])
    args = parser.parse_args()

    if args.command == "prepare-data":
        data.fetch_upstream()
        for name in args.datasets:
            data.PREPARE[name]()
            print("prepared", name)
        return
    if args.command == "train":
        train.train(args.model, args.dataset, args.seed, args.max_steps)
        return
    config.OUTPUTS.mkdir(exist_ok=True)
    if args.command == "evaluate":
        frame, name = evaluate.reproduce_small(args.sources), "reproduction_16bit.csv"
    elif args.command == "evaluate-large":
        frame, name = large.reproduce(args.datasets), "reproduction_large.csv"
    else:
        frame = mps_check(args.source, args.bonds, args.datasets)
        name = f"mps_check_{args.source}_{'_'.join(args.datasets)}.csv"
    frame.to_csv(config.OUTPUTS / name, index=False)
    print(frame.to_string(index=False))
