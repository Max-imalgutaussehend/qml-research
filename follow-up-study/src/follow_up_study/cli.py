"""Command line entry point."""

import argparse

from iqp_reproduction import config

from . import experiments, hardware, simulate, sparsify
from .paths import OUTPUTS


def main() -> None:
    parser = argparse.ArgumentParser(prog="follow-up-study")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prune", "mps"):
        sub.add_parser(name).add_argument("--source", default="published")
    again = sub.add_parser("retrain")
    again.add_argument("--source", default="published")
    again.add_argument("--steps", type=int, default=3000)
    again.add_argument("--mode", default="low-order", choices=sparsify.MODES)
    again.add_argument("--datasets", nargs="+", default=list(config.SMALL), choices=config.SMALL)
    for name in ("prune-large", "retrain-large"):
        command = sub.add_parser(name)
        command.add_argument("--datasets", nargs="+", default=list(config.LARGE),
                             choices=config.LARGE)
        if name == "retrain-large":
            command.add_argument("--steps", type=int, default=1000)
    big_mps = sub.add_parser("mps-large")
    big_mps.add_argument("--datasets", nargs="+", default=["dwave"], choices=config.LARGE)
    big_mps.add_argument("--fraction", type=float, default=0.01)
    big_mps.add_argument("--bond", type=int, default=16)
    device = sub.add_parser("hardware", help="plan / submit / fetch / analyze IBM runs")
    device.add_argument("action", choices=["plan", "submit", "fetch", "analyze"])
    device.add_argument("--backend", default=hardware.BACKEND)
    device.add_argument("--shots", type=int, default=10000)
    device.add_argument("--bond", type=int, default=256, help="MPS bond dimension of the check")
    device.add_argument("--mps-shots", type=int, default=20000)
    device.add_argument("--job-seconds", type=float, default=240.0,
                        help="largest estimated QPU time of one job")
    device.add_argument("--max-seconds", type=float, default=300.0,
                        help="most QPU seconds this campaign may use, with safety factor")
    device.add_argument("--yes-submit", action="store_true",
                        help="needed for submit; a typed confirmation follows")
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    if args.command == "hardware":
        if args.action == "plan":
            hardware.plan(args.backend, args.shots, args.bond, args.mps_shots,
                          args.job_seconds, args.max_seconds)
        elif args.action == "submit":
            hardware.submit(args.backend, args.yes_submit)
        elif args.action == "fetch":
            hardware.fetch(args.backend)
        else:
            hardware.analyze()
    elif args.command == "prune":
        experiments.small(args.source)
    elif args.command == "retrain":
        experiments.small_retrain(args.steps, args.source, args.mode, args.datasets)
    elif args.command == "mps":
        simulate.mps_study(args.source)
    elif args.command == "mps-large":
        simulate.mps_large(args.datasets, args.fraction, args.bond)
    elif args.command == "prune-large":
        experiments.big(args.datasets)
    else:
        experiments.big_retrain(args.datasets, args.steps)
