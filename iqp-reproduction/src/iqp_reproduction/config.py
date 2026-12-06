"""Paths and settings shared by the reproduction."""

from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parent
DATA = ROOT / "data"
UPSTREAM = DATA / "upstream" / "paper"
UPSTREAM_URL = "https://github.com/XanaduAI/scaling-gqml"
UPSTREAM_COMMIT = "8e5620cfa71f9a4e4254597b2dfe1692231d3723"
OUTPUTS = PROJECT / "outputs"

SMALL = ("2D_ising", "8_blobs")
LARGE = ("dwave", "genomic-805", "MNIST")
MODELS = ("IqpSimulator", "IqpSimulatorBitflip", "RestrictedBoltzmannMachine", "DeepEBM")

DATASET_FILES = {
    "2D_ising": ("ising/2d_random_lattice_dataset", "ising_4_4_T_3_{}.csv"),
    "8_blobs": ("blobs/8_blobs_dataset", "16_spins_8_blobs_{}.csv"),
    "dwave": ("dwave", "dwave_X_{}.csv"),
    "genomic-805": ("genomic", "805_SNP_1000G_real_{}.csv"),
    "MNIST": ("MNIST", "x_{}.csv"),
}


def hyperparameters() -> dict:
    with open(UPSTREAM / "training" / "best_hyperparameters.yaml") as handle:
        return yaml.safe_load(handle)
