"""Read the published parameter files without allowing arbitrary code in the pickle."""

import pickle

import numpy as np

from . import config

ALLOWED = {
    ("jax._src.array", "_reconstruct_array"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.random._pickle", "__generator_ctor"),
    ("numpy.random._pickle", "__bit_generator_ctor"),
    ("numpy.random._pcg64", "PCG64"),
    ("qml_benchmarks.models.energy_based_model", "RestrictedBoltzmannMachine"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global in parameter file: {module}.{name}")
        return super().find_class(module, name)


def read(path):
    with open(path, "rb") as handle:
        return RestrictedUnpickler(handle).load()


def published(model: str, dataset: str) -> dict:
    """Published parameters as plain numpy arrays."""
    value = read(config.UPSTREAM / "training" / "trained_parameters"
                 / f"params_{model}_{dataset}.pkl")
    if model.startswith("IqpSimulator"):
        return {"theta": np.asarray(value, dtype=np.float64)}
    if model == "RestrictedBoltzmannMachine":
        return {
            "weights": value.components_,
            "visible": value.intercept_visible_,
            "hidden": value.intercept_hidden_,
        }
    return flatten_ebm(value)


def flatten_ebm(tree) -> dict:
    layers = tree["params"]
    out = {}
    for index in range(len(layers)):
        out[f"kernel{index}"] = np.asarray(layers[f"Dense_{index}"]["kernel"], np.float64)
        out[f"bias{index}"] = np.asarray(layers[f"Dense_{index}"]["bias"], np.float64)
    return out
