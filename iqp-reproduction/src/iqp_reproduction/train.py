"""Retrain the four models with the published best hyperparameters."""

import json
import time

import numpy as np

from . import config, data, params


def run_dir(seed: int):
    return config.OUTPUTS / "checkpoints" / f"seed{seed}"


def checkpoint(model: str, dataset: str, seed: int):
    return run_dir(seed) / f"{model}_{dataset}.npz"


def _train_iqp(model: str, x: np.ndarray, settings: dict, seed: int, max_steps):
    import iqpopt.gen_qml as gen
    import jax.numpy as jnp
    from iqpopt import IqpSimulator, Trainer
    from iqpopt.utils import initialize_from_data, local_gates

    x = jnp.array(x, dtype=int)
    gate_list = local_gates(**settings["gates_config"]["kwargs"])
    circuit = IqpSimulator(gates=gate_list, **settings["model_config"],
                           bitflip=model.endswith("Bitflip"))
    initial = initialize_from_data(gate_list, x, scale=settings["init_config"]["init_scale"],
                                   param_noise=settings["init_config"]["param_noise"])
    trainer = Trainer(loss=gen.mmd_loss_iqp, **settings["trainer_config"])
    kwargs = dict(settings["loss_config"], iqp_circuit=circuit, ground_truth=x, sqrt_loss=False,
                  params=initial, wires=list(range(x.shape[1])))
    train_config = dict(settings["train_config"])
    if max_steps:
        train_config["n_iters"] = max_steps
    trainer.train(**train_config, loss_kwargs=kwargs,
                  random_state=int(np.random.randint(0, 99999)))
    return {"theta": np.asarray(trainer.final_params)}, np.asarray(trainer.losses)


def _train_rbm(x, settings, seed, max_steps):
    from qml_benchmarks.models.energy_based_model import RestrictedBoltzmannMachine

    settings = dict(settings)
    if max_steps:
        settings["n_iter"] = max_steps
    model = RestrictedBoltzmannMachine(**settings, random_state=int(np.random.randint(0, 99999)))
    model.fit(x)
    out = {"weights": model.components_, "visible": model.intercept_visible_,
           "hidden": model.intercept_hidden_}
    return out, np.array([])


def _train_ebm(x, settings, seed, max_steps):
    from qml_benchmarks.models.energy_based_model import DeepEBM

    settings = dict(settings)
    if max_steps:
        settings["max_steps"] = max_steps
    model = DeepEBM(**settings, random_state=int(np.random.randint(0, 99999)))
    model.fit(np.asarray(x, dtype=int))
    return params.flatten_ebm(model.params_), np.asarray(model.loss_history_)


def train(model: str, dataset: str, seed: int, max_steps: int | None = None) -> None:
    if dataset not in config.SMALL:
        raise ValueError("retraining is set up for the 16-bit datasets only")
    np.random.seed(seed)
    x = data.load(dataset, "train")
    settings = config.hyperparameters()[model][dataset]
    started = time.time()
    if model.startswith("IqpSimulator"):
        result, losses = _train_iqp(model, x, settings, seed, max_steps)
    elif model == "RestrictedBoltzmannMachine":
        result, losses = _train_rbm(x, settings, seed, max_steps)
    else:
        result, losses = _train_ebm(x, settings, seed, max_steps)
    target = checkpoint(model, dataset, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **result)
    np.savez(target.with_suffix(".losses.npz"), losses=losses)
    meta = {"model": model, "dataset": dataset, "seed": seed, "max_steps_override": max_steps,
            "steps_run": len(losses), "seconds": round(time.time() - started, 1)}
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def load(model: str, dataset: str, source: str) -> dict:
    """source is 'published' or 'seed<k>'."""
    if source == "published":
        return params.published(model, dataset)
    with np.load(checkpoint(model, dataset, int(source.removeprefix("seed")))) as stored:
        return dict(stored)
