"""Retrain the remaining parameters after pruning, with the paper's loss and optimiser."""

import numpy as np
from iqp_reproduction import config


def retrain(dataset: str, gate_list, theta, mask, train_data, steps: int, seed: int):
    import iqpopt.gen_qml as gen
    import jax.numpy as jnp
    from iqpopt import IqpSimulator, Trainer

    settings = config.hyperparameters()["IqpSimulator"][dataset]
    kept = [[list(gate_list[i])] for i in np.flatnonzero(mask)]
    circuit = IqpSimulator(gates=kept, **settings["model_config"])
    x = jnp.array(train_data, dtype=int)
    trainer = Trainer(loss=gen.mmd_loss_iqp, **settings["trainer_config"])
    kwargs = dict(settings["loss_config"], iqp_circuit=circuit, ground_truth=x, sqrt_loss=False,
                  params=jnp.array(theta[mask]), wires=list(range(x.shape[1])))
    interval = min(settings["train_config"]["convergence_interval"], max(steps // 4, 1))
    trainer.train(n_iters=steps, convergence_interval=interval, loss_kwargs=kwargs,
                  random_state=seed)
    result = np.zeros_like(theta)
    result[mask] = np.asarray(trainer.final_params)
    return result, len(trainer.losses)
