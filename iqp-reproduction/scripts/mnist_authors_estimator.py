"""Evaluate the published MNIST IQP model with the authors' own estimator (iqpopt), in chunks."""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import iqpopt as iqp
import iqpopt.gen_qml as gen
from iqp_reproduction import config, data, gates, train

n_chunks, sigma, splits = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
settings = config.hyperparameters()["IqpSimulator"]["MNIST"]
gate_list, n, _ = gates.for_model("IqpSimulator", "MNIST")
theta = jnp.array(train.load("IqpSimulator", "MNIST", "published")["theta"], dtype=jnp.float64)
model = iqp.IqpSimulator(gates=[[list(g)] for g in gate_list], **settings["model_config"])
test = data.load("MNIST", "test")
key = jax.random.key(1)
losses = []
for i, chunk in enumerate(np.array_split(test, splits)[:n_chunks]):
    key, sub = jax.random.split(key)
    t = time.time()
    loss = gen.mmd_loss_iqp(params=theta, iqp_circuit=model, ground_truth=jnp.array(chunk, dtype=int),
                            sigma=sigma, n_ops=3000, n_samples=3000, key=sub, wires=list(range(n)),
                            max_batch_ops=3000, max_batch_samples=3000)
    losses.append(float(loss)); print(i, len(chunk), losses[-1], round(time.time() - t, 1), flush=True)
sem = np.std(losses, ddof=1) / np.sqrt(len(losses)) if len(losses) > 1 else float("nan")
print("RESULT sigma", sigma, "chunk", len(chunk), "mean", np.mean(losses), "sem", sem)
