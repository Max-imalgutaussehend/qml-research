"""Tables: exact evaluation (16 bits) and the paper's estimator (large datasets)."""

import numpy as np
import pandas as pd

from . import config, data, exact, train


def sigmas(dataset: str) -> list[float]:
    return config.hyperparameters()["IqpSimulator"][dataset]["loss_config"]["sigma"]


def paper_sigmas(dataset: str) -> np.ndarray:
    values = sigmas(dataset)
    return np.linspace(min(values), max(values), 10).round(5)


def exact_rows(dataset: str, sources: list[str]) -> pd.DataFrame:
    test = data.load(dataset, "test")
    train_data = data.load(dataset, "train")
    entries = [("train data", "-", np.bincount(exact.indices(train_data), minlength=2**16)
                / len(train_data))]
    entries.append(("uniform", "-", np.full(2**16, 2.0**-16)))
    for source in sources:
        for model in config.MODELS:
            try:
                stored = train.load(model, dataset, source)
            except FileNotFoundError:
                continue
            entries.append((model, source, exact.model_probs(model, stored, dataset)))
    test_cov = np.cov((2.0 * test - 1).T, bias=True)
    rows = []
    for model, source, probs in entries:
        row = {"dataset": dataset, "model": model, "source": source}
        for sigma in sigmas(dataset):
            row[f"mmd2_sigma{sigma}"] = exact.mmd2(probs, test, sigma)
        grid = [exact.mmd2(probs, test, s) for s in paper_sigmas(dataset)]
        row["mmd2_mean_paper_grid"] = float(np.mean(grid))
        row["test_nll"] = np.nan if model == "train data" else exact.nll(probs, test)
        row["cov_rmse"] = float(np.sqrt(np.mean((exact.covariance(probs, 16) - test_cov) ** 2)))
        rows.append(row)
    return pd.DataFrame(rows)


def published_table(dataset: str) -> pd.DataFrame:
    """The MMD values the authors committed, averaged over their sigma grid."""
    table = pd.read_csv(config.UPSTREAM / "plots" / "tables" / f"{dataset}-mmd_loss.csv")
    table = table[table.sigma.between(min(sigmas(dataset)) - 1e-4, max(sigmas(dataset)) + 1e-4)]
    grouped = table.groupby("model")[["loss", "loss_std"]].mean()
    return grouped.rename(columns={"loss": "authors_mmd2", "loss_std": "authors_stderr"})


def reproduce_small(sources: list[str]) -> pd.DataFrame:
    frames = []
    for dataset in config.SMALL:
        frame = exact_rows(dataset, sources)
        frames.append(frame.merge(published_table(dataset), left_on="model",
                                  right_index=True, how="left"))
    return pd.concat(frames, ignore_index=True)
