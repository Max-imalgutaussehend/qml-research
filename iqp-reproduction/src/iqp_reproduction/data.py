"""Datasets: fetch the paper repository and the large public datasets, load bit arrays."""

import gzip
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

DWAVE_URL = "https://zenodo.org/records/7250436/files/datasets.tar.gz?download=1"
GENOMIC_URL = (
    "https://gitlab.inria.fr/ml_genetics/public/artificial_genomes/-/raw/"
    "29c1ef7cf242e842df4360abae2eebeec995f40e/1000G_real_genomes/805_SNP_1000G_real.hapt"
)
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/{}"


def fetch_upstream() -> None:
    target = config.UPSTREAM.parent
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", config.UPSTREAM_URL, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", config.UPSTREAM_COMMIT],
                       check=True)


def path(name: str, split: str) -> Path:
    folder, pattern = config.DATASET_FILES[name]
    if name in config.SMALL:
        return config.UPSTREAM / "datasets" / folder / pattern.format(split)
    return config.DATA / folder / pattern.format(split)


def load(name: str, split: str) -> np.ndarray:
    values = pd.read_csv(path(name, split), header=None).to_numpy()
    if values.min() < 0:
        values = (1 + values) // 2
    values = values.astype(np.int8)
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"{name}/{split} is not binary")
    return values


def _download(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
    return target


def _save(name: str, train: np.ndarray, test: np.ndarray) -> None:
    for split, values in (("train", train), ("test", test)):
        target = path(name, split)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(target, values, fmt="%d", delimiter=",")


def prepare_genomic() -> None:
    raw = _download(GENOMIC_URL, config.DATA / "genomic" / "raw" / "805_SNP_1000G_real.hapt")
    values = pd.read_csv(raw, sep=r"\s+", header=None).drop(columns=[0, 1]).to_numpy()
    np.random.seed(666)  # same split as the paper script
    train, test = train_test_split(values, test_size=1 / 3)
    _save("genomic-805", train, test)


def prepare_mnist() -> None:
    raw = _download(MNIST_URL.format("train-images-idx3-ubyte.gz"),
                    config.DATA / "MNIST" / "raw" / "train-images-idx3-ubyte.gz")
    with gzip.open(raw) as handle:
        images = np.frombuffer(handle.read(), np.uint8, offset=16).reshape(-1, 784)
    binary = (images / 256 > 0.5).astype(int)
    # as in the paper script: both parts come from the 60,000 training images
    _save("MNIST", binary[:50000], binary[-10000:])


def prepare_dwave() -> None:
    folder = config.DATA / "dwave" / "raw"
    archive = _download(DWAVE_URL, folder / "datasets.tar.gz")
    stem = "datasets/484-z8-100mus/{}-484spins-3nn-uniform-100mus.npy"
    wanted = {stem.format(split) for split in ("train", "test")}
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.removeprefix("./") in wanted]
        tar.extractall(folder, members=members, filter="data")
    arrays = {s: np.load(folder / stem.format(s), allow_pickle=False) for s in ("train", "test")}
    train, test = (((1 + a.reshape(len(a), -1)) / 2).astype(int) for a in arrays.values())
    _save("dwave", train[:10000], test)


PREPARE = {"genomic-805": prepare_genomic, "MNIST": prepare_mnist, "dwave": prepare_dwave}
