# Reproduction: IQP Born machines trained on classical hardware

Paper: E. Recio-Armengol, S. Ahmed, J. Bowles, "Train on classical, deploy on quantum:
scaling generative quantum machine learning to a thousand qubits", arXiv:2503.02934.
Authors' code and published parameters:
[XanaduAI/scaling-gqml](https://github.com/XanaduAI/scaling-gqml) (Apache 2.0), pinned
in `src/iqp_reproduction/config.py`. Circuits and training use `iqpopt` and
`qml-benchmarks`, pinned in `pyproject.toml`.

## Setup

Run all commands in this folder.

```bash
uv sync
uv run iqp-reproduction prepare-data                          # paper repository
uv run iqp-reproduction prepare-data dwave genomic-805 MNIST  # large datasets
uv run pytest
```

## Commands

```bash
uv run iqp-reproduction evaluate --sources published       # 16 bit, published parameters
./train_all.sh 0                                           # retrain all four models
uv run iqp-reproduction evaluate --sources published seed0
uv run iqp-reproduction evaluate-large                     # 484 to 805 qubits
uv run iqp-reproduction mps-check --bonds 1 2 4 8 16 32 64
```

Results are written to `outputs/`.

## Method

- Models: IQP circuit, "bitflip" model (the same gates as a classical stochastic
  circuit), restricted Boltzmann machine, deep energy-based model.
- 16-bit datasets (`2D_ising`, `8_blobs`): all 2^16 probabilities are computed exactly.
  This gives the squared MMD without sampling noise on the model side, the test negative
  log likelihood (NLL) and the error of the pairwise covariances.
- Large datasets (`dwave` 484 bit, `genomic-805`, `MNIST` 784 bit): own chunked
  estimator of the squared MMD (2000 operators, 2000 samples, 3 repeats, at most 10,000
  test rows).

## Results: 16 bit, published parameters

"MMD²" is the mean over the paper's bandwidth grid, lower is better.

| Dataset | Model | MMD² (ours, exact) | MMD² (authors) | Test NLL |
|---|---|---|---|---|
| 2D_ising | IQP | 0.00016 | -0.00009 ± 0.00017 | 7.82 |
| 2D_ising | Bitflip | 0.00008 | 0.00000 ± 0.00023 | 7.52 |
| 2D_ising | RBM | 0.0049 | 0.0039 ± 0.0007 | 7.78 |
| 2D_ising | DeepEBM | 0.00041 | 0.00026 ± 0.00021 | 7.53 |
| 8_blobs | IQP | 0.0023 | 0.0021 ± 0.0001 | 6.35 |
| 8_blobs | Bitflip | 0.026 | 0.026 ± 0.001 | 6.67 |
| 8_blobs | RBM | 0.039 | 0.038 ± 0.002 | 5.65 |
| 8_blobs | DeepEBM | 0.00017 | -0.00016 ± 0.00032 | 5.34 |

The authors estimate from samples (unbiased, can be negative). For comparison, the
training data itself reaches 0.00017 on both datasets.

- The IQP model beats the bitflip model clearly on `8_blobs`. On `2D_ising` the
  published bitflip model is slightly better than the IQP model.
- DeepEBM is the best of the published models on `8_blobs`.

## Results: 16 bit, own training

See `outputs/reproduction_16bit.csv`.

IQP and bitflip models: one run (seed 0) with the published hyperparameters. RBM and
DeepEBM: three seeds. MMD² as above (mean over the bandwidth grid).

| Dataset | Model | Published | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| 2D_ising | IQP | 0.00016 | 0.00020 | | |
| 2D_ising | Bitflip | 0.00008 | 0.00007 | | |
| 2D_ising | RBM | 0.0049 | 0.0068 | 0.0013 | 0.0015 |
| 2D_ising | DeepEBM | 0.00041 | 0.0082 | 0.0023 | 0.00087 |
| 8_blobs | IQP | 0.0023 | 0.0023 | | |
| 8_blobs | Bitflip | 0.026 | 0.026 | | |
| 8_blobs | RBM | 0.039 | 0.014 | 0.019 | 0.015 |
| 8_blobs | DeepEBM | 0.00017 | 0.0013 | 0.0027 | 0.00068 |

- Own IQP runs match the published ones (test NLL 7.820 against 7.824 on `2D_ising`,
  6.313 against 6.355 on `8_blobs`).
- DeepEBM varies strongly between seeds and never reaches the published value on
  `8_blobs`; RBM is better than the published one there. The baselines are therefore
  less certain than the IQP result. The test NLL of both stays close to the published
  value.

## Results: large datasets, published parameters

Squared MMD at the smallest and largest bandwidth.

| Dataset | σ | IQP ours | IQP authors | Bitflip ours | Bitflip authors |
|---|---|---|---|---|---|
| dwave | 3.93 | 0.0037 | 0.0042 | 0.0100 | 0.0105 |
| dwave | 7.76 | 0.0072 | 0.0076 | 0.042 | 0.044 |
| genomic-805 | 4.26 | 0.000069 | 0.000066 | 0.00012 | 0.00015 |
| genomic-805 | 10.02 | 0.00106 | 0.00110 | 0.0070 | 0.0071 |
| MNIST | 3.38 | 0.0014 | 0.0020 | 0.0028 | 0.0034 |
| MNIST | 9.89 | 0.0011 | 0.0031 | 0.0026 | 0.0047 |

The ranking of IQP against bitflip is the same as in the paper. `dwave` and
`genomic-805` agree closely. On MNIST our values are lower than the authors', and this
comes from the evaluation, not the model. The authors split the 10,000 test images into
20 chunks of 500 and average the iqpopt loss over them (`plots/calc_mmd_loss.py`). Running
that code (3000 operators, 3000 samples, 20 chunks) on the same published IQP model gives
0.0032 at σ=9.89 and 0.0020 at σ=3.39, the authors' 0.0031 and 0.0020. The same code on
all 10,000 images in one chunk gives 0.0011, our value. The estimator therefore returns
larger values for small chunks, by about 1/(chunk size) (0.002 at 500); that this is its
bias was not derived. The table above uses all test images, so it is smaller than the
paper's numbers for MNIST; the comparison with the bitflip model is made with the same
estimator and is unaffected. Only one model (IQP) was re-evaluated with the authors' code
(`uv run python scripts/mnist_authors_estimator.py <chunks> <sigma> <splits>`, for example
`20 9.88686 20` for the authors' setting and `1 9.88686 1` for all images at once).

## Matrix product states

The full 16-qubit circuit for `2D_ising` (2516 gates on up to four qubits), sampled with
Qiskit Aer's `matrix_product_state` method, compared with the exact distribution
(total variation distance, TVD):

| Bond dimension | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| TVD | 0.83 | 0.66 | 0.42 | 0.37 | 0.32 |
| Test NLL (exact: 7.82) | 26.2 | 9.40 | 8.22 | 8.13 | 7.99 |

A truncated matrix product state does not represent this circuit well. Larger bond
dimensions were too slow here and are not reported.

## Limits

- Not reproduced: the scale-free dataset (1000 bit, the data files are not in the
  authors' repository) and the spin glass dataset.
- Large models: only the published parameters were evaluated, nothing was retrained.
  RBM and DeepEBM were not evaluated on the large datasets.
- Hyperparameters are the authors' published best values; no new search.
