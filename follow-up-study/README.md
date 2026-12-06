# Follow-up Study: sparsifying the two-qubit gates

**Question:** In the trained IQP circuit Born machines of `../iqp-reproduction/`, what
happens if only the two-qubit gates with the largest angles |θ| are kept, for example
the top 1% or 5%? Fewer two-qubit gates mean cheaper circuits on hardware and in matrix
product state simulation.

## Setup

Run all commands in this folder, after the setup of `../iqp-reproduction/`.

```bash
uv sync
uv run follow-up-study prune                      # 16 bit, no retraining, exact
uv run follow-up-study retrain --steps 3000       # 16 bit, pruned to 1+2 body, retrained
uv run follow-up-study retrain --mode two-body --datasets 2D_ising
uv run follow-up-study mps                        # bond dimension and CZ cost
uv run follow-up-study prune-large                # dwave, genomic-805, MNIST
uv run follow-up-study retrain-large --steps 1000
uv run follow-up-study mps-large --datasets dwave --fraction 0.01 --bond 16
uv run pytest
```

Results are written to `outputs/*.csv`.

## Method

- Two-qubit gates are ranked by |θ|; the top 50, 25, 10, 5, 1 and 0% are kept.
  Single-qubit gates are always kept.
- Controls: the same number of gates chosen at random, or by the absolute covariance of
  the training data for the two qubits.
- The 16-bit models also contain gates on more than two qubits. Mode `two-body` keeps
  them and prunes only two-qubit gates. Mode `low-order` removes them, so the circuit
  has gates on one and two qubits only. The large models have no higher-order gates.
- Pruning is evaluated twice: with the remaining angles unchanged, and after retraining
  them (starting from the old values, the paper's loss and optimiser).
- Starting point are the authors' published parameters.

## Results: pruning without retraining

Squared MMD at the smallest bandwidth for 16 bit (exact), at the largest bandwidth for
the large datasets (estimator). Lower is better.

| Kept two-qubit gates | 2D_ising (two-body) | 8_blobs (two-body) | dwave | genomic-805 | MNIST |
|---|---|---|---|---|---|
| 100% | 0.00009 | 0.0012 | 0.0072 | 0.0011 | 0.0011 |
| top 50% | 0.0044 | 0.0013 | 0.0093 | 0.0014 | 0.0011 |
| top 25% | 0.0075 | 0.0016 | 0.016 | 0.0037 | 0.0010 |
| top 10% | 0.0074 | 0.0022 | 0.032 | 0.010 | 0.0019 |
| top 5% | 0.0072 | 0.0029 | 0.039 | 0.015 | 0.0041 |
| top 1% | 0.0064 | 0.0051 | 0.047 | 0.022 | 0.014 |
| random 5% | 0.0063 | 0.0068 | 0.050 | 0.021 | 0.021 |
| 0% | 0.0063 | 0.0069 | 0.052 | 0.024 | 0.023 |

- Top 1% and top 5% lose much of the quality of the full model.
- On the large datasets and on `8_blobs`, choosing by |θ| is better than random
  choice. How much can be removed depends on the data: MNIST keeps its quality with the
  top 25%, while `dwave` and `genomic-805` already lose quality at 50%.
- On `2D_ising` choosing by |θ| brings no benefit below 50%.

## Results: after retraining

16 bit, exact. MMD² at σ = 0.6 and test negative log likelihood (NLL).

| Kept two-qubit gates | 2D_ising two-body | | 2D_ising low-order | | 8_blobs low-order | |
|---|---|---|---|---|---|---|
| | MMD² | NLL | MMD² | NLL | MMD² | NLL |
| 100% | 0.00014 | 7.82 | 0.0002 | 7.92 | 0.023 | 6.83 |
| top 5% | 0.00012 | 7.80 | 0.0018 | 8.53 | 0.033 | 8.50 |
| random 5% (3 seeds) | 0.00012–0.00018 | 7.81–7.82 | 0.0018–0.0019 | 8.36–8.45 | 0.034–0.035 | 8.59–8.88 |
| covariance 5% | 0.00011 | 7.81 | 0.0017 | 8.32 | 0.033 | 8.69 |
| top 1% | 0.00013 | 7.80 | 0.0024 | 8.47 | 0.035 | 8.82 |
| 0% | 0.00012 | 7.80 | 0.0024 | 8.46 | 0.035 | 8.89 |

- `2D_ising` with higher-order gates kept: after retraining, removing **all** two-qubit
  gates costs nothing. The gates on three and four qubits compensate for them.
- Circuits with only one- and two-qubit gates: after retraining, top |θ| is no better
  than random or covariance choice.
- `8_blobs` cannot be fitted well with one- and two-qubit gates even with all of them
  (0.023 against 0.0012 for the full model), so that column says little about pruning.

Large datasets, retrained for at most 1000 steps, MMD² at the largest bandwidth:

| Kept | dwave top | dwave random | genomic-805 top | genomic-805 random | MNIST top | MNIST random |
|---|---|---|---|---|---|---|
| full model, no pruning | 0.0072 | | 0.0011 | | 0.0011 | |
| 5%, not retrained | 0.039 | 0.050 | 0.015 | 0.021 | 0.0041 | 0.021 |
| 5%, retrained | 0.030 | 0.039 | 0.0057 | 0.0065 | 0.0010 | 0.0027 |
| 1%, not retrained | 0.047 | 0.051 | 0.022 | 0.024 | 0.014 | 0.023 |
| 1%, retrained | 0.039 | 0.041 | 0.0068 | 0.0069 | 0.0018 | 0.0027 |

- **MNIST:** with retraining, the top 5% of the two-qubit gates (about 15,000 of
  307,000) reach the quality of the full model; the top 1% are close. Random choice of
  the same number is clearly worse. This is the strongest result of the study.
- **dwave:** retraining helps, and choice by |θ| is better than random, but both stay far
  from the full model.
- **genomic-805:** retraining helps a lot, choice by |θ| is slightly better than random,
  and the result is still five times worse than the full model.
- Runs are limited to 1000 steps and one seed; several stopped on the convergence
  criterion after 670 to 940 steps, the `dwave` top-5% run at the limit. Differences of
  a few percent between top and random on `genomic-805` are within what one seed can
  show.

## Results: simulation and gate cost

16 qubits, one- and two-qubit gates only, pruned by |θ|. CZ count after transpiling to
a heavy-hex coupling map; χ is the matrix product state bond dimension.

| Kept | 2D_ising CZ | χ needed | 8_blobs CZ | χ needed |
|---|---|---|---|---|
| 100% | 441 | TVD 0.039 at χ=32 | 412 | TVD 0.006 at χ=32 |
| 25% | 211 | TVD 0.028 at χ=32 | 140 | TVD 0.0001 at χ=32 |
| 10% | 120 | 32 (exact) | 42 | 4 (exact) |
| 5% | 78 | 4 (exact) | 12 | 2 (exact) |
| 1% | 53 | 2 (exact) | 2 | 2 (exact) |

The cheap circuits are also the ones that fit the data badly (table above).

Large circuits: an upper bound on log2 of the bond dimension needed for exact
simulation (from the gates crossing a cut, checked at ten cuts, so only indicative) is
about 12 for `dwave`, 91 for MNIST and 211 for `genomic-805` at the top 1%. `dwave` at
the top 1%, 2000 samples, MMD² at σ = 7.76 (estimator: 0.047): χ=4 gives 0.0514,
χ=16 0.0499, χ=64 0.0493 (4.5 minutes). χ=256 did not finish in the time limit. The
sampling noise of these 2000-sample values has not been measured.

## Limits

- One trained model per dataset (the published parameters); no repetition over
  training seeds of the starting model.
- Retraining uses the original hyperparameters and one seed per choice.
- Large datasets are judged by the squared MMD only.
- The MNIST reproduction does not match the authors' values (see
  `../iqp-reproduction/`).
- No quantum hardware. Sampling the pruned large circuits is not verified: the matrix
  product state results above are not converged.
