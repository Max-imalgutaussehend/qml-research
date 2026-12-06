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
  the same number is clearly worse. This is the strongest result of the study. It holds
  over three retraining seeds (0 to 2, 5%, σ=9.89): top 0.00104 ± 0.00002, random
  0.00258 ± 0.00006, full model 0.0011 (`outputs/retrain_MNIST_seeds.csv`).
- **dwave:** retraining helps, and choice by |θ| is better than random, but both stay far
  from the full model.
- **genomic-805:** retraining helps a lot, choice by |θ| is slightly better than random,
  and the result is still five times worse than the full model.
- Runs are limited to 1000 steps and one seed (three for MNIST at 5%); several stopped on the convergence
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

## Hardware runs (IBM ibm_kingston)

Retrained circuits with gates on one and two qubits only were run on `ibm_kingston`
(156 qubits, Heron), 10,000 shots each, with dynamical decoupling and no error
mitigation. Run 1 (5 circuits, 1 job) was a first test; run 2 (42 circuits, 1 job)
compares selection rules at equal gate counts, with repeats on different qubits.
All commands run in this folder; **only a person submits jobs**: `plan`, `fetch` and
`analyze` send nothing, and `submit` needs `--yes-submit` plus a typed confirmation.

```bash
uv add qiskit-ibm-runtime    # once; save the account with QiskitRuntimeService.save_account
uv run follow-up-study retrain --steps 3000 --extra           # circuits for run 2
uv run follow-up-study hardware plan --campaign run2
uv run follow-up-study hardware submit --campaign run2                 # dry run: prints the cost
uv run follow-up-study hardware submit --campaign run2 --yes-submit    # typed confirmation
uv run follow-up-study hardware fetch --campaign run2                  # after an interruption
uv run follow-up-study hardware analyze --campaign run2
```

`plan` transpiles for the backend and estimates the QPU time (circuit duration,
repetition delay, assumed overheads, safety factor 1.5). It compares that with the
remaining free budget that IBM reports and writes `plan.json`. `submit` refuses to run if
the plan failed, a circuit file changed, or jobs were submitted before. The check of the
transpiled circuits differs between the runs: run 1 sampled the circuit with a matrix
product state and compared means and covariances; for run 2 the transpiled circuit
(layout, routing, measurement mapping) is simulated as a matrix product state of bond
dimension 256, which is exact for 16 qubits, and its whole distribution must equal the
exact one (total variation distance below 1e-6; unit tests in `tests/test_hardware.py`).
The run 1 circuit files pass the same check. QPU time used: run 1 16 s (estimate 28 s),
run 2 114 s (estimate 160 s, 240 s with the safety factor).

Squared MMD against the test data, ideal (noise-free, exact) and measured. Lower is
better; a uniform distribution gives 0.029 / 0.069 on `2D_ising` and 0.038 / 0.115 on
`8_blobs` (σ = 0.6 / 1.3).

**Run 1** (one circuit each, selection by |θ|):

| Circuit | CZ | σ=0.6 ideal | σ=0.6 hardware | σ=1.3 ideal | σ=1.3 hardware |
|---|---|---|---|---|---|
| 2D_ising, 100% | 419 | 0.0002 | 0.021 | 0.0007 | 0.036 |
| 2D_ising, 5% | 91 | 0.0018 | 0.0084 | 0.0033 | 0.0067 |
| 2D_ising, 1% | 31 | 0.0024 | 0.0077 | 0.0030 | 0.0045 |
| 8_blobs, 100% | 500 | 0.023 | 0.032 | 0.013 | 0.036 |
| 8_blobs, 5% | 12 | 0.033 | 0.033 | 0.027 | 0.028 |

**Run 2** (mean over the circuits in the "Circuits" column; same circuit on different
qubits, or three random selections; ± is the standard deviation over those circuits;
CZ counts differ between selections because of routing):

`2D_ising`:

| Selection | Kept | Circuits | CZ | σ=0.6 ideal | σ=0.6 hardware ± sd | σ=1.3 ideal | σ=1.3 hardware ± sd |
|---|---|---|---|---|---|---|---|
| top \|θ\| | 100% | 2 | 475 | 0.0002 | 0.0174 ± 0.0008 | 0.0007 | 0.0281 ± 0.0019 |
| top \|θ\| | 25% | 2 | 196 | 0.0007 | 0.0090 ± 0.0010 | 0.0016 | 0.0103 ± 0.0013 |
| top \|θ\| | 10% | 2 | 114 | 0.0015 | 0.0105 ± 0.0009 | 0.0023 | 0.0104 ± 0.0005 |
| top \|θ\| | 5% | 2 | 89 | 0.0018 | 0.0082 ± 0.0013 | 0.0033 | 0.0062 ± 0.0015 |
| top \|θ\| | 1% | 2 | 31 | 0.0024 | 0.0087 ± 0.0002 | 0.0030 | 0.0052 ± 0.0001 |
| random | 10% | 3 | 109 | 0.0013 | 0.0093 ± 0.0015 | 0.0024 | 0.0087 ± 0.0026 |
| random | 5% | 3 | 64 | 0.0019 | 0.0079 ± 0.0004 | 0.0027 | 0.0058 ± 0.0002 |
| random | 1% | 3 | 38 | 0.0024 | 0.0084 ± 0.0013 | 0.0029 | 0.0050 ± 0.0014 |
| covariance | 5% | 2 | 85 | 0.0017 | 0.0110 ± 0.0013 | 0.0021 | 0.0104 ± 0.0030 |

`8_blobs`:

| Selection | Kept | Circuits | CZ | σ=0.6 ideal | σ=0.6 hardware ± sd | σ=1.3 ideal | σ=1.3 hardware ± sd |
|---|---|---|---|---|---|---|---|
| top \|θ\| | 100% | 2 | 430 | 0.0235 | 0.0316 ± 0.0007 | 0.0125 | 0.0327 ± 0.0029 |
| top \|θ\| | 25% | 2 | 140 | 0.0297 | 0.0313 ± 0.0002 | 0.0206 | 0.0248 ± 0.0003 |
| top \|θ\| | 10% | 2 | 36 | 0.0310 | 0.0318 ± 0.0002 | 0.0236 | 0.0245 ± 0.0001 |
| top \|θ\| | 5% | 2 | 12 | 0.0330 | 0.0331 ± 0.0002 | 0.0268 | 0.0280 ± 0.0001 |
| top \|θ\| | 1% | 2 | 2 | 0.0350 | 0.0350 ± 0.0001 | 0.0303 | 0.0303 ± 0.0003 |
| random | 10% | 3 | 33 | 0.0341 | 0.0345 ± 0.0004 | 0.0289 | 0.0297 ± 0.0007 |
| random | 5% | 3 | 12 | 0.0348 | 0.0349 ± 0.0004 | 0.0303 | 0.0305 ± 0.0007 |
| random | 1% | 3 | 2 | 0.0350 | 0.0351 ± 0.0000 | 0.0307 | 0.0308 ± 0.0002 |
| covariance | 5% | 2 | 15 | 0.0333 | 0.0337 ± 0.0002 | 0.0288 | 0.0294 ± 0.0001 |

- Fewer gates help on hardware. The full `2D_ising` circuit (475 CZ) reaches 0.017 and
  0.028 at the two bandwidths, all pruned ones 0.008 to 0.011 and 0.005 to 0.010,
  although the ideal values are worse. Between 31 and about 200 CZ gates the hardware
  value hardly changes for `2D_ising`; a plausible reason is readout and other noise that
  does not depend on the gate count, which was not tested.
- **Selecting by |θ| brings no measurable benefit on hardware at equal gate count on
  `2D_ising`**: 0.0082 against 0.0079 at 5%, 0.0087 against 0.0084 at 1% (spread about
  0.001). Covariance selection is not better. This agrees with the retraining results
  above.
- On `8_blobs` the hardware values follow the ideal ones (excess of 0.0001 to 0.0016);
  top |θ| is better than random there because the retrained model is better ideally, not
  because it is more robust to noise. At σ=1.3 the top 10% and 25% circuits (0.0245,
  0.0248) beat the full circuit (0.0327).
- Spread comes from two or three circuits per entry; entries with one standard deviation
  of overlap should not be ranked.

## Limits

- One trained model per dataset (the published parameters); no repetition over
  training seeds of the starting model.
- Retraining uses the original hyperparameters; one seed per choice, except MNIST at 5% (three seeds).
- Large datasets are judged by the squared MMD only, estimated over all 10,000 test
  images. The authors' estimator on chunks of 500 images gives larger values (see
  `../iqp-reproduction/`); all comparisons in this study use one estimator.
- Hardware: 16-qubit circuits only, two jobs, one backend and day. The pruned large
  circuits do not fit on 156 qubits, and sampling them with a matrix product state is
  not verified: those results above are not converged.
