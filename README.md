# QML Research

Generative quantum machine learning: parameterised IQP circuits that are trained
classically and would be sampled on quantum hardware.

| Folder | Content |
|---|---|
| `iqp-reproduction/` | Reproduction of Recio-Armengol, Ahmed, Bowles, "Train on classical, deploy on quantum" (arXiv:2503.02934) |
| `follow-up-study/` | Own extension: what happens if only the largest two-qubit gates are kept? |
| `data/` | Paper repository and prepared datasets, shared by both subprojects, not in Git |

Most runs are local (exact calculation, classical estimators, matrix product states).
Two jobs with 16-qubit circuits on IBM hardware (`ibm_kingston`) are described in
`follow-up-study/README.md`.

## Research summary

**Reproduction.** The paper's central claim holds in our runs: an IQP circuit trained
classically with a squared-MMD loss matches the published numbers on the two 16-bit
datasets (test NLL 7.82 against 7.82 on `2D_ising`; MMD² within the authors' error bars
on `8_blobs`) and beats the classical "bitflip" baseline clearly on `8_blobs`. On the
484 to 805 bit datasets `dwave` and `genomic-805` agree with the authors' values.
On MNIST our MMD² is lower than the authors', because they average the loss over chunks
of 500 test images, which gives larger values; with their evaluation we get their number
(0.0032 against 0.0031). RBM and DeepEBM baselines vary strongly between seeds, and two
of the paper's datasets (scale-free, spin glass) were not reproduced.

**Extension: keep only the largest two-qubit gates.** Two-qubit gates were sorted by
|θ| and only the top 1% or 5% kept, compared with random and covariance-based choice,
with and without retraining of the remaining angles. Result: mixed, depending on the
dataset.

| Dataset | Top 5% / top 1% after retraining | Selection by \|θ\| vs random |
|---|---|---|
| MNIST (784 bit) | 5%: as good as the full model (MMD² 0.0010 vs 0.0011); 1%: 0.0018 | clearly better (random 0.0027; three seeds: 0.00104 ± 0.00002 vs 0.00258 ± 0.00006) |
| dwave (484 bit) | 0.030 / 0.039 vs 0.0072 full | better, but far from full model |
| genomic-805 | 0.0057 / 0.0068 vs 0.0011 full | slightly better, within one-seed noise |
| 2D_ising (16 bit, higher-order gates kept) | no loss, even with **no** two-qubit gates | no difference |
| 8_blobs (16 bit) | needs the higher-order gates; pruning without retraining: top 5% 0.0029 vs random 0.0068 | better |

- Without retraining, 1% and 5% lose most of the quality everywhere except MNIST at
  25% and above.
- A success for MNIST (the sparse circuit is as good as the full one), no success for
  `dwave` and `genomic-805`, and on `2D_ising` the question does not arise because the
  two-qubit gates are redundant.
- Hardware (`ibm_kingston`, two runs, 47 circuits): the full `2D_ising` circuit (about
  450 CZ) is close to noise (MMD² 0.017 against 0.0002 ideal), while pruned circuits with
  30 to 200 CZ reach 0.008 to 0.010, although they are worse ideally. So fewer gates pay
  off on real devices. **At equal gate count, selecting by |θ| is not better than random
  selection on hardware** (0.0082 against 0.0079 at 5%, spread about 0.001), in line with
  the retraining results on 16 bit. On `8_blobs` the hardware values follow the ideal
  ones.
- Cost side: on 16 qubits the top 5% need 12 to 78 CZ gates on a heavy-hex layout
  instead of 412 to 441, and bond dimension 2 to 4 for exact matrix product state
  simulation. For the large pruned circuits a truncated matrix product state did not
  converge (`dwave`, top 1%, bond dimension up to 64).

**Limits.** One trained model per dataset and one retraining seed per choice (three for MNIST at 5%), 1000
retraining steps for the large models, and quality judged by squared MMD only. The MNIST
claim is relative to our own full model, which differs from the authors'. Hardware
only for 16-qubit circuits (two jobs, one device); the large pruned circuits do not fit on
current devices.

Details and all numbers: `iqp-reproduction/README.md`, `follow-up-study/README.md`.
