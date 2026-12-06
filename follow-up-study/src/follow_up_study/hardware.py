"""Prepare, check and (on request of the user only) submit the 16-qubit circuits to IBM hardware.

Four steps, each its own command:

    plan     transpile for the backend, check every circuit against the exact distribution
             with a matrix product state simulation, estimate QPU time and compare it with
             the remaining free budget. Only read-only queries go to IBM.
    submit   send all circuits in as few jobs as possible. Needs --yes-submit and a typed
             confirmation in an interactive terminal. Only a person starts this.
    fetch    download the results of a job that was submitted earlier (read-only).
    analyze  compare the hardware samples with the exact distribution.

A campaign is a list of circuits (data set, fraction of two-qubit gates, selection rule,
selection seed, transpiler seed offset), see CAMPAIGNS.
"""

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from iqp_reproduction import data, evaluate, exact, gates, mps, train
from qiskit import QuantumCircuit

from . import experiments, sparsify
from .paths import OUTPUTS

BACKEND = "ibm_kingston"
SEED = 7
CHECK_VERSION = "v2"  # exact comparison of the transpiled circuit; run 1 used a sampled check
BOND = 256  # exact for 16 qubits
TVD_TOLERANCE = 1e-6

# Assumptions for the QPU time estimate. IBM bills the time the QPU is busy; the overheads
# below are guesses, hence the safety factor. The real usage of each job is printed.
JOB_OVERHEAD_S = 10.0
CIRCUIT_OVERHEAD_S = 1.0
SAFETY = 1.5
DEFAULT_REP_DELAY_S = 250e-6


def _run1():
    return [(d, f, "top", 0, 0) for d, f in [("2D_ising", 1.0), ("2D_ising", 0.05),
                                              ("2D_ising", 0.01), ("8_blobs", 1.0),
                                              ("8_blobs", 0.05)]]


def _run2():
    """Top against random and covariance at equal gate counts, more fractions, repeats.

    Layout 0, 1 and 2 are transpiler seeds, so the same circuit runs on different qubits.
    """
    out = []
    for dataset in ("2D_ising", "8_blobs"):
        out += [(dataset, 1.0, "top", 0, layout) for layout in (1, 2)]
        for fraction in (0.25, 0.1, 0.05, 0.01):
            out += [(dataset, fraction, "top", 0, layout) for layout in (0, 1)]
        for fraction in (0.1, 0.05, 0.01):
            out += [(dataset, fraction, "random", seed, 0) for seed in range(3)]
        out += [(dataset, 0.05, "covariance", 0, layout) for layout in (0, 1)]
    return out


CAMPAIGNS = {"run1": (OUTPUTS / "hardware", _run1), "run2": (OUTPUTS / "hardware_run2", _run2)}


def _folder(campaign: str):
    return CAMPAIGNS[campaign][0]


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_circuit_model(dataset: str, fraction: float, selection: str = "top", seed: int = 0):
    gate_list, n, spin_sym = gates.for_model("IqpSimulator", dataset)
    published = train.load("IqpSimulator", dataset, "published")["theta"]
    train_data = data.load(dataset, "train")
    mask = sparsify.keep_mask(published, gate_list, fraction, selection, "low-order", seed,
                              train_data)
    stored = experiments._theta_file(dataset, "low-order", fraction, selection, seed,
                                     "published")
    if not stored.exists():
        raise FileNotFoundError(f"{stored}: run `follow-up-study retrain` first")
    theta = np.load(stored)["theta"] * mask
    return gate_list, n, spin_sym, theta


def _service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(name="ibm", instance="auto")


def _remaining(service) -> dict:
    usage = service.usage()
    seconds = usage["usage_limit_seconds"]
    units = usage["usage_limit_ru"]
    return {"remaining_seconds": usage["usage_remaining_seconds"],
            "remaining_ru": usage["usage_remaining_ru"],
            "ru_per_second": units / seconds if seconds else None,
            "period_end": usage["usage_period"]["end_time"]}


def _estimate_seconds(isa, backend, shots: int) -> float:
    rep_delay = getattr(backend, "default_rep_delay", None) or DEFAULT_REP_DELAY_S
    duration = isa.estimate_duration(backend.target, unit="s")
    return shots * (duration + rep_delay) + CIRCUIT_OVERHEAD_S


def isa_distribution(isa: QuantumCircuit, n: int, bond: int = BOND) -> np.ndarray:
    """Noise-free output distribution of a transpiled circuit over its classical bits.

    Idle qubits are dropped, the rest is simulated as a matrix product state, and the
    result is marginalised and permuted to the order of the classical bits (bit i of the
    index is classical bit i). Routing, layout and measurement mapping are all included,
    so a mistake in any of them shows up as a difference to the exact distribution.
    """
    measured, used = {}, set()
    for inst in isa.data:
        qubits = [isa.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            measured[isa.find_bit(inst.clbits[0]).index] = qubits[0]
        elif inst.operation.name != "barrier":
            used.update(qubits)
    used.update(measured.values())
    active = sorted(used)
    index = {q: i for i, q in enumerate(active)}
    reduced = QuantumCircuit(len(active))
    for inst in isa.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        reduced.append(inst.operation, [index[isa.find_bit(q).index] for q in inst.qubits])
    state = mps.state(reduced, bond)
    probs = np.abs(state) ** 2
    probs /= probs.sum()
    m = len(active)
    keep = [index[measured[i]] for i in range(n)]
    tensor = probs.reshape([2] * m)  # axis a is bit m-1-a
    dropped = tuple(m - 1 - j for j in range(m) if j not in keep)
    if dropped:
        tensor = tensor.sum(axis=dropped)
    position = {bit: k for k, bit in enumerate(sorted(keep, reverse=True))}
    axes = [position[keep[n - 1 - k]] for k in range(n)]
    return tensor.transpose(axes).reshape(-1)


def _check(file, isa, probs, n: int) -> dict:
    cache_file = file.parent / "check_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    key = f"{CHECK_VERSION}:{_digest(file)}"
    if key not in cache:
        simulated = isa_distribution(isa, n)
        tvd = float(0.5 * np.abs(simulated - probs).sum())
        cache[key] = {"tvd_to_exact": tvd, "bond": BOND, "ok": bool(tvd < TVD_TOLERANCE)}
        cache_file.write_text(json.dumps(cache, indent=2))
    return cache[key]


def _physical_qubits(isa) -> list[int]:
    return sorted({isa.find_bit(q).index for inst in isa.data for q in inst.qubits
                   if inst.operation.name != "barrier"})


def plan(campaign: str, backend_name: str, shots: int, job_seconds: float,
         max_seconds: float) -> None:
    from qiskit import qpy
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    folder = _folder(campaign)
    folder.mkdir(parents=True, exist_ok=True)
    service = _service()
    backend = service.backend(backend_name)
    budget = _remaining(service)
    entries, models = [], {}
    for dataset, fraction, selection, sel_seed, layout in CAMPAIGNS[campaign][1]():
        if (dataset, fraction, selection, sel_seed) not in models:
            models[(dataset, fraction, selection, sel_seed)] = _load_circuit_model(
                dataset, fraction, selection, sel_seed)
        gate_list, n, spin_sym, theta = models[(dataset, fraction, selection, sel_seed)]
        circuit = mps.build(theta, gate_list, n, spin_sym)
        circuit.measure_all()
        pass_manager = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                                    seed_transpiler=SEED + layout)
        isa = pass_manager.run(circuit)
        name = f"{dataset}_{fraction}_{selection}{sel_seed}_L{layout}.qpy"
        file = folder / name
        with open(file, "wb") as handle:
            qpy.dump(isa, handle)
        probs = exact.iqp_probs(theta, gates.masks(gate_list), n, spin_sym)
        entry = {"dataset": dataset, "fraction": fraction, "selection": selection,
                 "selection_seed": sel_seed, "layout": layout, "file": name,
                 "sha256": _digest(file), "shots": shots,
                 "cz": isa.count_ops().get("cz", 0), "depth": isa.depth(),
                 "duration_us": isa.estimate_duration(backend.target, unit="s") * 1e6,
                 "physical_qubits": _physical_qubits(isa),
                 "estimated_seconds": _estimate_seconds(isa, backend, shots),
                 "check": _check(file, isa, probs, n)}
        entry["active_qubits"] = len(entry["physical_qubits"])
        entries.append(entry)
        print({k: v for k, v in entry.items() if k not in ("sha256", "physical_qubits")},
              flush=True)

    jobs, current = [], []
    for entry in entries:
        if current and JOB_OVERHEAD_S + sum(e["estimated_seconds"] for e in current) \
                + entry["estimated_seconds"] > job_seconds:
            jobs.append(current)
            current = []
        current.append(entry)
    jobs.append(current)
    total = sum(JOB_OVERHEAD_S + sum(e["estimated_seconds"] for e in group) for group in jobs)
    needed = total * SAFETY
    limit = min(budget["remaining_seconds"], max_seconds)
    ru = needed * budget["ru_per_second"] if budget["ru_per_second"] else None
    max_circuits = getattr(backend, "max_circuits", None) or 10**6
    checks = {
        "all circuits equal the exact distribution": all(e["check"]["ok"] for e in entries),
        "circuits fit the device": all(e["active_qubits"] <= backend.num_qubits
                                       for e in entries),
        "shots allowed": shots <= (getattr(backend, "max_shots", None) or shots),
        "circuits per job allowed": all(len(g) <= max_circuits for g in jobs),
        "estimate within budget": needed <= limit,
    }
    report = {"campaign": campaign, "backend": backend_name, "shots": shots, "seed": SEED,
              "entries": entries, "jobs": [[e["file"] for e in g] for g in jobs],
              "estimated_seconds": total, "safety_factor": SAFETY,
              "needed_seconds_with_safety": needed, "needed_ru_with_safety": ru,
              "budget": budget, "max_seconds": max_seconds, "checks": checks,
              "ok": all(checks.values())}
    (folder / "plan.json").write_text(json.dumps(report, indent=2))
    print(f"\n{len(entries)} circuits in {len(jobs)} job(s); estimated QPU time {total:.0f} s, "
          f"with safety factor {needed:.0f} s = {ru} RU; remaining {budget['remaining_seconds']} s "
          f"({budget['remaining_ru']} RU), cap {max_seconds:.0f} s")
    for name, passed in checks.items():
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    print("\nplan written to", folder / "plan.json", "| nothing was submitted")


def _load_plan(campaign: str, backend_name: str) -> dict:
    folder = _folder(campaign)
    report = json.loads((folder / "plan.json").read_text())
    if report["backend"] != backend_name:
        raise SystemExit("plan was made for another backend; run plan again")
    for entry in report["entries"]:
        if _digest(folder / entry["file"]) != entry["sha256"]:
            raise SystemExit(f"{entry['file']} changed since the plan; run plan again")
    return report


def submit(campaign: str, backend_name: str, confirmed: bool) -> None:
    """Send the planned circuits. Never called by anything except this command."""
    from qiskit import qpy
    from qiskit_ibm_runtime import SamplerV2

    folder = _folder(campaign)
    report = _load_plan(campaign, backend_name)
    if not report["ok"]:
        raise SystemExit("the plan has failed checks; nothing submitted")
    jobs_file = folder / "jobs.json"
    if jobs_file.exists():
        raise SystemExit(f"{jobs_file} exists: jobs were submitted before. Use `fetch`, or "
                         "move that file away if you really want to submit again")
    service = _service()
    budget = _remaining(service)
    limit = min(budget["remaining_seconds"], report["max_seconds"])
    if report["needed_seconds_with_safety"] > limit:
        raise SystemExit("estimate no longer fits the remaining budget; run plan again")
    print(f"campaign {campaign}, backend {backend_name}: {len(report['entries'])} circuits, "
          f"{len(report['jobs'])} job(s), {report['shots']} shots each")
    print(f"estimated QPU time {report['estimated_seconds']:.0f} s "
          f"(with safety {report['needed_seconds_with_safety']:.0f} s, "
          f"{report['needed_ru_with_safety']} RU), remaining {budget['remaining_seconds']} s")
    if not confirmed:
        raise SystemExit("dry run: add --yes-submit to submit")
    if not sys.stdin.isatty():
        raise SystemExit("submitting needs an interactive terminal")
    phrase = f"SUBMIT {len(report['jobs'])} JOBS TO {backend_name}"
    if input(f"type exactly '{phrase}' to submit: ").strip() != phrase:
        raise SystemExit("not confirmed, nothing submitted")

    backend = service.backend(backend_name)
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XpXm"
    entries = {e["file"]: e for e in report["entries"]}
    submitted, spent = [], 0.0
    for names in report["jobs"]:
        if spent > limit:
            print("cap reached, stopping before the next job")
            break
        circuits = []
        for name in names:
            with open(folder / name, "rb") as handle:
                circuits.append((qpy.load(handle)[0],))
        job = sampler.run(circuits, shots=report["shots"])
        submitted.append({"job_id": job.job_id(), "files": names})
        jobs_file.write_text(json.dumps(submitted, indent=2))  # before waiting
        print("submitted", job.job_id(), flush=True)
        result = job.result()
        _save_result(folder, job.job_id(), names, entries, result)
        used = _usage(job)
        spent += used or 0.0
        print(f"job done, QPU time used: {used} s, total {spent:.1f} s", flush=True)


def _usage(job):
    try:
        return float(job.usage())
    except Exception:  # noqa: BLE001 - usage is informational only
        return None


def _save_result(folder, job_id: str, names, entries, result) -> None:
    target = folder / "results"
    target.mkdir(exist_ok=True)
    payload = {"job_id": job_id, "circuits": []}
    for name, pub in zip(names, result, strict=True):
        payload["circuits"].append({"file": name, "counts": pub.data.meas.get_counts()})
    (target / f"{job_id}.json").write_text(json.dumps(payload))


def fetch(campaign: str, backend_name: str) -> None:
    """Download results of the jobs recorded in jobs.json (read-only)."""
    folder = _folder(campaign)
    report = _load_plan(campaign, backend_name)
    entries = {e["file"]: e for e in report["entries"]}
    service = _service()
    for record in json.loads((folder / "jobs.json").read_text()):
        job = service.job(record["job_id"])
        print(record["job_id"], job.status())
        if str(job.status()) == "DONE":
            _save_result(folder, record["job_id"], record["files"], entries, job.result())
            print("   usage", _usage(job), "s")


_TEST_TERMS = {}
_TESTS = {}


def _kernel_sum(a, b, sigma: float, block: int = 2000) -> float:
    """Sum of exp(-hamming / (2 sigma^2)) over all pairs, in blocks to bound memory."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    total, b_sum = 0.0, b.sum(1)[None, :]
    for start in range(0, len(a), block):
        part = a[start:start + block]
        hamming = part.sum(1)[:, None] + b_sum - 2 * part @ b.T
        total += float(np.exp(-hamming / (2 * sigma**2)).sum(dtype=np.float64))
    return total


def _mmd_from_samples(samples, test, sigma: float) -> float:
    """Unbiased squared MMD (Gaussian kernel); the test-test term is computed once."""
    key = (id(test), sigma)
    m = len(test)
    if key not in _TEST_TERMS:
        _TEST_TERMS[key] = (_kernel_sum(test, test, sigma) - m) / (m * (m - 1))
    n = len(samples)
    return ((_kernel_sum(samples, samples, sigma) - n) / (n * (n - 1)) + _TEST_TERMS[key]
            - 2 * _kernel_sum(samples, test, sigma) / (n * m))


def _signs(bits):
    return 2.0 * np.asarray(bits, float) - 1


def analyze(campaign: str) -> None:
    folder = _folder(campaign)
    report = json.loads((folder / "plan.json").read_text())
    for e in report["entries"]:  # run 1 was planned before these fields existed
        e.setdefault("selection", "top"), e.setdefault("selection_seed", 0)
        e.setdefault("layout", 0)
    entries = {e["file"]: e for e in report["entries"]}
    models, rows = {}, []
    for path in sorted((folder / "results").glob("*.json")):
        stored = json.loads(path.read_text())
        for item in stored["circuits"]:
            entry = entries[item["file"]]
            spec = (entry["dataset"], entry["fraction"], entry["selection"],
                    entry["selection_seed"])
            if spec not in models:
                models[spec] = _load_circuit_model(*spec)
            gate_list, n, spin_sym, theta = models[spec]
            probs = exact.iqp_probs(theta, gates.masks(gate_list), n, spin_sym)
            words = np.repeat(list(item["counts"]), list(item["counts"].values()))
            samples = np.array([[int(c) for c in w[::-1]] for w in words], np.int8)
            shots = len(samples)
            indices = (samples * (1 << np.arange(n))).sum(1)
            empirical = np.bincount(indices, minlength=len(probs)) / shots
            test = _TESTS.setdefault(entry["dataset"], data.load(entry["dataset"], "test"))
            low, high = evaluate.sigmas(entry["dataset"])
            signs = _signs(samples)
            grid = _signs((np.arange(len(probs))[:, None] >> np.arange(n)) & 1)
            ideal_cov = (grid * probs[:, None]).T @ grid
            off_diagonal = ~np.eye(n, dtype=bool)
            row = {"job": stored["job_id"], **{k: entry[k] for k in (
                "dataset", "fraction", "selection", "selection_seed", "layout", "cz", "depth")},
                "shots": shots,
                "tvd_hardware_to_ideal": 0.5 * np.abs(empirical - probs).sum(),
                "mmd2_ideal_low_sigma": exact.mmd2(probs, test, low),
                "mmd2_hardware_low_sigma": _mmd_from_samples(samples, test, low),
                "mmd2_ideal_high_sigma": exact.mmd2(probs, test, high),
                "mmd2_hardware_high_sigma": _mmd_from_samples(samples, test, high),
                "max_cov_error": float(np.abs((signs.T @ signs) / shots
                                              - ideal_cov)[off_diagonal].max())}
            row["excess_low_sigma"] = row["mmd2_hardware_low_sigma"] - row["mmd2_ideal_low_sigma"]
            row["excess_high_sigma"] = (row["mmd2_hardware_high_sigma"]
                                        - row["mmd2_ideal_high_sigma"])
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "hardware_results.csv", index=False)
    print(frame.drop(columns="job").to_string(index=False))
    summary = frame.groupby(["dataset", "selection", "fraction"]).agg(
        circuits=("cz", "size"), cz=("cz", "mean"),
        ideal_low=("mmd2_ideal_low_sigma", "mean"),
        hardware_low=("mmd2_hardware_low_sigma", "mean"),
        hardware_low_sd=("mmd2_hardware_low_sigma", "std"),
        hardware_high=("mmd2_hardware_high_sigma", "mean"),
        hardware_high_sd=("mmd2_hardware_high_sigma", "std")).reset_index()
    summary.to_csv(folder / "hardware_summary.csv", index=False)
    print()
    print(summary.to_string(index=False))
