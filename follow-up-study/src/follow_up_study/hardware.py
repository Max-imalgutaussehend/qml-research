"""Prepare, check and (on request of the user only) submit the 16-qubit circuits to IBM hardware.

Four steps, each its own command:

    plan     transpile for the backend, check every circuit with a matrix product state
             simulation, estimate QPU time and compare it with the remaining free budget.
             Nothing is sent to IBM except read-only queries.
    submit   send all circuits in as few jobs as possible. Needs --yes-submit and a typed
             confirmation in an interactive terminal. Only a person starts this.
    fetch    download the results of a job that was submitted earlier (read-only).
    analyze  compare the hardware samples with the exact and the noise-free distribution.
"""

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from iqp_reproduction import data, evaluate, exact, gates, mps, train

from . import experiments, sparsify
from .paths import OUTPUTS
from .simulate import _mmd_from_samples

FOLDER = OUTPUTS / "hardware"
PLAN_FILE = FOLDER / "plan.json"
JOBS_FILE = FOLDER / "jobs.json"

# (data set, fraction of two-qubit gates kept); retrained low-order circuits, see README
CIRCUITS = [("2D_ising", 1.0), ("2D_ising", 0.05), ("2D_ising", 0.01),
            ("8_blobs", 1.0), ("8_blobs", 0.05)]
BACKEND = "ibm_kingston"
SEED = 7

# Assumptions for the QPU time estimate. IBM bills the time the QPU is busy; the overheads
# below are guesses, hence the safety factor. The real usage of each job is printed.
JOB_OVERHEAD_S = 10.0
CIRCUIT_OVERHEAD_S = 1.0
SAFETY = 1.5
DEFAULT_REP_DELAY_S = 250e-6


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_circuit_model(dataset: str, fraction: float):
    gate_list, n, spin_sym = gates.for_model("IqpSimulator", dataset)
    published = train.load("IqpSimulator", dataset, "published")["theta"]
    train_data = data.load(dataset, "train")
    mask = sparsify.keep_mask(published, gate_list, fraction, "top", "low-order", 0, train_data)
    stored = experiments._theta_file(dataset, "low-order", fraction, "top", 0, "published")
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


def _marginals(samples):
    signs = 2.0 * np.asarray(samples, float) - 1
    return signs.mean(0), (signs.T @ signs) / len(signs)


def _mps_check(isa, probs, n: int, shots: int, bond: int, test, sigma: float) -> dict:
    """Run the transpiled circuit, with all routing, in the matrix product state simulator."""
    from qiskit_aer import AerSimulator

    started = time.time()
    simulator = AerSimulator(method="matrix_product_state", seed_simulator=1,
                             matrix_product_state_max_bond_dimension=bond)
    memory = simulator.run(isa, shots=shots, memory=True).result().get_memory()
    samples = np.array([[int(c) for c in word[::-1]] for word in memory], np.int8)
    reference = np.random.default_rng(1).choice(len(probs), size=shots, p=probs)
    reference = ((reference[:, None] >> np.arange(n)) & 1).astype(np.int8)
    mean, cov = _marginals(samples)
    _ref_mean, ref_cov = _marginals(reference)
    exact_cov = _exact_cov(probs, n)
    tolerance = 5.0 / np.sqrt(shots)
    off_diagonal = ~np.eye(n, dtype=bool)
    worst_mean = float(np.abs(mean - _exact_mean(probs, n)).max())
    worst_cov = float(np.abs((cov - exact_cov)[off_diagonal]).max())
    return {"mps_bond": bond, "mps_shots": shots, "tolerance": tolerance,
            "max_mean_error": worst_mean, "max_cov_error": worst_cov,
            "sampling_only_cov_error": float(np.abs((ref_cov - exact_cov)[off_diagonal]).max()),
            "mmd2_noise_free_low_sigma": _mmd_from_samples(samples, test, sigma),
            "ok": bool(worst_mean < tolerance and worst_cov < tolerance),
            "seconds": round(time.time() - started, 1)}


def _exact_mean(probs, n):
    bits = (np.arange(len(probs))[:, None] >> np.arange(n)) & 1
    return (probs[:, None] * (2.0 * bits - 1)).sum(0)


def _exact_cov(probs, n):
    signs = 2.0 * ((np.arange(len(probs))[:, None] >> np.arange(n)) & 1) - 1
    return (signs * probs[:, None]).T @ signs


def _cached_check(file, isa, probs, n, shots, bond, test, sigma) -> dict:
    """The check takes minutes; reuse it for byte-identical circuits."""
    cache_file = FOLDER / "mps_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    key = f"{_digest(file)}:{bond}:{shots}"
    if key not in cache:
        cache[key] = _mps_check(isa, probs, n, shots, bond, test, sigma)
        cache_file.write_text(json.dumps(cache, indent=2))
    return cache[key]


def plan(backend_name: str, shots: int, bond: int, mps_shots: int, job_seconds: float,
         max_seconds: float) -> None:
    from qiskit import qpy
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    FOLDER.mkdir(parents=True, exist_ok=True)
    service = _service()
    backend = service.backend(backend_name)
    budget = _remaining(service)
    pass_manager = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                                seed_transpiler=SEED)
    entries = []
    for dataset, fraction in CIRCUITS:
        gate_list, n, spin_sym, theta = _load_circuit_model(dataset, fraction)
        circuit = mps.build(theta, gate_list, n, spin_sym)
        circuit.measure_all()
        isa = pass_manager.run(circuit)
        file = FOLDER / f"{dataset}_{fraction}.qpy"
        with open(file, "wb") as handle:
            qpy.dump(isa, handle)
        probs = exact.iqp_probs(theta, gates.masks(gate_list), n, spin_sym)
        test = data.load(dataset, "test")
        check = _cached_check(file, isa, probs, n, mps_shots, bond, test,
                              evaluate.sigmas(dataset)[0])
        entry = {"dataset": dataset, "fraction": fraction, "file": file.name,
                 "sha256": _digest(file), "shots": shots,
                 "cz": isa.count_ops().get("cz", 0), "depth": isa.depth(),
                 "duration_us": isa.estimate_duration(backend.target, unit="s") * 1e6,
                 "active_qubits": len({isa.find_bit(q).index for inst in isa.data
                                       for q in inst.qubits}),
                 "estimated_seconds": _estimate_seconds(isa, backend, shots), "mps": check}
        entries.append(entry)
        print({k: v for k, v in entry.items() if k != "mps"}, flush=True)
        print("   MPS", check, flush=True)

    jobs, current = [], []
    for entry in entries:
        extra = entry["estimated_seconds"]
        if current and JOB_OVERHEAD_S + sum(e["estimated_seconds"] for e in current) + extra \
                > job_seconds:
            jobs.append(current)
            current = []
        current.append(entry)
    jobs.append(current)
    total = sum(JOB_OVERHEAD_S + sum(e["estimated_seconds"] for e in group) for group in jobs)
    needed = total * SAFETY
    limit = min(budget["remaining_seconds"], max_seconds)
    ru = needed * budget["ru_per_second"] if budget["ru_per_second"] else None
    checks = {
        "all mps ok": all(e["mps"]["ok"] for e in entries),
        "circuits fit the device": all(e["active_qubits"] <= backend.num_qubits for e in entries),
        "shots allowed": shots <= (getattr(backend, "max_shots", None) or shots),
        "circuits per job allowed": all(len(g) <= (getattr(backend, "max_circuits", None) or 10**6) for g in jobs),
        "estimate within budget": needed <= limit,
    }
    report = {"backend": backend_name, "shots": shots, "seed": SEED, "entries": entries,
              "jobs": [[e["file"] for e in g] for g in jobs],
              "estimated_seconds": total, "safety_factor": SAFETY,
              "needed_seconds_with_safety": needed, "needed_ru_with_safety": ru,
              "budget": budget, "max_seconds": max_seconds, "checks": checks,
              "ok": all(checks.values())}
    PLAN_FILE.write_text(json.dumps(report, indent=2))
    print(f"\n{len(entries)} circuits in {len(jobs)} job(s); estimated QPU time {total:.0f} s, "
          f"with safety factor {needed:.0f} s = {ru} RU; remaining {budget['remaining_seconds']} s "
          f"({budget['remaining_ru']} RU), cap {max_seconds:.0f} s")
    for name, passed in checks.items():
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    print("\nplan written to", PLAN_FILE, "| nothing was submitted")


def _load_plan(backend_name: str) -> dict:
    report = json.loads(PLAN_FILE.read_text())
    if report["backend"] != backend_name:
        raise SystemExit("plan was made for another backend; run plan again")
    for entry in report["entries"]:
        if _digest(FOLDER / entry["file"]) != entry["sha256"]:
            raise SystemExit(f"{entry['file']} changed since the plan; run plan again")
    return report


def submit(backend_name: str, confirmed: bool) -> None:
    """Send the planned circuits. Never called by anything except this command."""
    from qiskit import qpy
    from qiskit_ibm_runtime import SamplerV2

    report = _load_plan(backend_name)
    if not report["ok"]:
        raise SystemExit("the plan has failed checks; nothing submitted")
    if JOBS_FILE.exists():
        raise SystemExit(f"{JOBS_FILE} exists: jobs were submitted before. Use `fetch`, or "
                         "move that file away if you really want to submit again")
    service = _service()
    budget = _remaining(service)
    limit = min(budget["remaining_seconds"], report["max_seconds"])
    if report["needed_seconds_with_safety"] > limit:
        raise SystemExit("estimate no longer fits the remaining budget; run plan again")
    print(f"backend {backend_name}: {len(report['entries'])} circuits, "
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
            with open(FOLDER / name, "rb") as handle:
                circuits.append((qpy.load(handle)[0],))
        job = sampler.run(circuits, shots=report["shots"])
        submitted.append({"job_id": job.job_id(), "files": names})
        JOBS_FILE.write_text(json.dumps(submitted, indent=2))  # before waiting
        print("submitted", job.job_id(), flush=True)
        result = job.result()
        _save_result(job.job_id(), names, entries, result)
        used = _usage(job)
        spent += used or 0.0
        print(f"job done, QPU time used: {used} s, total {spent:.1f} s", flush=True)


def _usage(job):
    try:
        return float(job.usage())
    except Exception:  # noqa: BLE001 - usage is informational only
        return None


def _save_result(job_id: str, names, entries, result) -> None:
    folder = FOLDER / "results"
    folder.mkdir(exist_ok=True)
    payload = {"job_id": job_id, "circuits": []}
    for name, pub in zip(names, result):
        counts = pub.data.meas.get_counts()
        payload["circuits"].append({"file": name, "dataset": entries[name]["dataset"],
                                    "fraction": entries[name]["fraction"], "counts": counts})
    (folder / f"{job_id}.json").write_text(json.dumps(payload))


def fetch(backend_name: str) -> None:
    """Download results of the jobs recorded in jobs.json (read-only)."""
    report = _load_plan(backend_name)
    entries = {e["file"]: e for e in report["entries"]}
    service = _service()
    for record in json.loads(JOBS_FILE.read_text()):
        job = service.job(record["job_id"])
        print(record["job_id"], job.status())
        if str(job.status()) == "DONE":
            _save_result(record["job_id"], record["files"], entries, job.result())
            print("   usage", _usage(job), "s")


def analyze() -> None:
    report = json.loads(PLAN_FILE.read_text())
    rows = []
    for path in sorted((FOLDER / "results").glob("*.json")):
        stored = json.loads(path.read_text())
        for item in stored["circuits"]:
            dataset, fraction = item["dataset"], item["fraction"]
            gate_list, n, spin_sym, theta = _load_circuit_model(dataset, fraction)
            probs = exact.iqp_probs(theta, gates.masks(gate_list), n, spin_sym)
            words = np.repeat(list(item["counts"]), list(item["counts"].values()))
            samples = np.array([[int(c) for c in w[::-1]] for w in words], np.int8)
            shots = len(samples)
            indices = (samples * (1 << np.arange(n))).sum(1)
            empirical = np.bincount(indices, minlength=len(probs)) / shots
            reference = np.random.default_rng(2).choice(len(probs), size=shots, p=probs)
            floor = 0.5 * np.abs(np.bincount(reference, minlength=len(probs)) / shots
                                 - probs).sum()
            test = data.load(dataset, "test")
            low, high = evaluate.sigmas(dataset)
            entry = next(e for e in report["entries"] if e["dataset"] == dataset
                         and e["fraction"] == fraction)
            rows.append({
                "job": stored["job_id"], "dataset": dataset, "fraction": fraction,
                "cz": entry["cz"], "shots": shots,
                "tvd_hardware_to_ideal": 0.5 * np.abs(empirical - probs).sum(),
                "tvd_shot_noise_floor": floor,
                "mmd2_ideal_low_sigma": exact.mmd2(probs, test, low),
                "mmd2_hardware_low_sigma": _mmd_from_samples(samples, test, low),
                "mmd2_ideal_high_sigma": exact.mmd2(probs, test, high),
                "mmd2_hardware_high_sigma": _mmd_from_samples(samples, test, high),
                "max_cov_error": float(np.abs(
                    _marginals(samples)[1] - _exact_cov(probs, n))[~np.eye(n, dtype=bool)].max())})
    frame = pd.DataFrame(rows)
    frame.to_csv(FOLDER / "hardware_results.csv", index=False)
    print(frame.to_string(index=False))
