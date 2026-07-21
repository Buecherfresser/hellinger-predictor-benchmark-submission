"""Path B: build Hellinger labels via noisy vs noiseless simulation."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from tqdm import tqdm

from hellinger_bench.config import (
    DATA_DIR,
    DEFAULT_MAX_CIRCUITS,
    INDEP_OPT_LEVEL,
    MAX_DEPTH,
    MAX_FAMILY_SHARE,
    MAX_QUBITS,
    MIN_QUBITS,
    RANDOM_MAX_DEPTH,
    SEED,
    SHOTS,
)
from hellinger_bench.data.representations import (
    create_dag,
    create_device_feature_vector,
    create_feature_vector,
    create_sequence,
)

# MQT Bench catalog minus dynamic/mid-circuit, QEC, and heavy/fixed arithmetic.
EXCLUDED_FAMILIES = frozenset(
    {
        "ghz_dynamic",
        "dynamic_qft",
        "seven_qubit_steane_code",
        "shors_nine_qubit_code",
        "multiplier",
        "hrs_cumulative_multiplier",
        "rg_qft_multiplier",
        "shor",
        "hhl",
    }
)
OPT_LEVELS = (0, 1, 2, 3)

# Single fake device: calibration-grounded Aer noise from a real-device snapshot.
DEVICE_NAME = "fake_sherbrooke"


def hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Hellinger distance between two probability vectors (same formula as MQT)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    return float((1.0 / np.sqrt(2.0)) * np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def _counts_to_prob(counts: dict[str, int], n_qubits: int) -> np.ndarray:
    dim = 2**n_qubits
    probs = np.zeros(dim, dtype=np.float64)
    shots = sum(counts.values()) or 1
    for bitstring, c in counts.items():
        idx = int(bitstring.replace(" ", ""), 2)
        if 0 <= idx < dim:
            probs[idx] = c / shots
    return probs


@dataclass
class SampleRecord:
    sample_id: str
    circuit_name: str
    base_benchmark_id: str
    family: str
    opt_level: int
    num_qubits: int
    depth: int
    device_name: str
    hellinger: float
    feature_vector: list[float]
    device_feature_vector: list[float]
    qasm: str
    path_b: bool = True


@dataclass
class CollectedCircuit:
    """One MQT-Bench mapped variant (family × qubits × opt_level).

    ``circuit`` is always the circuit whose noisy/noiseless simulation produces the
    Hellinger label (device-mapped). ``feature_circuit`` is the circuit the models
    see for their representations; when ``None`` it defaults to ``circuit`` (the
    compiled dataset). For the INDEP dataset it holds the *logical* circuit so the
    models see the pre-compilation circuit while the label stays the compiled outcome.
    """

    variant_name: str
    base_id: str
    family: str
    opt_level: int
    circuit: QuantumCircuit
    feature_circuit: QuantumCircuit | None = None


def _make_sim() -> tuple[str, Any, AerSimulator, AerSimulator]:
    """FakeSherbrooke transpile target + NoiseModel.from_backend for Aer."""
    backend = FakeSherbrooke()
    nm = NoiseModel.from_backend(backend)
    return DEVICE_NAME, backend, AerSimulator(), AerSimulator(noise_model=nm)


def _mapping_target() -> Any:
    """FakeSherbrooke Target for MQT Bench MAPPED generation.

    MQT Bench inspects ``target.description`` (rigetti / ionq special cases);
    FakeSherbrooke ships ``description=None``, so we set a harmless string.
    """
    target = FakeSherbrooke().target
    if not getattr(target, "description", None):
        target.description = DEVICE_NAME
    return target


def _strip_idle_qubits(qc: QuantumCircuit) -> QuantumCircuit:
    """Drop unused device qubits so summary/DAG/seq features see active width."""
    dag = circuit_to_dag(qc)
    idle = [w for w in dag.idle_wires() if isinstance(w, Qubit)]
    if idle:
        dag.remove_qubits(*idle)
    return dag_to_circuit(dag)


def _circuit_text(qc: QuantumCircuit) -> str:
    """Serialize for hashing / on-disk QASM; fall back if qasm2 export fails."""
    try:
        from qiskit.qasm2 import dumps

        return dumps(qc)
    except Exception:
        try:
            from qiskit.qasm3 import dumps as dumps3

            return dumps3(qc)
        except Exception:
            # Structural fingerprint — enough for dedup / debugging.
            ops = []
            for inst in qc.data:
                qubits = [qc.find_bit(q).index for q in inst.qubits]
                params = [float(p) if hasattr(p, "real") or isinstance(p, (int, float)) else str(p) for p in inst.operation.params]
                ops.append(f"{inst.operation.name}:{qubits}:{params}")
            return f"nq={qc.num_qubits}\n" + "\n".join(ops)


def _qasm_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def _scalable_families() -> list[str]:
    from mqt.bench.benchmarks import get_benchmark_catalog

    return sorted(name for name in get_benchmark_catalog() if name not in EXCLUDED_FAMILIES)


def _balance_families(
    circuits: list[CollectedCircuit],
    *,
    max_share: float = MAX_FAMILY_SHARE,
    seed: int = SEED,
) -> list[CollectedCircuit]:
    """Downsample until no family exceeds ``max_share`` of the set."""
    if not circuits or max_share <= 0 or max_share >= 1:
        return circuits
    rng = np.random.default_rng(seed)
    by_fam: dict[str, list[CollectedCircuit]] = defaultdict(list)
    for c in circuits:
        by_fam[c.family].append(c)

    changed = True
    while changed:
        changed = False
        total = sum(len(v) for v in by_fam.values())
        if total == 0:
            break
        cap = max(1, int(max_share * total))
        for fam, items in list(by_fam.items()):
            if len(items) <= cap:
                continue
            idx = rng.choice(len(items), size=cap, replace=False)
            by_fam[fam] = [items[i] for i in sorted(idx.tolist())]
            changed = True

    out: list[CollectedCircuit] = []
    for fam in sorted(by_fam):
        out.extend(by_fam[fam])
    return out


def _collect_circuits(
    min_qubits: int,
    max_qubits: int,
    max_depth: int,
    max_circuits: int,
    seed: int,
    *,
    random_max_depth: int = RANDOM_MAX_DEPTH,
    max_family_share: float = MAX_FAMILY_SHARE,
) -> list[CollectedCircuit]:
    """Collect MQT-Bench MAPPED circuits only (opt_level augmentation + QASM dedup)."""
    from mqt.bench import BenchmarkLevel, get_benchmark

    target = _mapping_target()
    families = _scalable_families()
    seen_hashes: set[str] = set()
    collected: list[CollectedCircuit] = []

    for n in range(min_qubits, max_qubits + 1):
        for family in families:
            for opt_level in OPT_LEVELS:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        qc = get_benchmark(
                            family,
                            BenchmarkLevel.MAPPED,
                            n,
                            target=target,
                            opt_level=opt_level,
                        )
                except Exception:
                    continue

                active = _strip_idle_qubits(qc)
                depth_cap = random_max_depth if family == "randomcircuit" else max_depth
                if active.depth() > depth_cap:
                    continue
                if active.num_qubits < min_qubits or active.num_qubits > max_qubits:
                    continue

                try:
                    text = _circuit_text(active)
                except Exception:
                    continue
                digest = _qasm_hash(text)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

                base_id = f"{family}_{n}q"
                variant = f"{base_id}_opt{opt_level}"
                collected.append(
                    CollectedCircuit(
                        variant_name=variant,
                        base_id=base_id,
                        family=family,
                        opt_level=opt_level,
                        circuit=qc,
                    )
                )

    collected = _balance_families(collected, max_share=max_family_share, seed=seed)
    # Stable order, then hard cap.
    collected.sort(key=lambda c: (c.family, c.base_id, c.opt_level))
    if len(collected) > max_circuits:
        rng = np.random.default_rng(seed)
        # Cap while roughly preserving family mix: shuffle then take prefix of balanced list.
        # Prefer keeping coverage: sample without replacement across the balanced set.
        pick = rng.choice(len(collected), size=max_circuits, replace=False)
        collected = [collected[i] for i in sorted(pick.tolist())]
        collected = _balance_families(collected, max_share=max_family_share, seed=seed + 1)
    return collected


def _collect_indep_circuits(
    min_qubits: int,
    max_qubits: int,
    max_depth: int,
    seed: int,
    *,
    opt_level: int = INDEP_OPT_LEVEL,
    random_max_depth: int = RANDOM_MAX_DEPTH,
) -> list[CollectedCircuit]:
    """Collect one (INDEP logical, MAPPED compiled) pair per family × qubits.

    The logical INDEP circuit is what the models see (features); the MAPPED circuit
    at ``opt_level`` is what gets simulated for the Hellinger label. ``opt_level``
    collapses at INDEP (no routing divergence), so a single logical circuit stands
    in for all four levels — deduped by logical QASM to drop any stragglers.
    """
    from mqt.bench import BenchmarkLevel, get_benchmark

    target = _mapping_target()
    families = _scalable_families()
    seen_hashes: set[str] = set()
    collected: list[CollectedCircuit] = []

    for n in range(min_qubits, max_qubits + 1):
        for family in families:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    indep = get_benchmark(
                        family, BenchmarkLevel.INDEP, n, opt_level=opt_level
                    )
                    mapped = get_benchmark(
                        family,
                        BenchmarkLevel.MAPPED,
                        n,
                        target=target,
                        opt_level=opt_level,
                    )
            except Exception:
                continue

            # Label feasibility is governed by the mapped (simulated) circuit.
            active_map = _strip_idle_qubits(mapped)
            depth_cap = random_max_depth if family == "randomcircuit" else max_depth
            if active_map.depth() > depth_cap:
                continue

            active_indep = _strip_idle_qubits(indep)
            if active_indep.num_qubits < min_qubits or active_indep.num_qubits > max_qubits:
                continue

            # Collapse identical logical circuits (opt_level rarely diverges at INDEP).
            try:
                text = _circuit_text(active_indep)
            except Exception:
                continue
            digest = _qasm_hash(text)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            base_id = f"{family}_{n}q"
            collected.append(
                CollectedCircuit(
                    variant_name=f"{base_id}_indep",
                    base_id=base_id,
                    family=family,
                    opt_level=opt_level,
                    circuit=mapped,
                    feature_circuit=indep,
                )
            )

    collected.sort(key=lambda c: (c.family, c.base_id))
    return collected


def _simulate_hellinger(
    qc: QuantumCircuit,
    ideal_sim: AerSimulator,
    noisy_sim: AerSimulator,
    shots: int,
    seed: int,
) -> float:
    circ = qc.copy()
    # Fake backends keep full device width; only add measures if none exist yet.
    if circ.num_clbits == 0:
        circ.measure_all()
    ideal = ideal_sim.run(circ, shots=shots, seed_simulator=seed).result().get_counts()
    noisy = noisy_sim.run(circ, shots=shots, seed_simulator=seed + 1).result().get_counts()
    # Counts bitstrings match classical bits (active qubits), not device width.
    n_meas = circ.num_clbits
    p = _counts_to_prob(ideal, n_meas)
    q = _counts_to_prob(noisy, n_meas)
    return hellinger_distance(p, q)


def _simulate_hellinger_timeout(
    qc: QuantumCircuit,
    ideal_sim: AerSimulator,
    noisy_sim: AerSimulator,
    shots: int,
    seed: int,
    *,
    timeout_s: int = 90,
) -> float | None:
    """Best-effort timeout around Aer (SIGALRM). Returns None on timeout/failure."""
    if timeout_s <= 0:
        return _simulate_hellinger(qc, ideal_sim, noisy_sim, shots, seed)

    import signal

    def _handler(signum: int, frame: Any) -> None:
        raise TimeoutError("aer timeout")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    try:
        return _simulate_hellinger(qc, ideal_sim, noisy_sim, shots, seed)
    except TimeoutError:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


# Per-process Aer backends for parallel labeling (avoid rebuilding FakeSherbrooke each task).
_WORKER: dict[str, Any] = {}


def _init_label_worker() -> None:
    """Initializer for ProcessPool workers: one FakeSherbrooke noise stack each."""
    # Many workers: keep each Aer instance single-threaded to avoid oversubscription.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    device_name, backend, ideal_sim, noisy_sim = _make_sim()
    _WORKER["device_name"] = device_name
    _WORKER["backend"] = backend
    _WORKER["ideal"] = ideal_sim
    _WORKER["noisy"] = noisy_sim


def _label_one(
    item: CollectedCircuit,
    *,
    shots: int,
    seed: int,
    max_depth: int,
    random_max_depth: int,
    device_name: str | None = None,
    backend: Any | None = None,
    ideal_sim: AerSimulator | None = None,
    noisy_sim: AerSimulator | None = None,
    sim_timeout_s: int = 90,
) -> dict[str, Any] | None:
    """Label one mapped circuit → record + graph/seq payloads (or None on skip/fail)."""
    if backend is None:
        device_name = _WORKER["device_name"]
        backend = _WORKER["backend"]
        ideal_sim = _WORKER["ideal"]
        noisy_sim = _WORKER["noisy"]
    assert device_name is not None and ideal_sim is not None and noisy_sim is not None

    tqc = item.circuit
    active = _strip_idle_qubits(tqc)
    depth_cap = random_max_depth if item.family == "randomcircuit" else max_depth
    if active.depth() > depth_cap:
        return None
    # Density-matrix cost blows up with width×depth; skip pathological cases so
    # the worker pool does not stall for hours on a handful of circuits.
    n_active = int(active.num_qubits)
    if n_active >= 14 and active.depth() > 60:
        return None
    if n_active >= 13 and active.depth() > 100:
        return None
    if n_active >= 12 and active.depth() > 200:
        return None

    try:
        # Simulate the active subcircuit only (full 127-wide layouts are wasteful).
        sim_qc = active.copy()
        if sim_qc.num_clbits == 0:
            sim_qc.measure_all()
        h = _simulate_hellinger_timeout(
            sim_qc, ideal_sim, noisy_sim, shots, seed, timeout_s=sim_timeout_s
        )
        if h is None:
            return None
    except Exception:
        return None

    sample_id = hashlib.sha1(
        f"{item.variant_name}|{device_name}|{seed}".encode()
    ).hexdigest()[:16]

    # Representations come from the circuit the models are meant to see. For the
    # compiled dataset that is the mapped circuit itself; for INDEP it is the
    # logical circuit while the label above stays the compiled outcome.
    feat_qc = item.feature_circuit if item.feature_circuit is not None else tqc
    feat_active = _strip_idle_qubits(feat_qc)
    qasm_text = _circuit_text(feat_active)

    try:
        feat = create_feature_vector(feat_active)
        dfeat = create_device_feature_vector(tqc, backend.target).tolist()
        node_x, edge_index, n_nodes = create_dag(feat_active)
        seq = create_sequence(feat_active)
    except Exception:
        return None

    return {
        "sample_id": sample_id,
        "circuit_name": item.variant_name,
        "base_benchmark_id": item.base_id,
        "family": item.family,
        "opt_level": int(item.opt_level),
        "num_qubits": int(feat_active.num_qubits),
        "depth": int(feat_active.depth()),
        "device_name": device_name,
        "hellinger": float(h),
        "feature_vector": feat,
        "device_feature_vector": dfeat,
        "qasm_text": qasm_text,
        "path_b": True,
        "graph": {
            "x": node_x.numpy(),
            "edge_index": edge_index.numpy(),
            "n_nodes": n_nodes,
        },
        "sequence": {
            "gate_ids": seq["gate_ids"],
            "cont_feats": seq["cont_feats"],
            "length": seq["length"],
            "n_gate_types": seq["n_gate_types"],
        },
    }


def _label_one_job(
    args: tuple[CollectedCircuit, int, int, int, int],
) -> dict[str, Any] | None:
    item, shots, seed, max_depth, random_max_depth = args
    return _label_one(
        item,
        shots=shots,
        seed=seed,
        max_depth=max_depth,
        random_max_depth=random_max_depth,
    )


def build_path_b_dataset(
    out_dir: Path | None = None,
    *,
    min_qubits: int = MIN_QUBITS,
    max_qubits: int = MAX_QUBITS,
    max_depth: int = MAX_DEPTH,
    max_circuits: int = DEFAULT_MAX_CIRCUITS,
    shots: int = SHOTS,
    seed: int = SEED,
    random_max_depth: int = RANDOM_MAX_DEPTH,
    jobs: int = 1,
    level: str = "compiled",
    opt_level: int = INDEP_OPT_LEVEL,
) -> Path:
    """Generate a Path B dataset and write under ``out_dir``.

    ``level="compiled"`` (default) is the MAPPED dataset (opt_level augmentation).
    ``level="indep"`` builds the secondary dataset: one logical circuit per
    (family × qubits) base benchmark for the model features, labelled by compiling
    that circuit to the device at ``opt_level`` and simulating noisy vs noiseless.
    """
    out_dir = Path(out_dir or DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    qasm_dir = out_dir / "qasm"
    qasm_dir.mkdir(exist_ok=True)

    if level == "indep":
        circuits = _collect_indep_circuits(
            min_qubits,
            max_qubits,
            max_depth,
            seed,
            opt_level=opt_level,
            random_max_depth=random_max_depth,
        )
    else:
        circuits = _collect_circuits(
            min_qubits,
            max_qubits,
            max_depth,
            max_circuits,
            seed,
            random_max_depth=random_max_depth,
        )
    records: list[dict[str, Any]] = []
    graphs: dict[str, Any] = {}
    sequences: dict[str, Any] = {}

    jobs = max(1, int(jobs))
    labeled: list[dict[str, Any] | None]
    if jobs == 1:
        device_name, backend, ideal_sim, noisy_sim = _make_sim()
        labeled = [
            _label_one(
                item,
                shots=shots,
                seed=seed,
                max_depth=max_depth,
                random_max_depth=random_max_depth,
                device_name=device_name,
                backend=backend,
                ideal_sim=ideal_sim,
                noisy_sim=noisy_sim,
            )
            for item in tqdm(circuits, desc="Path B labeling")
        ]
    else:
        payloads = [(item, shots, seed, max_depth, random_max_depth) for item in circuits]
        labeled = [None] * len(payloads)
        # spawn: cli imports torch/CUDA before build-data; fork after CUDA deadlocks.
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=ctx,
            initializer=_init_label_worker,
        ) as pool:
            futures = {pool.submit(_label_one_job, p): i for i, p in enumerate(payloads)}
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Path B labeling×{jobs}"):
                i = futures[fut]
                try:
                    labeled[i] = fut.result()
                except Exception:
                    labeled[i] = None

    for payload in labeled:
        if payload is None:
            continue
        sample_id = payload["sample_id"]
        qasm_path = qasm_dir / f"{sample_id}.qasm"
        qasm_path.write_text(payload["qasm_text"])
        graphs[sample_id] = payload["graph"]
        sequences[sample_id] = payload["sequence"]
        records.append(
            {
                "sample_id": sample_id,
                "circuit_name": payload["circuit_name"],
                "base_benchmark_id": payload["base_benchmark_id"],
                "family": payload["family"],
                "opt_level": payload["opt_level"],
                "num_qubits": payload["num_qubits"],
                "depth": payload["depth"],
                "device_name": payload["device_name"],
                "hellinger": payload["hellinger"],
                "feature_vector": payload["feature_vector"],
                "device_feature_vector": payload["device_feature_vector"],
                "qasm_file": str(qasm_path.relative_to(out_dir)),
                "path_b": True,
            }
        )

    # Save
    import pandas as pd

    df = pd.DataFrame(records)
    labels_path = out_dir / "labels.csv"
    df.drop(columns=["feature_vector", "device_feature_vector"], errors="ignore").to_csv(
        labels_path, index=False
    )

    meta_keys = {
        "sample_ids": np.asarray([r["sample_id"] for r in records]),
        "y": np.asarray([r["hellinger"] for r in records], dtype=np.float64),
        "num_qubits": np.asarray([r["num_qubits"] for r in records]),
        "depth": np.asarray([r["depth"] for r in records]),
        "device_name": np.asarray([r["device_name"] for r in records]),
        "circuit_name": np.asarray([r["circuit_name"] for r in records]),
        "base_benchmark_id": np.asarray([r["base_benchmark_id"] for r in records]),
        "family": np.asarray([r["family"] for r in records]),
        "opt_level": np.asarray([r["opt_level"] for r in records], dtype=np.int64),
    }
    np.savez_compressed(
        out_dir / "features.npz",
        feature_vector=np.asarray([r["feature_vector"] for r in records], dtype=object),
        device_feature_vector=np.asarray(
            [r["device_feature_vector"] for r in records], dtype=object
        ),
        **meta_keys,
    )
    # pad feature matrices
    fv = [np.asarray(r["feature_vector"], dtype=np.float64) for r in records]
    dv = [np.asarray(r["device_feature_vector"], dtype=np.float64) for r in records]
    max_d = max(len(x) for x in dv) if dv else 0
    max_f = max(len(x) for x in fv) if fv else 0
    F = np.zeros((len(fv), max_f), dtype=np.float64)
    D = np.zeros((len(dv), max_d), dtype=np.float64)
    for i, x in enumerate(fv):
        F[i, : len(x)] = x
    for i, x in enumerate(dv):
        D[i, : len(x)] = x
    np.savez_compressed(
        out_dir / "features_matrix.npz",
        X_summary=F,
        X_device=D,
        **meta_keys,
    )
    graph_store = {sid: graphs[sid] for sid in graphs}
    seq_store = {sid: sequences[sid] for sid in sequences}
    import pickle

    with (out_dir / "graphs.pkl").open("wb") as f:
        pickle.dump(graph_store, f)
    with (out_dir / "sequences.pkl").open("wb") as f:
        pickle.dump(seq_store, f)

    fam_counts = Counter(r["family"] for r in records)
    n_samples = len(records)
    is_indep = level == "indep"
    if is_indep:
        description = (
            "Secondary INDEP dataset. Models see the MQT-Bench INDEP *logical* "
            "circuit (device-independent, opt_level collapsed to one circuit per "
            f"family×qubits, deduped by logical QASM). The Hellinger label is the "
            "*compiled* outcome: the logical circuit is mapped to FakeSherbrooke at "
            f"opt_level={opt_level} and simulated noisy vs noiseless (NoiseModel."
            "from_backend calibration snapshot; not a live QPU)."
        )
    else:
        description = (
            "Hellinger labels from noisy vs noiseless Aer simulation on "
            "FakeSherbrooke (NoiseModel.from_backend calibration snapshot; not "
            "a live QPU). Circuits are MQT-Bench MAPPED only (no hand-built), "
            "augmented via opt_level ∈ {0,1,2,3}, deduped by QASM hash."
        )
    manifest = {
        "path": "B",
        "level": level,
        "description": description,
        "seed": seed,
        "shots": shots,
        "min_qubits": min_qubits,
        "max_qubits": max_qubits,
        "max_depth": max_depth,
        "random_max_depth": random_max_depth,
        "n_samples": n_samples,
        "n_circuits": len({r["circuit_name"] for r in records}),
        "n_base_benchmarks": len({r["base_benchmark_id"] for r in records}),
        "n_families": len(fam_counts),
        "family_counts": dict(sorted(fam_counts.items())),
        "max_family_share": (max(fam_counts.values()) / n_samples) if n_samples else 0.0,
        "device": DEVICE_NAME,
        "noise_model": "NoiseModel.from_backend(FakeSherbrooke)",
        "mapping": "mqt.bench get_benchmark(..., BenchmarkLevel.MAPPED, target=FakeSherbrooke)",
        "features_level": "INDEP (logical)" if is_indep else "MAPPED (compiled)",
        "label_level": "MAPPED (compiled)",
        "opt_levels": [opt_level] if is_indep else list(OPT_LEVELS),
        "excluded_families": sorted(EXCLUDED_FAMILIES),
        "label_jobs": jobs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out_dir
