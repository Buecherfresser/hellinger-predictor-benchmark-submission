"""Lock-down tests for Hellinger distance and counts→probability."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile

from hellinger_bench.data.labeling import (
    DEVICE_NAME,
    _counts_to_prob,
    _make_sim,
    _simulate_hellinger,
    _strip_idle_qubits,
    hellinger_distance,
)


class TestHellingerDistance:
    def test_identical_distributions_are_zero(self) -> None:
        p = np.array([0.25, 0.25, 0.25, 0.25])
        assert hellinger_distance(p, p) == pytest.approx(0.0, abs=1e-12)

    def test_orthogonal_two_outcome(self) -> None:
        # H = (1/√2) * ||√p-√q||₂ → for [1,0] vs [0,1] this is 1.0 (max Hellinger)
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        assert hellinger_distance(p, q) == pytest.approx(1.0, abs=1e-12)

    def test_renormalizes_unnormalized_inputs(self) -> None:
        p = np.array([2.0, 2.0])
        q = np.array([1.0, 1.0])
        assert hellinger_distance(p, q) == pytest.approx(0.0, abs=1e-12)

    def test_zero_sum_vectors_are_finite(self) -> None:
        p = np.zeros(4)
        q = np.zeros(4)
        result = hellinger_distance(p, q)
        assert np.isfinite(result)


class TestCountsToProb:
    def test_full_coverage_two_qubits(self) -> None:
        counts = {"00": 50, "11": 50}
        probs = _counts_to_prob(counts, n_qubits=2)
        assert probs.shape == (4,)
        assert probs.sum() == pytest.approx(1.0)
        assert probs[0b00] == pytest.approx(0.5)
        assert probs[0b11] == pytest.approx(0.5)
        assert probs[0b01] == 0.0
        assert probs[0b10] == 0.0

    def test_spaces_in_bitstrings(self) -> None:
        counts = {"0 0": 10, "1 1": 10}
        probs = _counts_to_prob(counts, n_qubits=2)
        assert probs[0b00] == pytest.approx(0.5)
        assert probs[0b11] == pytest.approx(0.5)

    def test_missing_outcomes_stay_zero(self) -> None:
        counts = {"01": 100}
        probs = _counts_to_prob(counts, n_qubits=2)
        assert probs[0b01] == pytest.approx(1.0)
        assert probs[0b00] == 0.0
        assert probs[0b10] == 0.0
        assert probs[0b11] == 0.0

    def test_empty_counts_no_divide_by_zero(self) -> None:
        probs = _counts_to_prob({}, n_qubits=2)
        assert probs.shape == (4,)
        assert np.all(probs == 0.0)

    def test_out_of_range_indices_ignored(self) -> None:
        # "100" = 4 is out of range for 2 qubits (dim=4)
        counts = {"00": 50, "100": 50}
        probs = _counts_to_prob(counts, n_qubits=2)
        assert probs.shape == (4,)
        # only in-range outcome contributes; shots still include out-of-range count
        assert probs[0b00] == pytest.approx(0.5)
        assert probs.sum() == pytest.approx(0.5)


class TestFakeSherbrookePipeline:
    def test_make_sim_uses_calibration_noise(self) -> None:
        name, backend, ideal_sim, noisy_sim = _make_sim()
        assert name == DEVICE_NAME == "fake_sherbrooke"
        assert backend.num_qubits == 127
        nm = noisy_sim.options.noise_model
        assert nm is not None
        # Calibration snapshot includes ECR (Sherbrooke native 2q), not hand-built CX depole.
        assert "ecr" in nm.basis_gates
        assert ideal_sim.options.noise_model is None

    def test_strip_idle_keeps_active_width(self) -> None:
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.measure_all()
        _, backend, _, _ = _make_sim()
        tqc = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=42)
        assert tqc.num_qubits == 127
        active = _strip_idle_qubits(tqc)
        assert active.num_qubits == 3
        assert active.num_clbits == 3

    def test_hellinger_on_sherbrooke_transpile_is_finite(self) -> None:
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        _, backend, ideal_sim, noisy_sim = _make_sim()
        tqc = transpile(qc, backend=backend, optimization_level=1, seed_transpiler=42)
        h = _simulate_hellinger(tqc, ideal_sim, noisy_sim, shots=256, seed=0)
        assert np.isfinite(h)
        assert 0.0 <= h <= 1.0
        assert h > 0.0  # calibration noise should move the distribution


class TestMQTBenchCollection:
    def test_scalable_families_are_27_and_exclude_banned(self) -> None:
        from hellinger_bench.data.labeling import EXCLUDED_FAMILIES, _scalable_families

        families = _scalable_families()
        assert len(families) == 27
        assert not (set(families) & EXCLUDED_FAMILIES)
        assert "ghz" in families
        assert "randomcircuit" in families
        assert "hand_ghz" not in families

    def test_collect_is_mqt_only_with_base_ids(self) -> None:
        from hellinger_bench.data.labeling import _collect_circuits

        # Tiny smoke: few qubits / low cap so CI stays fast.
        circuits = _collect_circuits(2, 3, max_depth=1000, max_circuits=40, seed=0)
        assert 5 <= len(circuits) <= 40
        assert all(not c.variant_name.startswith("hand_") for c in circuits)
        assert all(c.base_id.endswith("q") for c in circuits)
        assert all(c.opt_level in (0, 1, 2, 3) for c in circuits)
        # Same base_id may appear with different opt_levels; never without base.
        bases = {c.base_id for c in circuits}
        assert len(bases) >= 2
