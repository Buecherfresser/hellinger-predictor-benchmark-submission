"""Shared fixtures for lock-down tests."""

from __future__ import annotations

import math

import pytest
from qiskit import QuantumCircuit


@pytest.fixture
def bell_circuit() -> QuantumCircuit:
    """2-qubit Bell state with measurements."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


@pytest.fixture
def ghz_circuit() -> QuantumCircuit:
    """3-qubit GHZ-like circuit with measurements."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


@pytest.fixture
def parametric_rz_circuit() -> QuantumCircuit:
    """Circuit with a parametric rz to exercise sin/cos features."""
    qc = QuantumCircuit(1, 1)
    qc.rz(math.pi / 3, 0)
    qc.sx(0)
    qc.measure(0, 0)
    return qc


@pytest.fixture
def barrier_circuit() -> QuantumCircuit:
    """Circuit with a barrier that should be stripped before DAG/sequence."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc
