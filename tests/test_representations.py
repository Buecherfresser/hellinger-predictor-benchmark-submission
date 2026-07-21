"""Lock-down tests for DAG/sequence dimensions and agreement."""

from __future__ import annotations

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode

from hellinger_bench.data.representations import (
    create_dag,
    create_feature_vector,
    create_sequence,
    get_gnn_input_features,
    get_openqasm3_gates,
)


def _strip_barriers(qc: QuantumCircuit) -> QuantumCircuit:
    if hasattr(qc, "remove_barriers"):
        return qc.remove_barriers()
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import RemoveBarriers

    return PassManager(RemoveBarriers()).run(qc)


def _topo_remap_node_features(qc: QuantumCircuit, node_features: np.ndarray) -> np.ndarray:
    """Remap create_dag op_nodes order → topological_op_nodes order."""
    qc2 = _strip_barriers(qc)
    qc2 = transpile(qc2, optimization_level=0, basis_gates=get_openqasm3_gates())
    dag = circuit_to_dag(qc2)
    op_nodes = list(dag.op_nodes())
    idx_map = {node: i for i, node in enumerate(op_nodes)}
    topo = [n for n in dag.topological_op_nodes() if isinstance(n, DAGOpNode)]
    order = [idx_map[n] for n in topo]
    return node_features[order]


class TestDimensions:
    def test_gnn_input_features_is_39(self) -> None:
        assert get_gnn_input_features() == 39

    def test_dag_node_feature_width(self, bell_circuit: QuantumCircuit) -> None:
        node_vector, edge_index, n_nodes = create_dag(bell_circuit)
        assert node_vector.shape == (n_nodes, 39)
        assert edge_index.shape[0] == 2
        assert n_nodes > 0

    def test_feature_vector_length_50(self, bell_circuit: QuantumCircuit) -> None:
        # 43 OpenQASM-ish gates (incl. ecr for FakeSherbrooke) + qubits + depth + 5 SuperMarQ
        feats = create_feature_vector(bell_circuit)
        assert len(feats) == 50

    def test_sequence_cont_feats_and_gate_types(self, bell_circuit: QuantumCircuit) -> None:
        seq = create_sequence(bell_circuit)
        assert seq["cont_feats"].shape[1] == 9
        assert seq["n_gate_types"] == 27  # 26 OpenQASM3 + measure


class TestDagDeterminism:
    def test_create_dag_deterministic(self, ghz_circuit: QuantumCircuit) -> None:
        a_x, a_e, a_n = create_dag(ghz_circuit)
        b_x, b_e, b_n = create_dag(ghz_circuit)
        assert a_n == b_n
        assert torch.equal(a_x, b_x)
        assert torch.equal(a_e, b_e)


class TestSequenceDagAgreement:
    def test_length_matches_n_nodes(self, bell_circuit: QuantumCircuit) -> None:
        seq = create_sequence(bell_circuit)
        assert seq["length"] == seq["n_nodes"]

    def test_topo_aligned_gate_ids_and_cont_feats(self, parametric_rz_circuit: QuantumCircuit) -> None:
        seq = create_sequence(parametric_rz_circuit)
        assert seq["length"] == seq["n_nodes"]

        node_topo = _topo_remap_node_features(parametric_rz_circuit, seq["node_features"])
        assert node_topo.shape[0] == seq["length"]

        onehot = node_topo[:, :27]
        cont_from_dag = node_topo[:, 27:36]
        gate_ids = seq["gate_ids"]
        cont_feats = seq["cont_feats"]

        for i in range(seq["length"]):
            assert int(np.argmax(onehot[i])) == int(gate_ids[i])
            np.testing.assert_allclose(cont_from_dag[i], cont_feats[i], rtol=1e-5, atol=1e-6)

    def test_agreement_on_bell_and_barrier(self, bell_circuit: QuantumCircuit, barrier_circuit: QuantumCircuit) -> None:
        for qc in (bell_circuit, barrier_circuit):
            seq = create_sequence(qc)
            assert seq["length"] == seq["n_nodes"]
            node_topo = _topo_remap_node_features(qc, seq["node_features"])
            onehot = node_topo[:, :27]
            cont_from_dag = node_topo[:, 27:36]
            for i in range(seq["length"]):
                assert int(np.argmax(onehot[i])) == int(seq["gate_ids"][i])
                np.testing.assert_allclose(
                    cont_from_dag[i], seq["cont_feats"][i], rtol=1e-5, atol=1e-6
                )
