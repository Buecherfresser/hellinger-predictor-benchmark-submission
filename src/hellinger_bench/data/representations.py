"""Circuit representations: RF features, DAG (PR #430 style), gate sequences."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode
from qiskit.transpiler import Target

from mqt.predictor.hellinger import calc_device_specific_features
from mqt.predictor.utils import calc_supermarq_features


def get_openqasm_gates() -> list[str]:
    """OpenQASM 2.0-ish gate list used by the classic feature vector."""
    return [
        "u3", "u2", "u1", "cx", "id", "u0", "u", "p", "x", "y", "z", "h", "s", "sdg",
        "t", "tdg", "rx", "ry", "rz", "sx", "sxdg", "cz", "cy", "swap", "ch", "ccx",
        "cswap", "crx", "cry", "crz", "cu1", "cp", "cu3", "csx", "cu", "rxx", "rzz",
        "rccx", "rc3x", "c3x", "c3sqrtx", "c4x", "ecr",
    ]


def get_openqasm3_gates() -> list[str]:
    """OpenQASM 3.0 standard-library gate list (same snapshot as PR #430)."""
    return [
        "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "p", "rx", "ry", "rz", "u",
        "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "cu", "swap", "ccx", "cswap",
    ]


def get_gnn_input_features() -> int:
    """Node feature width used by the PR #430 GNN."""
    return len(get_openqasm3_gates()) + 1 + 6 + 1 + 1 + 1 + 1 + 2


def create_feature_vector(qc: QuantumCircuit) -> list[float]:
    """Summary feature vector (gate counts + SuperMarQ), device-agnostic."""
    ops = dict.fromkeys(get_openqasm_gates(), 0.0)
    for key, val in qc.count_ops().items():
        if key in ops:
            ops[key] = float(val)
    features = list(ops.values())
    features.append(float(qc.num_qubits))
    features.append(float(qc.depth()))
    sm = calc_supermarq_features(qc)
    features.extend([
        float(sm.program_communication),
        float(sm.critical_depth),
        float(sm.entanglement_ratio),
        float(sm.parallelism),
        float(sm.liveness),
    ])
    return features


def create_device_feature_vector(qc: QuantumCircuit, device: Target) -> np.ndarray:
    """Device-specific features from MQT Predictor (matches the Hellinger paper FoM)."""
    return np.asarray(calc_device_specific_features(qc, device), dtype=np.float64)


def create_dag(qc: QuantumCircuit) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Feature-annotated DAG from PR #430 (`create_dag`).

    Node features: one-hot gate, sin/cos params, arity, controls, num_params,
    critical-path flag, fan-in, fan-out.
    """
    if hasattr(qc, "remove_barriers"):
        qc = qc.remove_barriers()
    else:
        from qiskit.transpiler.passes import RemoveBarriers
        from qiskit.transpiler import PassManager
        qc = PassManager(RemoveBarriers()).run(qc)
    try:
        qc = transpile(qc, optimization_level=0, basis_gates=get_openqasm3_gates())
    except Exception as e:
        msg = f"Transpilation failed: {e}"
        raise ValueError(msg) from e
    dag = circuit_to_dag(qc)

    unique_gates = [*get_openqasm3_gates(), "measure"]
    gate2idx = {g: i for i, g in enumerate(unique_gates)}
    number_gates = len(unique_gates)

    def _safe_float(val: object, default: float = 0.0) -> float:
        try:
            return float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default

    def param_vector(node: DAGOpNode, dim: int = 3) -> list[float]:
        raw_params = getattr(node.op, "params", [])
        params = [_safe_float(v) for v in raw_params[:dim]]
        params += [0.0] * (dim - len(params))
        out: list[float] = []
        for p in params:
            out.extend([math.sin(p), math.cos(p)])
        return out

    nodes = list(dag.op_nodes())
    number_nodes = len(nodes)

    onehots = torch.zeros((number_nodes, number_gates), dtype=torch.float32)
    num_params = torch.zeros((number_nodes, 1), dtype=torch.float32)
    params = torch.zeros((number_nodes, 6), dtype=torch.float32)
    arity = torch.zeros((number_nodes, 1), dtype=torch.float32)
    controls = torch.zeros((number_nodes, 1), dtype=torch.float32)
    fan_in = torch.zeros((number_nodes, 1), dtype=torch.float32)
    fan_out = torch.zeros((number_nodes, 1), dtype=torch.float32)

    for i, node in enumerate(nodes):
        name = node.op.name
        if name not in unique_gates:
            msg = f"Unknown gate: {name}"
            raise ValueError(msg)
        onehots[i, gate2idx[name]] = 1.0
        params[i] = torch.tensor(param_vector(node), dtype=torch.float32)
        arity[i] = float(len(node.qargs))
        controls[i] = float(getattr(node.op, "num_ctrl_qubits", 0))
        num_params[i] = float(len(getattr(node.op, "params", [])))
        preds = [p for p in dag.predecessors(node) if isinstance(p, DAGOpNode)]
        succs = [s for s in dag.successors(node) if isinstance(s, DAGOpNode)]
        fan_in[i] = len(preds)
        fan_out[i] = len(succs)

    idx_map = {node: i for i, node in enumerate(nodes)}
    edges: list[list[int]] = []
    for src, dst, _ in dag.edges():
        if src in idx_map and dst in idx_map:
            edges.append([idx_map[src], idx_map[dst]])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    topo_nodes = list(dag.topological_op_nodes())
    if not topo_nodes:
        critical_flag = torch.zeros((number_nodes, 1), dtype=torch.float32)
        node_vector = torch.cat(
            [onehots, params, arity, controls, num_params, critical_flag, fan_in, fan_out], dim=1
        )
        return node_vector, edge_index, number_nodes

    dist_in = dict.fromkeys(topo_nodes, 0)
    for node in topo_nodes:
        preds = [p for p in dag.predecessors(node) if isinstance(p, DAGOpNode)]
        if preds:
            dist_in[node] = max(dist_in.get(p, 0) + 1 for p in preds)

    dist_out = dict.fromkeys(topo_nodes, 0)
    for node in reversed(topo_nodes):
        succs = [s for s in dag.successors(node) if isinstance(s, DAGOpNode)]
        if succs:
            dist_out[node] = max(dist_out.get(s, 0) + 1 for s in succs)

    critical_len = max(dist_in.get(n, 0) + dist_out.get(n, 0) for n in topo_nodes)
    critical_flag = torch.zeros((number_nodes, 1), dtype=torch.float32)
    for i, node in enumerate(nodes):
        if dist_in.get(node, 0) + dist_out.get(node, 0) == critical_len:
            critical_flag[i] = 1.0

    node_vector = torch.cat(
        [onehots, params, arity, controls, num_params, critical_flag, fan_in, fan_out], dim=1
    )
    return node_vector, edge_index, number_nodes


def create_sequence(qc: QuantumCircuit) -> dict[str, Any]:
    """Gate sequence for the Transformer (topo order of the same DAG the GNN uses)."""
    node_vector, edge_index, n = create_dag(qc)
    qc2 = qc
    if hasattr(qc2, "remove_barriers"):
        qc2 = qc2.remove_barriers()
    else:
        from qiskit.transpiler.passes import RemoveBarriers
        from qiskit.transpiler import PassManager
        qc2 = PassManager(RemoveBarriers()).run(qc2)
    qc2 = transpile(qc2, optimization_level=0, basis_gates=get_openqasm3_gates())
    dag = circuit_to_dag(qc2)
    unique_gates = [*get_openqasm3_gates(), "measure"]
    gate2idx = {g: i for i, g in enumerate(unique_gates)}

    gate_ids: list[int] = []
    cont_feats: list[list[float]] = []
    for node in dag.topological_op_nodes():
        name = node.op.name
        if name not in gate2idx:
            continue
        gate_ids.append(gate2idx[name])
        # Match create_dag: pad raw params to 3, then sin/cos each (cos(0)=1 for pads)
        raw = getattr(node.op, "params", [])
        raw_f: list[float] = []
        for v in list(raw)[:3]:
            try:
                raw_f.append(float(v))
            except (TypeError, ValueError):
                raw_f.append(0.0)
        while len(raw_f) < 3:
            raw_f.append(0.0)
        params: list[float] = []
        for p in raw_f:
            params.extend([math.sin(p), math.cos(p)])
        cont = [
            *params,
            float(len(node.qargs)),
            float(getattr(node.op, "num_ctrl_qubits", 0)),
            float(len(getattr(node.op, "params", []))),
        ]
        cont_feats.append(cont)

    return {
        "gate_ids": np.asarray(gate_ids, dtype=np.int64),
        "cont_feats": (
            np.asarray(cont_feats, dtype=np.float32)
            if cont_feats
            else np.zeros((0, 9), dtype=np.float32)
        ),
        "length": len(gate_ids),
        "n_gate_types": len(unique_gates),
        "node_features": node_vector.numpy(),
        "edge_index": edge_index.numpy(),
        "n_nodes": n,
    }
