"""Model package init."""

from hellinger_bench.models.gnn_arch import GNN
from hellinger_bench.models.transformer import CircuitTransformer

__all__ = ["CircuitTransformer", "GNN"]
