"""Shared constants and paths."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PACKAGE_ROOT / "data" / "hellinger"
RESULTS_DIR = PACKAGE_ROOT / "results"

# Secondary dataset: models see the INDEP *logical* circuit (device-independent),
# but the Hellinger label is still the *compiled* hardware outcome on FakeSherbrooke.
# opt_level collapses at INDEP (no routing/layout divergence) → one circuit per
# (family × qubits) base benchmark (~202). Labels come from compiling that logical
# circuit to the device at a single opt_level, since NoiseModel.from_backend only
# applies to the device basis gates.
INDEP_DATA_DIR = PACKAGE_ROOT / "data" / "hellinger_indep"
INDEP_RESULTS_DIR = PACKAGE_ROOT / "results" / "indep"
INDEP_OPT_LEVEL = 2

# Path B defaults (MQT-Bench-only, single FakeSherbrooke device)
MIN_QUBITS = 2
MAX_QUBITS = 14
MAX_DEPTH = 1000
# randomcircuit maps very deep; keep a tighter post-map cap.
RANDOM_MAX_DEPTH = 400
SHOTS = 8192
SEED = 42
DEFAULT_MAX_CIRCUITS = 1000
# Soft cap so no single family dominates the set.
MAX_FAMILY_SHARE = 0.15

# Fair tuning budget (same for RF / XGBoost / GNN / Transformer) — scaled up for more compute
N_TRIALS = 80
MAX_EPOCHS = 80
PATIENCE = 15
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # of train portion
# Error bars: retrain over this many split/init seeds (1 = single holdout).
N_SEEDS = 5
# Circuit-grouped CV folds (1 = disabled; if >1, overrides multi-seed holdout).
N_FOLDS = 1

# Neural readout pooling for GNN/Transformer: "mean" (default) collapses per-gate
# vectors into a circuit vector by averaging, which normalizes away total gate
# count; "sum" preserves the magnitude signal (gate count / depth) the tabular
# models get for free. Fixed toggle (not Optuna-searched) so the ablation isolates
# exactly this change.
POOLING = "mean"
POOLING_CHOICES = ("mean", "sum")
