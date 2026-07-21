#!/usr/bin/env bash
# Secondary INDEP-logical benchmark: models see the device-independent logical
# circuit, but the Hellinger label is the compiled outcome on FakeSherbrooke
# (opt_level collapsed → ~202 base benchmarks). Writes to data/hellinger_indep/
# and results/indep/, leaving the compiled dataset/results untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
OPT_LEVEL="${OPT_LEVEL:-2}"
uv run hellinger-bench build-data --dataset indep --max-qubits 14 --max-depth 1000 \
  --shots 8192 --opt-level "$OPT_LEVEL"
N_TRIALS="${N_TRIALS:-80}"
N_SEEDS="${N_SEEDS:-5}"
uv run hellinger-bench train all --dataset indep --n-trials "$N_TRIALS" --n-seeds "$N_SEEDS"
uv run hellinger-bench eval --dataset indep
echo "Done. See results/indep/comparison.csv (mean±std over seeds)"
