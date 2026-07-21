#!/usr/bin/env bash
# MQT-Bench-only Path B benchmark on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run hellinger-bench build-data --max-circuits 1000 --max-qubits 14 --max-depth 1000 --shots 8192
N_TRIALS="${N_TRIALS:-80}"
N_SEEDS="${N_SEEDS:-5}"
uv run hellinger-bench train all --n-trials "$N_TRIALS" --n-seeds "$N_SEEDS"
uv run hellinger-bench eval
echo "Done. See results/comparison.csv (mean±std over seeds)"
