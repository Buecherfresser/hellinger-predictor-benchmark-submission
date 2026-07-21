# Reproducibility pack (NVIDIA L4 run)

This folder freezes what we need to rerun / cite the scaled Path B experiment.

**Note.** The L4 freeze was trained on the older dual-device Path~B set (252 samples)
and still records a toy device-selection metric. The live pipeline is now
**single-device** (`fake_sherbrooke` / `NoiseModel.from_backend`, 126 samples) with
device selection removed — rebuild Path B labels, retrain + `eval` to refresh
`results/` against the current dataset.

## Contents
- `environment.txt` — host, `nvidia-smi`, Python/Torch/CUDA, full `uv pip freeze`
- `train_gpu.log` — full GNN → Transformer → eval log from the L4
- `checksums.json` — SHA-256 of dataset + model + metric artifacts
- `file_list.txt` — files present on the training host under data/results
- copies of `manifest.json`, `splits.npz`, `comparison.csv` / `.json`

## How to regenerate metrics from frozen weights
From the repo root (same split files under `data/hellinger/`):

```bash
uv sync
uv run hellinger-bench eval
```

To retrain on a CUDA host with the same budget:

```bash
uv run hellinger-bench train rf --n-trials 80
uv run hellinger-bench train xgb --n-trials 80
uv run hellinger-bench train gnn --n-trials 80
uv run hellinger-bench train transformer --n-trials 80
uv run hellinger-bench eval
```

Seed and Path B settings are in `data/hellinger/manifest.json` and `src/hellinger_bench/config.py`.
