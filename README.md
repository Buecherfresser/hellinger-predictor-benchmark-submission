# Hellinger Predictor Benchmark

Compare four predictors of Hellinger distance for quantum circuits:

1. **Random Forest** — summary features (MQT Predictor–style tabular baseline)
2. **XGBoost** — same summary features (secondary tabular baseline)
3. **GNN** — circuit as a graph ([MQT Predictor PR #430](https://github.com/munich-quantum-toolkit/predictor/pull/430))
4. **Transformer** — circuit as a gate sequence (encoder-only, trained from scratch)

Research questions:

- Does circuit structure help beyond summary features?
- Is a graph (GNN) or a sequence (Transformer) the better structure prior?

## What’s included

This repo ships **code, Path B datasets (labels/splits/feature pickles), trained weights, metrics, and plots**. You can inspect results and re-run `eval` without retraining.

| Path | Contents |
| --- | --- |
| `src/hellinger_bench/` | Installable package + `hellinger-bench` CLI |
| `data/hellinger/` | Compiled Path B labels, splits, feature matrices, graph/sequence pickles |
| `data/hellinger_indep/` | Logical-circuit (indep) evaluation set |
| `results/` | Multi-seed model weights, predictions, `comparison.csv` / `.json`, plots |
| `reproducibility/` | Older L4 freeze pack (see note below) |
| `Hellinger_Predictor_Benchmark_15min.pdf` | Short presentation |

## Data caveat (Path B)

Public MQT artifacts include circuits and training code, but not the paper’s real-QPU Hellinger labels.

**Path B** labels MQT-Bench circuits with noisy vs noiseless Aer simulation on a single fake device (`FakeSherbrooke`). Labels are **simulated**, not IQM / real-hardware. Same labels are used for all models.

Rebuild labels (optional; precomputed data is already present):

```bash
uv sync
uv run hellinger-bench build-data --max-circuits 1000 --max-qubits 14 --shots 8192
```

## Reproduce

Default tuning budget: **80 Optuna trials**, max 80 epochs, patience 15.  
Error bars: **5 seeds** (`--n-seeds 5`); use `--n-folds 5` for group-aware CV by base benchmark id.

```bash
uv sync
uv run hellinger-bench train all --n-trials 80 --n-seeds 5
uv run hellinger-bench eval
```

Or skip retrain and evaluate the shipped weights:

```bash
uv sync
uv run hellinger-bench eval
```

Quick smoke: `--n-seeds 1`. Full pipeline script: `./scripts/run_all.sh`.

## Compute

Apple Silicon (MPS) or CPU is enough. RF / XGBoost: minutes. GNN / Transformer with 80 trials: a few hours on MPS/CPU. CUDA helps if you use a PyTorch CUDA build and set `CUDA_VISIBLE_DEVICES`.

## Reproducibility note

[`reproducibility/`](reproducibility/) freezes an older NVIDIA L4 run (dual-device Path B, 252 samples, now-removed device-selection metric). The **live** pipeline is single-device (`FakeSherbrooke`, current `data/hellinger/` + `results/`). Prefer the live artifacts; use the L4 pack only as a historical freeze.

## Scope

We do **not** book real QPUs, retrain RL compilers, or use a pretrained Transformer. The Transformer is small and trained from scratch so the graph-vs-sequence comparison stays fair.

## License

MIT — see [`LICENSE`](LICENSE).
