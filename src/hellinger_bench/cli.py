"""CLI for the Hellinger benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from hellinger_bench.config import (
    DATA_DIR,
    DEFAULT_MAX_CIRCUITS,
    INDEP_DATA_DIR,
    INDEP_OPT_LEVEL,
    INDEP_RESULTS_DIR,
    MAX_DEPTH,
    MAX_QUBITS,
    N_FOLDS,
    N_SEEDS,
    N_TRIALS,
    POOLING,
    POOLING_CHOICES,
    RESULTS_DIR,
    SEED,
)
from hellinger_bench.data.dataset import (
    iter_eval_runs,
    load_dataset,
    make_splits,
    save_splits,
)
from hellinger_bench.data.labeling import build_path_b_dataset
from hellinger_bench.eval.compare import evaluate_model_runs, write_comparison
from hellinger_bench.train.train_gnn import graphs_to_data_list, predict_gnn, train_gnn
from hellinger_bench.train.train_rf import train_rf
from hellinger_bench.train.train_transformer import SeqDataset, predict_transformer, train_transformer
from hellinger_bench.train.train_xgb import train_xgb

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Hellinger RF / XGBoost vs GNN vs Transformer benchmark",
)

MODEL_CHOICES = ("rf", "xgb", "gnn", "transformer")
DATASET_CHOICES = ("compiled", "indep")


def _dataset_dirs(dataset: str) -> tuple[Path, Path]:
    """Map a dataset name to its (data_dir, base results_dir)."""
    if dataset == "indep":
        return INDEP_DATA_DIR, INDEP_RESULTS_DIR
    if dataset == "compiled":
        return DATA_DIR, RESULTS_DIR
    raise typer.BadParameter(
        f"Unknown dataset {dataset}; choose from {', '.join(DATASET_CHOICES)}"
    )


def _resolve_run_dirs(dataset: str, pooling: str) -> tuple[Path, Path]:
    """(data_dir, results_dir), routing non-default pooling to a ``pool_<p>/`` subdir.

    Keeps the mean-pooling baseline paths (results/, results/indep/) untouched so the
    sum-pooling ablation writes a parallel comparison.csv alongside rather than over it.
    """
    if pooling not in POOLING_CHOICES:
        raise typer.BadParameter(
            f"Unknown pooling {pooling}; choose from {', '.join(POOLING_CHOICES)}"
        )
    data_dir, results_base = _dataset_dirs(dataset)
    results_dir = results_base if pooling == POOLING else results_base / f"pool_{pooling}"
    return data_dir, results_dir


@app.command("build-data")
def build_data(
    dataset: str = typer.Option(
        "compiled",
        help="compiled (MAPPED variants) | indep (logical features, compiled labels)",
    ),
    max_circuits: int = typer.Option(
        DEFAULT_MAX_CIRCUITS, help="Cap on circuits (MQT-Bench MAPPED variants)"
    ),
    max_qubits: int = typer.Option(MAX_QUBITS, help="Max qubits for Path B simulation"),
    max_depth: int = typer.Option(MAX_DEPTH, help="Skip circuits deeper than this after mapping"),
    shots: int = typer.Option(8192, help="Shots per noisy/noiseless simulation"),
    jobs: int = typer.Option(1, help="Parallel labeling workers (CPU processes)"),
    opt_level: int = typer.Option(
        INDEP_OPT_LEVEL, help="Compilation opt_level for the label (indep dataset only)"
    ),
    seed: int = SEED,
) -> None:
    """Build a Path B dataset (MQT-Bench only; noisy vs noiseless Hellinger labels).

    ``--dataset indep`` builds the secondary logical-circuit dataset: features from
    the INDEP circuit, labels from compiling it to FakeSherbrooke at ``--opt-level``.
    """
    data_dir, _ = _dataset_dirs(dataset)
    level = "indep" if dataset == "indep" else "compiled"
    out = build_path_b_dataset(
        data_dir,
        max_circuits=max_circuits,
        max_qubits=max_qubits,
        max_depth=max_depth,
        shots=shots,
        seed=seed,
        jobs=jobs,
        level=level,
        opt_level=opt_level,
    )
    ds = load_dataset(out)
    # Group by base benchmark so opt_level variants never straddle train/test.
    splits = make_splits(len(ds), seed=seed, groups=ds.base_benchmark_id)
    save_splits(splits, out / "splits.npz")
    typer.echo(f"Wrote {len(ds)} samples to {out}")
    typer.echo(
        f"Manifest path={ds.manifest.get('path')} "
        f"n_circuits={ds.manifest.get('n_circuits')} "
        f"n_base={ds.manifest.get('n_base_benchmarks')} "
        f"families={ds.manifest.get('n_families')} "
        f"max_family_share={ds.manifest.get('max_family_share')}"
    )


def _run_out_dir(model: str, tag: str, results_dir: Path = RESULTS_DIR) -> Path:
    base = results_dir / model
    return base if not tag else base / tag


def _train_one_run(
    model: str,
    ds,
    splits,
    *,
    X: np.ndarray,
    n_trials: int,
    seed: int,
    out: Path,
    pooling: str = POOLING,
) -> tuple[np.ndarray, dict]:
    out.mkdir(parents=True, exist_ok=True)
    save_splits(splits, out / "splits.npz")
    if model == "rf":
        clf, info = train_rf(
            X[splits.train],
            ds.y[splits.train],
            X[splits.val],
            ds.y[splits.val],
            n_trials=n_trials,
            seed=seed,
            out_dir=out,
        )
        pred = clf.predict(X[splits.test])
    elif model == "xgb":
        clf, info = train_xgb(
            X[splits.train],
            ds.y[splits.train],
            X[splits.val],
            ds.y[splits.val],
            n_trials=n_trials,
            seed=seed,
            out_dir=out,
        )
        pred = clf.predict(X[splits.test])
    elif model == "gnn":
        gnn_model, info = train_gnn(
            ds.sample_ids,
            ds.graphs,
            ds.y,
            splits.train,
            splits.val,
            n_trials=n_trials,
            seed=seed,
            pooling=pooling,
            out_dir=out,
        )
        test_data = graphs_to_data_list(ds.sample_ids, splits.test, ds.graphs, ds.y)
        pred = predict_gnn(gnn_model, test_data)
    elif model == "transformer":
        tr_model, info = train_transformer(
            ds.sample_ids,
            ds.sequences,
            ds.y,
            splits.train,
            splits.val,
            n_trials=n_trials,
            seed=seed,
            pooling=pooling,
            out_dir=out,
        )
        any_sid = str(ds.sample_ids[int(splits.train[0])])
        pad_id = int(ds.sequences[any_sid]["n_gate_types"])
        max_len = int(info["max_len"])
        test_ds = SeqDataset(
            ds.sample_ids,
            splits.test,
            ds.sequences,
            ds.y,
            pad_id,
            max_len,
        )
        from torch.utils.data import DataLoader

        pred = predict_transformer(tr_model, DataLoader(test_ds, batch_size=32, shuffle=False))
    else:
        raise typer.BadParameter(f"Unknown model {model}")

    np.save(out / "test_pred.npy", pred)
    np.save(out / "test_true.npy", ds.y[splits.test])
    np.save(out / "test_idx.npy", splits.test)
    (out / "train_info.json").write_text(json.dumps(info, indent=2, default=str))
    return pred, info


@app.command("train")
def train(
    model: str = typer.Argument(..., help="rf | xgb | gnn | transformer | all"),
    dataset: str = typer.Option(
        "compiled", help="compiled (MAPPED) | indep (logical circuit)"
    ),
    pooling: str = typer.Option(
        POOLING,
        help="Neural readout pooling: mean (default) | sum (preserves gate-count magnitude)",
    ),
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    n_seeds: int = typer.Option(N_SEEDS, help="Holdout seeds for mean±std error bars"),
    n_folds: int = typer.Option(N_FOLDS, help="Circuit-grouped CV folds (overrides n-seeds if >1)"),
) -> None:
    """Train one model (or all) under the shared tuning budget.

    Use ``--n-seeds 5`` (default) for multi-seed error bars, or ``--n-folds 5``
    for circuit-grouped CV. Pass ``--n-seeds 1`` for a single holdout run.
    ``--dataset indep`` trains on the secondary logical-circuit dataset.
    ``--pooling sum`` runs the sum-pooling ablation for GNN/Transformer (writes to a
    ``pool_sum/`` subdir so the mean-pooling baseline is preserved).
    """
    data_dir, results_dir = _resolve_run_dirs(dataset, pooling)
    ds = load_dataset(data_dir)
    # Canonical split (seed) kept for reference / single-run eval fallback.
    splits_path = data_dir / "splits.npz"
    if not splits_path.exists():
        save_splits(make_splits(len(ds), seed=seed, groups=ds.base_benchmark_id), splits_path)

    # Summary features = classic MQT-style tabular FoM (no device vector: single-device Path B).
    X = ds.X_summary
    if model == "all":
        models = list(MODEL_CHOICES)
    elif model in MODEL_CHOICES:
        models = [model]
    else:
        raise typer.BadParameter(f"Unknown model {model}; choose from {', '.join(MODEL_CHOICES)} | all")
    runs = list(
        iter_eval_runs(
            len(ds),
            ds.base_benchmark_id,
            seed=seed,
            n_seeds=n_seeds,
            n_folds=n_folds,
        )
    )
    typer.echo(
        f"Protocol: n_seeds={n_seeds} n_folds={n_folds} → {len(runs)} run(s); "
        f"tabular features={X.shape[1]} (summary only); pooling={pooling} → {results_dir}"
    )
    for m in models:
        for tag, splits in runs:
            out = _run_out_dir(m, tag, results_dir)
            label = tag or "main"
            typer.echo(f"Training {m} [{label}] n_trials={n_trials} seed={splits.seed} …")
            _, info = _train_one_run(
                m, ds, splits, X=X, n_trials=n_trials, seed=splits.seed, out=out, pooling=pooling
            )
            typer.echo(f"  val pearson={info['val_metrics'].get('pearson_r')} saved → {out}")


@app.command("eval")
def eval_cmd(
    dataset: str = typer.Option(
        "compiled", help="compiled (MAPPED) | indep (logical circuit)"
    ),
    pooling: str = typer.Option(
        POOLING, help="Which pooling run to evaluate: mean (default) | sum"
    ),
) -> None:
    """Evaluate saved predictions (aggregates seed_/fold_ runs into mean±std)."""
    data_dir, results_dir = _resolve_run_dirs(dataset, pooling)
    ds = load_dataset(data_dir)
    results = []
    preds = {}
    for name in MODEL_CHOICES:
        model_dir = results_dir / name
        try:
            res = evaluate_model_runs(
                name,
                model_dir,
                y=ds.y,
                num_qubits=ds.num_qubits,
                depth=ds.depth,
            )
        except FileNotFoundError:
            typer.echo(f"skip {name}: no predictions")
            continue
        results.append(res)
        overall = res["overall"]
        pr = overall.get("pearson_r")
        std = overall.get("pearson_r_std", 0.0)
        n_runs = int(overall.get("n_runs", res.get("n_runs", 1)))
        if n_runs > 1 and std:
            typer.echo(
                f"{name}: pearson={pr:.3f}±{std:.3f} mae={overall.get('mae'):.4f} (n={n_runs})"
            )
        else:
            typer.echo(f"{name}: pearson={pr:.3f} mae={overall.get('mae'):.4f}")
        # Prefer first run preds for optional Q1 scatter if shapes match.
        run0 = model_dir / "test_pred.npy"
        tagged = sorted(model_dir.glob("seed_*/test_pred.npy")) + sorted(
            model_dir.glob("fold_*/test_pred.npy")
        )
        pred_path = tagged[0] if tagged else run0
        if pred_path.is_file():
            preds[name] = np.load(pred_path)

    if results:
        # Q1 plot uses first available aligned preds when single-run.
        y_true = None
        depth = None
        if len(preds) and (results_dir / "rf" / "test_true.npy").is_file():
            y_true = np.load(results_dir / "rf" / "test_true.npy")
            idx_path = results_dir / "rf" / "test_idx.npy"
            depth = ds.depth[np.load(idx_path)] if idx_path.is_file() else None
        path = write_comparison(
            results,
            results_dir,
            y_true=y_true,
            preds=preds if y_true is not None else None,
            depth=depth,
        )
        typer.echo(f"Wrote {path}")


@app.command("compare")
def compare_cmd(
    dataset: str = typer.Option(
        "compiled", help="compiled (MAPPED) | indep (logical circuit)"
    ),
    pooling: str = typer.Option(
        POOLING, help="Which pooling run to evaluate: mean (default) | sum"
    ),
) -> None:
    """Alias for eval."""
    eval_cmd(dataset=dataset, pooling=pooling)


@app.command("smoke")
def smoke() -> None:
    """Quick sanity check: one circuit → RF features, DAG, sequence."""
    from qiskit import QuantumCircuit

    from hellinger_bench.data.representations import create_dag, create_feature_vector, create_sequence

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    feat = create_feature_vector(qc)
    x, ei, n = create_dag(qc)
    seq = create_sequence(qc)
    typer.echo(f"features={len(feat)} dag_nodes={n} edges={ei.shape} seq_len={seq['length']}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
