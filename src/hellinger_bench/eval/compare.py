"""Compare models and write result tables / plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hellinger_bench.eval.metrics import (
    aggregate_metrics,
    discover_run_dirs,
    regression_metrics,
    stratified_metrics,
)


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    num_qubits: np.ndarray,
    depth: np.ndarray,
) -> dict[str, Any]:
    overall = regression_metrics(y_true, y_pred)
    stratified = stratified_metrics(y_true, y_pred, num_qubits, depth)
    return {
        "model": name,
        "overall": overall,
        "stratified": stratified,
    }


def evaluate_model_runs(
    name: str,
    model_dir: Path,
    *,
    y: np.ndarray,
    num_qubits: np.ndarray,
    depth: np.ndarray,
    test_indices_by_run: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate one or many seed_/fold_ runs and attach mean±std error bars."""
    model_dir = Path(model_dir)
    run_dirs = discover_run_dirs(model_dir)
    if not run_dirs:
        msg = f"no predictions under {model_dir}"
        raise FileNotFoundError(msg)

    per_run: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        y_pred = np.load(run_dir / "test_pred.npy")
        true_path = run_dir / "test_true.npy"
        if true_path.is_file():
            y_true = np.load(true_path)
        elif test_indices_by_run is not None and run_dir.name in test_indices_by_run:
            idx = test_indices_by_run[run_dir.name]
            y_true = y[idx]
        elif test_indices_by_run is not None and "" in test_indices_by_run and run_dir == model_dir:
            y_true = y[test_indices_by_run[""]]
        else:
            # Fall back to aligned prefix (legacy single-split artifacts).
            y_true = y[: len(y_pred)]
        n = min(len(y_pred), len(y_true))
        y_pred = y_pred[:n]
        y_true = y_true[:n]
        # Stratification metadata: prefer saved indices sidecar.
        idx_path = run_dir / "test_idx.npy"
        if idx_path.is_file():
            idx = np.load(idx_path)[:n]
            q = num_qubits[idx]
            d = depth[idx]
        else:
            q = num_qubits[:n]
            d = depth[:n]
        res = evaluate_predictions(name, y_true, y_pred, num_qubits=q, depth=d)
        res["run"] = run_dir.name if run_dir != model_dir else "main"
        per_run.append(res)

    overall = aggregate_metrics([r["overall"] for r in per_run])
    return {
        "model": name,
        "overall": overall,
        "runs": per_run,
        "n_runs": len(per_run),
        "stratified": per_run[0].get("stratified", {}) if len(per_run) == 1 else {},
    }


def write_comparison(
    results: list[dict[str, Any]],
    out_dir: Path,
    *,
    y_true: np.ndarray | None = None,
    preds: dict[str, np.ndarray] | None = None,
    num_qubits: np.ndarray | None = None,
    depth: np.ndarray | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2))

    rows = []
    for r in results:
        row = {"model": r["model"], "n_runs": r.get("n_runs", 1)}
        overall = r["overall"]
        for key in ("mae", "rmse", "r2", "pearson_r", "spearman_rho"):
            if key in overall:
                row[key] = overall[key]
            if f"{key}_std" in overall:
                row[f"{key}_std"] = overall[f"{key}_std"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison.csv", index=False)

    # Per-run long table (useful for error-bar plots later)
    run_rows = []
    for r in results:
        for run in r.get("runs", []):
            run_rows.append({"model": r["model"], "run": run.get("run", "main"), **run["overall"]})
    if run_rows:
        pd.DataFrame(run_rows).to_csv(out_dir / "comparison_runs.csv", index=False)

    # Stratified long table (single-run only)
    strat_rows = []
    for r in results:
        for key, mets in r.get("stratified", {}).items():
            strat_rows.append({"model": r["model"], "slice": key, **mets})
    if strat_rows:
        pd.DataFrame(strat_rows).to_csv(out_dir / "stratified.csv", index=False)

    # Bar chart for Pearson r with error bars when available
    if len(df) and "pearson_r" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"][: len(df)]
        yerr = df["pearson_r_std"].to_numpy() if "pearson_r_std" in df.columns else None
        ax.bar(df["model"], df["pearson_r"], yerr=yerr, color=colors, capsize=4)
        ax.set_ylabel("Pearson r")
        title = "Hellinger prediction: who correlates best?"
        if yerr is not None and np.nanmax(yerr) > 0:
            title += " (mean ± std)"
        ax.set_title(title)
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(out_dir / "pearson_bar.png", dpi=150)
        plt.close(fig)

    # Q1 plot: GNN - RF delta by depth if both present
    if preds is not None and y_true is not None and depth is not None and "rf" in preds and "gnn" in preds:
        rf_err = np.abs(preds["rf"] - y_true)
        gnn_err = np.abs(preds["gnn"] - y_true)
        delta = rf_err - gnn_err  # positive => GNN better
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(depth, delta, alpha=0.6, s=20)
        ax.axhline(0, color="gray", lw=1)
        ax.set_xlabel("Circuit depth")
        ax.set_ylabel("RF |err| − GNN |err|  (positive = GNN better)")
        ax.set_title("Question 1: where does structure help?")
        fig.tight_layout()
        fig.savefig(out_dir / "q1_structure_vs_depth.png", dpi=150)
        plt.close(fig)

    return out_dir / "comparison.csv"
