"""Regression metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    out: dict[str, float] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }
    if len(y_true) >= 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        out["pearson_r"] = float(pearsonr(y_true, y_pred)[0])
        out["spearman_rho"] = float(spearmanr(y_true, y_pred)[0])
    else:
        out["pearson_r"] = float("nan")
        out["spearman_rho"] = float("nan")
    return out


def aggregate_metrics(runs: list[dict[str, float]]) -> dict[str, float]:
    """Mean ± sample std over multiple seeds / CV folds (for error bars)."""
    if not runs:
        return {}
    keys = sorted({k for r in runs for k in r})
    out: dict[str, float] = {"n_runs": float(len(runs))}
    for key in keys:
        vals = np.asarray(
            [r[key] for r in runs if key in r and np.isfinite(r[key])],
            dtype=np.float64,
        )
        if len(vals) == 0:
            out[key] = float("nan")
            out[f"{key}_mean"] = float("nan")
            out[f"{key}_std"] = float("nan")
            continue
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[key] = mean
        out[f"{key}_mean"] = mean
        out[f"{key}_std"] = std
    return out


def bin_label(values: np.ndarray, edges: list[float], names: list[str]) -> np.ndarray:
    out = []
    for v in values:
        placed = names[-1]
        for e, name in zip(edges, names[:-1], strict=False):
            if v < e:
                placed = name
                break
        out.append(placed)
    return np.asarray(out)


def stratified_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_qubits: np.ndarray,
    depth: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Metrics sliced by qubit count and depth bins (Question 1)."""
    q_bins = bin_label(num_qubits, [4, 6], ["q2-3", "q4-5", "q6+"])
    d_bins = bin_label(depth, [20, 60], ["d_shallow", "d_mid", "d_deep"])
    result: dict[str, dict[str, float]] = {}
    for label, bins in [("qubits", q_bins), ("depth", d_bins)]:
        for name in sorted(set(bins.tolist())):
            mask = bins == name
            if mask.sum() < 3:
                continue
            result[f"{label}:{name}"] = regression_metrics(y_true[mask], y_pred[mask])
            result[f"{label}:{name}"]["n"] = float(mask.sum())
    return result


def discover_run_dirs(model_dir: Path) -> list[Path]:
    """Find seed_*/fold_* run dirs, or the model dir itself for a single run."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        return []
    tagged = sorted(
        [
            p
            for p in model_dir.iterdir()
            if p.is_dir()
            and (p.name.startswith("seed_") or p.name.startswith("fold_"))
            and (p / "test_pred.npy").is_file()
        ],
        key=lambda p: p.name,
    )
    if tagged:
        return tagged
    if (model_dir / "test_pred.npy").is_file():
        return [model_dir]
    return []
