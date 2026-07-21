"""XGBoost tabular baseline with Optuna under a shared trial budget (same as RF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

from hellinger_bench.config import N_TRIALS, SEED
from hellinger_bench.eval.metrics import regression_metrics


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    out_dir: Path | None = None,
) -> tuple[XGBRegressor, dict[str, Any]]:
    """Train XGBoost with Optuna HPO (same trial budget as RF / neural models)."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = XGBRegressor(
            random_state=seed,
            n_jobs=-1,
            objective="reg:squarederror",
            tree_method="hist",
            **params,
        )
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=min(5, len(y_train)),
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return float(-scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    model = XGBRegressor(
        random_state=seed,
        n_jobs=-1,
        objective="reg:squarederror",
        tree_method="hist",
        **best,
    )
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    metrics = regression_metrics(y_val, val_pred)
    info = {"best_params": best, "val_metrics": metrics, "n_trials": n_trials, "model": "xgboost"}

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out_dir / "model.joblib")
        (out_dir / "hparams.json").write_text(json.dumps(info, indent=2))
    return model, info
