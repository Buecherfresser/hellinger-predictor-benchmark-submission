"""Random Forest baseline with Optuna / GridSearch under a shared trial budget."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

from hellinger_bench.config import N_TRIALS, SEED
from hellinger_bench.eval.metrics import regression_metrics


def train_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    out_dir: Path | None = None,
) -> tuple[RandomForestRegressor, dict[str, Any]]:
    """Train RF with Optuna HPO (same trial budget as neural models)."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 1.0]),
        }
        model = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
        # Use negative MAE; Optuna minimizes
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
    model = RandomForestRegressor(random_state=seed, n_jobs=-1, **best)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    metrics = regression_metrics(y_val, val_pred)
    info = {"best_params": best, "val_metrics": metrics, "n_trials": n_trials, "model": "random_forest"}

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out_dir / "model.joblib")
        (out_dir / "hparams.json").write_text(json.dumps(info, indent=2))
    return model, info
