"""Tests for multi-seed / CV splits and metric aggregation."""

from __future__ import annotations

import numpy as np

from hellinger_bench.config import SEED
from hellinger_bench.data.dataset import iter_eval_runs, make_cv_folds
from hellinger_bench.eval.metrics import aggregate_metrics, regression_metrics


def _groups(n: int = 30) -> np.ndarray:
    return np.asarray([f"c{i}" for i in range(n)], dtype=object)


class TestCVFolds:
    def test_fold_count_and_coverage(self) -> None:
        names = _groups(30)
        folds = make_cv_folds(names, n_folds=5, seed=SEED)
        assert len(folds) == 5
        n = len(names)
        for sp in folds:
            assert set(sp.train) | set(sp.val) | set(sp.test) == set(range(n))
            assert set(sp.train).isdisjoint(sp.test)
            assert set(sp.val).isdisjoint(sp.test)
            # groups don't leak across train/test
            assert set(names[sp.train]).isdisjoint(set(names[sp.test]))

    def test_iter_eval_runs_seeds(self) -> None:
        names = _groups(20)
        runs = list(iter_eval_runs(len(names), names, seed=10, n_seeds=3, n_folds=1))
        assert [t for t, _ in runs] == ["seed_10", "seed_11", "seed_12"]
        # Different seeds → different test sets (with high probability)
        tests = [frozenset(sp.test.tolist()) for _, sp in runs]
        assert len(set(tests)) >= 2

    def test_iter_eval_runs_single_untagged(self) -> None:
        names = _groups(20)
        runs = list(iter_eval_runs(len(names), names, seed=SEED, n_seeds=1, n_folds=1))
        assert len(runs) == 1
        assert runs[0][0] == ""

    def test_iter_eval_runs_folds_override_seeds(self) -> None:
        names = _groups(25)
        runs = list(iter_eval_runs(len(names), names, seed=SEED, n_seeds=9, n_folds=5))
        assert len(runs) == 5
        assert all(t.startswith("fold_") for t, _ in runs)


class TestAggregateMetrics:
    def test_mean_std(self) -> None:
        a = regression_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.1, 0.9, 2.1]))
        b = regression_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        agg = aggregate_metrics([a, b])
        assert agg["n_runs"] == 2.0
        assert agg["mae_mean"] == (a["mae"] + b["mae"]) / 2
        assert agg["mae_std"] > 0
        assert agg["mae"] == agg["mae_mean"]
