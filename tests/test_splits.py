"""Lock-down tests for group-aware splits (no base-benchmark leakage)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hellinger_bench.config import DATA_DIR, SEED
from hellinger_bench.data.dataset import load_splits, make_splits


def _groups(n_groups: int = 12) -> np.ndarray:
    """One sample per base benchmark id."""
    return np.asarray([f"c{i}" for i in range(n_groups)], dtype=object)


def _assert_disjoint_and_cover(splits, n: int) -> None:
    train, val, test = set(splits.train), set(splits.val), set(splits.test)
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(range(n))


def _assert_group_sets_disjoint(groups: np.ndarray, splits) -> None:
    train_c = set(groups[splits.train])
    val_c = set(groups[splits.val])
    test_c = set(groups[splits.test])
    assert train_c.isdisjoint(val_c)
    assert train_c.isdisjoint(test_c)
    assert val_c.isdisjoint(test_c)


class TestMakeSplitsGrouped:
    def test_indices_disjoint_and_cover_all(self) -> None:
        groups = _groups(12)
        n = len(groups)
        splits = make_splits(n, seed=SEED, groups=groups)
        _assert_disjoint_and_cover(splits, n)

    def test_group_names_pairwise_disjoint(self) -> None:
        groups = _groups(12)
        splits = make_splits(len(groups), seed=SEED, groups=groups)
        _assert_group_sets_disjoint(groups, splits)

    def test_determinism_same_seed(self) -> None:
        groups = _groups(12)
        n = len(groups)
        a = make_splits(n, seed=SEED, groups=groups)
        b = make_splits(n, seed=SEED, groups=groups)
        np.testing.assert_array_equal(a.train, b.train)
        np.testing.assert_array_equal(a.val, b.val)
        np.testing.assert_array_equal(a.test, b.test)
        assert a.seed == b.seed == SEED

    def test_grouped_path_never_leaks_circuits(self) -> None:
        """With ≥10 unique groups, grouping must keep group sets disjoint."""
        groups = _groups(15)
        splits = make_splits(len(groups), seed=7, groups=groups)
        _assert_group_sets_disjoint(groups, splits)

    def test_opt_level_variants_stay_together(self) -> None:
        """Variants of one base id must not straddle train/val/test."""
        # Need ≥10 unique base ids to trigger group-aware splitting.
        base = np.asarray(
            [
                "ghz_4q", "ghz_4q", "ghz_4q",
                "qft_3q", "qft_3q",
                "bv_5q", "bv_5q",
                "ae_2q", "dj_6q", "wstate_4q", "qnn_3q", "qaoa_4q",
                "graphstate_5q", "vqe_su2_4q", "grover_3q",
            ],
            dtype=object,
        )
        assert len(np.unique(base)) >= 10
        splits = make_splits(len(base), seed=SEED, groups=base)
        _assert_group_sets_disjoint(base, splits)


class TestFrozenSplits:
    @pytest.fixture
    def frozen_paths(self) -> tuple[Path, Path]:
        splits_path = DATA_DIR / "splits.npz"
        feats_path = DATA_DIR / "features_matrix.npz"
        if not splits_path.is_file() or not feats_path.is_file():
            pytest.skip("frozen Path B artifacts not present")
        return splits_path, feats_path

    def test_frozen_no_base_leakage(self, frozen_paths: tuple[Path, Path]) -> None:
        splits_path, feats_path = frozen_paths
        splits = load_splits(splits_path)
        feat = np.load(feats_path, allow_pickle=True)
        groups = feat["base_benchmark_id"] if "base_benchmark_id" in feat.files else feat["circuit_name"]
        n = len(groups)
        _assert_disjoint_and_cover(splits, n)
        _assert_group_sets_disjoint(groups, splits)

    def test_single_device(self, frozen_paths: tuple[Path, Path]) -> None:
        _, feats_path = frozen_paths
        feat = np.load(feats_path, allow_pickle=True)
        devices = {str(d) for d in feat["device_name"].tolist()}
        assert len(devices) == 1

    def test_no_hand_built(self, frozen_paths: tuple[Path, Path]) -> None:
        _, feats_path = frozen_paths
        feat = np.load(feats_path, allow_pickle=True)
        names = [str(n) for n in feat["circuit_name"].tolist()]
        assert not any(n.startswith("hand_") for n in names)

    def test_regenerate_matches_frozen(self, frozen_paths: tuple[Path, Path]) -> None:
        splits_path, feats_path = frozen_paths
        frozen = load_splits(splits_path)
        feat = np.load(feats_path, allow_pickle=True)
        groups = feat["base_benchmark_id"] if "base_benchmark_id" in feat.files else feat["circuit_name"]
        regenerated = make_splits(len(groups), seed=SEED, groups=groups)
        np.testing.assert_array_equal(np.sort(regenerated.train), np.sort(frozen.train))
        np.testing.assert_array_equal(np.sort(regenerated.val), np.sort(frozen.val))
        np.testing.assert_array_equal(np.sort(regenerated.test), np.sort(frozen.test))
