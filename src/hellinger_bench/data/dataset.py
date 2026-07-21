"""Dataset loader and train/val/test splits."""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, train_test_split

from hellinger_bench.config import DATA_DIR, SEED, TEST_SIZE, VAL_SIZE


@dataclass
class HellingerDataset:
    """Shared dataset all three models consume."""

    sample_ids: np.ndarray
    X_summary: np.ndarray
    X_device: np.ndarray
    y: np.ndarray
    num_qubits: np.ndarray
    depth: np.ndarray
    device_name: np.ndarray
    circuit_name: np.ndarray
    base_benchmark_id: np.ndarray
    family: np.ndarray
    opt_level: np.ndarray
    graphs: dict[str, Any]
    sequences: dict[str, Any]
    manifest: dict[str, Any]

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    seed: int


def load_dataset(data_dir: Path | None = None) -> HellingerDataset:
    data_dir = Path(data_dir or DATA_DIR)
    feat = np.load(data_dir / "features_matrix.npz", allow_pickle=True)
    with (data_dir / "graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    with (data_dir / "sequences.pkl").open("rb") as f:
        sequences = pickle.load(f)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    circuit_name = feat["circuit_name"]
    # Group key for splits: base benchmark (family×qubits), not opt_level variant.
    if "base_benchmark_id" in feat.files:
        base_id = feat["base_benchmark_id"]
    else:
        base_id = circuit_name
    family = feat["family"] if "family" in feat.files else np.asarray([""] * len(circuit_name))
    opt_level = (
        feat["opt_level"].astype(np.int64)
        if "opt_level" in feat.files
        else np.zeros(len(circuit_name), dtype=np.int64)
    )
    return HellingerDataset(
        sample_ids=feat["sample_ids"],
        X_summary=feat["X_summary"],
        X_device=feat["X_device"],
        y=feat["y"].astype(np.float64),
        num_qubits=feat["num_qubits"].astype(np.int64),
        depth=feat["depth"].astype(np.int64),
        device_name=feat["device_name"],
        circuit_name=circuit_name,
        base_benchmark_id=base_id,
        family=family,
        opt_level=opt_level,
        graphs=graphs,
        sequences=sequences,
        manifest=manifest,
    )


def make_splits(
    n: int,
    *,
    seed: int = SEED,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    groups: np.ndarray | None = None,
    circuit_names: np.ndarray | None = None,
) -> SplitIndices:
    """Fixed splits. Prefer grouping by ``groups`` (base benchmark id) when available.

    ``circuit_names`` is accepted as a deprecated alias for ``groups``.
    """
    if groups is None:
        groups = circuit_names
    indices = np.arange(n)
    if groups is not None:
        unique = np.unique(groups)
        if len(unique) >= 10:
            train_c, test_c = train_test_split(unique, test_size=test_size, random_state=seed)
            train_c, val_c = train_test_split(train_c, test_size=val_size, random_state=seed)
            train = indices[np.isin(groups, train_c)]
            val = indices[np.isin(groups, val_c)]
            test = indices[np.isin(groups, test_c)]
            return SplitIndices(train=train, val=val, test=test, seed=seed)

    train_val, test = train_test_split(indices, test_size=test_size, random_state=seed)
    train, val = train_test_split(train_val, test_size=val_size, random_state=seed)
    return SplitIndices(train=train, val=val, test=test, seed=seed)


def make_cv_folds(
    groups: np.ndarray,
    *,
    n_folds: int,
    seed: int = SEED,
    val_size: float = VAL_SIZE,
) -> list[SplitIndices]:
    """Group-aware K-fold CV (no base benchmark appears in both train and test)."""
    if n_folds < 2:
        msg = "n_folds must be >= 2"
        raise ValueError(msg)
    groups = np.asarray(groups)
    indices = np.arange(len(groups))
    gkf = GroupKFold(n_splits=n_folds)
    folds: list[SplitIndices] = []
    # GroupKFold ignores random_state; shuffle groups once for seed control.
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)
    remap = {c: order[i] for i, c in enumerate(unique)}
    fold_groups = np.asarray([remap[c] for c in groups])
    for fold_i, (train_val_idx, test_idx) in enumerate(gkf.split(indices, groups=fold_groups)):
        tv_groups = np.unique(groups[train_val_idx])
        if len(tv_groups) < 2:
            train_idx, val_idx = train_val_idx, train_val_idx[:0]
        else:
            train_c, val_c = train_test_split(
                tv_groups, test_size=val_size, random_state=seed + fold_i
            )
            train_idx = train_val_idx[np.isin(groups[train_val_idx], train_c)]
            val_idx = train_val_idx[np.isin(groups[train_val_idx], val_c)]
        folds.append(
            SplitIndices(
                train=np.asarray(train_idx, dtype=np.int64),
                val=np.asarray(val_idx, dtype=np.int64),
                test=np.asarray(test_idx, dtype=np.int64),
                seed=seed + fold_i,
            )
        )
    return folds


def iter_eval_runs(
    n: int,
    groups: np.ndarray,
    *,
    seed: int = SEED,
    n_seeds: int = 1,
    n_folds: int = 1,
) -> Iterator[tuple[str, SplitIndices]]:
    """Yield (run_tag, splits) for multi-seed holdout or group-aware CV.

    - ``n_folds > 1`` → CV folds tagged ``fold_0`` …
    - else ``n_seeds`` holdout splits tagged ``seed_<s>`` (empty tag if single).
    """
    if n_folds > 1:
        for i, splits in enumerate(make_cv_folds(groups, n_folds=n_folds, seed=seed)):
            yield f"fold_{i}", splits
        return
    if n_seeds < 1:
        msg = "n_seeds must be >= 1"
        raise ValueError(msg)
    for offset in range(n_seeds):
        s = seed + offset
        splits = make_splits(n, seed=s, groups=groups)
        tag = "" if n_seeds == 1 else f"seed_{s}"
        yield tag, splits


def save_splits(splits: SplitIndices, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        train=splits.train,
        val=splits.val,
        test=splits.test,
        seed=np.asarray([splits.seed]),
    )


def load_splits(path: Path) -> SplitIndices:
    z = np.load(path)
    return SplitIndices(
        train=z["train"],
        val=z["val"],
        test=z["test"],
        seed=int(z["seed"][0]),
    )
