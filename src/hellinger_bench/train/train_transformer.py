"""Transformer training with shared Optuna budget.

Pipeline in ARENA terms:

- ``SeqDataset`` **tokenizes** each circuit into a fixed-length row of gate tokens
  (padding/truncating to the **context length** ``max_len``) plus a padding mask.
- ``_train_one`` is a standard supervised training loop: forward pass through the
  residual stream, an **MSE** loss (regression, not the cross-entropy over logits you'd
  use for next-token prediction), backprop, Adam step, with early stopping on val loss.
- ``train_transformer`` wraps this in an **Optuna** hyperparameter search over
  ``d_model`` (residual width), ``num_layers`` (n_layers), heads, dropout, and lr.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from hellinger_bench.config import MAX_EPOCHS, N_TRIALS, PATIENCE, POOLING, SEED
from hellinger_bench.eval.metrics import regression_metrics
from hellinger_bench.models.transformer import CircuitTransformer


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Avoid MPS on this Mac: graph dumps filled the disk earlier.
    return torch.device("cpu")



class SeqDataset(Dataset):
    """Turns each circuit into a fixed-length token sequence the Transformer can batch.

    A circuit is a variable-length list of gate **tokens**; to stack many circuits into
    one ``[batch, seq, ...]`` tensor they must share a **context length** ``max_len``, so
    we pad short ones with the PAD token and truncate long ones. ``key_padding_mask``
    tells attention which positions are PAD (so it ignores them).
    """

    def __init__(
        self,
        sample_ids: np.ndarray,
        indices: np.ndarray,
        sequences: dict[str, Any],
        y: np.ndarray,
        pad_id: int,
        max_len: int | None = None,
    ) -> None:
        self.items = []
        lengths = []
        for i in indices:
            sid = str(sample_ids[i])
            seq = sequences[sid]
            lengths.append(int(seq["length"]))  # token count of this circuit
            self.items.append((seq, float(y[i])))
        self.pad_id = pad_id  # the PAD token id (== vocab size, the model's padding_idx)
        # Context length: given explicitly (so train/val/test share it) or the longest seq.
        self.max_len = max_len or (max(lengths) if lengths else 1)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq, y = self.items[idx]
        gate_ids = np.asarray(seq["gate_ids"], dtype=np.int64)  # [t] token ids
        cont = np.asarray(seq["cont_feats"], dtype=np.float32)  # [t, cont_dim]
        t = len(gate_ids)
        t_use = min(t, self.max_len)  # truncate anything past the context length
        # Start fully padded, then copy in the real tokens/features for the first t_use slots.
        g = np.full((self.max_len,), self.pad_id, dtype=np.int64)
        c = np.zeros((self.max_len, cont.shape[1] if cont.ndim == 2 and cont.shape[0] else 9), dtype=np.float32)
        if t_use > 0:
            g[:t_use] = gate_ids[:t_use]
            c[:t_use] = cont[:t_use]
        # Padding mask: True on padded positions (t_use:), which attention will skip.
        mask = np.zeros((self.max_len,), dtype=np.bool_)
        mask[t_use:] = True
        return {
            "gate_ids": torch.from_numpy(g),           # [max_len]
            "cont_feats": torch.from_numpy(c),         # [max_len, cont_dim]
            "key_padding_mask": torch.from_numpy(mask),  # [max_len] True=PAD
            "y": torch.tensor([y], dtype=torch.float32),  # regression target (Hellinger)
        }


def _train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    lr: float,
    epochs: int,
    patience: int,
    device: torch.device,
) -> float:
    """One full training run; returns the best validation MSE reached.

    Standard supervised loop: Adam optimizer, MSE loss (we regress a scalar rather than
    predicting next-token logits), and **early stopping** — keep a snapshot of the
    lowest-val-loss weights and stop once val loss fails to improve for `patience` epochs.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best = float("inf")
    bad = 0  # epochs since the last val-loss improvement
    best_state = None
    for _ in range(epochs):
        # --- Train pass: one gradient step per batch ---
        model.train()
        for batch in train_loader:
            gate_ids = batch["gate_ids"].to(device)
            cont = batch["cont_feats"].to(device)
            mask = batch["key_padding_mask"].to(device)
            y = batch["y"].to(device)
            pred = model(gate_ids, cont, mask)  # forward: -> [batch, 1]
            loss = loss_fn(pred, y)
            opt.zero_grad()  # clear old grads
            loss.backward()  # backprop through the residual stream
            opt.step()       # Adam parameter update
        # --- Validation pass: no grads, just measure generalization ---
        model.eval()
        vals = []
        with torch.no_grad():
            for batch in val_loader:
                gate_ids = batch["gate_ids"].to(device)
                cont = batch["cont_feats"].to(device)
                mask = batch["key_padding_mask"].to(device)
                y = batch["y"].to(device)
                pred = model(gate_ids, cont, mask)
                vals.append(loss_fn(pred, y).item())
        v = float(np.mean(vals)) if vals else float("inf")
        # Early stopping: snapshot best weights, else count a "bad" epoch toward patience.
        if v + 1e-6 < best:
            best = v
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    # Restore the best-val checkpoint (not the last epoch's, which may have overfit).
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return best


@torch.no_grad()
def predict_transformer(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Inference: run the trained model over a loader and return a flat vector of predictions."""
    device = next(model.parameters()).device
    model.eval()
    preds = []
    for batch in loader:
        gate_ids = batch["gate_ids"].to(device)
        cont = batch["cont_feats"].to(device)
        mask = batch["key_padding_mask"].to(device)
        preds.append(model(gate_ids, cont, mask).detach().cpu().numpy())
    return np.concatenate(preds, axis=0).ravel()


def train_transformer(
    sample_ids: np.ndarray,
    sequences: dict[str, Any],
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    n_trials: int = N_TRIALS,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    seed: int = SEED,
    pooling: str = POOLING,
    out_dir: Path | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()

    # Vocabulary size d_vocab = number of distinct gate types (same across all sequences).
    # The PAD token id is n_gate_types (one past the real vocab), matching the model's padding_idx.
    any_sid = str(sample_ids[int(train_idx[0])])
    n_gate_types = int(sequences[any_sid]["n_gate_types"])
    pad_id = n_gate_types
    # Context length n_ctx: longest training circuit (+1 headroom), clamped to [8, 5000].
    # Circuits longer than this get truncated in SeqDataset.
    max_len = max(int(sequences[str(sample_ids[i])]["length"]) for i in train_idx) + 1
    max_len = min(max(max_len, 8), 5000)

    def objective(trial: optuna.Trial) -> float:
        # Optuna proposes a set of hyperparameters; we return the best val MSE for them.
        d_model = trial.suggest_categorical("d_model", [64, 96, 128])  # residual-stream width
        num_layers = trial.suggest_int("num_layers", 2, 4)             # n_layers (blocks)
        dropout = trial.suggest_float("dropout", 0.05, 0.3)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
        # nhead must divide d_model (d_head = d_model // nhead); all our widths are /4.
        nhead = 4 if d_model % 4 == 0 else 2

        model = CircuitTransformer(
            n_gate_types=n_gate_types,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_len=max_len,
            pooling=pooling,
        ).to(device)
        train_ds = SeqDataset(sample_ids, train_idx, sequences, y, pad_id, max_len)
        val_ds = SeqDataset(sample_ids, val_idx, sequences, y, pad_id, max_len)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return _train_one(
            model, train_loader, val_loader, lr=lr, epochs=max_epochs, patience=patience, device=device
        )

    # Search the hyperparameter space with a TPE sampler, minimizing val MSE over n_trials.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    bp = study.best_params  # best hyperparameters found

    # Refit a fresh model on the winning config (weights during search were thrown away).
    nhead = 4 if bp["d_model"] % 4 == 0 else 2
    model = CircuitTransformer(
        n_gate_types=n_gate_types,
        d_model=bp["d_model"],
        nhead=nhead,
        num_layers=bp["num_layers"],
        dropout=bp["dropout"],
        max_len=max_len,
        pooling=pooling,
    ).to(device)
    train_ds = SeqDataset(sample_ids, train_idx, sequences, y, pad_id, max_len)
    val_ds = SeqDataset(sample_ids, val_idx, sequences, y, pad_id, max_len)
    train_loader = DataLoader(train_ds, batch_size=bp["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bp["batch_size"], shuffle=False)
    _train_one(
        model,
        train_loader,
        val_loader,
        lr=bp["lr"],
        epochs=max_epochs,
        patience=patience,
        device=device,
    )
    # Final validation metrics (Pearson r, MAE, ...) on the refit model, for reporting.
    val_pred = predict_transformer(model, val_loader)
    metrics = regression_metrics(y[val_idx], val_pred)
    info = {
        "best_params": bp,
        "val_metrics": metrics,
        "n_trials": n_trials,
        "model": "transformer",
        "n_gate_types": n_gate_types,
        "max_len": max_len,
        "pooling": pooling,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "info": info}, out_dir / "model.pt")
        (out_dir / "hparams.json").write_text(json.dumps(info, indent=2, default=str))
    return model, info
