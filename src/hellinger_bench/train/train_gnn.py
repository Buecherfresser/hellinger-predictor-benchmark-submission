"""GNN training (PR #430 architecture) with shared Optuna budget."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from hellinger_bench.config import MAX_EPOCHS, N_TRIALS, PATIENCE, POOLING, SEED
from hellinger_bench.data.representations import get_gnn_input_features
from hellinger_bench.eval.metrics import regression_metrics
from hellinger_bench.models.gnn_arch import GNN


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Avoid MPS on this Mac: graph dumps filled the disk earlier.
    return torch.device("cpu")




def graphs_to_data_list(
    sample_ids: np.ndarray,
    indices: np.ndarray,
    graphs: dict[str, Any],
    y: np.ndarray,
) -> list[Data]:
    data_list: list[Data] = []
    for i in indices:
        sid = str(sample_ids[i])
        g = graphs[sid]
        x = torch.tensor(g["x"], dtype=torch.float32)
        edge_index = torch.tensor(g["edge_index"], dtype=torch.long)
        if edge_index.ndim == 1:
            edge_index = edge_index.view(2, -1)
        data_list.append(Data(x=x, edge_index=edge_index, y=torch.tensor([[y[i]]], dtype=torch.float32)))
    return data_list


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
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best = float("inf")
    bad = 0
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            target = batch.y
            if target.dim() == 1:
                target = target.unsqueeze(1)
            loss = loss_fn(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch)
                target = batch.y
                if target.dim() == 1:
                    target = target.unsqueeze(1)
                val_losses.append(loss_fn(pred, target).item())
        v = float(np.mean(val_losses)) if val_losses else float("inf")
        if v + 1e-6 < best:
            best = v
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return best


@torch.no_grad()
def predict_gnn(model: nn.Module, data_list: list[Data], batch_size: int = 32) -> np.ndarray:
    device = next(model.parameters()).device
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    model.eval()
    preds = []
    for batch in loader:
        batch = batch.to(device)
        preds.append(model(batch).detach().cpu().numpy())
    return np.concatenate(preds, axis=0).ravel()


def train_gnn(
    sample_ids: np.ndarray,
    graphs: dict[str, Any],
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
    in_feats = get_gnn_input_features()
    train_data = graphs_to_data_list(sample_ids, train_idx, graphs, y)
    val_data = graphs_to_data_list(sample_ids, val_idx, graphs, y)

    def objective(trial: optuna.Trial) -> float:
        hidden = trial.suggest_categorical("hidden_dim", [32, 64, 96, 128])
        n_conv = trial.suggest_int("num_conv_wo_resnet", 1, 3)
        n_res = trial.suggest_int("num_resnet_layers", 0, 2)
        dropout = trial.suggest_float("dropout", 0.05, 0.4)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        bidirectional = trial.suggest_categorical("bidirectional", [True, False])
        sag = trial.suggest_categorical("sag_pool", [False, True])
        mlp_choice = trial.suggest_categorical("mlp", ["none", "64", "64,32", "128,64"])
        mlp_units = [] if mlp_choice == "none" else [int(x) for x in mlp_choice.split(",")]
        batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])

        model = GNN(
            in_feats=in_feats,
            hidden_dim=hidden,
            num_conv_wo_resnet=n_conv,
            num_resnet_layers=n_res,
            mlp_units=mlp_units,
            dropout_p=dropout,
            bidirectional=bidirectional,
            output_dim=1,
            use_sag_pool=sag,
            pooling=pooling,
        ).to(device)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        return _train_one(
            model, train_loader, val_loader, lr=lr, epochs=max_epochs, patience=patience, device=device
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    bp = study.best_params
    mlp_units = [] if bp["mlp"] == "none" else [int(x) for x in bp["mlp"].split(",")]
    model = GNN(
        in_feats=in_feats,
        hidden_dim=bp["hidden_dim"],
        num_conv_wo_resnet=bp["num_conv_wo_resnet"],
        num_resnet_layers=bp["num_resnet_layers"],
        mlp_units=mlp_units,
        dropout_p=bp["dropout"],
        bidirectional=bp["bidirectional"],
        output_dim=1,
        use_sag_pool=bp["sag_pool"],
        pooling=pooling,
    ).to(device)
    train_loader = DataLoader(train_data, batch_size=bp["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=bp["batch_size"], shuffle=False)
    _train_one(
        model,
        train_loader,
        val_loader,
        lr=bp["lr"],
        epochs=max_epochs,
        patience=patience,
        device=device,
    )
    val_pred = predict_gnn(model, val_data)
    metrics = regression_metrics(y[val_idx], val_pred)
    info = {
        "best_params": bp,
        "val_metrics": metrics,
        "n_trials": n_trials,
        "model": "gnn",
        "pooling": pooling,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "hparams.json").write_text(json.dumps(info, indent=2, default=str))
    return model, info
