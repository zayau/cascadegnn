"""Training and experiment runner.

Example (all baselines, both feature sets, 5 grouped folds on IEEE-24)::

    python -m cascadegnn.train --grid ieee24 --models mlp gcn gat gine transformer \
        --features base phys --split group --folds 0 1 2 3 4 --out results/ieee24_baselines.jsonl

Example (own model and its ablations, see ``cascade_model.CASCADE_VARIANTS``)::

    python -m cascadegnn.train --grid ieee24 --models cascade cascade-nogate cascade-notrip \
        cascade-nocontext cascade-onestage --features phys --split group --folds 0 1 2 3 4 \
        --out results/ieee24/group_cascade.jsonl

Each run appends one JSON line (config, test metrics, learning curves) to ``--out``, saves the
test-set predictions to ``<out_dir>/preds/<run_id>.npz`` and the trained weights to
``<out_dir>/models/<run_id>.pt``. Runs already present in ``--out`` are skipped, so an
interrupted sweep can simply be restarted.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

from .cascade_model import CASCADE_VARIANTS, CascadeGNN, cascade_loss
from .data import EDGE_COLS, FEATURE_SETS, PowerGraphCascades, feature_columns
from .metrics import regression_report
from .models import MODELS, GraphRegressor
from .splits import grouped_kfold, random_split

ALL_MODELS = list(MODELS) + list(CASCADE_VARIANTS)


@dataclass
class RunConfig:
    """Everything that defines one training run."""

    grid: str = "ieee24"
    model: str = "gine"
    features: str = "base"
    split: str = "group"        # "group" (unseen outage sets) or "random" (benchmark protocol)
    fold: int = 0               # test fold for "group"; repetition index for "random"
    seed: int = 0               # model initialisation / batching seed
    hidden: int = 32
    layers: int = 3
    readout: str = "max"
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    epochs: int = 200
    patience: int = 30          # early stopping on validation MSE
    root: str = "data/powergraph"
    device: str = "cpu"
    target_scaling: bool = True  # divide DNS by its training std (the benchmark trains on raw MW values)
    trip_weight: float = 1.0     # weight of the line-trip loss (own model only)
    ev_weight: float = 0.0       # weight of the expected-value loss term (own model, two-stage head only)

    @property
    def run_id(self) -> str:
        tag = "" if self.target_scaling else "_rawtarget"
        if self.ev_weight > 0:   # keeps runs with/without the expected-value term apart
            tag += f"_ev{self.ev_weight:g}"
        return f"{self.grid}_{self.model}_{self.features}_{self.split}_f{self.fold}_s{self.seed}{tag}"


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_splits(cfg: RunConfig, ds: PowerGraphCascades):
    """Index arrays (train, val, test) for the configured split."""
    if cfg.split == "random":
        return random_split(len(ds), seed=cfg.fold)
    return grouped_kfold(ds.group.numpy(), ds.y.numpy(), fold=cfg.fold)


def build_model(cfg: RunConfig) -> torch.nn.Module:
    """A baseline ``GraphRegressor`` or (for names in CASCADE_VARIANTS) our ``CascadeGNN``."""
    node_cols, edge_cols = feature_columns(cfg.features)
    if cfg.model in CASCADE_VARIANTS:
        return CascadeGNN(node_cols, edge_cols, cfg.hidden, cfg.layers, **CASCADE_VARIANTS[cfg.model])
    return GraphRegressor(cfg.model, node_cols, edge_cols, cfg.hidden, cfg.layers, cfg.readout, cfg.dropout)


def graph_pred(out) -> torch.Tensor:
    """Per-graph prediction from either model type (baselines return a tensor, ours a dict)."""
    return out["pred"] if isinstance(out, dict) else out


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    """Model predictions (in target units of the scaled model output) for every graph in loader order."""
    model.eval()
    return np.concatenate([graph_pred(model(b.to(device))).cpu().numpy() for b in loader])


@torch.no_grad()
def trip_report(model: torch.nn.Module, loader: DataLoader, device: str) -> dict:
    """Line-trip metrics on a split: AUROC / average precision of the model's trip predictions,
    next to a no-learning reference that ranks lines by post-outage loading (``load_post``)."""
    model.eval()
    logits, labels, load = [], [], []
    for b in loader:
        out = model(b.to(device))
        logits.append(out["trip_logit"].cpu())
        labels.append(b.edge_mask.cpu())
        load.append(b.edge_attr[:, EDGE_COLS.index("load_post")].cpu())
    logits, labels, load = torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(load).numpy()
    if labels.sum() == 0:
        return {}
    return {"trip_auroc": roc_auc_score(labels, logits), "trip_ap": average_precision_score(labels, logits),
            "trip_auroc_loadpost": roc_auc_score(labels, load), "trip_ap_loadpost": average_precision_score(labels, load)}


def run_one(cfg: RunConfig, ds: PowerGraphCascades, pred_dir: str | None = None) -> dict:
    """Train one model with early stopping and evaluate it on the test split.

    The target is divided by its training standard deviation so the MSE loss is O(1) on every grid.
    Returns a JSON-serialisable record with the config, test metrics and learning curves.
    """
    set_seed(cfg.seed)
    t0 = time.time()
    tr, va, te = get_splits(cfg, ds)
    y = ds.y.numpy()
    y_scale = float(y[tr].std()) if cfg.target_scaling else 1.0
    model = build_model(cfg).to(cfg.device)
    is_cascade = cfg.model in CASCADE_VARIANTS
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    train_loader = DataLoader(ds[torch.as_tensor(tr)], batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(ds[torch.as_tensor(va)], batch_size=512)
    test_loader = DataLoader(ds[torch.as_tensor(te)], batch_size=512)

    trip_pos_weight = None
    if is_cascade:
        # Tripped lines are rare (~0.5% on IEEE-24). Weight them by sqrt(negatives / positives):
        # strong enough that "never trips" is not a good answer, milder than the full ratio
        # (~190), which makes training unstable.
        n_pos = sum(float(b.edge_mask.sum()) for b in DataLoader(ds[torch.as_tensor(tr)], batch_size=4096))
        n_all = sum(b.num_edges for b in DataLoader(ds[torch.as_tensor(tr)], batch_size=4096))
        trip_pos_weight = torch.tensor(np.sqrt((n_all - n_pos) / max(n_pos, 1.0)), device=cfg.device)

    curves = {"train_loss": [], "val_loss": [], "val_r2": []}
    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = batch.to(cfg.device)
            opt.zero_grad()
            out = model(batch)
            if is_cascade:   # blackout loss (two-stage) + weighted line-trip loss
                loss = cascade_loss(out, batch.y / y_scale, batch.edge_mask, cfg.trip_weight, trip_pos_weight,
                                    cfg.ev_weight)
            else:            # baselines: plain squared error on DNS
                loss = F.mse_loss(out, batch.y / y_scale)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        # Early stopping / model selection uses the validation error of the main task (demand
        # lost) for every model, including our multi-task one, so all models are selected alike.
        p_val = predict(model, val_loader, cfg.device) * y_scale
        val_loss = float(np.mean((p_val - y[va]) ** 2) / y_scale ** 2)
        sched.step(val_loss)
        curves["train_loss"].append(float(np.mean(losses)))
        curves["val_loss"].append(val_loss)
        curves["val_r2"].append(float(1 - np.mean((p_val - y[va]) ** 2) / max(y[va].var(), 1e-12)))
        if val_loss < best_loss:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break

    model.load_state_dict(best_state)
    p_test = predict(model, test_loader, cfg.device) * y_scale
    y_tr = y[tr]
    metrics = regression_report(
        y[te], p_test,
        pos_threshold=0.5 * float(y_tr[y_tr > 0].min()),
        severe_threshold=float(np.quantile(y_tr, 0.99)),
    )
    if is_cascade and model.trip_head is not None:
        metrics.update(trip_report(model, test_loader, cfg.device))
    if pred_dir:
        os.makedirs(pred_dir, exist_ok=True)
        np.savez_compressed(os.path.join(pred_dir, f"{cfg.run_id}.npz"), idx=te, y=y[te], pred=p_test)
        model_dir = os.path.join(os.path.dirname(pred_dir), "models")
        os.makedirs(model_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(model_dir, f"{cfg.run_id}.pt"))  # for later analysis
    return {
        "run_id": cfg.run_id, **asdict(cfg), **metrics,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch, "epochs_run": epoch + 1, "seconds": round(time.time() - t0, 1),
        "curves": curves,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default="ieee24")
    ap.add_argument("--models", nargs="+", default=["gine"], choices=ALL_MODELS)
    ap.add_argument("--features", nargs="+", default=["base"], choices=list(FEATURE_SETS))
    ap.add_argument("--split", default="group", choices=["group", "random"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads per process")
    for name, default in [("hidden", 32), ("layers", 3), ("batch_size", 128), ("epochs", 200), ("patience", 30)]:
        ap.add_argument(f"--{name}", type=int, default=default)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--readout", default="max")
    ap.add_argument("--root", default="data/powergraph")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, mps, or auto")
    ap.add_argument("--no-target-scaling", dest="target_scaling", action="store_false",
                    help="train on raw DNS values, as the benchmark code does")
    ap.add_argument("--trip-weight", dest="trip_weight", type=float, default=1.0,
                    help="weight of the line-trip loss for the own model")
    ap.add_argument("--ev-weight", dest="ev_weight", type=float, default=0.0,
                    help="weight of the expected-value loss term for the own model's two-stage head")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            done = {json.loads(line)["run_id"] for line in fh if line.strip()}

    ds = PowerGraphCascades(args.root, args.grid)
    pred_dir = os.path.join(os.path.dirname(args.out) or ".", "preds")
    for model, feats, fold, seed in itertools.product(args.models, args.features, args.folds, args.seeds):
        cfg = RunConfig(grid=args.grid, model=model, features=feats, split=args.split, fold=fold, seed=seed,
                        hidden=args.hidden, layers=args.layers, readout=args.readout, dropout=args.dropout,
                        lr=args.lr, batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
                        root=args.root, device=device, target_scaling=args.target_scaling,
                        trip_weight=args.trip_weight, ev_weight=args.ev_weight)
        if cfg.run_id in done:
            print(f"skip {cfg.run_id} (done)")
            continue
        rec = run_one(cfg, ds, pred_dir)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{cfg.run_id}: R2={rec['r2']:.3f} R2(batch)={rec['r2_batch_mean']:.3f} MAE={rec['mae']:.4f} "
              f"severe recall={rec['severe_recall']:.2f} ({rec['epochs_run']} ep, {rec['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
