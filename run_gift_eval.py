#!/usr/bin/env python3
import os
import sys
import json
import math
import argparse
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader

# ---- import Gift-Eval loader ----

from src.gift_eval.data import Dataset  # local fork name
# ---- import your model ----
# Adjust this import to YOUR actual file name/module path.
from src.arch.dpvae_enhanced import god_dynamight
from gluonts.time_feature import get_seasonality


# ----------------------------
# Utilities
# ----------------------------
def parse_task(s: str):
    """
    Supports:
      - name/freq/term (e.g., electricity/15T/short)
      - name/term      (e.g., m4_daily/short)
    Returns: (name, freq_or_None, term)
    """
    parts = s.split("/")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], None, parts[1]
    raise ValueError(f"Task must be name/freq/term or name/term, got: {s}")

def to_tensor_target(item) -> np.ndarray:
    """
    Works for dict rows (GiftEval) and tuple rows (HF cached).
    Returns (T, C) float32.
    """
    if isinstance(item, dict) and "target" in item:
        tgt = np.asarray(item["target"])
    else:
        # fall back: last array-like field
        tgt = None
        if isinstance(item, (list, tuple)):
            for f in reversed(item):
                if isinstance(f, (list, tuple, np.ndarray)):
                    arr = np.asarray(f)
                    if arr.ndim >= 1:
                        tgt = arr
                        break
        if tgt is None:
            raise TypeError("Could not locate target in item.")
    # sanitize
    tgt = np.asarray(tgt, dtype=np.float32)
    # shape to (T, C)
    if tgt.ndim == 1:
        tgt = tgt[:, None]
    elif tgt.shape[0] <= tgt.shape[1]:
        tgt = tgt.T
    return tgt

def make_windows(ts: np.ndarray, seq_len: int, pred_len: int, stride: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    ts: (T, C). Create sliding windows (X: seq_len, Y: pred_len).
    """
    T, C = ts.shape
    out = []
    end = T - pred_len
    if end <= seq_len:
        # Not enough length: left-pad the context
        x = np.zeros((seq_len, C), dtype=np.float32)
        x[-end:, :] = ts[:end, :]
        y = ts[end:end+pred_len, :]
        out.append((x, y))
        return out

    i = seq_len
    while i <= end:
        x = ts[i-seq_len:i, :]
        y = ts[i:i+pred_len, :]
        out.append((x, y))
        i += stride
    return out


class GiftWindows(TorchDataset):
    def __init__(self, glt_dataset, seq_len: int, pred_len: int, stride: int):
        self.X, self.Y = [], []
        for item in glt_dataset:
            ts = to_tensor_target(item)  # (T, C)
            # forward-fill per channel, then 0-backfill
            ts = pd.DataFrame(ts).ffill().bfill().to_numpy(dtype=np.float32)
            ts = np.nan_to_num(ts, nan=0.0, posinf=0.0, neginf=0.0)

            for x, y in make_windows(ts, seq_len, pred_len, stride):
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    continue
                # (optional) clip extreme outliers to stabilize training
                x = np.clip(x, -1e6, 1e6)
                y = np.clip(y, -1e6, 1e6)
                self.X.append(torch.from_numpy(x))  # (L,C)
                self.Y.append(torch.from_numpy(y))  # (H,C)
        if not self.X:
            raise RuntimeError("No training windows could be built (all invalid).")

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.Y[idx]


# ----------------------------
# Metrics (local, deterministic)
# ----------------------------
def mse(a, b) -> float:
    return float(np.mean((a - b) ** 2))

def mae(a, b) -> float:
    return float(np.mean(np.abs(a - b)))

def mape(a, b) -> float:
    eps = 1e-8
    denom = np.clip(np.abs(a), eps, None)
    return float(np.mean(np.abs((a - b) / denom)))

def smape(a, b) -> float:
    eps = 1e-8
    denom = np.clip((np.abs(a) + np.abs(b)), eps, None)
    return float(np.mean(2.0 * np.abs(a - b) / denom))

def rmse(a, b) -> float:
    return math.sqrt(mse(a, b))

def nrmse(a, b) -> float:
    # normalize by std of target
    std = float(np.std(a)) if np.std(a) > 0 else 1.0
    return rmse(a, b) / std

def nd(a, b) -> float:
    # normalized deviation sum |err| / sum |a|
    eps = 1e-8
    return float(np.sum(np.abs(a - b)) / (np.sum(np.abs(a)) + eps))

def mase(a_true, a_hat, insample: np.ndarray, m: int) -> float:
    """
    MASE vs seasonal naive on insample.
    """
    eps = 1e-8
    if len(insample) <= m:
        return float("nan")
    denom = np.mean(np.abs(insample[m:] - insample[:-m])) + eps
    return float(np.mean(np.abs(a_true - a_hat)) / denom)

def mean_weighted_sum_quantile_loss_point(y_true_list, y_hat_list, qs=None) -> float:
    """
    Degenerate MWSQL from point forecast as all quantiles == point.
    """
    if qs is None:
        qs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
    scores = []
    for y, yhat in zip(y_true_list, y_hat_list):
        y = y.reshape(-1); yhat = yhat.reshape(-1)
        denom = float(np.sum(np.abs(y)) + 1e-8)
        pinball = [np.sum(np.abs((y - yhat) * (q - (y < yhat).astype(np.float32))))/denom for q in qs]
        scores.append(float(np.mean(pinball)))
    return float(np.mean(scores)) if scores else float("nan")


# ----------------------------
# Train / Eval loops
# ----------------------------
def train_model(model: nn.Module,
                train_loader: DataLoader,
                device: torch.device,
                epochs: int = 5,
                lr: float = 1e-4):          # a bit lower for stability
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    clip = 1.0

    for ep in range(1, epochs + 1):
        total, n = 0.0, 0
        for X, Y in train_loader:
            X = torch.nan_to_num(X.to(device), nan=0.0, posinf=0.0, neginf=0.0)
            Y = torch.nan_to_num(Y.to(device), nan=0.0, posinf=0.0, neginf=0.0)

            opt.zero_grad(set_to_none=True)
            loss, _ = model(X, Y)          # your model returns (loss, metrics)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += float(loss.item()); n += 1

        mean_loss = total / max(1, n)
        print(f"[train] epoch {ep}/{epochs} loss={mean_loss:.6f}")


@torch.no_grad()
def infer_point_forecast(model: nn.Module,
                         series_list,
                         seq_len: int,
                         pred_len: int,
                         device: torch.device):
    model.eval().to(device)
    y_true_all, y_hat_all = [], []
    for item in series_list:
        ts = to_tensor_target(item)  # (T, C)
        # clean the full series
        ts = pd.DataFrame(ts).ffill().bfill().to_numpy(dtype=np.float32)
        ts = np.nan_to_num(ts, nan=0.0, posinf=0.0, neginf=0.0)

        T, C = ts.shape
        if T < 1:
            continue
        y_true = ts[-pred_len:, :] if T >= pred_len else np.zeros((pred_len, C), np.float32)

        ctx = np.zeros((seq_len, C), dtype=np.float32)
        take = min(seq_len, max(T - pred_len, 0))
        if take > 0:
            ctx[-take:, :] = ts[T - pred_len - take:T - pred_len, :]
        x = torch.from_numpy(ctx).unsqueeze(0).to(device)  # [1,L,C]
        out = model.forecast(x)                            # [1,H,C] or (y, _)
        if isinstance(out, (list, tuple)): out = out[0]
        y_hat = out.squeeze(0).detach().cpu().numpy()
        y_true_all.append(y_true); y_hat_all.append(y_hat)
    return y_true_all, y_hat_all


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, required=True,
                    help="Comma-separated dataset configs: name/freq/term e.g. 'electricity/15T/short,traffic/1H/short'")
    ap.add_argument("--results_dir", type=str, default="results/god-dynamight")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=None,
                    help="Training window stride (default = prediction_length)")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--num_components", type=int, default=7)
    ap.add_argument("--tree_depth", type=int, default=3)
    ap.add_argument("--leaf_kernel", type=int, default=5)
    ap.add_argument("--overlap", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    data_root = os.getenv("GIFT_EVAL", None)
    if not data_root:
        raise RuntimeError("Set GIFT_EVAL to the GiftEval dataset root (e.g., export GIFT_EVAL=/path/to/GiftEval)")
    prop_path = os.path.join(data_root, "dataset_properties.json")
    with open(prop_path, "r") as f:
        dataset_properties_map: Dict = json.load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    rows = []
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        name, freq, term = parse_task(task)
        print(f"\n=== Task: {name}/{freq}/{term} ===")

        # Build GiftEval dataset (keep multivariate)
        ds_name_full = f"{name}/{freq}"  # <---- IMPORTANT
        probe = Dataset(name=ds_name_full, term=term, to_univariate=False)
        to_univariate = False if probe.target_dim == 1 else True

        ds = Dataset(name=ds_name_full, term=term,  to_univariate=to_univariate)

        pred_len = ds.prediction_length
        seq_len = 336 #max(pred_len, min(336, 4 * pred_len))  # simple default
        print("seq_len is",seq_len)
        stride = args.stride or pred_len

        # Dataloaders (training from training split only)
        train_ds = GiftWindows(ds.training_dataset, seq_len=seq_len, pred_len=pred_len, stride=stride)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

        # Model init
        # Infer input_dim from data (C)
        sample_item = next(iter(ds.training_dataset))
        C = to_tensor_target(sample_item).shape[1]

        model = god_dynamight(
            input_dim=C,
            hidden_dim=args.hidden_dim,
            output_dim=C,
            step_emb=0,
            num_residual_blocks=args.num_layers,
            num_features=0,
            num_components=args.num_components,
            residual_block="dwglu",
            dropout=args.dropout,
            init_skip=True,
            stick_alpha=1.0,
            seq_len=seq_len,
            pred_len=pred_len,
            latent_dim=32,
            pretrain_mode=True,
        )

        # Train
        train_model(model, train_loader, device, epochs=args.epochs, lr=1e-4)

        # Evaluate on test_data
        test_list = list(ds.test_data)
        y_true_list, y_hat_list = infer_point_forecast(model, test_list, seq_len, pred_len, device)

        # Metrics (averaged over series & channels)
        def flat_avg(mfunc):
            vals = []
            for y, yhat in zip(y_true_list, y_hat_list):
                vals.append(mfunc(y.reshape(-1), yhat.reshape(-1)))
            return float(np.mean(vals)) if vals else float("nan")

        # MASE needs insample + seasonality
        try:
            season_len = int(getattr(ds, "seasonality", 0)) or int(get_seasonality(ds.freq))
        except Exception:
            season_len = 1
        mase_vals = []
        for item, y, yhat in zip(test_list, y_true_list, y_hat_list):
            full = to_tensor_target(item)           # (T,C)
            ins = full[:-pred_len, :]               # context (T-H,C)
            # per-channel MASE then average channels
            ch_vals = []
            for c in range(full.shape[1]):
                ch_vals.append(mase(y[:, c], yhat[:, c], ins[:, c], m=max(1, season_len)))
            mase_vals.append(np.nanmean(ch_vals))
        mase_score = float(np.nanmean(mase_vals)) if mase_vals else float("nan")

        row = {
            "dataset": f"{name}/{freq}/{term}",
            "model": "god-dynamight",
            "eval_metrics/MSE[mean]": flat_avg(mse),           # deterministic: mean==median mse
            "eval_metrics/MSE[0.5]": flat_avg(mse),
            "eval_metrics/MAE[0.5]": flat_avg(mae),
            "eval_metrics/MASE[0.5]": mase_score,
            "eval_metrics/MAPE[0.5]": flat_avg(mape),
            "eval_metrics/sMAPE[0.5]": flat_avg(smape),
            "eval_metrics/MSIS": float("nan"),                 # no intervals → NaN
            "eval_metrics/RMSE[mean]": flat_avg(rmse),
            "eval_metrics/NRMSE[mean]": flat_avg(nrmse),
            "eval_metrics/ND[0.5]": flat_avg(nd),
            "eval_metrics/mean_weighted_sum_quantile_loss": mean_weighted_sum_quantile_loss_point(
                [y for y in y_true_list], [yhat for yhat in y_hat_list]
            ),
            "domain": dataset_properties_map.get(name.lower(), {}).get("domain", "Unknown"),
            "num_variates": int(dataset_properties_map.get(name.lower(), {}).get("num_variates", to_tensor_target(sample_item).shape[1])),
        }
        rows.append(row)
        print(f"→ {row['dataset']}: MSE[mean]={row['eval_metrics/MSE[mean]']:.4f}, MAE={row['eval_metrics/MAE[0.5]']:.4f}")

    # Write results
    out_dir = args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "all_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    out_cfg = os.path.join(out_dir, "config.json")
    with open(out_cfg, "w") as f:
        json.dump(
            {
                "model": "god-dynamight",
                "model_type": "deep-learning",
                "model_dtype": "float32",
                "model_link": "",
                "org": "local",
                "testdata_leakage": "No",
            },
            f,
            indent=2,
        )

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_cfg}")
    print("Done.")
    

if __name__ == "__main__":
    main()
