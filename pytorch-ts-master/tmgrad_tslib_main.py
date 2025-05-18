#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_grad_electricity.py

Train & evaluate the TimeGrad model on your own electricity CSV
(using a 0.7/0.2/0.1 split + 1-step sliding to mimic tslib.Dataset_Custom).

This is not the new version, use newtry.py

"""
from gluonts.transform import ExpectedNumInstanceSampler

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from gluonts.dataset.common import ListDataset
from gluonts.evaluation import MultivariateEvaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from sklearn.preprocessing import StandardScaler

from pts import Trainer
from pts.model.time_grad import TimeGradEstimator

# -------------------------------------------------------------------
# 1-step‐sliding / 70/20/10 split utility (mimics tslib.Dataset_Custom)
# -------------------------------------------------------------------
# -------------------------------------------------------------------
# 1-step‐sliding / 70/20/10 split utility (mimics tslib.Dataset_Custom)
# -------------------------------------------------------------------
# def build_split(
#     csv_path: str,
#     freq: str,
#     seq_len: int,
#     label_len: int,
#     pred_len: int,
# ):
#     """
#     Load the CSV, do a 70/20/10 chronological split,
#     then within each split produce sliding windows
#     of length seq_len+pred_len, just like tslib.
#     Returns: train_ds, val_ds, test_ds, D, pred_len
#     """
#     # 1) load & index
#     df = pd.read_csv(csv_path, parse_dates=["date"])
#     df.set_index("date", inplace=True)
#     # print out your raw CSV shape: (T, D) where D is #columns
#     print(f"Raw DataFrame shape: {df.shape}")
#
#     # assume final column is the target; others are ignored (features='S')
#     # for univariate: arr will be (T,)
#     arr = df.iloc[:, -1].values
#     print(f"Univariate arr shape (T,): {arr.shape}")
#
#     T = len(arr)
#     D = 1  # single series per ListDataset entry
#
#     # 2) compute raw splits
#     n_train = int(T * 0.7)
#     n_test  = int(T * 0.2)
#     n_val   = T - n_train - n_test
#
#     borders = {
#         "train": (0,                 n_train),
#         "val":   (n_train - seq_len, n_train + n_val),
#         "test":  (T - n_test - seq_len, T),
#     }
#
#     # 3) slide windows
#     def make_ds(split: str):
#         lo, hi = borders[split]
#         recs = []
#         # print the span we’re sliding over
#         print(f"{split} span in make dataset sliding: indices [{lo}:{hi}] → {hi-lo} points")
#         for start in range(lo, hi - seq_len - pred_len + 1):
#             end = start + seq_len + pred_len
#             window = arr[start:end]  # <-- shape (seq_len + pred_len,)
#             # print the very first window shape
#             if start == lo:
#                 print(f"  first {split} window shape: {window.shape}")
#             recs.append({
#                 "start": df.index[start],
#                 "target": window,        # 1‑D array of length seq_len+pred_len
#             })
#         print(f"  total {split} windows: {len(recs)}")
#         return ListDataset(recs, freq=freq)
#     return (
#         make_ds("train"),
#         make_ds("val"),
#         make_ds("test"),
#         D,
#         pred_len,
#     )


import numpy as np

class FixedBoundarySampler:
    """
    A GluonTS InstanceSampler that always returns the single cut
    point at `past_length` (i.e. your seq_len).
    """
    def __init__(self, past_length: int, future_length: int):
        self.past_length = past_length
        self.future_length = future_length

    def __call__(self, ts: np.ndarray) -> np.ndarray:
        # ts is the full array of shape (D, T) (or (T,) univariate),
        # but we ignore it—just return the one index.
        return np.array([self.past_length], dtype=int)


def build_split(
    csv_path: str,
    freq: str,
    seq_len: int,
    label_len: int,
    pred_len: int,
):
    """
    build_split_multivariate!!
    Load a CSV with 1 date column + D target columns,
    do a 70/20/10 chronological split,
    then within each split produce sliding windows
    of length seq_len+pred_len, just like tslib.Dataset_Custom,
    but now multivariate (D series).
    Returns: train_ds, val_ds, test_ds, D, pred_len
    """
    # 1) load & index
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df.set_index("date", inplace=True)

    # now arr is shape (T, D):
    arr = df.values
    T, D = arr.shape

    # 2) compute raw splits
    n_train = int(T * 0.7)
    n_test  = int(T * 0.2)
    n_val   = T - n_train - n_test

    # for train: [0:n_train)
    # for val:  [n_train-seq_len : n_train+n_val)
    # for test: [T-n_test-seq_len : T)
    borders = {
        "train": (0,                 n_train),
        "val":   (n_train - seq_len, n_train + n_val),
        "test":  (T - n_test - seq_len, T),
    }

    def make_ds(split: str):
        lo, hi = borders[split]
        recs = []
        # slide by one step
        for start in range(lo, hi - seq_len - pred_len + 1):
            end = start + seq_len + pred_len
            window = arr[start:end, :]   # → (seq_len+pred_len, D)
            recs.append({
                "start": df.index[start],
                "target": window.T        # → (D, seq_len+pred_len)
            })
        return ListDataset(recs, freq=freq, one_dim_target=False)

    return (
        make_ds("train"),
        make_ds("val"),
        make_ds("test"),
        D,        # now D=321
        pred_len,
    )


# -------------------------------------------------------------------
# Plotting helper (unchanged)
# -------------------------------------------------------------------
def plot_forecast(
    target: pd.DataFrame,
    forecast,
    prediction_length: int,
    intervals=(50.0, 90.0),
    rows: int = 4,
    cols: int = 4,
    color: str = "g",
    outpath: Path = None,
):
    fig, axes = plt.subplots(rows, cols, figsize=(24, 24))
    axes = axes.ravel()
    ps = [50.0] + [
        50.0 + f * c / 2.0 for c in intervals for f in (-1.0, +1.0)
    ]
    ps_sorted = sorted(set(ps))
    def alpha(p: float) -> float:
        return (p / 100.0) ** 0.3

    for i, ax in enumerate(axes[: target.shape[1]]):
        segment = target.iloc[-2 * prediction_length :, i]
        segment.plot(ax=ax, label="observations")
        quantiles = [forecast.quantile(p / 100.0)[:, i] for p in ps_sorted]
        median = quantiles[len(ps_sorted) // 2]
        pd.Series(median, index=forecast.index).plot(
            ax=ax, color=color, linestyle="-", label="median"
        )
        for j in range(len(ps_sorted) // 2):
            lower, upper = quantiles[j], quantiles[-j - 1]
            ax.fill_between(
                forecast.index,
                lower,
                upper,
                facecolor=color,
                alpha=alpha(ps_sorted[j]),
                interpolate=True,
            )
    axes[0].legend(loc="upper left")
    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight", pad_inches=0.05)
    else:
        plt.show()


# -------------------------------------------------------------------
# Main workflow
# -------------------------------------------------------------------
def main(args):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # — build custom splits + get dims & pred_len
    csv_file = os.path.join(args.root_path, args.data_path)
    train_ds, val_ds, test_ds, max_dim, pred_len = build_split(
        csv_file, args.freq, args.seq_len, args.label_len, args.pred_len
    )
    logging.info(f"num train windows: {len(train_ds)}")
    logging.info(f"num  val windows: {len(val_ds)}")
    logging.info(f"num test windows: {len(test_ds)}")

    # — synthesize a mini‐meta so the downstream code still sees meta.freq etc.
    class _Meta:
        freq = args.freq
        prediction_length = args.pred_len
        feat_static_cat = [type("C", (), {"cardinality": [max_dim]})()]

    meta = _Meta()
    logging.info(f"Using freq={meta.freq}, prediction_length={meta.prediction_length}, D={max_dim}")

    # — debug shape of first record
    sample = next(iter(train_ds))
    logging.info(f"raw train record target shape: {sample['target'].shape}")

    # — compute RNN input_size exactly as before
    from pts.feature import (
        lags_for_fourier_time_features_from_frequency,
        fourier_time_features_from_frequency,
    )
    time_feats = fourier_time_features_from_frequency(meta.freq)
    lags_seq  = lags_for_fourier_time_features_from_frequency(meta.freq)
    dummy_idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01")], freq=meta.freq)
    time_dim  = sum(feat(dummy_idx).shape[0] for feat in time_feats)
    lag_dim   = len(lags_seq) * max_dim
    embed_dim = 1
    embed_dim_total = embed_dim * max_dim
    input_size = lag_dim + embed_dim_total + time_dim

    logging.info(
        f"input_size = {lag_dim} (lags) + "
        f"{embed_dim_total} (embed) + "
        f"{time_dim} (time) = {input_size}"
        f' len(lags_seq) = { len(lags_seq) }'
    )
    print(
        f"input_size = {lag_dim} (lags) + "
        f"{embed_dim_total} (embed) + "
        f"{time_dim} (time feats) = "
        f"{time_dim} (time) = {input_size}"

    )



    # — build & train estimator (train_ds used; val_ds could be used for early‐stop)
    estimator = TimeGradEstimator(
        target_dim=max_dim,
        prediction_length=meta.prediction_length,
        context_length=meta.prediction_length,
        cell_type=args.cell_type,
        input_size=input_size,
        freq=meta.freq,
        loss_type=args.loss,
        scaling=args.scaling,
        diff_steps=args.diff_steps,
        beta_schedule=args.beta_schedule,
        beta_end=args.beta_end,
        trainer=Trainer(
            device=device,
            epochs=args.epochs,
            learning_rate=args.lr,
            num_batches_per_epoch=args.batches_per_epoch,
            batch_size=args.batch_size,
        ),
    )
    # 5) Override samplers so *each* record → exactly one (past, future) instance
    estimator.train_sampler = ExpectedNumInstanceSampler(
        num_instances=1,
        min_past=args.seq_len,
        min_future=args.pred_len,
    )
    estimator.validation_sampler = ExpectedNumInstanceSampler(
        num_instances=1,
        min_past=args.seq_len,
        min_future=args.pred_len,
    )

    logging.info("Starting training…")
    predictor = estimator.train(train_ds, num_workers=args.num_workers)

    # — forecast / evaluate on *test_ds*
    logging.info("Generating forecasts…")
    # forecast_it, ts_it = make_evaluation_predictions(
    #     dataset=test_ds, predictor=predictor, num_samples=args.num_samples
    # )

    # Process only the first N test windows (e.g., N=5)
    from itertools import islice
    N_TEST_WINDOWS = 5
    logging.warning(f"DEBUG: Processing only first {N_TEST_WINDOWS} test windows!")
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=islice(test_ds, N_TEST_WINDOWS),  # Use only a slice
        predictor=predictor,
        num_samples=args.num_samples
    )
    # # Important: Adjust evaluation if needed, as it's only on a subset
    # num_series_eval = N_TEST_WINDOWS



    forecasts = list(forecast_it)
    targets   = list(ts_it)

    # — plot first series
    plot_forecast(
        target=targets[0],
        forecast=forecasts[0],
        prediction_length=meta.prediction_length,
        intervals=args.intervals,
        outpath=Path(args.output_plot) if args.output_plot else None,
    )

    # — main metrics
    evaluator = MultivariateEvaluator(
        quantiles=(np.arange(20) / 20.0)[1:], target_agg_funcs={"sum": np.sum}
    )
    agg_metrics, _ = evaluator(targets, forecasts, num_series=len(test_ds))

    for k in ["mean_wQuantileLoss", "ND", "NRMSE"]:
        logging.info(f"{k}: {agg_metrics[k]:.4f}")
    for k in ["m_sum_mean_wQuantileLoss", "m_sum_ND", "m_sum_NRMSE"]:
        logging.info(f"{k}: {agg_metrics[k]:.4f}")

    # — raw MAE / MSE
    total_abs, total_sq, n_pts = 0.0, 0.0, 0
    for ts, fc in zip(targets, forecasts):
        y_true = ts.loc[fc.index].values
        y_pred = fc.quantile(0.5).values
        err = y_true - y_pred
        total_abs += np.abs(err).sum()
        total_sq  += (err**2).sum()
        n_pts    += err.size
    logging.info(f"MAE: {total_abs / n_pts:.4f}")
    logging.info(f"MSE: {total_sq  / n_pts:.4f}")

    # — sum‐level MAE/MSE
    abs_s, sq_s = 0.0, 0.0
    for ts, fc in zip(targets, forecasts):
        yt = ts.loc[fc.index].sum(axis=1).values
        yp = fc.quantile(0.5).sum(axis=1).values
        e  = yt - yp
        abs_s += np.abs(e).sum()
        sq_s  += (e**2).sum()
    denom = len(forecasts) * meta.prediction_length
    logging.info(f"MAE-Sum: {abs_s/denom:.4f}")
    logging.info(f"MSE-Sum: {sq_s/denom:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train & evaluate TimeGrad on Electricity CSV"
    )
    # ── your new flags ────────────────────────────────────────────────
    parser.add_argument("--root_path", type=str, default="/home/wma79/timegrad/pytorch-ts-master/tslib_data/",
                        help="folder containing the CSV")
    parser.add_argument("--data_path", type=str, default="./electricity/electricity.csv",
                        help="CSV file name (must have ‘date’ + target col)")
    parser.add_argument("--freq",      type=str, default="H",
                        help="Pandas freq string, e.g. 'H', '30min'")
    parser.add_argument("--seq_len",   type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len",  type=int, default=96)
    # ── your existing flags ─────────────────────────────────────────
    parser.add_argument("--cell_type",    type=str, default="GRU",
                        choices=["GRU", "LSTM"])
    parser.add_argument("--loss",         type=str, default="l2")
    parser.add_argument("--scaling",      type=bool, default=True)
    parser.add_argument("--diff_steps",   type=int, default=100)
    parser.add_argument("--beta_schedule",type=str, default="linear")
    parser.add_argument("--beta_end",     type=float, default=0.1)
    parser.add_argument("--epochs",       type=int, default=1)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--batches_per_epoch",
                        type=int, default=100)
    parser.add_argument("--batch_size",   type=int, default=64)
    parser.add_argument("--num_workers",  type=int, default=8)
    parser.add_argument("--num_samples",  type=int, default=100)
    parser.add_argument("--intervals",    type=float, nargs="+",
                        default=[50.0, 90.0])
    parser.add_argument("--output_plot",  type=str, default=None)
    # optional override for train_sampler if you want custom
    parser.add_argument("--train_sampler_override", default=None)
    args = parser.parse_args()
    main(args)
