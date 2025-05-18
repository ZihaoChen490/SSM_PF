#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_grad_electricity.py

A standalone script for training and evaluating the TimeGrad model
on the “electricity_nips” dataset using PyTorchTS and GluonTS.

NOTICE: THE TRAIN/TEST/VAL DIVISION AND WINDOW SEGMETATION IN DEFAULT GLUONTS,
 I.E THE ONE USED IN THIS FILE, IS NOT THE SAME AS TSLIB LOGIC, PLEASE SEE tsgrad_main_index.py FOR THE
 ATTEMPT OF MODIFYING GLUONTS DATA LOADING TO BE LIKE STLIB
"""

# Available datasets: ['constant', 'exchange_rate', 'solar-energy', 'electricity', 'traffic', 'exchange_rate_nips', 'electricity_nips', 'traffic_nips', 'solar_nips', 'wiki2000_nips', 'wiki-rolling_nips', 'taxi_30min', 'kaggle_web_traffic_with_missing', 'kaggle_web_traffic_without_missing', 'kaggle_web_traffic_weekly', 'm1_yearly', 'm1_quarterly', 'm1_monthly', 'nn5_daily_with_missing', 'nn5_daily_without_missing', 'nn5_weekly', 'tourism_monthly', 'tourism_quarterly', 'tourism_yearly', 'cif_2016', 'london_smart_meters_without_missing', 'wind_farms_without_missing', 'car_parts_without_missing', 'dominick', 'fred_md', 'pedestrian_counts', 'hospital', 'covid_deaths', 'kdd_cup_2018_without_missing', 'weather', 'm3_monthly', 'm3_quarterly', 'm3_yearly', 'm3_other', 'm4_hourly', 'm4_daily', 'm4_weekly', 'm4_monthly', 'm4_quarterly', 'm4_yearly', 'm5', 'uber_tlc_daily', 'uber_tlc_hourly', 'airpassengers', 'australian_electricity_demand', 'electricity_hourly', 'electricity_weekly', 'rideshare_without_missing', 'saugeenday', 'solar_10_minutes', 'solar_weekly', 'sunspot_without_missing', 'temperature_rain_without_missing', 'vehicle_trips_without_missing', 'ercot', 'ett_small_15min', 'ett_small_1h']
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
# import numpy as np
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.dataset.repository.datasets import get_dataset, dataset_recipes
from gluonts.evaluation import MultivariateEvaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.transform import ExpectedNumInstanceSampler


from pts import Trainer
from pts.model.time_grad import TimeGradEstimator

# ------------------------------------------------------------------------------
# Plotting helper
# ------------------------------------------------------------------------------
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
    """
    Plot the last 2 * prediction_length of each series, with median and
    prediction intervals.
    """
    fig, axes = plt.subplots(rows, cols, figsize=(24, 24))
    axes = axes.ravel()

    # build sorted list of percentiles [50, 50 - c/2, 50 + c/2, ...]
    ps = [50.0] + [
        50.0 + f * c / 2.0 for c in intervals for f in (-1.0, +1.0)
    ]
    ps_sorted = sorted(set(ps))

    def alpha(p: float) -> float:
        return (p / 100.0) ** 0.3

    for i, ax in enumerate(axes[: target.shape[1]]):
        # plot observations
        segment = target.iloc[-2 * prediction_length :, i]
        segment.plot(ax=ax, label="observations")

        # fetch quantiles for this dimension
        quantiles = [forecast.quantile(p / 100.0)[:, i] for p in ps_sorted]
        median = quantiles[len(ps_sorted) // 2]
        pd.Series(median, index=forecast.index).plot(
            ax=ax, color=color, linestyle="-", label="median"
        )

        # fill intervals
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


# ------------------------------------------------------------------------------
# Main workflow
# ------------------------------------------------------------------------------
def main(args):
    # Logging setup
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # List available recipes
    logging.info(f"Available datasets: {list(dataset_recipes.keys())}")

    # Load dataset
    dataset = get_dataset(args.dataset, regenerate=False)
    meta = dataset.metadata
    max_dim = int(meta.feat_static_cat[0].cardinality)

    # Wrap as multivariate
    train_grouper = MultivariateGrouper(max_target_dim=min(2000, max_dim))
    test_grouper = MultivariateGrouper(
        num_test_dates=len(dataset.test) // len(dataset.train),
        max_target_dim=min(2000, max_dim),
    )
    dataset_train = train_grouper(dataset.train)
    dataset_test = test_grouper(dataset.test)

    ########### DEBUG###########
    # right after grouping:
    mv = next(iter(dataset_train))
    print("multivariate shape:", mv['target'].shape)  # (dim, T)

    from pts.feature import (
        lags_for_fourier_time_features_from_frequency,
        fourier_time_features_from_frequency,
    )

    # --- after you load dataset and compute max_dim (i.e. target_dim) ---
    meta = dataset.metadata
    max_dim = int(meta.feat_static_cat[0].cardinality)
    #int(dataset.metadata.feat_static_cat[0].cardinality),

    # 1. pick up the default lags and time-features that TimeGrad normally uses:
    # 1) get the feature objects
    time_feats = fourier_time_features_from_frequency(meta.freq)
    lags_seq = lags_for_fourier_time_features_from_frequency(meta.freq)

    # 2) compute their true output dimensions
    # time_dim = sum(tf.feat_dim for tf in time_feats)  # 4 for "H"

    # 2) make a dummy 1-step index at your dataset’s frequency
    dummy_idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01")], freq=meta.freq)

    # 3) each feature(feat) returns a (2,T) array; its row-count is feat_dim
    time_dims = [feat(dummy_idx).shape[0] for feat in time_feats]
    time_dim = sum(time_dims)

    print(f"time_dims per feature: {time_dims} → total time_dim = {time_dim}")


    lag_dim = len(lags_seq) * max_dim  # 4*370=1480
    embed_dim = 1
    embed_dim_total = embed_dim * max_dim  # 370

    # 3) total RNN input width
    computed_input_size = lag_dim + embed_dim_total + time_dim

    print(
        f"input_size = {lag_dim} (lags) + "
        f"{embed_dim_total} (embed) + "
        f"{time_dim} (time feats) = "
        f"{computed_input_size}"
    )




    # Build estimator
    estimator = TimeGradEstimator(
        target_dim=max_dim,
        prediction_length=meta.prediction_length * 8,
        context_length=meta.prediction_length * 4,
        cell_type=args.cell_type,
        input_size= computed_input_size,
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

    print("context_length:", estimator.context_length)
    print("prediction_length:", estimator.prediction_length)
    print("max lags:", max(estimator.lags_seq))
    print("=> history_length:", estimator.history_length)


    # … after you create `estimator` but before `estimator.train(...)`:
    estimator.train_sampler = ExpectedNumInstanceSampler(
        num_instances=args.batches_per_epoch,  # e.g. 100
        min_past=estimator.history_length,
        min_future=estimator.prediction_length,
    )



    # Train
    logging.info("Starting training...")
    predictor = estimator.train(dataset_train, num_workers=args.num_workers)

    # Predict & evaluate
    logging.info("Generating forecasts...")
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=dataset_test, predictor=predictor, num_samples=args.num_samples
    )
    forecasts = list(forecast_it)
    targets = list(ts_it)

    # Plot first series
    plot_forecast(
        target=targets[0],
        forecast=forecasts[0],
        prediction_length=meta.prediction_length,
        intervals=args.intervals,
        outpath=Path(args.output_plot) if args.output_plot else None,
    )

    # Quantitative evaluation
    evaluator = MultivariateEvaluator(
        quantiles=(np.arange(20) / 20.0)[1:], target_agg_funcs={"sum": np.sum}
    )
    agg_metrics, _ = evaluator(targets, forecasts, num_series=len(dataset_test))
    logging.info(f"CRPS: {agg_metrics['mean_wQuantileLoss']:.4f}")
    logging.info(f"ND:   {agg_metrics['ND']:.4f}")
    logging.info(f"NRMSE:{agg_metrics['NRMSE']:.4f}")
    logging.info(f"CRPS-Sum: {agg_metrics['m_sum_mean_wQuantileLoss']:.4f}")
    logging.info(f"ND-Sum:   {agg_metrics['m_sum_ND']:.4f}")
    logging.info(f"NRMSE-Sum:{agg_metrics['m_sum_NRMSE']:.4f}")

    ########## More evaluation ####################
    # … after
    agg_metrics, _ = evaluator(targets, forecasts, num_series=len(dataset_test))
    logging.info(f"CRPS: {agg_metrics['mean_wQuantileLoss']:.4f}")
    logging.info(f"ND:   {agg_metrics['ND']:.4f}")
    logging.info(f"NRMSE:{agg_metrics['NRMSE']:.4f}")
    logging.info(f"CRPS-Sum: {agg_metrics['m_sum_mean_wQuantileLoss']:.4f}")
    logging.info(f"ND-Sum:   {agg_metrics['m_sum_ND']:.4f}")
    logging.info(f"NRMSE-Sum:{agg_metrics['m_sum_NRMSE']:.4f}")

    # — now compute raw MAE & MSE over all series & time‐steps:

    import numpy as np

    total_abs_err = 0.0
    total_sq_err = 0.0
    n_points = 0

    for ts, forecast in zip(targets, forecasts):
        # align true & pred on the forecast index
        y_true = ts.loc[forecast.index].values  # shape (H, D)
        y_pred = forecast.quantile(0.5).values  # median prediction

        err = y_true - y_pred
        total_abs_err += np.abs(err).sum()
        total_sq_err += (err ** 2).sum()
        n_points += err.size

    mae = total_abs_err / n_points
    mse = total_sq_err / n_points

    logging.info(f"MAE: {mae:.4f}")
    logging.info(f"MSE: {mse:.4f}")

    # sum‐level MAE/MSE
    total_abs_err_sum = 0.0
    total_sq_err_sum = 0.0

    for ts, forecast in zip(targets, forecasts):
        y_true_sum = ts.loc[forecast.index].sum(axis=1).values  # shape (H,)
        y_pred_sum = forecast.quantile(0.5).sum(axis=1).values
        err_sum = y_true_sum - y_pred_sum

        total_abs_err_sum += np.abs(err_sum).sum()
        total_sq_err_sum += (err_sum ** 2).sum()

    mae_sum = total_abs_err_sum / (len(targets) * forecast.prediction_length)
    mse_sum = total_sq_err_sum / (len(targets) * forecast.prediction_length)

    logging.info(f"MAE-Sum: {mae_sum:.4f}")
    logging.info(f"MSE-Sum: {mse_sum:.4f}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate TimeGrad on Electricity dataset")
    parser.add_argument("--dataset", type=str, default="electricity")
    parser.add_argument("--cell_type", type=str, default="GRU", choices=["GRU", "LSTM"])
    parser.add_argument("--loss", type=str, default="l2")
    parser.add_argument("--scaling", type=bool, default=True)
    parser.add_argument("--diff_steps", type=int, default=100)
    parser.add_argument("--beta_schedule", type=str, default="linear")
    parser.add_argument("--beta_end", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batches_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument(
        "--intervals", type=float, nargs="+", default=[50.0, 90.0],
        help="Prediction intervals to display"
    )
    parser.add_argument(
        "--output_plot", type=str, default=None,
        help="Path to save the forecast plot (PNG). If omitted, shows interactively."
    )
    args = parser.parse_args()
    main(args)
