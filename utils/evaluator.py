


from gluonts.evaluation import (
    make_evaluation_predictions, Evaluator, aggregate_no_nan)
from gluonts.evaluation._base import (worker_function, validate_forecast)
import logging
import multiprocessing
import sys
from functools import partial
from itertools import chain, tee
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
    Mapping,
    cast,
)

import numpy as np
import pandas as pd

from gluonts.gluonts_tqdm import tqdm
from gluonts.model.forecast import Forecast, Quantile

from gluonts.evaluation.metrics import (
    abs_error,
    abs_target_mean,
    abs_target_sum,
    calculate_seasonal_error,
    coverage,
    mape,
    mase,
    mse,
    msis,
    quantile_loss,
    smape,
)

import torch.nn.functional as F

class light_Evaluator(Evaluator):
    """
    Evaluator class, to compute accuracy metrics by comparing observations to
    forecasts.

    Parameters
    ----------
    quantiles
        list of strings of the form 'p10' or floats in [0, 1] with
        the quantile levels
    seasonality
        seasonality to use for seasonal_error, if nothing is passed
        uses the default seasonality
        for the given series frequency as returned by `get_seasonality`
    alpha
        Parameter of the MSIS metric from the M4 competition that
        defines the prediction interval.
        For alpha=0.05 (default) the 95% considered is considered in the
        metric, see
        https://www.m4.unic.ac.cy/wp-content/uploads/2018/03/M4-Competitors-Guide.pdf
        for more detail on MSIS
    calculate_owa
        Determines whether the OWA metric should also be calculated,
        which is computationally expensive to evaluate and thus slows
        down the evaluation process considerably.
        By default False.
    custom_eval_fn
        Option to include custom evaluation metrics. Expected input is
        a dictionary with keys specifying the name of the custom metric
        and the values are a list containing three elements.
        First, a callable which takes as input target and forecast and
        returns the evaluation metric.
        Second, a string specifying the aggregation metric across all
        time series, f.e. "mean", "sum".
        Third, either "mean" or "median" to specify whether mean or median
        forecast should be passed to the custom evaluation function.
        E.g. {"RMSE": [rmse, "mean", "median"]}
    num_workers
        The number of multiprocessing workers that will be used to process
        the data in parallel. Default is multiprocessing.cpu_count().
        Setting it to 0 or None means no multiprocessing.
    chunk_size
        Controls the approximate chunk size each workers handles at a time.
        Default is 32.
    ignore_invalid_values
        Ignore `NaN` and `inf` values in the timeseries when calculating
        metrics.
    aggregation_strategy
        Function for aggregating per timeseries metrics.
        Available options are:
        aggregate_valid | aggregate_all | aggregate_no_nan
        The default function is aggregate_no_nan.
    allow_nan_forecast
        Whether to allow `NaN` values in forecasts.
        If False, raises an error when forecast contains `NaN` values.
        Defaults to False.
    """

    default_quantiles = 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9

    def __init__(
        self,
        quantiles: Iterable[Union[float, str]] = default_quantiles,
        seasonality: Optional[int] = None,
        alpha: float = 0.05,
        calculate_owa: bool = False,
        custom_eval_fn: Optional[Dict] = None,
        num_workers: Optional[int] = multiprocessing.cpu_count(),
        chunk_size: int = 32,
        aggregation_strategy: Callable = aggregate_no_nan,
        ignore_invalid_values: bool = True,
        allow_nan_forecast: bool = False,
    ) -> None:
        self.quantiles = tuple(map(Quantile.parse, quantiles))
        self.seasonality = seasonality
        self.alpha = alpha
        self.calculate_owa = calculate_owa
        self.custom_eval_fn = custom_eval_fn
        self.num_workers = num_workers
        self.chunk_size = chunk_size
        self.aggregation_strategy = aggregation_strategy
        self.ignore_invalid_values = ignore_invalid_values
        self.allow_nan_forecast = allow_nan_forecast



    def get_aggregate_metrics(
        self, metric_per_ts: pd.DataFrame
    ) -> Tuple[Dict[str, float], pd.DataFrame]:
        # Define how to aggregate metrics
        agg_funs = {
            "MSE": "mean",
            "abs_error": "sum",
            "abs_target_sum": "sum",
            "abs_target_mean": "mean",
            #"seasonal_error": "mean",
            "MASE": "mean",
            "MAPE": "mean",
            #"sMAPE": "mean",
            #"MSIS": "mean",
        }
        if self.calculate_owa:
            agg_funs["sMAPE_naive2"] = "mean"
            agg_funs["MASE_naive2"] = "mean"

        for quantile in self.quantiles:
            agg_funs[f"QuantileLoss[{quantile}]"] = "sum"
            agg_funs[f"Coverage[{quantile}]"] = "mean"

        if self.custom_eval_fn is not None:
            for k, (_, agg_type, _) in self.custom_eval_fn.items():
                agg_funs.update({k: agg_type})

        assert (
            set(metric_per_ts.columns) >= agg_funs.keys()
        ), "Some of the requested item metrics are missing."

        # Compute the aggregation
        totals = self.aggregation_strategy(
            metric_per_ts=metric_per_ts, agg_funs=agg_funs
        )

        # Compute derived metrics
        totals["RMSE"] = np.sqrt(totals["MSE"])
        totals["NRMSE"] = totals["RMSE"] / totals["abs_target_mean"]
        totals["ND"] = totals["abs_error"] / totals["abs_target_sum"]

        for quantile in self.quantiles:
            totals[f"wQuantileLoss[{quantile}]"] = (
                totals[f"QuantileLoss[{quantile}]"] / totals["abs_target_sum"]
            )

        totals["mean_absolute_QuantileLoss"] = np.array(
            [
                totals[f"QuantileLoss[{quantile}]"]
                for quantile in self.quantiles
            ]
        ).mean()

        totals["mean_wQuantileLoss"] = np.array(
            [
                totals[f"wQuantileLoss[{quantile}]"]
                for quantile in self.quantiles
            ]
        ).mean()

        totals["MAE_Coverage"] = np.mean(
            [
                np.abs(totals[f"Coverage[{quantile}]"] - np.array([q.value]))
                for q in self.quantiles
            ]
        )

        # Compute OWA if required
        if self.calculate_owa:
            if totals["sMAPE_naive2"] == 0 or totals["MASE_naive2"] == 0:
                logging.warning(
                    "OWA cannot be computed as Naive2 yields an sMAPE or MASE"
                    " of 0."
                )
                totals["OWA"] = np.nan
            else:
                totals["OWA"] = 0.5 * (
                    totals["sMAPE"] / totals["sMAPE_naive2"]
                    + totals["MASE"] / totals["MASE_naive2"]
                )
            # We get rid of the naive_2 metrics
            del totals["sMAPE_naive2"]
            del totals["MASE_naive2"]
        else:
            totals["OWA"] = np.nan

        return totals, metric_per_ts


import matplotlib.pyplot as plt
import wandb
import torch
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from torchvision.utils import save_image
import wandb

# Context FID calculation helper
from pytorch_fid.fid_score import calculate_fid_given_paths
import json
import numpy as np
from scipy.stats import norm



def compute_crps(forecast_samples, observed):
    """
    Compute CRPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average CRPS over the prediction length.
    """
    num_samples, prediction_length = forecast_samples.shape
    crps_list = []
    for t in range(prediction_length):
        forecast_cdf = np.sort(forecast_samples[:, t])  # Empirical CDF
        observed_indicator = forecast_cdf >= observed[t]
        crps = np.mean((forecast_cdf - observed_indicator)**2)
        crps_list.append(crps)
    return np.mean(crps_list)



def compute_lps(forecast_samples, observed):
    """
    Compute LPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average LPS over the prediction length.
    """
    mean_forecast = np.mean(forecast_samples, axis=0)  # Shape: (prediction_length,)
    std_forecast = np.std(forecast_samples, axis=0)  # Shape: (prediction_length,)
    lps_list = -norm.logpdf(observed, loc=mean_forecast, scale=std_forecast)
    return np.mean(lps_list)

def evaluate_autoencoder(
    model,
    data_loader,
    save_dir="./evaluation_results",
    wandb_logger=None,
    num_examples=5,
    channels_to_plot=3,
):
    from pytorch_fid.fid_score import calculate_fid_given_paths  # Ensure you've installed pytorch-fid

    device = next(model.encoder.parameters()).device
    model.eval()
    real_series_dir = os.path.join(save_dir, "real_samples")
    generated_series_dir = os.path.join(save_dir, "generated_samples")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(real_series_dir, exist_ok=True)
    os.makedirs(generated_series_dir, exist_ok=True)

    total_loss = 0.0
    total_samples = 0
    examples_saved = 0

    # Metrics to compute
    correlation_scores = []
    discriminator_scores = []
    predictive_scores = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            x, _, features = model._extract_features(batch)
            if features is not None:
                features = features.to(device)

            # Set t=0 for pretraining (no noise)
            t = torch.zeros(x.shape[0], device=device, dtype=torch.long)

            # Encode and Decode
            latent, mu, log_var = model.encoder(x, t, features)
            recon = model.decoder(latent, features)

            # Compute MSE
            loss = F.mse_loss(recon, x, reduction="sum").item()
            total_loss += loss
            total_samples += x.numel()

            # Save real and generated time series for analysis
            for i in range(x.size(0)):
                # Save time series as CSV (for time series analysis)
                real_series_path = os.path.join(
                    real_series_dir, f"real_{batch_idx}_{i}.csv"
                )
                generated_series_path = os.path.join(
                    generated_series_dir, f"generated_{batch_idx}_{i}.csv"
                )

                pd.DataFrame(x[i].cpu().numpy()).to_csv(
                    real_series_path, index=False, header=False
                )
                pd.DataFrame(recon[i].cpu().numpy()).to_csv(
                    generated_series_path, index=False, header=False
                )

                # Optionally, save time series as plots
                if examples_saved < num_examples:
                    plt.figure()
                    for ch in range(min(channels_to_plot, x.size(1))):
                        plt.plot(x[i, ch].cpu().numpy(), label=f"Real Channel {ch}")
                        plt.plot(
                            recon[i, ch].cpu().numpy(),
                            label=f"Generated Channel {ch}",
                            linestyle="dashed",
                        )
                    plt.legend()
                    plt.title(f"Time Series Comparison (Sample {batch_idx}_{i})")
                    plt.savefig(
                        os.path.join(save_dir, f"comparison_{batch_idx}_{i}.png")
                    )
                    plt.close()
                    examples_saved += 1

            # Compute Correlational Score
            for i in range(x.size(0)):
                corr_real, _ = pearsonr(
                    x[i].cpu().numpy().flatten(),
                    recon[i].cpu().numpy().flatten(),
                )
                correlation_scores.append(corr_real)

            # Discriminator Scores (if available)
            if hasattr(model, "discriminator"):
                real_preds = model.discriminator(x, t)
                fake_preds = model.discriminator(recon.detach(), t)
                disc_score = (
                    -torch.mean(torch.log(real_preds) + torch.log(1.0 - fake_preds)).item()
                )
                discriminator_scores.append(disc_score)

            # Predictive Score (if predictor available)
            if hasattr(model, "predictor"):
                pred_real = model.predictor(x)
                pred_fake = model.predictor(recon)
                pred_score = mean_squared_error(
                    pred_real.cpu().numpy(), pred_fake.cpu().numpy()
                )
                predictive_scores.append(pred_score)

            # Save Reconstructions
            if examples_saved < num_examples:
                for i in range(x.size(0)):
                    if examples_saved >= num_examples:
                        break

                    original = x[i].cpu().numpy()
                    reconstructed = recon[i].cpu().numpy()

                    plt.figure(figsize=(10, 4))
                    for channel in range(min(channels_to_plot, original.shape[1])):
                        plt.plot(
                            original[:, channel],
                            label=f"Original Channel {channel+1}",
                        )
                        plt.plot(
                            reconstructed[:, channel],
                            linestyle="--",
                            label=f"Reconstructed Channel {channel+1}",
                        )

                    plt.legend()
                    plt.title(f"Reconstruction Example {examples_saved + 1}")
                    plt.xlabel("Time Steps")
                    plt.ylabel("Value")

                    plot_path = os.path.join(
                        save_dir, f"reconstruction_{examples_saved + 1}.png"
                    )
                    plt.savefig(plot_path)
                    plt.close()

                    if wandb_logger is not None:
                        wandb_logger.experiment.log(
                            {
                                f"Reconstruction {examples_saved + 1}": wandb.Image(
                                    plot_path
                                )
                            }
                        )

                    examples_saved += 1

    # Compute Final Metrics
    mse = total_loss / total_samples

    # 1) FID Score Calculation (note this is for images, so we are using CSV
    #    directories, which won't work by default for `calculate_fid_given_paths`.
    #    If you truly want FID for time series, see instructions below for adapting
    #    a time-series feature extractor.
    fid_score = None
    try:
        # Adapt the next line if you have actual image data or have converted
        # your time series to images. For CSV-based data, you'll need a custom pipeline.
        fid_score = calculate_fid_given_paths(
            [real_series_dir, generated_series_dir],
            batch_size=50,
            device=device.type,
            dims=2048,
            num_workers=4,
        )
    except Exception as e:
        print("Error computing FID (likely due to non-image data):", e)

    avg_corr = np.mean(correlation_scores)
    avg_disc = np.mean(discriminator_scores) if discriminator_scores else None
    avg_pred = np.mean(predictive_scores) if predictive_scores else None

    metrics = {
        "MSE": mse,
        "FID": fid_score,
        "Correlational Score": avg_corr,
        "Discriminative Score": avg_disc,
        "Predictive Score": avg_pred,
    }

    # Save Metrics
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics saved to {metrics_path}")
    return metrics
