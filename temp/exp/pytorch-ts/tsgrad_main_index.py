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
os.environ["CUDA_VISIBLE_DEVICES"] = "5"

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


import numpy as np
from gluonts.transform import InstanceSampler
from typing import Optional

# Define the Custom Sampler
import numpy as np
from gluonts.transform import InstanceSampler
# Import validated if needed, based on your GluonTS version and if base class uses it
from gluonts.core.component import validated
from typing import Optional
# (Keep imports and plot_forecast)
from gluonts.transform import InstanceSplitter, Chain, RenameFields # Add these
from pts.model.utils import get_module_forward_input_names # Add this
from gluonts.torch.model.predictor import PyTorchPredictor # Add this
import wandb

# --- Standard Imports ---
import os
import argparse
import logging
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from itertools import islice
import random # <-- For seeding
import math # Used in TimeGrad network potentially, good to have
import traceback # For debugging prints if reactivated

# --- GluonTS/PTS Imports ---
from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName
from gluonts.evaluation import MultivariateEvaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.transform import InstanceSampler, InstanceSplitter, Chain, RenameFields
from gluonts.core.component import validated # For sampler if needed
from pts import Trainer
from pts.model.time_grad import TimeGradEstimator
# Assuming time_grad_network and epsilon_theta are in pts.model.time_grad subfolder
from pts.model.time_grad.time_grad_network import TimeGradTrainingNetwork, TimeGradPredictionNetwork
# from pts.model.time_grad.epsilon_theta import EpsilonTheta # If needed directly
from pts.feature import (
    lags_for_fourier_time_features_from_frequency,
    fourier_time_features_from_frequency
)
from pts.model.utils import get_module_forward_input_names
from gluonts.torch.model.predictor import PyTorchPredictor

# --- Weights & Biases Import ---
import wandb
from typing import List, Optional # Keep for type hints

from gluonts.dataset.field_names import FieldName # Add this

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

# Define the Custom Sampler with Class Attributes declared
class SlidingWindowSampler(InstanceSampler):
    """
    Generates sample indices for a sliding window pattern, mimicking tslib.
    Requires class attributes to be declared for Pydantic compatibility.
    Calls super().__init__(**kwargs) to let Pydantic handle initialization.
    """

    # --- DECLARE CLASS ATTRIBUTES ---
    past_length: int
    future_length: int
    max_lags: int
    start_idx: int
    end_idx: Optional[int]
    stride: int
    # axis: int # Inherited from InstanceSampler

    # No @validated()
    def __init__(
        self,
        past_length: int,
        future_length: int,
        max_lags: int,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        stride: int = 1,
        **kwargs # Accept potential extra kwargs
    ):
        # --- Perform custom validation FIRST (Optional) ---
        # You can still do checks before passing to Pydantic's init
        if not past_length > 0: raise ValueError("past_length must be > 0")
        if not future_length > 0: raise ValueError("future_length must be > 0")
        if not max_lags >= 0: raise ValueError("max_lags must be >= 0")
        if not stride > 0: raise ValueError("stride must be > 0")
        if not start_idx >= 0: raise ValueError("start_idx must be >= 0")

        # --- Call super().__init__ PASSING arguments ---
        # Pydantic's BaseModel.__init__ will use these keyword arguments
        # to initialize the declared fields (past_length, future_length, etc.)
        # and set up internal state like __fields_set__.
        super().__init__(
            past_length=past_length,
            future_length=future_length,
            max_lags=max_lags,
            start_idx=start_idx,
            end_idx=end_idx,
            stride=stride,
            **kwargs # Pass along any extra arguments
        )

        # --- REMOVE manual assignments below ---
        # These are now redundant because super().__init__ handles them.
        # self.past_length = past_length
        # self.future_length = future_length
        # self.max_lags = max_lags
        # self.start_idx = start_idx
        # self.end_idx = end_idx
        # self.stride = stride

    # --- _get_window_indices and __call__ methods remain the same ---
    # They will use self.past_length etc. which were set by super().__init__
    def _get_window_indices(self, time_series_length: int) -> np.ndarray:
        # (Same logic as before)
        effective_end_idx = self.end_idx if self.end_idx is not None else time_series_length
        first_past_start = self.start_idx + self.max_lags
        first_future_start = first_past_start + self.past_length
        last_future_start = effective_end_idx - self.future_length
        last_valid_future_start = last_future_start

        if first_future_start >= time_series_length or first_future_start > last_valid_future_start:
             return np.array([], dtype=int)

        last_valid_future_start = min(last_valid_future_start, time_series_length - self.future_length)

        if first_future_start > last_valid_future_start: # Check again after potential adjustment
            return np.array([], dtype=int)

        indices = np.arange(
            first_future_start,
            last_valid_future_start + 1,
            self.stride,
            dtype=int
        )
        return indices

    def __call__(self, ts: np.ndarray) -> np.ndarray:
        ts_len = ts.shape[self.axis] # axis is inherited
        return self._get_window_indices(ts_len)
# (Keep the import statements from your original script)


def build_split(
    csv_path: str,
    freq: str,
    seq_len: int, # past_length for the model
    pred_len: int, # future_length for the model
    lags_seq: list, # Pass the model's lags_seq here
):
    """
    Load a CSV, do a 70/20/10 chronological split, ensuring each split
    contains enough history for lag calculation. Returns three ListDatasets,
    each containing ONE long series entry.
    Returns: train_ds, val_ds, test_ds, D, max_lags
    """
    # --- 1) Load & calculate dimensions ---
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df.set_index("date", inplace=True)
    arr = df.values # Shape (T, D)
    T, D = arr.shape
    logging.info(f"Loaded data: {T} timesteps, {D} dimensions")

    max_lags = max(lags_seq) if lags_seq else 0
    logging.info(f"Model requires max_lags = {max_lags}")

    # --- 2) Calculate split points ---
    n_train = int(T * 0.7)
    n_test = int(T * 0.2)
    n_val = T - n_train - n_test
    logging.info(f"Splitting into: Train={n_train}, Val={n_val}, Test={n_test}")

    # --- 3) Create data chunks WITH overlap for history ---
    # Ensure each chunk includes max_lags before its "official" start
    # except for train which starts at 0.

    # Train: Starts at index 0, ends at n_train
    train_data_chunk = arr[0:n_train, :]
    train_start_time = df.index[0]

    # Validation: Needs history going back max_lags before n_train
    # Ensure start index isn't negative
    val_start_idx = max(0, n_train - max_lags)
    # Ends at n_train + n_val
    val_end_idx = n_train + n_val
    val_data_chunk = arr[val_start_idx:val_end_idx, :]
    val_start_time = df.index[val_start_idx]
    val_effective_start_offset = n_train - val_start_idx # Where validation *logically* starts within this chunk

    # Test: Needs history going back max_lags before (n_train + n_val)
    test_start_idx = max(0, n_train + n_val - max_lags)
    # Ends at T
    test_end_idx = T
    test_data_chunk = arr[test_start_idx:test_end_idx, :]
    test_start_time = df.index[test_start_idx]
    test_effective_start_offset = (n_train + n_val) - test_start_idx # Where test *logically* starts

    logging.info(f"Train chunk shape: {train_data_chunk.shape}, starts: {train_start_time}")
    logging.info(f"Val   chunk shape: {val_data_chunk.shape}, starts: {val_start_time}, effective start offset: {val_effective_start_offset}")
    logging.info(f"Test  chunk shape: {test_data_chunk.shape}, starts: {test_start_time}, effective start offset: {test_effective_start_offset}")

    # --- 4) Create ListDatasets ---
    # Each dataset contains only ONE entry
    train_ds = ListDataset(
        [{FieldName.TARGET: train_data_chunk.T, FieldName.START: train_start_time}],
        freq=freq,
        one_dim_target=False,
    )
    val_ds = ListDataset(
        [{FieldName.TARGET: val_data_chunk.T, FieldName.START: val_start_time}],
        freq=freq,
        one_dim_target=False,
    )
    test_ds = ListDataset(
        [{FieldName.TARGET: test_data_chunk.T, FieldName.START: test_start_time}],
        freq=freq,
        one_dim_target=False,
    )

    # --- 5) Return datasets and info ---
    # We also return the effective start offsets needed for the sampler
    split_info = {
        "train": {"start_offset": 0, "length": n_train},
        "val": {"start_offset": val_effective_start_offset, "length": n_val},
        "test": {"start_offset": test_effective_start_offset, "length": n_test},
    }

    return train_ds, val_ds, test_ds, D, max_lags, split_info


# --- Main workflow ---
# def main(args):
#     # --- Set Random Seeds ---
#     seed = args.seed
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)  # for multi-GPU
#         # Ensure deterministic behavior for CuDNN
#         torch.backends.cudnn.deterministic = True
#         torch.backends.cudnn.benchmark = False
#     logging.info(f"Set random seed to {seed}")
#     # --- End Set Random Seeds ---
#
#     # --- WANDB Initialization ---
#     run = wandb.init(
#         project=args.wandb_project,  # Use arg for project name
#         entity=args.wandb_entity,  # Use arg for entity (optional, often your username)
#         # group=args.wandb_group,   # Optional: Group runs together
#         name=args.run_name,  # Optional: Give run a specific name
#         config=vars(args)  # Log all command line arguments
#     )
#     # Log seed explicitly in config
#     wandb.config.update({"effective_seed": seed})
#     # --- End WANDB Initialization ---
#
#
#
#
#     logging.basicConfig(level=logging.INFO,
#                         format="%(asctime)s %(levelname)s %(message)s")
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logging.info(f"Using device: {device}")
#
#     # --- Calculate lags_seq (needed early) ---
#     from pts.feature import lags_for_fourier_time_features_from_frequency
#     lags_seq  = lags_for_fourier_time_features_from_frequency(args.freq)
#
#     # --- Build custom splits (provides datasets and split info) ---
#     csv_file = os.path.join(args.root_path, args.data_path)
#     train_ds, val_ds, test_ds, max_dim, max_lags, split_info = build_split(
#         csv_file, args.freq, args.seq_len, args.pred_len, lags_seq
#     )
#     logging.info(f"Num train records (should be 1): {len(train_ds)}")
#     logging.info(f"Num val   records (should be 1): {len(val_ds)}")
#     logging.info(f"Num test  records (should be 1): {len(test_ds)}")
#
#     # --- Synthesize metadata ---
#     class _Meta:
#         freq = args.freq
#         prediction_length = args.pred_len
#         feat_static_cat = [type("C", (), {"cardinality": [max_dim]})()]
#     meta = _Meta()
#     logging.info(f"Using freq={meta.freq}, prediction_length={meta.prediction_length}, D={max_dim}")
#
#     # --- Compute RNN input_size ---
#     from pts.feature import fourier_time_features_from_frequency
#     time_feats = fourier_time_features_from_frequency(meta.freq)
#     dummy_idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01")], freq=meta.freq)
#     time_dim  = sum(feat(dummy_idx).shape[0] for feat in time_feats)
#     lag_dim   = len(lags_seq) * max_dim
#     embed_dim = 1 # Assuming default embed_dim=1
#     embed_dim_total = embed_dim * max_dim
#     input_size = lag_dim + embed_dim_total + time_dim
#     logging.info(
#         f"input_size = {lag_dim} (lags) + "
#         f"{embed_dim_total} (embed) + "
#         f"{time_dim} (time) = {input_size}"
#     )
#
#     # --- Define the Sampler INSTANCES ---
#     train_sampler_instance = SlidingWindowSampler(
#         past_length=args.seq_len,
#         future_length=args.pred_len,
#         max_lags=max_lags,
#         start_idx=split_info["train"]["start_offset"],
#     )
#     validation_sampler_instance = SlidingWindowSampler(
#         past_length=args.seq_len,
#         future_length=args.pred_len,
#         max_lags=max_lags,
#         start_idx=split_info["val"]["start_offset"],
#     )
#     # NOTE: test_sampler instance created later before prediction
#
#     # --- Calculate Train/Val Sample Counts ---
#     print("\n--- Calculating Number of Train/Val Samples ---")
#     num_train_samples = 0
#     num_val_samples = 0
#     try:
#         train_target_array = next(iter(train_ds))['target']
#         val_target_array = next(iter(val_ds))['target']
#
#         train_indices = train_sampler_instance(train_target_array)
#         val_indices = validation_sampler_instance(val_target_array)
#
#         num_train_samples = len(train_indices)
#         num_val_samples = len(val_indices)
#
#         logging.info(f"Calculated number of TRAIN samples (windows): {num_train_samples}")
#         logging.info(f"Calculated number of VALIDATION samples (windows): {num_val_samples}")
#
#     except Exception as e:
#         logging.error(f"An error occurred during train/val sample count calculation: {e}", exc_info=True)
#     print("--- End Train/Val Sample Calculation ---\n")
#
#
#     # --- Calculate num_batches_per_epoch (using train samples) ---
#     # Decide if you want to use args.batches_per_epoch or calculate based on samples
#     # Option 1: Use value from args (if specified)
#     # num_batches_to_use = args.batches_per_epoch
#     # logging.info(f"Using num_batches_per_epoch = {num_batches_to_use} (from args if provided, else None)")
#
#     # Option 2: Calculate based on samples (more common for full epoch pass)
#     if num_train_samples > 0:
#         num_batches_to_use = num_train_samples // args.batch_size
#         if num_train_samples % args.batch_size != 0:
#             num_batches_to_use += 1
#         logging.info(f"Calculated num_batches_per_epoch based on samples: {num_batches_to_use}")
#     elif hasattr(args, 'batches_per_epoch') and args.batches_per_epoch is not None:
#          # Fallback to arg if calculation failed but arg was provided
#          num_batches_to_use = args.batches_per_epoch
#          logging.warning(f"No training samples found, using num_batches_per_epoch = {num_batches_to_use} from args")
#     else:
#         logging.error("No training samples found and --batches_per_epoch not specified. Cannot train.")
#         return # Exit if no batches can be run
#
#     # --- Initialize Trainer ---
#     trainer = Trainer(
#             device=device,
#             epochs=args.epochs,
#             learning_rate=args.lr,
#             num_batches_per_epoch=num_batches_to_use, # Use the determined value
#             batch_size=args.batch_size,
#         )
#
#     # --- Initialize Estimator ---
#     estimator = TimeGradEstimator(
#         target_dim=max_dim,
#         prediction_length=meta.prediction_length,
#         context_length=args.seq_len,
#         cell_type=args.cell_type,
#         input_size=input_size,
#         freq=meta.freq,
#         loss_type=args.loss,
#         scaling=args.scaling,
#         diff_steps=args.diff_steps,
#         beta_schedule=args.beta_schedule,
#         beta_end=args.beta_end,
#         lags_seq=lags_seq,
#         # Add other relevant TimeGradEstimator args here if needed
#         trainer=trainer
#     )
#
#     # --- Assign Train/Val Samplers to Estimator ---
#     estimator.train_sampler = train_sampler_instance
#     estimator.validation_sampler = validation_sampler_instance
#
#
#     # --- Train ---
#     logging.info("Starting training…")
#     predictor = estimator.train(train_ds, validation_data=val_ds, num_workers=args.num_workers)
#
#     # --- Prepare for Prediction ---
#     transformation = estimator.create_transformation()
#
#     # Create the test Sampler instance HERE
#     test_sampler = SlidingWindowSampler( # <--- Defined HERE
#         past_length=args.seq_len,
#         future_length=args.pred_len,
#         max_lags=max_lags,
#         start_idx=split_info["test"]["start_offset"],
#     )
#
#     # --- Calculate Test Sample Count ---
#     print("\n--- Calculating Number of Test Samples ---")
#     num_test_samples = 0
#     try:
#         test_target_array = next(iter(test_ds))['target']
#         test_indices = test_sampler(test_target_array) # Use the test_sampler instance
#         num_test_samples = len(test_indices)
#         logging.info(f"Calculated number of TEST samples (windows): {num_test_samples}")
#     except Exception as e:
#          logging.error(f"An unexpected error occurred during test sample count calculation: {e}", exc_info=True)
#     print("--- End Test Sample Calculation ---\n")
#     # --- End Test Sample Count ---
#
#     model_history_length = args.seq_len + max_lags
#     logging.info(f"Configuring test InstanceSplitter with past_length={model_history_length}")
#
#     # Create the test splitter HERE
#     test_splitter = InstanceSplitter(
#              target_field=FieldName.TARGET,
#              is_pad_field=FieldName.IS_PAD,
#              start_field=FieldName.START,
#              forecast_start_field=FieldName.FORECAST_START,
#              instance_sampler=test_sampler, # Use our custom test sampler
#              past_length=model_history_length, # Use full history
#              future_length=args.pred_len,
#              time_series_fields=[
#                  FieldName.FEAT_TIME,
#                  FieldName.OBSERVED_VALUES,
#              ],
#          ) + (
#              RenameFields(
#                  {
#                      f"past_{FieldName.TARGET}": f"past_{FieldName.TARGET}_cdf",
#                      f"future_{FieldName.TARGET}": f"future_{FieldName.TARGET}_cdf",
#                  }
#              )
#          )
#
#     prediction_transformation = transformation + test_splitter
#
#     # Recreate predictor using the specific test pipeline
#     trained_net = predictor.prediction_net
#     input_names = predictor.input_names
#     predictor = PyTorchPredictor(
#         input_transform=prediction_transformation,
#         input_names=input_names,
#         prediction_net=trained_net,
#         batch_size=estimator.trainer.batch_size,
#         prediction_length=args.pred_len,
#         device=device,
#     )
#
#     # --- Forecast & Evaluate on test_ds ---
#     logging.info("Generating forecasts using custom test pipeline...")
#     # Use islice for debugging if needed
#     from itertools import islice
#     N_TEST_WINDOWS = args.num_test_windows if hasattr(args, 'num_test_windows') and args.num_test_windows else num_test_samples # Default to all if not specified
#     if N_TEST_WINDOWS < num_test_samples:
#          logging.warning(f"Processing only first {N_TEST_WINDOWS} test windows!")
#          dataset_to_predict = islice(test_ds, N_TEST_WINDOWS)
#     else:
#          dataset_to_predict = test_ds # Use the full test dataset
#          N_TEST_WINDOWS = num_test_samples # Ensure consistency
#
#     forecast_it, ts_it = make_evaluation_predictions(
#         dataset=dataset_to_predict,
#         predictor=predictor,
#         num_samples=args.num_samples
#     )
#
#     forecasts = list(forecast_it)
#     targets   = list(ts_it)
#
#     logging.info(f"Generated {len(forecasts)} forecasts.")
#     if not forecasts:
#         logging.error("No forecasts were generated. Check sampler logic and data lengths.")
#         return
#
#
#
#     # --- Plot first series ---
#     # Note: targets[0] is the *entire* test chunk. We need to plot the
#     # relevant segment corresponding to the first forecast's range.
#     first_forecast_start_date = forecasts[0].start_date
#     first_forecast_end_date = forecasts[0].end_date
#     # The target series in targets[0] needs conversion to DataFrame
#     target_df = pd.DataFrame(
#         targets[0]['target'].T, # Transpose back to (T, D)
#         index=pd.date_range(
#             start=targets[0]['start'],
#             periods=targets[0]['target'].shape[1],
#             freq=meta.freq
#         )
#     )
#     plot_segment = target_df[first_forecast_start_date:first_forecast_end_date]
#
#     # Adjust plotting to handle potentially shorter segments if needed
#     # Or plot a fixed window around the forecast
#     plot_window_start = first_forecast_start_date - pd.Timedelta(days=1) # Example window
#     plot_target_segment = target_df[plot_window_start:first_forecast_end_date]
#
#
#     plot_forecast(
#         target=plot_target_segment, # Pass the relevant part of the target
#         forecast=forecasts[0],
#         prediction_length=meta.prediction_length,
#         intervals=args.intervals,
#         outpath=Path(args.output_plot) if args.output_plot else None,
#     )
#
#     # --- Evaluate ---
#     evaluator = MultivariateEvaluator(
#         quantiles=(np.arange(20) / 20.0)[1:], target_agg_funcs={"sum": np.sum}
#     )
#     # Evaluate only on the forecast horizon for each target/forecast pair
#     agg_metrics, item_metrics = evaluator(targets, forecasts, num_series=len(test_ds))
#
#     logging.info("--- Evaluation Metrics ---")
#     for k in ["mean_wQuantileLoss", "ND", "NRMSE"]:
#         logging.info(f"{k}: {agg_metrics[k]:.4f}")
#     for k in ["m_sum_mean_wQuantileLoss", "m_sum_ND", "m_sum_NRMSE"]:
#         logging.info(f"{k}: {agg_metrics[k]:.4f}")
#
#     # (Keep the MAE/MSE calculation part as you had it, it should work correctly
#     # if forecasts and targets align, which make_evaluation_predictions ensures)
#     # — raw MAE / MSE
#     total_abs, total_sq, n_pts = 0.0, 0.0, 0
#     for ts, fc in zip(targets, forecasts):
#         # ts['target'] is (D, T_chunk), transpose to (T_chunk, D)
#         ts_df = pd.DataFrame(
#             ts['target'].T,
#             index=pd.date_range(start=ts['start'], periods=ts['target'].shape[1], freq=meta.freq)
#         )
#         y_true = ts_df.loc[fc.index].values # Align based on forecast index
#         y_pred = fc.quantile(0.5).values
#         err = y_true - y_pred
#         total_abs += np.abs(err).sum()
#         total_sq  += (err**2).sum()
#         n_pts    += err.size
#     logging.info(f"MAE: {total_abs / n_pts:.4f}")
#     logging.info(f"MSE: {total_sq  / n_pts:.4f}")
#
#     # — sum‐level MAE/MSE
#     abs_s, sq_s = 0.0, 0.0
#     for ts, fc in zip(targets, forecasts):
#          ts_df = pd.DataFrame(
#             ts['target'].T,
#             index=pd.date_range(start=ts['start'], periods=ts['target'].shape[1], freq=meta.freq)
#         )
#          yt = ts_df.loc[fc.index].sum(axis=1).values  # shape (H,)
#          yp = fc.quantile(0.5).sum(axis=1).values
#          e  = yt - yp
#          abs_s += np.abs(e).sum()
#          sq_s  += (e**2).sum()
#     denom = len(forecasts) * meta.prediction_length # Denom is n_windows * horizon
#     logging.info(f"MAE-Sum: {abs_s/denom:.4f}")
#     logging.info(f"MSE-Sum: {sq_s/denom:.4f}")

# -------------------------------------------------------------------
# Main Workflow
# -------------------------------------------------------------------
def main(args):
    # --- Set Random Seeds ---
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # for multi-GPU
        # Using deterministic algorithms can impact performance, enable if needed
        # torch.use_deterministic_algorithms(True)
        # Ensure deterministic behavior for CuDNN if possible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False # Must be False for determinism
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s") # Setup logging early
    logging.info(f"Set random seed to {seed}")
    # --- End Set Random Seeds ---

    # --- WANDB Initialization ---
    try:
        run = wandb.init(
            project=args.wandb_project,
            # entity=args.wandb_entity,
            name=args.run_name,
            config=vars(args) # Log all command line arguments
        )
        # Log seed explicitly in config
        wandb.config.update({"effective_seed": seed})
        logging.info(f"Wandb run initialized: {run.url}")
    except Exception as e:
         logging.error(f"Failed to initialize WandB: {e}. Proceeding without logging.")
         run = None # Set run to None if init fails
    # --- End WANDB Initialization ---

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    if run: wandb.config.update({"device": str(device)})

    try: # Wrap main logic in try/finally for wandb.finish()

        # --- Calculate lags_seq (needed early) ---
        lags_seq  = lags_for_fourier_time_features_from_frequency(args.freq)

        # --- Build custom splits ---
        csv_file = os.path.join(args.root_path, args.data_path)
        try:
            train_ds, val_ds, test_ds, max_dim, max_lags, split_info = build_split(
                csv_file, args.freq, args.seq_len, args.pred_len, lags_seq
            )
        except FileNotFoundError:
             logging.error(f"Data file not found at {csv_file}. Exiting.")
             if run: run.finish(exit_code=1)
             return
        except Exception as e:
            logging.error(f"Error during data loading/splitting: {e}", exc_info=True)
            if run: run.finish(exit_code=1)
            return

        # logging.info(f"Num train records (should be 1): {len(train_ds)}")
        # logging.info(f"Num val   records (should be 1): {len(val_ds)}")
        # logging.info(f"Num test  records (should be 1): {len(test_ds)}")

        # --- Synthesize metadata ---
        class _Meta:
            freq = args.freq
            prediction_length = args.pred_len
            # Handle case where max_dim might be 0 if data loading failed or was empty
            feat_static_cat = [type("C", (), {"cardinality": [max_dim]})()] if max_dim > 0 else []
        meta = _Meta()
        logging.info(f"Using freq={meta.freq}, prediction_length={meta.prediction_length}, D={max_dim}")
        if max_dim <= 0:
            logging.error("Max dimension (D) is zero or negative. Cannot proceed.")
            if run: run.finish(exit_code=1)
            return

        # --- Compute RNN input_size ---
        time_feats = fourier_time_features_from_frequency(meta.freq)
        dummy_idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01")], freq=meta.freq)
        time_dim  = sum(feat(dummy_idx).shape[0] for feat in time_feats)
        lag_dim   = len(lags_seq) * max_dim
        # Get embedding_dimension from estimator args or use default
        # Need to decide where this comes from - let's add to argparse or use a fixed value
        embed_dim = args.embedding_dimension # Make sure this arg exists!
        embed_dim_total = embed_dim * max_dim
        input_size = lag_dim + embed_dim_total + time_dim
        logging.info(
            f"input_size = {lag_dim} (lags) + "
            f"{embed_dim_total} (embed) + "
            f"{time_dim} (time) = {input_size}"
        )

        ############

        if run: wandb.config.update({"calculated_input_size": input_size})

        # --- Define the Sampler INSTANCES ---
        train_sampler_instance = SlidingWindowSampler(
            past_length=args.seq_len, future_length=args.pred_len,
            max_lags=max_lags, start_idx=split_info["train"]["start_offset"],
        )
        validation_sampler_instance = SlidingWindowSampler(
            past_length=args.seq_len, future_length=args.pred_len,
            max_lags=max_lags, start_idx=split_info["val"]["start_offset"],
        )
        test_sampler = SlidingWindowSampler( # Defined here for sample count calc
            past_length=args.seq_len, future_length=args.pred_len,
            max_lags=max_lags, start_idx=split_info["test"]["start_offset"],
        )

        # --- Calculate Sample Counts & Log ---
        print("\n--- Calculating Number of Samples per Split ---")
        num_train_samples = 0; num_val_samples = 0; num_test_samples = 0
        try:
            train_target_array = next(iter(train_ds))['target']
            val_target_array = next(iter(val_ds))['target']
            test_target_array = next(iter(test_ds))['target']

            train_indices = train_sampler_instance(train_target_array)
            val_indices = validation_sampler_instance(val_target_array)
            test_indices = test_sampler(test_target_array)

            num_train_samples = len(train_indices)
            num_val_samples = len(val_indices)
            num_test_samples = len(test_indices)

            logging.info(f"Calculated number of TRAIN samples (windows): {num_train_samples}")
            logging.info(f"Calculated number of VALIDATION samples (windows): {num_val_samples}")
            logging.info(f"Calculated number of TEST samples (windows): {num_test_samples}")
            # ---> Log to wandb config <---
            if run: wandb.config.update({
                "num_train_samples": num_train_samples,
                "num_val_samples": num_val_samples,
                "num_test_samples": num_test_samples,
            })
        except Exception as e:
            logging.error(f"An error occurred during sample count calculation: {e}", exc_info=True)
        print("--- End Sample Calculation ---\n")

        # --- Calculate num_batches_per_epoch (using train samples) ---
        if num_train_samples > 0:
            num_batches_to_use = num_train_samples // args.batch_size
            if num_train_samples % args.batch_size != 0:
                num_batches_to_use += 1
            logging.info(f"Calculated num_batches_per_epoch based on samples: {num_batches_to_use}")
        else:
            logging.error("No training samples generated based on sampler. Cannot train.")
            if run: run.finish(exit_code=1)
            return
        if run: wandb.config.update({"num_batches_per_epoch": num_batches_to_use})

        # --- Initialize Trainer ---
        trainer = Trainer(
                device=device, epochs=args.epochs, learning_rate=args.lr,
                num_batches_per_epoch=num_batches_to_use, batch_size=args.batch_size,
                # Add other Trainer args if needed (e.g., learning rate scheduler)
            )

        # --- Initialize Estimator ---
        estimator = TimeGradEstimator(
                target_dim=max_dim,
                prediction_length=meta.prediction_length,
                context_length=args.seq_len,
                cell_type=args.cell_type,
                input_size=input_size,
                freq=meta.freq,
                loss_type=args.loss,
                scaling=args.scaling,
                diff_steps=args.diff_steps,
                beta_schedule=args.beta_schedule,
                beta_end=args.beta_end,
                lags_seq=lags_seq,
                # Add other relevant TimeGradEstimator args here if needed
                trainer=trainer
            )

        #      target_dim=max_dim, prediction_length=meta.prediction_length,
        #      context_length=args.seq_len, cell_type=args.cell_type,
        #      input_size=input_size, freq=meta.freq, loss_type=args.loss,
        #      scaling=args.scaling, diff_steps=args.diff_steps,
        #      beta_schedule=args.beta_schedule, beta_end=args.beta_end,
        #      lags_seq=lags_seq, num_parallel_samples=args.num_samples,
        #      embedding_dimension=args.embedding_dimension, # Pass embedding dim
        #      # Pass other network params if defined in args
        #      num_layers=args.num_layers,
        #      num_cells=args.num_cells,
        #      dropout_rate=args.dropout_rate,
        #      # Pass diffusion arch params if defined in args
        #      residual_layers=args.residual_layers,
        #      residual_channels=args.residual_channels,
        #      dilation_cycle_length=args.dilation_cycle_length,
        #      trainer=trainer
        # )




        # --- Assign Train/Val Samplers to Estimator ---
        estimator.train_sampler = train_sampler_instance
        estimator.validation_sampler = validation_sampler_instance

        # --- Train ---
        logging.info("Starting training…")
        # Log config again before training, allowing changes
        if run: wandb.config.update(vars(args), allow_val_change=True)
        predictor = estimator.train(train_ds, validation_data=val_ds, num_workers=args.num_workers)
        logging.info("Training finished.")
        # NOTE: Cannot easily log per-epoch loss without Trainer modification


        # --- Prepare for Prediction ---
        transformation = estimator.create_transformation()
        # test_sampler instance already created above

        model_history_length = args.seq_len + max_lags
        logging.info(f"Configuring test InstanceSplitter with past_length={model_history_length}")

        # Create the test splitter HERE
        test_splitter = InstanceSplitter(
                 target_field=FieldName.TARGET, is_pad_field=FieldName.IS_PAD,
                 start_field=FieldName.START, forecast_start_field=FieldName.FORECAST_START,
                 instance_sampler=test_sampler, past_length=model_history_length,
                 future_length=args.pred_len,
                 time_series_fields=[FieldName.FEAT_TIME, FieldName.OBSERVED_VALUES],
             ) + (
                 RenameFields({
                     f"past_{FieldName.TARGET}": f"past_{FieldName.TARGET}_cdf",
                     f"future_{FieldName.TARGET}": f"future_{FieldName.TARGET}_cdf",
                 })
             )

        prediction_transformation = transformation + test_splitter

        # Recreate predictor
        trained_net = predictor.prediction_net
        num_model_params = sum(p.numel() for p in trained_net.parameters() if p.requires_grad)
        logging.info(f"Number of trainable model parameters: {num_model_params}")
        if run: wandb.config.update({"num_model_parameters": num_model_params})

        input_names = get_module_forward_input_names(trained_net)
        predictor = PyTorchPredictor(
            input_transform=prediction_transformation, input_names=input_names,
            prediction_net=trained_net, batch_size=args.batch_size, # Use train batch size for prediction
            prediction_length=args.pred_len, device=device,
        )

        # --- Forecast & Evaluate on test_ds ---
        logging.info("Generating forecasts using custom test pipeline...")
        N_TEST_WINDOWS = args.num_test_windows if hasattr(args, 'num_test_windows') and args.num_test_windows is not None else num_test_samples # Default to all
        if N_TEST_WINDOWS <= 0: N_TEST_WINDOWS = num_test_samples # Handle zero/negative case
        if N_TEST_WINDOWS < num_test_samples and num_test_samples > 0:
             logging.warning(f"Processing only first {N_TEST_WINDOWS} test windows!")
             dataset_to_predict = islice(test_ds, N_TEST_WINDOWS)
        elif num_test_samples > 0:
             dataset_to_predict = test_ds # Use the full test dataset if num_test_samples > 0
             N_TEST_WINDOWS = num_test_samples # Use actual number if processing all
        else:
             logging.warning("No test samples generated based on sampler. Skipping prediction & evaluation.")
             dataset_to_predict = [] # Empty iterable
             N_TEST_WINDOWS = 0

        forecasts = []
        targets = []
        if N_TEST_WINDOWS > 0:
            forecast_it, ts_it = make_evaluation_predictions(
                dataset=dataset_to_predict,
                predictor=predictor,
                num_samples=args.num_samples
            )
            print("Collecting forecasts (this may take a long time)...")
            try:
                 forecasts = list(forecast_it)
                 targets   = list(ts_it)
                 print("... Forecast collection finished.")
            except Exception as e:
                 logging.error(f"Error during forecast collection: {e}", exc_info=True)
                 if run: run.finish(exit_code=1) # Mark run as failed
                 return # Stop execution

        logging.info(f"Generated {len(forecasts)} forecasts.")
        if not forecasts and N_TEST_WINDOWS > 0:
            logging.error("No forecasts were generated despite having test windows. Check sampler/predictor logic.")
            # No metrics or plot if no forecasts
        elif forecasts: # Only proceed if forecasts list is not empty
             # --- Log Plot to WANDB ---
            logging.info("Generating and logging forecast plot...")
            try:
                matplotlib.use('Agg') # Use non-interactive backend

                # Prepare target df for plotting
                target_df = pd.DataFrame(
                    targets[0]['target'].T,
                    index=pd.date_range(
                        start=targets[0]['start'],
                        periods=targets[0]['target'].shape[1],
                        freq=meta.freq
                    )
                )
                first_forecast_start_date = forecasts[0].start_date
                first_forecast_end_date = forecasts[0].end_date
                # Define plot range (adjust context as needed)
                plot_start = first_forecast_start_date - pd.Timedelta(hours=args.seq_len)
                plot_end = first_forecast_end_date
                plot_target_segment = target_df[plot_start:plot_end]

                # Create a figure and axes for plot_forecast
                n_plots = min(16, max_dim) # Plot max 16 series
                nrows = math.ceil(math.sqrt(n_plots))
                ncols = math.ceil(n_plots / nrows)
                fig, axes_arr = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 4), sharex=True)
                fig = plot_forecast( # Call function which returns fig
                    target=plot_target_segment, # Use consistent segment
                    forecast=forecasts[0],
                    prediction_length=meta.prediction_length,
                    intervals=args.intervals,
                    rows=nrows, cols=ncols, # Pass calculated layout
                    fig=fig, # Pass figure
                    axes=axes_arr.ravel() # Pass flattened axes
                )
                if run: wandb.log({"forecast_example_plot": wandb.Image(fig)})
                plt.close(fig) # Close the figure
                logging.info("Forecast plot logged to W&B.")
            except Exception as e:
                logging.error(f"Failed to generate or log plot: {e}", exc_info=True)


            # --- Log Evaluation Metrics to WANDB ---
            logging.info("Calculating and logging evaluation metrics...")
            evaluator = MultivariateEvaluator(
                quantiles=(np.arange(20) / 20.0)[1:], target_agg_funcs={"sum": np.sum}
            )
            try:
                 # Make sure num_series matches the number of forecasts actually generated
                 agg_metrics, item_metrics = evaluator(targets, forecasts, num_series=len(forecasts))

                 wandb_metrics = {}
                 logging.info("--- Evaluation Metrics (Test Set) ---")
                 test_metric_keys = ["mean_wQuantileLoss", "ND", "NRMSE", "m_sum_mean_wQuantileLoss", "m_sum_ND", "m_sum_NRMSE"]
                 for k in test_metric_keys:
                     value = agg_metrics.get(k, float('nan'))
                     logging.info(f"{k}: {value:.4f}")
                     wandb_metrics[f"test_{k}"] = value # Add prefix

                 # Calculate and Log MAE/MSE
                 try:
                     total_abs, total_sq, n_pts = 0.0, 0.0, 0
                     for ts, fc in zip(targets, forecasts):
                         ts_df = pd.DataFrame(
                             ts['target'].T,
                             index=pd.date_range(start=ts['start'], periods=ts['target'].shape[1], freq=meta.freq)
                         )
                         common_index = fc.index
                         y_true = ts_df.loc[common_index].values
                         y_pred = fc.quantile(0.5).values # Median forecast
                         valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
                         if np.any(valid_mask):
                             err = y_true[valid_mask] - y_pred[valid_mask]
                             total_abs += np.abs(err).sum()
                             total_sq  += (err**2).sum()
                             n_pts    += err.size

                     mae = total_abs / n_pts if n_pts > 0 else float('nan')
                     mse = total_sq  / n_pts if n_pts > 0 else float('nan')
                     logging.info(f"MAE: {mae:.4f}")
                     logging.info(f"MSE: {mse:.4f}")
                     wandb_metrics["test_MAE"] = mae
                     wandb_metrics["test_MSE"] = mse

                     # Sum‐level MAE/MSE
                     abs_s, sq_s, n_steps = 0.0, 0.0, 0
                     for ts, fc in zip(targets, forecasts):
                          ts_df = pd.DataFrame(
                              ts['target'].T,
                              index=pd.date_range(start=ts['start'], periods=ts['target'].shape[1], freq=meta.freq)
                          )
                          common_index = fc.index
                          yt = ts_df.loc[common_index].sum(axis=1).values
                          yp = fc.quantile(0.5).sum(axis=1).values
                          valid_mask = ~np.isnan(yt) & ~np.isnan(yp)
                          if np.any(valid_mask):
                              e  = yt[valid_mask] - yp[valid_mask]
                              abs_s += np.abs(e).sum()
                              sq_s  += (e**2).sum()
                              n_steps += len(e)

                     mae_sum = abs_s / n_steps if n_steps > 0 else float('nan')
                     mse_sum = sq_s / n_steps if n_steps > 0 else float('nan')
                     logging.info(f"MAE-Sum: {mae_sum:.4f}")
                     logging.info(f"MSE-Sum: {mse_sum:.4f}")
                     wandb_metrics["test_MAE_sum"] = mae_sum
                     wandb_metrics["test_MSE_sum"] = mse_sum

                 except Exception as e:
                     logging.error(f"Error calculating MAE/MSE: {e}", exc_info=True)

                 # Log all collected metrics to W&B
                 if run: wandb.log(wandb_metrics)
                 logging.info("Evaluation metrics logged to W&B.")

            except Exception as e:
                logging.error(f"Error during evaluation: {e}", exc_info=True)
        else:
            logging.info("Skipping evaluation and metric logging as no forecasts were generated.")

    finally:
        # --- Finish WANDB Run ---
        if run: # Check if init was successful
            # Ensure run finishes even if errors occurred mid-script
            exit_code = 0 # Assume success unless error happened
            # Potentially check for specific error flags if needed
            run.finish(exit_code=exit_code)
            logging.info("Wandb run finished.")
        # --- End Finish WANDB Run ---



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train & evaluate TimeGrad on Electricity CSV (tslib style)"
    )
    # --- Args for tslib style data handling ---
    parser.add_argument("--root_path", type=str, default="/home/wma79/timegrad/pytorch-ts-master/tslib_data/")
    parser.add_argument("--data_path", type=str, default="./electricity/electricity.csv")

    #parser.add_argument("--root_path", type=str, default="./data", help="Folder containing the CSV") # Adjust default path
    # parser.add_argument("--data_path", type=str, default="electricity.csv", help="CSV file name") # Adjust default path
    parser.add_argument("--freq",      type=str, default="H", help="Pandas freq string")
    parser.add_argument("--seq_len",   type=int, default=96, help="Model history length (past_length)")
    # label_len is not directly used by GluonTS model structure, only for windowing start point in tslib
    parser.add_argument("--pred_len",  type=int, default=96, help="Model forecast horizon (future_length)")

    # --- Original TimeGrad args ---
    parser.add_argument("--cell_type",    type=str, default="GRU", choices=["GRU", "LSTM"])
    parser.add_argument("--loss",         type=str, default="l2")
    parser.add_argument("--scaling",      type=bool, default=True) # Note: argparse bool handling can be tricky, consider action='store_true'
    parser.add_argument("--diff_steps",   type=int, default=100)
    parser.add_argument("--beta_schedule",type=str, default="linear")
    parser.add_argument("--beta_end",     type=float, default=0.1)
    parser.add_argument("--epochs",       type=int, default=100) # Reduce for quick testing
    parser.add_argument("--lr",           type=float, default=1e-3)
    # parser.add_argument("--batches_per_epoch", type=int, default=50) # Reduce for quick testing
    parser.add_argument("--batch_size",   type=int, default=64)
    parser.add_argument("--num_workers",  type=int, default=8)
    parser.add_argument("--num_samples",  type=int, default=100)
    parser.add_argument('--embedding_dimension', type=int, default=1, help='Dimension for target embedding') # Added estimator arg


    parser.add_argument("--intervals",    type=float, nargs="+", default=[50.0, 90.0])
    parser.add_argument("--output_plot",  type=str, default="forecast_plot.png") # Save plot by default

    # --- WANDB Args ---
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--wandb_project', type=str, default="TimeGrad-TSLib-Style", help='WandB project name')
    # parser.add_argument('--wandb_entity', type=str, default=None, help='WandB entity (username or team)')
    parser.add_argument('--run_name', type=str, default='timesgrad', help='Specific name for this W&B run (optional)')


    args = parser.parse_args()

    # Fix boolean arg parsing if needed:
    # e.g., parser.add_argument('--scaling', dest='scaling', action='store_true')
    #       parser.add_argument('--no-scaling', dest='scaling', action='store_false')
    #       parser.set_defaults(scaling=True)

    main(args)
