# import numpy as np
# import matplotlib
# matplotlib.use('Agg')

# import matplotlib.pyplot as plt
# import wandb
# from io import BytesIO

# import math
# import torch
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import matplotlib.pyplot as plt
# # import jax
# # import jax.numpy as jnp
# # from flax import linen as nn
# # import torchvision
# from matplotlib.backends.backend_agg import FigureCanvasAgg
# from matplotlib.figure import Figure
# import numpy as np
# from sklearn.decomposition import PCA


# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from typing import Type, Dict
from pathlib import Path
from argparse import ArgumentParser, ArgumentTypeError
from functools import partial
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import torch
from torch.utils.data import Dataset
from pandas.tseries.frequencies import to_offset

from gluonts.core.component import validated
from gluonts.dataset import DataEntry
from gluonts.dataset.field_names import FieldName
from gluonts.dataset.split import split
from gluonts.dataset.util import period_index
from gluonts.transform import (
    Chain,
    RemoveFields,
    SetField,
    AsNumpyArray,
    AddObservedValuesIndicator,
    AddTimeFeatures,
    AddAgeFeature,
    VstackFeatures,
    MapTransformation,
    ExpectedNumInstanceSampler,
    InstanceSplitter,
    TestSplitSampler,
    ValidationSplitSampler,
)
from gluonts.model.forecast import SampleForecast

import wandb
from tqdm.auto import tqdm

from tokenization.Bubble import BubbleDecompositionTokenization
from tokenization.Flourier import FourierTransform
from tokenization.concat_tokens import ConcatMultiRepresentations
from tokenization.DTW import DTWTokenization
from tokenization.Wavelet import WaveletTransform
import numpy as np

sns.set(
    style="white",
    font_scale=1.1,
    rc={"figure.dpi": 125, "lines.linewidth": 2.5, "axes.linewidth": 1.5},
)


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    #t = t.to(a.device)  # Ensure t is on the same device as a
    out = a.gather(-1, t.cpu())
    # out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def filter_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in select}





def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = (
        torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    )
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.1
    return torch.linspace(beta_start, beta_end, timesteps)


def plot_train_stats(df: pd.DataFrame, y_keys=None, skip_first_epoch=True):
    if skip_first_epoch:
        df = df.iloc[1:, :]
    if y_keys is None:
        y_keys = ["train_loss", "valid_loss"]

    fix, ax = plt.subplots(1, 1, figsize=(6.5, 4))
    for y_key in y_keys:
        sns.lineplot(
            ax=ax,
            data=df,
            x="epochs",
            y=y_key,
            label=y_key.replace("_", " ").capitalize(),
        )
    ax.legend()
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    plt.show()


def get_lags_for_freq(freq_str: str):
    offset = to_offset(freq_str)
    if offset.n > 1:
        raise NotImplementedError(
            "Lags for freq multiple > 1 are not implemented yet."
        )
    if offset.name == "h" or offset.name == "H":
        lags_seq = [24 * i for i in [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]]
    elif offset.name == "D" or offset.name == "B":
        # TODO: Fix lags for B
        lags_seq = [30 * i for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]
    else:
        raise NotImplementedError(
            f"Lags for {freq_str} are not implemented yet."
        )
    return lags_seq

def create_transforms(
    num_feat_dynamic_real,
    num_feat_static_cat,
    num_feat_static_real,
    time_features,
    prediction_length,
):
    remove_field_names = []
    if num_feat_static_real == 0:
        remove_field_names.append(FieldName.FEAT_STATIC_REAL)
    if num_feat_dynamic_real == 0:
        remove_field_names.append(FieldName.FEAT_DYNAMIC_REAL)

    return Chain(
        [RemoveFields(field_names=remove_field_names)]
        + (
            [SetField(output_field=FieldName.FEAT_STATIC_CAT, value=[0])]
            if not num_feat_static_cat > 0
            else []
        )
        + (
            [SetField(output_field=FieldName.FEAT_STATIC_REAL, value=[0.0])]
            if not num_feat_static_real > 0
            else []
        )
        + [
            AsNumpyArray(
                field=FieldName.FEAT_STATIC_CAT,
                expected_ndim=1,
                dtype=int,
            ),
            AsNumpyArray(
                field=FieldName.FEAT_STATIC_REAL,
                expected_ndim=1,
            ),
            AsNumpyArray(
                field=FieldName.TARGET,
                expected_ndim=1,
            ),
            AddObservedValuesIndicator(
                target_field=FieldName.TARGET,
                output_field=FieldName.OBSERVED_VALUES,
            ),
            AddTimeFeatures(
                start_field=FieldName.START,
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_TIME,
                time_features=time_features,
                pred_length=prediction_length,
            ),
            AddAgeFeature(
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_AGE,
                pred_length=prediction_length,
                log_scale=True,
            ),
            AddMeanAndStdFeature(
                target_field=FieldName.TARGET,
                output_field="stats",
            ),
            VstackFeatures(
                output_field=FieldName.FEAT_TIME,
                input_fields=[FieldName.FEAT_TIME, FieldName.FEAT_AGE]
                + (
                    [FieldName.FEAT_DYNAMIC_REAL]
                    if num_feat_dynamic_real > 0
                    else []
                ),
            ),
        ]
    )

def create_transforms_multifeatures(
    num_feat_dynamic_real,
    num_feat_static_cat,
    num_feat_static_real,
    time_features,
    prediction_length,

):
    remove_field_names = []
    if num_feat_static_real == 0:
        remove_field_names.append(FieldName.FEAT_STATIC_REAL)
    if num_feat_dynamic_real == 0:
        remove_field_names.append(FieldName.FEAT_DYNAMIC_REAL)

    base_transforms = [
        RemoveFields(field_names=remove_field_names),
    ] + (
        [SetField(output_field=FieldName.FEAT_STATIC_CAT, value=[0])] 
        if not num_feat_static_cat > 0 
        else []
    ) + (
        [SetField(output_field=FieldName.FEAT_STATIC_REAL, value=[0.0])] 
        if not num_feat_static_real > 0
        else []
    ) + [
        AsNumpyArray(
            field=FieldName.FEAT_STATIC_CAT,
            expected_ndim=1,
            dtype=int,
        ),
        AsNumpyArray(
            field=FieldName.FEAT_STATIC_REAL,
            expected_ndim=1,
        ),
        AsNumpyArray(
            field=FieldName.TARGET,
            expected_ndim=1,
        ),
        AddObservedValuesIndicator(
            target_field=FieldName.TARGET,
            output_field=FieldName.OBSERVED_VALUES,
        ),
        AddTimeFeatures(
            start_field=FieldName.START,
            target_field=FieldName.TARGET,
            output_field=FieldName.FEAT_TIME,
            time_features=time_features,
            pred_length=prediction_length,
        ),
        AddAgeFeature(
            target_field=FieldName.TARGET,
            output_field=FieldName.FEAT_AGE,
            pred_length=prediction_length,
            log_scale=True,
        ),
        AddMeanAndStdFeature(
            target_field=FieldName.TARGET,
            output_field="stats",
        ),
        VstackFeatures(
            output_field=FieldName.FEAT_TIME,
            input_fields=[FieldName.FEAT_TIME, FieldName.FEAT_AGE]
            + ([FieldName.FEAT_DYNAMIC_REAL] if num_feat_dynamic_real > 0 else [])
        ),
    ]


    multi_rep_transforms =[
        BubbleDecompositionTokenization(
            window_size=5,
            p=2,
            max_bubbles=9,
            energy_threshold=0.01,
        ),
        FourierTransform(
            top_k = 5,
        ),
        # DTWTokenization(
        #     num_segments=5,
        #     pred_length=prediction_length,
        # ),
        WaveletTransform(
            wavelet_name="db1",            
            level=1,
        ),
        ]
     
    return Chain(base_transforms + multi_rep_transforms)


def create_splitter(past_length: int, future_length: int, mode: str = "train"):
    if mode == "train":
        instance_sampler = ExpectedNumInstanceSampler(
            num_instances=1,
            min_past=past_length,
            min_future=future_length,
        )
    elif mode == "val":
        instance_sampler = ValidationSplitSampler(min_future=future_length)
    elif mode == "test":
        instance_sampler = TestSplitSampler()

    splitter = InstanceSplitter(
        target_field=FieldName.TARGET,
        is_pad_field=FieldName.IS_PAD,
        start_field=FieldName.START,
        forecast_start_field=FieldName.FORECAST_START,
        instance_sampler=instance_sampler,
        past_length=past_length,
        future_length=future_length,
        time_series_fields=[FieldName.FEAT_TIME, FieldName.OBSERVED_VALUES],
    )
    return splitter


def get_next_file_num(
    base_fname: str,
    base_dir: Path,
    file_type: str = "yaml",
    separator: str = "-",
):
    """Gets the next available file number in a directory.
    e.g., if `base_fname="results"` and `base_dir` has
    files ["results-0.yaml", "results-1.yaml"],
    this function returns 2.

    Parameters
    ----------
    base_fname
        Base name of the file.
    base_dir
        Base directory where files are located.

    Returns
    -------
        Next available file number
    """
    if file_type == "":
        # Directory
        items = filter(
            lambda x: x.is_dir() and x.name.startswith(base_fname),
            base_dir.glob("*"),
        )
    else:
        # File
        items = filter(
            lambda x: x.name.startswith(base_fname),
            base_dir.glob(f"*.{file_type}"),
        )
    run_nums = list(
        map(lambda x: int(x.stem.replace(base_fname + separator, "")), items)
    ) + [-1]

    return max(run_nums) + 1


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ArgumentTypeError("Boolean value expected.")


def add_config_to_argparser(config: Dict, parser: ArgumentParser):
    for k, v in config.items():
        sanitized_key = re.sub(r"[^\w\-]", "", k).replace("-", "_")
        val_type = type(v)
        if val_type not in {int, float, str, bool}:
            print(f"WARNING: Skipping key {k}!")
            continue
        if val_type == bool:
            parser.add_argument(f"--{sanitized_key}", type=str2bool, default=v)
        else:
            parser.add_argument(f"--{sanitized_key}", type=val_type, default=v)
    return parser


class AddMeanAndStdFeature(MapTransformation):
    @validated()
    def __init__(
        self,
        target_field: str,
        output_field: str,
        dtype: Type = np.float32,
    ) -> None:
        self.target_field = target_field
        self.feature_name = output_field
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        data[self.feature_name] = np.array(
            [data[self.target_field].mean(), data[self.target_field].std()]
        )

        return data


class ScaleAndAddMeanFeature(MapTransformation):
    def __init__(
        self, target_field: str, output_field: str, prediction_length: int
    ) -> None:
        """Scale the time series using mean scaler and
        add the scale to `output_field`.

        Parameters
        ----------
        target_field
            Key for target time series
        output_field
            Key for the mean feature
        prediction_length
            prediction length, only the time series before the
            last `prediction_length` timesteps is used for
            scale computation
        """
        self.target_field = target_field
        self.feature_name = output_field
        self.prediction_length = prediction_length

    def map_transform(self, data, is_train: bool):
        scale = np.mean(
            np.abs(data[self.target_field][..., : -self.prediction_length]),
            axis=-1,
            keepdims=True,
        )
        scale = np.maximum(scale, 1e-7)
        scaled_target = data[self.target_field] / scale
        data[self.target_field] = scaled_target
        data[self.feature_name] = scale

        return data


class ScaleAndAddMinMaxFeature(MapTransformation):
    def __init__(
        self, target_field: str, output_field: str, prediction_length: int
    ) -> None:
        """Scale the time series using min-max scaler and
        add the scale to `output_field`.

        Parameters
        ----------
        target_field
            Key for target time series
        output_field
            Key for the min-max feature
        prediction_length
            prediction length, only the time series before the
            last `prediction_length` timesteps is used for
            scale computation
        """
        self.target_field = target_field
        self.feature_name = output_field
        self.prediction_length = prediction_length

    def map_transform(self, data, is_train: bool):
        full_seq = data[self.target_field][..., : -self.prediction_length]
        min_val = np.min(full_seq, axis=-1, keepdims=True)
        max_val = np.max(full_seq, axis=-1, keepdims=True)
        loc = min_val
        scale = np.maximum(max_val - min_val, 1e-7)
        scaled_target = (full_seq - loc) / scale
        data[self.target_field] = scaled_target
        data[self.feature_name] = (loc, scale)

        return data


def descale(data, scale, scaling_type):
    if scaling_type == "mean":
        return data * scale
    elif scaling_type == "min-max":
        loc, scale = scale
        return data * scale + loc
    else:
        raise ValueError(f"Unknown scaling type: {scaling_type}")


def predict_and_descale(predictor, dataset, num_samples, scaling_type):
    """Generates forecasts using the predictor on the test
    dataset and then scales them back to the original space
    using the scale feature from `ScaleAndAddMeanFeature`
    or `ScaleAndAddMinMaxFeature` transformation.

    Parameters
    ----------
    predictor
        GluonTS predictor
    dataset
        Test dataset
    num_samples
        Number of forecast samples
    scaling_type
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Yields
    ------
        SampleForecast objects

    Raises
    ------
    ValueError
        If the predictor generates Forecast objects other than SampleForecast
    """
    forecasts = predictor.predict(dataset, num_samples=num_samples)
    for input_ts, fcst in zip(dataset, forecasts):
        scale = input_ts["scale"]
        if isinstance(fcst, SampleForecast):
            fcst.samples = descale(
                fcst.samples, scale, scaling_type=scaling_type
            )
        #     fcst.input_metadata = {
        #         "input_ts": descale(
        #         input_ts.samples, scale, scaling_type=scaling_type
        #     ),
        #     "item_id": input_ts.get("item_id", None),
        #     "start": input_ts.get("start", None),
        #     "scale": scale
        # }
        else:
            raise ValueError("Only SampleForecast objects supported!")
        yield fcst


def to_dataframe_and_descale(input_label, scaling_type) -> pd.DataFrame:
    """Glues together "input" and "label" time series and scales
    the back using the scale feature from transformation.

    Parameters
    ----------
    input_label
        Input-Label pair generated from the test template
    scaling_type
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Returns
    -------
        A DataFrame containing the time series
    """
    start = input_label[0][FieldName.START]
    scale = input_label[0]["scale"]
    targets = [entry[FieldName.TARGET] for entry in input_label]
    full_target = np.concatenate(targets, axis=-1)
    full_target = descale(full_target, scale, scaling_type=scaling_type)
    index = period_index(
        {FieldName.START: start, FieldName.TARGET: full_target}
    )
    return pd.DataFrame(full_target.transpose(), index=index)


def make_evaluation_predictions_with_scaling(
    dataset, predictor, num_samples: int = 100, scaling_type="mean"
):
    """A customized version of `make_evaluation_predictions` utility
    that first scales the test time series, generates the forecast and
    the scales it back to the original space.

    Parameters
    ----------
    dataset
        Test dataset
    predictor
        GluonTS predictor
    num_samples, optional
        Number of test samples, by default 100
    scaling_type, optional
        Scaling type should be one of {"mean", "min-max"}
        Min-max scaling is used in TimeGAN, defaults to "mean"

    Returns
    -------
        A tuple of forecast and time series iterators
    """
    window_length = predictor.prediction_length + predictor.lead_time
    _, test_template = split(dataset, offset=-window_length)
    test_data = test_template.generate_instances(window_length)
    input_test_data = list(test_data.input)

    return (
        predict_and_descale(
            predictor,
            input_test_data,
            num_samples=num_samples,
            scaling_type=scaling_type,
        ),
        map(
            partial(to_dataframe_and_descale, scaling_type=scaling_type),
            test_data,
        ),
    )


class PairDataset(Dataset):
    def __init__(self, x, y) -> None:
        super().__init__()
        assert x.shape[0] == y.shape[0]
        self.x = x
        self.y = y

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return self.x.shape[0]


class GluonTSNumpyDataset:
    """GluonTS dataset from a numpy array.

    Parameters
    ----------
    data
        Numpy array of samples with shape [N, T].
    start_date, optional
        Dummy start date field, by default pd.Period("2023", "H")
    """

    def __init__(
        self, data: np.ndarray, start_date: pd.Period = pd.Period("2023", "h")
    ):
        self.data = data
        self.start_date = start_date

    def __iter__(self):
        for ts in self.data:
            item = {"target": ts, "start": self.start_date}
            yield item

    def __len__(self):
        return len(self.data)


class MaskInput(MapTransformation):
    @validated()
    def __init__(
        self,
        target_field: str,
        observed_field: str,
        context_length: int,
        missing_scenario: str,
        missing_values: int,
        dtype: Type = np.float32,
    ) -> None:
        # FIXME: Remove hardcoding of fields
        self.target_field = target_field
        self.observed_field = observed_field
        self.context_length = context_length
        self.missing_scenario = missing_scenario
        self.missing_values = missing_values
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        data = deepcopy(data)
        data["orig_past_target"] = data["past_target"].copy()
        if self.missing_scenario == "BM-E" and self.missing_values > 0:
            data["past_target"][-self.missing_values :] = 0
            data["past_observed_values"][-self.missing_values :] = 0
        elif self.missing_scenario == "BM-B" and self.missing_values > 0:
            data["past_target"][
                -self.context_length : -self.context_length
                + self.missing_values
            ] = 0
            data["past_observed_values"][
                -self.context_length : -self.context_length
                + self.missing_values
            ] = 0
        elif self.missing_scenario == "RM" and self.missing_values > 0:
            weights = torch.ones(self.context_length)
            missing_idxs = -self.context_length + torch.multinomial(
                weights, self.missing_values, replacement=False
            )
            data["past_target"][missing_idxs] = 0
            data["past_observed_values"][missing_idxs] = 0
        return data


class ConcatDataset:
    def __init__(self, test_pairs, axis=-1) -> None:
        self.test_pairs = test_pairs
        self.axis = axis

    def _concat(self, test_pairs):
        for t1, t2 in test_pairs:
            yield {
                "target": np.concatenate(
                    [t1["target"], t2["target"]], axis=self.axis
                ),
                "start": t1["start"],
            }

    def __iter__(self):
        yield from self._concat(self.test_pairs)


def torch_pad_nan(arr, left=0, right=0, dim=0):
    if left > 0:
        padshape = list(arr.shape)
        padshape[dim] = left
        arr = torch.cat((torch.full(padshape, np.nan), arr), dim=dim)
    if right > 0:
        padshape = list(arr.shape)
        padshape[dim] = right
        arr = torch.cat((arr, torch.full(padshape, np.nan)), dim=dim)
    return arr


# Function to get observed indices
def get_observed_indices(observed_tensor):
    """
    Get indices where the values are observed (1) or missing (0).

    Args:
        observed_tensor (torch.Tensor): The observed values tensor.

    Returns:
        dict: A dictionary with 'observed' and 'missing' indices.
    """
    observed_indices = (observed_tensor == 1).nonzero(as_tuple=True)
    missing_indices = (observed_tensor == 0).nonzero(as_tuple=True)
    return {
        "observed": observed_indices,
        "missing": missing_indices
    }

import json
def log_first_batch_info(data_loader, save_dir):
    """
    Log the information of the first batch's samples into a JSON file, limited to the first 3 samples.

    Args:
        data_loader: The dataloader providing the data.
        save_dir: Directory where the log file will be saved.
    """
    # Extract the first batch
    first_batch = next(iter(data_loader))
    
    # Prepare a dictionary to hold sample data
    batch_info = {}

    # Loop through the first 3 samples
    for i in range(3):  # Limit to first 3 samples
        sample_info = {}
        for key, value in first_batch.items():
            # Extract data for current sample
            if isinstance(value, torch.Tensor):  # Handle tensor data
                sample_info[key] = value[i].cpu().numpy().tolist()
            elif isinstance(value, list):  # Handle lists (e.g., forecast_start)
                sample_info[key] = str(value[i])
            else:  # Handle other types (e.g., scalar or Period)
                sample_info[key] = value[i]
        
        # Add sample info to the batch dictionary
        batch_info[f"Sample {i+1}"] = sample_info

    # Define log file path
    log_file_path = f"{save_dir}/first_batch_log.json"

    # Write the batch information to a JSON file
    with open(log_file_path, "w") as log_file:
        json.dump(batch_info, log_file, indent=4)

    print(f"First batch information logged at: {log_file_path}")
    



def plot_first(data_loader, wandb_logger,save_dir,name="Samples",past_length=None):
    # Assuming 'data_loader' is your dataloader, and the first sample can be extracted like this
    try:
        first_batch = next(iter(data_loader))
        #print('first batch key',[key for key in first_batch.keys()])
        # Extract relevant data
        past_target = first_batch["past_target"].cpu().numpy()
        future_target = first_batch["future_target"].cpu().numpy()
        forecast_start = first_batch["forecast_start"]
    except:
        #print('Not dataloader, try treat it as pandas')
        forecasts,past_target = data_loader[0], data_loader[1]
        first_batch_forecasts = list(forecasts)[0]
        future_target = first_batch_forecasts.samples
        #print('first_batch_forecasts',first_batch_forecasts)
        #print('first_batch_tss', len(past_target))
        forecast_start = [first_batch_forecasts.start_date for i in range(5)]
    #batch_size = past_target.shape[0]
    # Loop through each sample in the batch
    for i in range(1,5):
        # Extract for the i-th sample
        past_series = past_target[i].squeeze()
        future_series = future_target[i]
        forecast_start_time = forecast_start[i].to_timestamp()  # Convert Period to Timestamp
        if past_length is None:
            # Generate time indices
            past_length = len(past_series)
        future_length = len(future_series)
        past_time_index = pd.date_range(
            start=forecast_start_time - pd.Timedelta(hours=past_length),
            periods=past_length,
            freq="h"
        )
        future_time_index = pd.date_range(
            start=forecast_start_time,
            periods=future_length,
            freq="h"
        )

        # Combine past and future time series
        combined_time_index = past_time_index.append(future_time_index)
        combined_series = pd.concat([pd.Series(past_series), pd.Series(future_series)])

        # Plot the time series
        plt.figure(figsize=(12, 6))
        plt.plot(past_time_index, past_series, label="Past Target", color="blue")
        plt.plot(future_time_index, future_series, label="Future Target", color="orange")
        plt.axvline(x=forecast_start_time, color="red", linestyle="--", label="Forecast Start")
        plt.title(f"{name }{i+1}: Time Series (Past and Future Targets)")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.grid()

        # Save plot to a local file
        plot_path =  f"{save_dir}/{name}_{i+1}.png"
        plt.savefig(plot_path)
        plt.close()

        # Log the plot to WandB
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                f"{name }{i+1}: Time Series": wandb.Image(plot_path)
            })
        #print(f'{name} de future_length is', future_length)



def plot_past_and_predicted(
    past_targets: list,
    pred_targets: list,
    pred_forecasts: list,
    num_series_to_plot: int = 5,
    save_dir: str = "./",
    name: str = "past_and_predicted_comparison",
    wandb_logger=None
):
    """
    Plot past targets and predicted targets for comparison.

    Parameters
    ----------
    past_targets : list
        List of past target sequences.
    pred_targets : list
        List of predicted target sequences.
    num_series_to_plot : int
        Number of series to plot.
    save_dir : str
        Directory to save the plots.
    name : str
        Base name for the plot files.
    """
    for i in range(min(len(past_targets), num_series_to_plot)):
        past = pd.Series(past_targets[i], name="Past Target")
        pred = pd.Series(
            pred_targets[i],
            name="Predicted Target",
            index=range(len(past), len(past) + len(pred_targets[i])),
        )
        
        # Combine past and predicted for visualization
        combined_series = pd.concat([past, pred])

        # Plot
        plt.figure(figsize=(12, 6))
        plt.plot(combined_series, label="Combined Series")
        plt.axvline(len(past) - 1, color="red", linestyle="--", label="Prediction Start")
        plt.scatter(past.index, past, label="Past Target", color="blue", marker="o")
        plt.scatter(pred.index, pred, label="Predicted Target", color="blue", marker="x")
        plt.scatter(pred.index, pred_forecasts[i][0], label="Forecast line 1", color="green", marker="x")
        plt.scatter(pred.index, pred_forecasts[i][1], label="Forecast line 2", color="orange", marker="x")  # Fixed color
        plt.scatter(pred.index, pred_forecasts[i][2], label="Forecast line 3", color="red", marker="x")
        plt.title(f"Past and Predicted Targets for Series {i + 1}")
        plt.xlabel("Time Steps")
        plt.ylabel("Value")
        plt.legend()
        plt.grid()

        # Save plot
        plot_path = f"{save_dir}/{name}_series_{i + 1}.png"
        plt.savefig(plot_path)
        plt.close()

        print(f"Saved plot for series {i + 1} to {plot_path}")
        # Log the plot to WandB
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                f"{name }{i+1}: Time Series": wandb.Image(plot_path)
            })
# def collect_trajectory(env, policy, max_steps=256, render=False):
#     """Collect a trajectory using the given policy."""
#     # Reset the environment
#     state = env.reset()
#     trajectory = [state]
#     done = False
#     steps = 0
#     while not done and steps < max_steps:
#         # Get the action from the policy
#         action = policy(state)
#         # Take a step in the environment
#         state, _, done, _ = env.step(action)
#         trajectory.append(state)
#         steps += 1
#     return np.array(trajectory)


# def trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
#     """Convert a trajectory to an image showing selected dimensions over sequence length."""
#     # print('trajectory',trajectory.shape)
#     if trajectory.ndim == 1:
#         trajectory = trajectory.reshape(1, -1)
#     selected_dims=[0,3,5]
#     if len(selected_dims) > trajectory.shape[0]:
#         selected_dims = list(range(trajectory.shape[0]))
#     #print('selected_dims',selected_dims)
#     # Define colors for each selected dimension
#     colors = ['red', 'green', 'blue', 'purple', 'orange', 'cyan']
#     # Ensure the selected_dims list has at most 3 dimensions
#     # Create a figure and attach it to a canvas
#     fig, axes = plt.subplots(len(selected_dims), 1, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
#     canvas = FigureCanvasAgg(fig)
#     fig.tight_layout(pad=0.5)
#     seq_length = trajectory.shape[1]
#     #print('trajectory',trajectory.shape,'seq_length',seq_length)
#     for idx, dim in enumerate(selected_dims):
#         ax = axes[idx] if len(selected_dims) > 1 else axes
#         ax.plot(np.arange(seq_length), trajectory[dim, :], label=f'Dim {dim+1}', color=colors[idx])
#         ax.set_xlim(0, seq_length)
#         dim_min = np.min(trajectory[dim, :])
#         dim_max = np.max(trajectory[dim, :])
#         ax.set_ylim(dim_min - 0.15, dim_max + 0.15)
#         #ax.set_ylim(-1, 1)
#         ax.set_ylabel(f'Dim {dim+1}')
#         ax.legend(loc='upper right')
#         ax.margins(0)
#         ax.set_aspect('auto')
#         ax.axis('on')

#     # Add an overall title
#     if title:
#         fig.suptitle(title)

#     # X label only on the bottom subplot
#     axes[-1].set_xlabel('Sequence Length') if isinstance(axes, np.ndarray) else axes.set_xlabel('Sequence Length')

#     # Remove x-axis labels from all but the bottom subplot
#     if isinstance(axes, np.ndarray):
#         for ax in axes[:-1]:
#             ax.label_outer()

#     # Retrieve a view on the renderer buffer
#     canvas.draw()
#     buf = canvas.buffer_rgba()

#     # Convert to a NumPy array
#     X = np.asarray(buf)
#     plt.close()

#     return X

# def latent_trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
#     """Convert a trajectory to an image with two subplots, each showing different PCA dimensions."""
    
#     # Create a figure and attach it to a canvas
#     fig, axes = plt.subplots(1, 2, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
#     canvas = FigureCanvasAgg(fig)
#     fig.tight_layout(pad=0.5)
    
#     seq_length = trajectory.shape[0]

#     # First subplot: PC1 vs Sequence Length
#     ax1 = axes[0]
#     ax1.plot(np.arange(seq_length), trajectory[:, 0], label='PC 1', color='red')
#     ax1.set_xlim(0, seq_length)
#     ax1.set_ylim(np.min(trajectory[:, 0]) - 1, np.max(trajectory[:, 0]) + 1)
#     ax1.set_ylabel('PC 1')
#     ax1.legend(loc='upper right')
    
#     # Second subplot: PC2 vs Sequence Length
#     ax2 = axes[1]
#     ax2.plot(np.arange(seq_length), trajectory[:, 1], label='PC 2', color='blue')
#     ax2.set_xlim(0, seq_length)
#     ax2.set_ylim(np.min(trajectory[:, 1]) - 1, np.max(trajectory[:, 1]) + 1)
#     ax2.set_ylabel('PC 2')
#     ax2.legend(loc='upper right')

#     # Set up the overall title
#     fig.suptitle(title)
    
#     # Retrieve a view on the renderer buffer
#     canvas.draw()
#     buf = canvas.buffer_rgba()
#     # Convert to a NumPy array
#     X = np.asarray(buf)
#     plt.close()
    
#     return X


# def images_to_video(images: np.ndarray) -> np.ndarray:
#     """Convert a sequence of images to a wandb video."""
#     # We will convert it to a wandb video.
#     images = images.transpose(0, 3, 1, 2)
#     return wandb.Video(images, fps=4)

# def pad_nan_to_target(array, target_length, axis=0, both_side=False):
#     assert array.dtype in [np.float16, np.float32, np.float64]
#     pad_size = target_length - array.shape[axis]
#     if pad_size <= 0:
#         return array
#     npad = [(0, 0)] * array.ndim
#     if both_side:
#         npad[axis] = (pad_size // 2, pad_size - pad_size//2)
#     else:
#         npad[axis] = (0, pad_size)
#     return np.pad(array, pad_width=npad, mode='constant', constant_values=np.nan)

def split_with_nan(x, sections, axis=0):
    assert x.dtype in [np.float16, np.float32, np.float64]
    arrs = np.array_split(x, sections, axis=axis)
    target_length = arrs[0].shape[axis]
    for i in range(len(arrs)):
        arrs[i] = pad_nan_to_target(arrs[i], target_length, axis=axis)
    return arrs

def take_per_row(A, indx, num_elem):
    all_indx = indx[:,None] + np.arange(num_elem)
    return A[torch.arange(all_indx.shape[0])[:,None], all_indx]

def centerize_vary_length_series(x):
    prefix_zeros = np.argmax(~np.isnan(x).all(axis=-1), axis=1)
    suffix_zeros = np.argmax(~np.isnan(x[:, ::-1]).all(axis=-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_indices = np.ogrid[:x.shape[0], :x.shape[1]]
    offset[offset < 0] += x.shape[1]
    column_indices = column_indices - offset[:, np.newaxis]
    return x[rows, column_indices]


def hierarchical_contrastive_loss(z1, z2, alpha=0.5, temporal_unit=0):
    loss = torch.tensor(0., device=z1.device)
    d = 0
    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                loss += (1 - alpha) * temporal_contrastive_loss(z1, z2)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        d += 1
    return loss / d

# # # Helper function to support different mask shapes.
# # # Output shape supports (batch_size, number of heads, seq length, seq length)
# # # If 2D: broadcasted over batch size and number of heads
# # # If 3D: broadcasted over number of heads
# # # If 4D: leave as is
# # def expand_mask(mask):
# #     assert mask.ndim >= 2, "Mask must be at least 2-dimensional with seq_length x seq_length"
# #     if mask.ndim == 3:
# #         mask = mask.unsqueeze(1)
# #     while mask.ndim < 4:
# #         mask = mask.unsqueeze(0)
# #     return mask


# # def scaled_dot_product(q, k, v, mask=None):
# #     d_k = q.shape[-1]
# #     attn_logits = jnp.matmul(q, jnp.swapaxes(k, -2, -1))
# #     attn_logits = attn_logits / math.sqrt(d_k)
# #     if mask is not None:
# #         attn_logits = jnp.where(mask == 0, -9e15, attn_logits)
# #     attention = nn.softmax(attn_logits, axis=-1)
# #     values = jnp.matmul(attention, v)
# #     return values, attention


# # def cosine_warmup_schedule(base_lr: float, warmup: int, max_iters: int):
# #     assert warmup > 0 and max_iters > 0
# #     # Create function to return lr based on iteration count
# #     def get_lr(train_iter):
# #         lr_factor = 0.5 * (1 + np.cos(np.pi * train_iter / max_iters))
# #         if train_iter <= warmup:
# #             lr_factor *= train_iter * 1.0 / warmup
# #         return lr_factor * base_lr
# #     return get_lr

# # def extract_features(model,params,dataset, save_file):
# #         # Jit its forward pass for efficiency
# #     apply_resnet = jax.jit(lambda imgs: model.apply(params, imgs, train=False))   
# #     if not os.path.isfile(save_file):
# #         data_loader = DataLoader(dataset, batch_size=128, shuffle=False, drop_last=False, 
# #                                       collate_fn=lambda batch: np.stack([b[0] for b in batch], axis=0))
# #         extracted_features = []
# #         for imgs in tqdm(data_loader):
# #             feats = apply_resnet(imgs)
# #             # Average pooling on the last conv features to obtain a image-level feature vector
# #             feats = feats['block4_2'].mean(axis=(1,2))
# #             extracted_features.append(feats)
# #         extracted_features = jnp.concatenate(extracted_features, axis=0)
# #         extracted_features = jax.device_get(extracted_features)
# #         np.savez_compressed(save_file, feats=extracted_features)
# #     else:
# #         extracted_features = np.load(save_file)['feats']
# #     return extracted_features


# # def visualize_exmp(indices, orig_dataset,SET_SIZE=10):
# #     images = [orig_dataset[idx][0] for idx in indices.reshape(-1)]
# #     images = jax.device_get(jnp.stack(images, axis=0)).astype(np.float32)
# #     images = torch.from_numpy(images)
# #     images = images.permute(0, 3, 1, 2)
# #     img_grid = torchvision.utils.make_grid(images, nrow=SET_SIZE, normalize=True, pad_value=0.5, padding=16)
# #     img_grid = img_grid.permute(1, 2, 0)

# #     plt.figure(figsize=(12,8))
# #     plt.title("Anomaly examples on CIFAR100")
# #     plt.imshow(img_grid)
# #     plt.axis('off')
# #     plt.show()
# #     plt.close()
import random

def plot_dataset_samples(dataset, num_samples=5,save_dir="./", name="Datasets_Overview"):
    """
    Plot a few samples from a GluonTS dataset.
    
    Parameters:
    -----------
    dataset : iterable
        A GluonTS dataset. Each item should be a dictionary containing at least a "target"
        key with a time series (e.g., a numpy array or list) and optionally a "start" key.
    num_samples : int, optional
        The number of random samples to plot (default is 5).
    """
    # Randomly select samples (if the dataset is large)
    dataset = list(dataset)
    if len(dataset) < num_samples:
        num_samples = len(dataset)
    sample_indices = random.sample(range(len(dataset)), num_samples)
    
    # Create the plots
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3*num_samples), sharex=True)
    
    # Ensure axes is a list even if num_samples==1.
    if num_samples == 1:
        axes = [axes]
    
    for ax, idx in zip(axes, sample_indices):
        sample = dataset[idx]
        target = sample["target"]
        
        # Create a time axis. If the sample has a "start" key with a datetime,
        # you might want to convert it to a proper time axis. Here, we simply use indices.
        time_axis = range(len(target))
        
        ax.plot(time_axis, target, marker='o', linestyle='-')
        ax.set_title(f"Sample index {idx}")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Value")
    
    plt.tight_layout()
    # Save plot
    plot_path = f"{save_dir}/{name}_Datasets.png"
    plt.savefig(plot_path)
    # plt.show()  