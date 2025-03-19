# forecast.py

import torch
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

import numpy as np
from src.predictor import PyTorchPredictorWGrads  # Adjust import path
from gluonts.dataset import Dataset
#from gluonts.evaluation import Evaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.transform import MapTransformation
from gluonts.dataset.field_names import FieldName

import logging
from omegaconf import DictConfig, OmegaConf
import hydra
# Initialize logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
from .arch.god_dynamight import god_dynamight
from src import diff_configs, get_gts_dataset
from .sampler import DDPMGuidance, DDIMGuidance, latentDDPMGuidance, latentDDIMGuidance # Ensure correct import path
from .sampler.consistency_guidance import ConsistencyGuidance
guidance_map = {
    "ddpm": latentDDPMGuidance,
    "ddim": latentDDIMGuidance,
    "csm": ConsistencyGuidance,  # Add your guidance class here
}
from gluonts.transform import Chain, AddObservedValuesIndicator, InstanceSplitter
matplotlib.use('Agg')  # Non-interactive backend

import pandas as pd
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
import torch.nn.functional as F
from gluonts.dataset.split import split
from gluonts.dataset.common import DataEntry, Dataset
from gluonts.dataset.field_names import FieldName
from gluonts.model.predictor import Predictor
from gluonts.model import Forecast


def period_index(entry: DataEntry, freq=None) -> pd.PeriodIndex:
    if freq is None:
        freq = entry[FieldName.START].freq

    return pd.period_range(
        start=entry[FieldName.START],
        periods=entry[FieldName.TARGET].shape[-1],
        freq=freq,
    )

def _to_dataframe(input_label: Tuple[DataEntry, DataEntry]) -> pd.DataFrame:
    """
    Turn a pair of consecutive (in time) data entries into a dataframe.
    """
    start = input_label[0][FieldName.START]
    targets = [entry[FieldName.TARGET] for entry in input_label]
    full_target = np.concatenate(targets, axis=-1)
    index = period_index(
        {FieldName.START: start, FieldName.TARGET: full_target}
    )
    return pd.DataFrame(full_target.transpose(), index=index)


def make_evaluation_predictions(
    dataset: Dataset,
    predictor: Predictor,
    num_samples: int = 100,
) -> Tuple[Iterator[Forecast], Iterator[pd.Series]]:
    """
    Returns predictions for the trailing prediction_length observations of the
    given time series, using the given predictor.

    The predictor will take as input the given time series without the trailing
    prediction_length observations.

    Parameters
    ----------
    dataset
        Dataset where the evaluation will happen. Only the portion excluding
        the prediction_length portion is used when making prediction.
    predictor
        Model used to draw predictions.
    num_samples
        Number of samples to draw on the model when evaluating. Only
        sampling-based models will use this.

    Returns
    -------
    Tuple[Iterator[Forecast], Iterator[pd.Series]]
        A pair of iterators, the first one yielding the forecasts, and the
        second one yielding the corresponding ground truth series.
    """

    window_length = predictor.prediction_length + predictor.lead_time
    _, test_template = split(dataset, offset=-window_length)
    test_data = test_template.generate_instances(window_length)

    return (
        predictor.predict(test_data.input, num_samples=num_samples),
        map(_to_dataframe, test_data),
    )


class Forecast:
    """
    A abstract class representing predictions.
    """

    start_date: pd.Period
    item_id: Optional[str]
    info: Optional[Dict]
    prediction_length: int
    mean: np.ndarray
    _index = None

    def quantile(self, q: Union[float, str]) -> np.ndarray:
        """
        Computes a quantile from the predicted distribution.

        Parameters
        ----------
        q
            Quantile to compute.

        Returns
        -------
        numpy.ndarray
            Value of the quantile across the prediction range.
        """
        raise NotImplementedError()

    def quantile_ts(self, q: Union[float, str]) -> pd.Series:
        return pd.Series(index=self.index, data=self.quantile(q))

    @property
    def median(self) -> np.ndarray:
        return self.quantile(0.5)

    @property
    def freq(self):
        return self.start_date.freq

    def __getitem__(self, name):
        if name == "mean":
            return self.mean
        elif name == "median":
            return self.median

        return self.quantile(name)

    def plot(
        self,
        prediction_intervals=(50.0, 90.0),
        show_mean=False,
        color="b",
        label=None,
        output_file=None,
        *args,
        **kwargs,
    ):
        """
        Plots the median of the forecast as well as prediction interval bounds
        (requires matplotlib and pandas).

        Parameters
        ----------
        prediction_intervals : float or list of floats in [0, 100]
            Prediction interval size(s). If a list, it will stack the error
            plots for each prediction interval. Only relevant for error styles
            with "ci" in the name.
        show_mean : boolean
            Whether to also show the mean of the forecast.
        color : matplotlib color name or dictionary
            The color used for plotting the forecast.
        label : string
            A label (prefix) that is used for the forecast
        output_file : str or None, default None
            Output path for the plot file. If None, plot is not saved to file.
        args :
            Other arguments are passed to main plot() call
        kwargs :
            Other keyword arguments are passed to main plot() call
        """

        # matplotlib==2.0.* gives errors in Brazil builds and has to be
        # imported locally
        import matplotlib.pyplot as plt

        label_prefix = "" if label is None else label + "-"

        for c in prediction_intervals:
            assert 0.0 <= c <= 100.0

        ps = [50.0] + [
            50.0 + f * c / 2.0
            for c in prediction_intervals
            for f in [-1.0, +1.0]
        ]
        percentiles_sorted = sorted(set(ps))

        def alpha_for_percentile(p):
            return (p / 100.0) ** 0.3

        ps_data = [self.quantile(p / 100.0) for p in percentiles_sorted]
        i_p50 = len(percentiles_sorted) // 2

        p50_data = ps_data[i_p50]
        p50_series = pd.Series(data=p50_data, index=self.index)
        p50_series.plot(color=color, ls="-", label=f"{label_prefix}median")

        if show_mean:
            mean_data = np.mean(self._sorted_samples, axis=0)
            pd.Series(data=mean_data, index=self.index).plot(
                color=color,
                ls=":",
                label=f"{label_prefix}mean",
                *args,
                **kwargs,
            )

        for i in range(len(percentiles_sorted) // 2):
            ptile = percentiles_sorted[i]
            alpha = alpha_for_percentile(ptile)
            plt.fill_between(
                self.index,
                ps_data[i],
                ps_data[-i - 1],
                facecolor=color,
                alpha=alpha,
                interpolate=True,
                *args,
                **kwargs,
            )
            # Hack to create labels for the error intervals. Doesn't actually
            # plot anything, because we only pass a single data point
            pd.Series(data=p50_data[:1], index=self.index[:1]).plot(
                color=color,
                alpha=alpha,
                linewidth=10,
                label=f"{label_prefix}{100 - ptile * 2}%",
                *args,
                **kwargs,
            )
        if output_file:
            plt.savefig(output_file)

    @property
    def index(self) -> pd.PeriodIndex:
        if self._index is None:
            self._index = pd.period_range(
                self.start_date,
                periods=self.prediction_length,
                freq=self.start_date.freq,
            )
        return self._index

    def dim(self) -> int:
        """
        Returns the dimensionality of the forecast object.
        """
        raise NotImplementedError()

    def copy_dim(self, dim: int):
        """
        Returns a new Forecast object with only the selected sub-dimension.

        Parameters
        ----------
        dim
            The returned forecast object will only represent this dimension.
        """
        raise NotImplementedError()

    def copy_aggregate(self, agg_fun: Callable):
        """
        Returns a new Forecast object with a time series aggregated over the
        dimension axis.

        Parameters
        ----------
        agg_fun
            Aggregation function that defines the aggregation operation
            (typically mean or sum).
        """
        raise NotImplementedError()


def load_model(checkpoint_path: str, config: dict, device: torch.device):
    """
    Load the trained TSDiff model from a checkpoint.
    
    Parameters:
    - checkpoint_path (str): Path to the saved model state_dict.
    - config (dict): Configuration dictionary with necessary parameters.
    - device (torch.device): Device to load the model onto.
    
    Returns:
    - model (TSDiff): The loaded model in evaluation mode.
    """
    model = god_dynamight(
        **getattr(diff_configs, config["diffusion_config"]),
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        num_feat_dynamic_real=config.get("num_feat_dynamic_real", 0),
        num_feat_static_cat=config.get("num_feat_static_cat", 0),
        num_feat_static_real=config.get("num_feat_static_real", 0),
        cardinalities=config.get("cardinalities", None),
        freq=config.get("freq", "H"),
        normalization=config.get("normalization", "none"),
        use_features=config.get("use_features", False),
        use_lags=config.get("use_lags", True),
        init_skip=config.get("init_skip", True),
        lr=config.get("lr", 1e-3),
    )
    
    # Load state_dict
    checkpoint = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(checkpoint, strict=True)
    except:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    logger.info("Model loaded successfully.")
    return model



def plot_forecasts(past, actual, forecasts, series_idx, save_dir):
    """
    Plot past data, actual future, and forecast samples for a single series.
    
    Parameters:
    - past (np.ndarray): Past target values.
    - actual (np.ndarray): Actual future target values.
    - forecasts (np.ndarray): Forecast samples.
    - series_idx (int): Index of the time series.
    - save_dir (str): Directory to save the plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(past)), past, label="Past", color="blue")
    cnt=0
    for sample in forecasts:
        plt.plot(range(len(past), len(past) + len(sample)), sample, color="orange", alpha=0.2)
        cnt+=1
        if cnt>10:
            break
    plt.plot(range(len(past), len(past) + len(actual)), actual, label="Actual Future", color="green")
    plt.legend()
    plt.title(f"Series {series_idx} Forecast")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/forecast_series_{series_idx}.png")
    plt.close()

def create_test_dataset(batch_size=1, context_length=12, prediction_length=4, num_time_features=5):
    """
    Create a fake test dataset in GluonTS format.

    Parameters:
    - batch_size (int): Number of time series samples.
    - context_length (int): Number of past time steps.
    - prediction_length (int): Number of future time steps to predict.
    - num_time_features (int): Number of time-based features.

    Returns:
    - test_dataset (list): List of dictionaries representing time series.
    """
    test_dataset = []
    for _ in range(batch_size):
        total_length = context_length + prediction_length
        entry = {
            "past_target": torch.tensor(np.random.randn(total_length).astype(np.float32)),
            "past_observed_values": torch.ones(total_length, dtype=torch.float32),
            "future_target": torch.tensor(np.random.randn(prediction_length).astype(np.float32)),
            "feat_static_cat": torch.tensor([0], dtype=torch.int64),  # Example categorical feature
            "feat_static_real": torch.tensor([1.0], dtype=torch.float32),  # Example real feature
            "past_time_feat": torch.randn(total_length, num_time_features),  # Random time features
            "future_time_feat": torch.randn(prediction_length, num_time_features),
            "stats": torch.tensor([[1.0, 1.0]], dtype=torch.float32),  # Example stats for normalization
        }
        test_dataset.append(entry)
    return test_dataset

def load_real_dataset(dataset_name: str = "electricity", batch_size: int = 5):
    """
    Load a real dataset from GluonTS.

    Parameters:
    - dataset_name (str): Name of the dataset to load (e.g., "electricity").
    - batch_size (int): Number of time series to include in the test set.

    Returns:
    - test_dataset (list): List of dictionaries representing time series.
    """
    dataset = get_gts_dataset(dataset_name)
    test_dataset = list(dataset.test)[:batch_size]
    logger.info(f"Loaded {batch_size} samples from the '{dataset_name}' dataset.")
    return test_dataset


def make_evaluation_predictions(dataset,    predictor,    num_samples: int = 100,) -> Tuple[Iterator[Forecast], Iterator[pd.Series]]:
    """
    Returns predictions for the trailing prediction_length observations of the
    given time series, using the given predictor.

    The predictor will take as input the given time series without the trailing
    prediction_length observations.

    Parameters
    ----------
    dataset
        Dataset where the evaluation will happen. Only the portion excluding
        the prediction_length portion is used when making prediction.
    predictor
        Model used to draw predictions.
    num_samples
        Number of samples to draw on the model when evaluating. Only
        sampling-based models will use this.

    Returns
    -------
    Tuple[Iterator[Forecast], Iterator[pd.Series]]
        A pair of iterators, the first one yielding the forecasts, and the
        second one yielding the corresponding ground truth series.
    """

    window_length = predictor.prediction_length + predictor.lead_time
    _, test_template = split(dataset, offset=-window_length)
    test_data = test_template.generate_instances(window_length)

    return (
        predictor.predict(test_data.input, num_samples=num_samples),
        map(_to_dataframe, test_data),
    )

# @hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
# def main(config: DictConfig):

    
#     # Paths
#     save_dir = Path.cwd() / config.log_dir / config.wandb.project / config.wandb.name
#     # Ensure save_dir exists
#     save_dir_path = Path(save_dir)
#     save_dir_path.mkdir(parents=True, exist_ok=True)
    
#     # Device
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     # Create test dataset
#     dataset_name = config["dataset"]
#     # Load the model
#     try:
#         checkpoint_path = save_dir / "best_checkpoint.ckpt" 
#         model = load_model(str(checkpoint_path), config, device)
#     except:
#         config_epoch = config["max_epochs"]
#         best_file_path = dataset_name+f"-epoch={str(int(config_epoch)-1)}.ckpt"
#         diffusion_ckpt_path = save_dir / best_file_path
#         model = load_model(str(diffusion_ckpt_path), config, device)


#     test_dataset = load_real_dataset(dataset_name=dataset_name, batch_size=8)
#     logger.info("Test dataset created.")
#     prediction_length = config["prediction_length"]

#     transformation = create_transforms(
#         num_feat_dynamic_real=0,
#         num_feat_static_cat=0,
#         num_feat_static_real=0,
#         time_features=model.time_features, # or pass in if known
#         prediction_length=prediction_length,
#     )


#     if config["setup"] == "forecasting":
#         missing_data_kwargs_list = [
#             {
#                 "missing_scenario": "none",
#                 "missing_values": 0,
#             }
#         ]
#         config["missing_data_configs"] = missing_data_kwargs_list

#     Guidance = guidance_map[config["sampler"]]
#     sampler_kwargs = config["sampler_params"]
#     num_samples = config["num_samples"]
#     for missing_data_kwargs in missing_data_kwargs_list:
#         logger.info(
#                 f"Evaluating scenario '{missing_data_kwargs['missing_scenario']}' "
#                 f"with {missing_data_kwargs['missing_values']:.1f} missing_values."
#             )
#         sampler = Guidance(
#                 model=model,
#                 prediction_length=config["prediction_length"],
#                 num_samples=num_samples,
#                 **missing_data_kwargs,
#                 **sampler_kwargs,
#                 )

#         transformed_testdata = transformation.apply(
#                 test_dataset, is_train=False
#             )


#         test_splitter = create_splitter(
#                 past_length=config["context_length"] + max(model.lags_seq),
#                 future_length=config["prediction_length"],
#                 mode="test",
#             )
#         masking_transform = MaskInput(
#             FieldName.TARGET,
#             FieldName.OBSERVED_VALUES,
#             config["context_length"],
#             missing_data_kwargs["missing_scenario"],
#             missing_data_kwargs["missing_values"],
#         )
#         test_transform = test_splitter + masking_transform

#         predictor = sampler.get_predictor(
#             test_transform,
#             batch_size=1280 // num_samples,
#             device=config["device"],
#         )
#         # Make forecasts using Guidance
#         forecast_it, ts_it = make_evaluation_predictions(
#             dataset=transformed_testdata,
#             predictor=predictor,  # Use Guidance instance
#             num_samples=num_samples,
#         )
#         # Inspect the first transformed data entry
#         if len(transformed_testdata) > 0:
#             first_entry = next(iter(transformed_testdata))
#             logger.info(f"First transformed data entry keys: {first_entry.keys()}")
#             for key, value in first_entry.items():
#                 if isinstance(value, torch.Tensor):
#                     logger.info(f"  {key}: shape={value.shape}, dtype={value.dtype}")
#                 else:
#                     logger.info(f"  {key}: type={type(value)}")

#         forecasts = list(forecast_it)
#         tss = list(ts_it)
#         logger.info("Forecasts generated.")
        
#         # Plot forecasts
#         for i, (ts, fcst) in enumerate(zip(tss, forecasts)):
#             past = ts[-config["context_length"]:]
#             actual = ts[-config["prediction_length"]:]
#             forecasts_samples = fcst.samples
#             plot_forecasts(
#                 past=past,
#                 actual=actual,
#                 forecasts=forecasts_samples,
#                 series_idx=i,
#                 save_dir=save_dir
#             )
#         logger.info("Forecast plots saved.")
        
#         # Optionally, compute and print evaluation metrics
#         evaluator = light_Evaluator()
#         metrics, _ = evaluator(tss, forecasts)
#         for metric_name, metric_value in metrics.items():
#             logger.info(f"{metric_name}: {metric_value}")
    
    
# if __name__ == "__main__":
#     main()
