# forecast.py

import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tokenization.Bubble import BubbleDecompositionTokenization  # Adjust import
from predictor import PyTorchPredictorWGrads  # Adjust import path
from gluonts.dataset import Dataset
#from gluonts.evaluation import Evaluator
from utils.evaluator import light_Evaluator
from gluonts.evaluation.backtest import make_evaluation_predictions
from gluonts.transform import MapTransformation
from gluonts.dataset.field_names import FieldName

import logging
from omegaconf import DictConfig, OmegaConf
import hydra
# Initialize logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
from arch.god_dynamight import god_dynamight
import diff_configs
from utils import create_transforms, create_splitter, MaskInput
from datasets import get_gts_dataset
from sampler import DDPMGuidance, DDIMGuidance, latentDDPMGuidance # Ensure correct import path
from sampler.consistency_guidance import ConsistencyGuidance
guidance_map = {
    "ddpm": latentDDPMGuidance,
    "ddim": DDIMGuidance,
    "csm": ConsistencyGuidance,  # Add your guidance class here
}
from gluonts.transform import Chain, AddObservedValuesIndicator, InstanceSplitter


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
    model.load_state_dict(checkpoint, strict=True)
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




@hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
def main(config: DictConfig):
    # # Configuration parameters
    # config = {
    #     "backbone_parameters": {
    #         "input_dim": 1,
    #         "output_dim": 1,
    #         "hidden_dim": 64,
    #         "step_emb": 10,
    #         "num_residual_blocks": 2,
    #         # Add any other required backbone parameters
    #     },
    #     "timesteps": 5,
    #     "diffusion_scheduler": lambda timesteps: torch.linspace(0.01, 0.1, steps=timesteps),  # Define or load your scheduler
    #     "context_length": 12,
    #     "prediction_length": 4,
    #     "freq": "H",
    #     "use_lags": True,
    #     "use_features": True,
    #     "normalization": "none",
    #     "init_skip": True,
    #     "lr": 1e-3,
    #     "setup": "forecasting",
    #     "sampler": "diffusion_sampler",
    #     "sampler_params": {
    #         # Define sampler-specific parameters
    #     },
    #     # Add other configuration parameters as needed
    # }
    
    # Paths
    save_dir = Path.cwd() / config.log_dir / config.wandb.project / config.wandb.name
    checkpoint_path = save_dir / "best_checkpoint.ckpt" 
    # Ensure save_dir exists
    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the model
    model = load_model(str(checkpoint_path), config, device)
    
    # Create test dataset
    dataset_name = config["dataset"]
    test_dataset = load_real_dataset(dataset_name=dataset_name, batch_size=8)
    logger.info("Test dataset created.")
    prediction_length = config["prediction_length"]

    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features, # or pass in if known
        prediction_length=prediction_length,
    )


    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [
            {
                "missing_scenario": "none",
                "missing_values": 0,
            }
        ]
        config["missing_data_configs"] = missing_data_kwargs_list

    Guidance = guidance_map[config["sampler"]]
    sampler_kwargs = config["sampler_params"]
    num_samples = config["num_samples"]
    for missing_data_kwargs in missing_data_kwargs_list:
        logger.info(
                f"Evaluating scenario '{missing_data_kwargs['missing_scenario']}' "
                f"with {missing_data_kwargs['missing_values']:.1f} missing_values."
            )
        sampler = Guidance(
                model=model,
                prediction_length=config["prediction_length"],
                num_samples=num_samples,
                **missing_data_kwargs,
                **sampler_kwargs,
                )

        transformed_testdata = transformation.apply(
                test_dataset, is_train=False
            )


        test_splitter = create_splitter(
                past_length=config["context_length"] + max(model.lags_seq),
                future_length=config["prediction_length"],
                mode="test",
            )
        masking_transform = MaskInput(
            FieldName.TARGET,
            FieldName.OBSERVED_VALUES,
            config["context_length"],
            missing_data_kwargs["missing_scenario"],
            missing_data_kwargs["missing_values"],
        )
        test_transform = test_splitter + masking_transform

        predictor = sampler.get_predictor(
            test_transform,
            batch_size=1280 // num_samples,
            device=config["device"],
        )
        # Make forecasts using Guidance
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,  # Use Guidance instance
            num_samples=num_samples,
        )
        # Inspect the first transformed data entry
        if len(transformed_testdata) > 0:
            first_entry = next(iter(transformed_testdata))
            logger.info(f"First transformed data entry keys: {first_entry.keys()}")
            for key, value in first_entry.items():
                if isinstance(value, torch.Tensor):
                    logger.info(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                else:
                    logger.info(f"  {key}: type={type(value)}")

        forecasts = list(forecast_it)
        tss = list(ts_it)
        logger.info("Forecasts generated.")
        
        # Plot forecasts
        for i, (ts, fcst) in enumerate(zip(tss, forecasts)):
            past = ts[-config["context_length"]:]
            actual = ts[-config["prediction_length"]:]
            forecasts_samples = fcst.samples
            plot_forecasts(
                past=past,
                actual=actual,
                forecasts=forecasts_samples,
                series_idx=i,
                save_dir=save_dir
            )
        logger.info("Forecast plots saved.")
        
        # Optionally, compute and print evaluation metrics
        evaluator = light_Evaluator()
        metrics, _ = evaluator(tss, forecasts)
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name}: {metric_value}")
    
    
if __name__ == "__main__":
    main()
