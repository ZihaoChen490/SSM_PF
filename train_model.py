import logging
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
import lightning
import pytorch_lightning as pl
from tqdm.auto import tqdm
from pathlib import Path

import yaml
import hydra

from arch.LatentTransformer import LatentDiffusionTransformer
from arch.CausalTransformer import CausalTransformerDecoder
from blade_scheduler import Blade_NoiseScheduler as NoiseScheduler
from utils import take_per_row, hierarchical_contrastive_loss, split_with_nan, centerize_vary_length_series
from byol import TSDiffBYOL
from einops import rearrange


import torch

from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar

import wandb

from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.dataset.field_names import FieldName


from utils import (
    create_transforms,
    create_splitter,
    add_config_to_argparser,
    filter_metrics,
    MaskInput,
    make_evaluation_predictions_with_scaling,
)
from sampler import DDPMGuidance, DDIMGuidance
import configs as diffusion_configs
from callback import EvaluateCallback
from datasets import get_gts_dataset
from arch.TimeSeriesTransformer import TimeSeriesTransformer



import matplotlib.pyplot as plt
import numpy as np

import wandb
import pandas as pd

from utils import log_first_batch_info, plot_first

guidance_map = {"ddpm": DDPMGuidance, "ddim": DDIMGuidance}

from arch.tsdiff import TSDiff


import matplotlib.pyplot as plt
import pandas as pd



def create_model(config):
    model = TSDiff(
        **getattr(diffusion_configs, config["diffusion_config"]),
        freq=config["freq"],
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        normalization=config["normalization"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        lr=config["lr"],
        init_skip=config["init_skip"],
    )
    model.to(config["device"])
    return model




def evaluate_guidance(
    config, model, test_dataset, transformation,save_dir ='./' ,wandb_logger=None, num_samples=100
):
    logger.info(f"Evaluating with {num_samples} samples.")
    results = []
    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [
            {
                "missing_scenario": "none",
                "missing_values": 0,
            }
        ]
        config["missing_data_configs"] = missing_data_kwargs_list
    elif config["setup"] == "missing_values":
        missing_data_kwargs_list = config["missing_data_configs"]
    else:
        raise ValueError(f"Unknown setup {config['setup']}")

    Guidance = guidance_map[config["sampler"]]
    sampler_kwargs = config["sampler_params"]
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
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        # forecast_it, ts_it = make_evaluation_predictions_with_scaling(
        #     dataset=transformed_testdata,
        #     predictor=predictor,
        #     num_samples=num_samples,
        # )
        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)
        
        evaluator = Evaluator()
        metrics, _ = evaluator(tss, forecasts)
        past_targets = []
        pred_targets = []
        pred_forecasts = []
        cnt=0
        for ts, fcst in zip(tss, forecasts):
            # Extract past target data
            past_data = evaluator.extract_past_data(ts, fcst)
            pred_target = evaluator.extract_pred_target(ts, fcst)

            context_data = past_data[-config["context_length"]:] 
            # Print or process the extracted past targets
            #print(f"Past target for series {fcst.item_id}: {past_data}")
            past_targets.append(context_data)
            pred_targets.append(pred_target)
            pred_forecasts.append(fcst.samples)
            if cnt>10:
                break
        plot_past_and_predicted(
                    past_targets=past_targets,
                    pred_targets=pred_targets,
                    pred_forecasts=pred_forecasts,
                    num_series_to_plot=10,  # Plot the first 5 series
                    save_dir=save_dir,    # Directory to save plots
                    name="Forecast samples",
                    wandb_logger=wandb_logger
                )
        #plot_first([forecasts,past_targets], wandb_logger, save_dir,name="forecasts_sample",past_length=config["context_length"])

        metrics = filter_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        # print(forecasts[0].samples.shape)
        # print(tss[0].shape)

    return results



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
            
            



def prepare_dataset_and_transforms(cfg):
    torch.manual_seed(cfg.seed)
    dataset_name = cfg["dataset"]
    freq = cfg["freq"]
    context_length = cfg["context_length"]
    prediction_length = cfg["prediction_length"]
    total_length = context_length + prediction_length
    
    # 1. Load dataset
    dataset = get_gts_dataset(dataset_name)
    assert dataset.metadata.freq == freq
    assert dataset.metadata.prediction_length == prediction_length
    
    # 2. Split the dataset if needed
    if cfg["setup"] == "forecasting":
        training_data = dataset.train
    elif cfg["setup"] == "missing_values":
        missing_values_splitter = OffsetSplitter(offset=-total_length)
        training_data, _ = missing_values_splitter.split(dataset.train)
    else:
        raise ValueError(f"Unknown setup {cfg['setup']}")
    model = create_model(cfg)  
    # 3. Create transforms
    #    (You can swap out create_transforms with create_transforms_with_multi_reps if debugging your tokenization)
    # For demonstration, let's assume we do not rely on the model here:
    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features, # or pass in if known
        prediction_length=prediction_length,
        #context_length= context_length,
    )

    # 4. Apply transforms
    transformed_data = transformation.apply(training_data, is_train=True)

    return training_data, transformed_data, dataset, model, transformation
    # encoder = TimeSeriesTransformer(**cfg.encoder ).to(device)
    # decoder =CausalTransformerDecoder(**cfg.decoder).to(device)
    # denoiser = LatentDiffusionTransformer(**cfg.denoiser).to(device)

    # model = TSDiffBYOL(
    #     encoder,
    #     decoder,
    #     denoiser,
    #     **getattr(diffusion_configs, cfg["diffusion_config"]),
    #     **cfg.noise_scheduler,
    #     context_length = cfg["context_length"],
    #     prediction_length=cfg["prediction_length"],
    #     freq=cfg.freq,
    #     use_features=cfg["use_features"],
    #     use_lags=cfg.use_lags,
    #     lr=cfg.lr,
    # )

def run_training(cfg: DictConfig):

    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    
    
    
    for i, item in enumerate(transformed_data):
        print(f"Item {i}, keys: {item.keys()}")
        # Possibly print item["bubble_features"], item["dtw_features"], etc.
        if i > 10:
            break
    
    num_rolling_evals = int(len(dataset.test) / len(dataset.train))

    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )

    callbacks = []
    
    if cfg["use_validation_set"]:
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-cfg["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            cfg["prediction_length"], num_rolling_evals
        )
        callbacks = [
            EvaluateCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=transformation,
                test_dataset=dataset.test,
                val_dataset=val_data,
                eval_every=cfg["eval_every"],
            )
        ]
    else:
        transformed_data = transformation.apply(training_data, is_train=True)
    

    dataset_name = cfg["dataset"]
    log_monitor = "train_loss"
    filename = dataset_name + "-{epoch:03d}-{train_loss:.3f}"
    for i, item in enumerate(transformed_data):
        print(f"Item {i} keys: {list(item.keys())}")
        for key, val in item.items():
            if isinstance(val, np.ndarray):
                print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
            else:
                print(f"  {key}: type={type(val)}")
        print("-" * 40)
        if i > 10:
            break


    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    for i, item in enumerate(data_loader):
        print(f"Item {i}:")
        for key, value in item.items():
            print(f"  {key}: type={type(value)}")
            if isinstance(value, np.ndarray):
                print(f"    shape={value.shape}, dtype={value.dtype}")
            elif isinstance(value, list):
                print(f"    length={len(value)}")
            elif isinstance(value, torch.Tensor):
                print(f"    shape={value.shape}, dtype={value.dtype}")

            else:
                print(f"    value={value}")
        if i >= 10:  # Stop after inspecting a few items
            break


    raise ValueError("Stop here for debugging")
    checkpoint_callback = ModelCheckpoint(
        save_top_k=3,
        monitor=f"{log_monitor}",
        mode="min",
        filename=filename,
        save_last=True,
        save_weights_only=True,
    )
    callbacks.append(checkpoint_callback)
    callbacks.append(RichProgressBar())
    
    #lr = cfg.base_lr * cfg.batch_size * torch.cuda.device_count()
    #optimizer = Adam(model.trainable_parameters(), lr=lr, weight_decay=cfg.weight_decay)
    #optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr)
    #lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_decay_epochs, gamma=cfg.lr_decay_rate)

    # wrapper = Trainer(
    #     model=model,
    #     optimizer=optimizer,
    #     lr_scheduler=lr_scheduler,
    #     cfg=OmegaConf.to_container(cfg),
        
    # )
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    #log_first_batch_info(data_loader, save_dir)

    wandb_logger = None
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb_logger = lightning.pytorch.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
            save_dir = str(save_dir)
        )
        print(f"Wandb ID: {wandb_logger.version}")
        
    
    print('callbacks',callbacks)
    plot_first(data_loader,wandb_logger,save_dir,name="original_test_sample")

    trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=str(save_dir),
        check_val_every_n_epoch=cfg.eval_every,
        max_epochs=cfg["max_epochs"],
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=20,
    )

    #ckpt_path = save_dir / filename
    trainer.fit(
        model,
        train_dataloaders=data_loader,
        ckpt_path=cfg.ckpt_path,
    )
    
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    metrics = (
        evaluate_guidance(cfg, model, dataset.test,transformation ,save_dir, wandb_logger)
        if cfg.get("do_final_eval", True)
        else "Final eval not performed"
    )
    with open( save_dir / "results.yaml", "w") as fp:

        yaml.dump(
            {
                "config": config_dict,
                "version": trainer.logger.version,
                "metrics": metrics,
            },
            fp,
        )


@hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
