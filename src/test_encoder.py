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
    create_splitter,
    MaskInput,
)
from src import light_Evaluator
from src import plot_past_and_predicted 
from sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance, EvalNoGuidance

import wandb

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from tqdm import tqdm

from utils.data_utils import prepare_dataset_and_transforms
from sampler._base import explore_latent_noise

guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance,"Eval":EvalNoGuidance}
def filter_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in select}

def filter_all_metrics(metrics, select={"ND", "NRMSE", "mean_wQuantileLoss"}):
    return {m: metrics[m].item() for m in metrics.keys()}

def evaluate_guidance(
    config, model, test_dataset, transformation,save_dir ='./' ,wandb_logger=None, num_samples=100
):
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
    model.eval()
    for missing_data_kwargs in missing_data_kwargs_list:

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
        print('Now we know the late was because the predictor')
        predictor = sampler.get_predictor(
            test_transform,
            batch_size=20 // num_samples,#1280 // num_samples,
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        print('Sure, we finnished the make_evaluation_predictions it')

        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)

        evaluator = light_Evaluator(calculate_owa=False,num_workers=24 )
        print('now we know the late was due to the evaluator')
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
                    wandb_logger=wandb_logger)
        #plot_first([forecasts,past_targets], wandb_logger, save_dir,name="forecasts_sample",past_length=config["context_length"])
        metrics = filter_all_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        # print(forecasts[0].samples.shape)
        # print(tss[0].shape)

    return results

def evaluate_autoencoder(
    config, 
    model: EvalNoGuidance,
    test_dataset,
    transformation,
    save_dir="./evaluation_results",
    wandb_logger=None,
    num_samples=100,
    channels_to_plot=3,
):
    results = []
    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [{"missing_scenario": "none", "missing_values": 0,}]
        config["missing_data_configs"] = missing_data_kwargs_list
    elif config["setup"] == "missing_values":
        missing_data_kwargs_list = config["missing_data_configs"]
    else:
        raise ValueError(f"Unknown setup {config['setup']}")
    
    Guidance = guidance_map["Eval"]
    sampler_kwargs = config["sampler_params"]
    for missing_data_kwargs in missing_data_kwargs_list:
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
        
        
        print('Now we know the late was because the predictor')
        predictor = sampler.get_predictor(
            test_transform,
            batch_size=128, 
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        print('Sure, we finnished the make_evaluation_predictions it')

        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)

        evaluator = light_Evaluator(calculate_owa=True,num_workers=24 )
        print('now we know the late was due to the evaluator')
        metrics, _ = evaluator(tss, forecasts)
        metrics = filter_all_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        if wandb_logger is not None:
            wandb_logger.experiment.log({
                "evaluation/MSE": metrics["MSE"],
                "evaluation/MAE": metrics["MAE_Coverage"],
            })
        else:
            print(f"Evaluation MSE: {metrics['MSE'].item():.6f}, MAE: {metrics['MAE_Coverage'].item():.6f}")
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
                    wandb_logger=wandb_logger)


    model.eval()

    return metrics

            
            
def run_training(cfg: DictConfig):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    print('Hey, we load the datasets')
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    num_rolling_evals = int(len(dataset.test) / len(dataset.train))

    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )

    #log_first_batch_info(data_loader, save_dir)
    print('Hey, we load the dataloader')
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
    pretrain_epochs = cfg.get("pretrain_epochs", 25)
    pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(pretrain_epochs)-1)}.ckpt"    
        # 2) If user wants pretrain stage0
    if cfg.get("do_pretrain", False):
        print('pretrain_ckpt_path',pretrain_ckpt_path)
        if pretrain_ckpt_path.exists():
            model = model.load_from_checkpoint(pretrain_ckpt_path, map_location=device, strict=True)
            print("Hey, we just loaded the pretrained stage.")
            pretrain_loader = TrainDataLoader(
                    dataset=Cached(transformed_data),  # or a subset
                    batch_size=cfg["batch_size"],
                    stack_fn=batchify,
                    transform=training_splitter,
                    # maybe no transform if you only want direct autoencoder, or same transform
                    num_batches_per_epoch=cfg["num_batches_per_epoch"]
                )
            evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)

        else:
            # Enable pretrain mode
            print("Pretraining model stage")
            model.pretrain_mode = True
            pretrain_loader = TrainDataLoader(
                    dataset=Cached(transformed_data),  # or a subset
                    batch_size=cfg["batch_size"],
                    stack_fn=batchify,
                    transform=training_splitter,
                    # maybe no transform if you only want direct autoencoder, or same transform
                    num_batches_per_epoch=cfg["num_batches_per_epoch"]
                )
            # Pretrain trainer
            pretrain_callbacks = [
                ModelCheckpoint(
                    dirpath= save_dir,
                    monitor="pretrain_loss",
                    mode="min",
                    filename="pretrain_{epoch}",
                    save_top_k=-1,               # Save all checkpoints
                    every_n_epochs=5,           # Save every 100 epochs
                    save_on_train_epoch_end=True
                ),
                RichProgressBar(),
            ]

            pretrain_trainer = pl.Trainer(
                default_root_dir=str(save_dir),
                max_epochs=cfg.get("pretrain_epochs", 25),
                callbacks=pretrain_callbacks,
                num_sanity_val_steps=cfg.num_sanity_val_steps,
                fast_dev_run=cfg.fast_dev_run,        
                accelerator="gpu" if torch.cuda.is_available() else None,
                devices=[int(cfg["device"].split(":")[-1])],
                enable_progress_bar=True,
                gradient_clip_val=cfg.get("gradient_clip_val", None),
                log_every_n_steps=5,
            )
            pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader

            # Save or use best checkpoint
            best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
            model = model.to(device)
            evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)

            # Optionally load best checkpoint to continue from that
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)






@hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
