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
    filter_metrics,
    MaskInput,
     plot_first,
    light_Evaluator,
)
from utils.evaluator import evaluate_autoencoder
import diff_configs
from callback import EvaluateCallback
from sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance

import wandb

import matplotlib.pyplot as plt
import pandas as pd


from utils.data_utils import prepare_dataset_and_transforms
from sampler._base import explore_latent_noise

guidance_map = {"ddpm": latentDDPMGuidance, "ddim": DDIMGuidance}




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
        print('Now we know the late was because the predictor')
        predictor = sampler.get_predictor(
            test_transform,
            batch_size=360 // num_samples,#1280 // num_samples,
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        print('Sure, we finnished the make_evaluation_predictions it')
        # forecast_it, ts_it = make_evaluation_predictions_with_scaling(
        #     dataset=transformed_testdata,
        #     predictor=predictor,
        #     num_samples=num_samples,
        # )

        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)

        evaluator = light_Evaluator(calculate_owa=False,num_workers=4 )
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
            #evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)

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
            #evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)

            # Optionally load best checkpoint to continue from that
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)
    # Now disable pretrain
    model.pretrain_mode = False   
    callbacks = []
    model = model.to(device)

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

    #Create a process to initialize some random noise samples, and then we can use this to generate the samples on the latent, to see give the refer noise on the latent?
    
    

    dataset_name = cfg["dataset"]
    log_monitor = "train_loss"
    filename = dataset_name + "-{epoch:03d}"
    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )
    # for noise_scale in range(1, 20):
    #     explore_latent_noise(
    #         model,
    #         data_loader,
    #         device=None,
    #         max_batches=1,
    #         pca_components=2,
    #         save_dir=save_dir,
    #         num_plot_examples=3,
    #         noise_scale=noise_scale,
    #     )
    # raise ValueError("Stop here for debugging")
    # raise ValueError("Stop here for debugging")
    checkpoint_callback = ModelCheckpoint(
        dirpath= save_dir,
        save_top_k=-1,               # Save all checkpoints
        every_n_epochs=100,           # Save every 100 epochs
        monitor=f"{log_monitor}",
        mode="min",
        filename=filename,
        save_last=True,
        #save_weights_only=True,
    )
    callbacks.append(checkpoint_callback)
    callbacks.append(RichProgressBar())
    

    
    #print('callbacks',callbacks)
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
        log_every_n_steps=100,
    )

    #ckpt_path = save_dir / filename
    trainer.fit(
        model,
        train_dataloaders=data_loader,
        ckpt_path=cfg.ckpt_path,
    )
    
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    metrics = (
        evaluate_guidance(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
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
