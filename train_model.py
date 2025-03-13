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
    plot_past_and_predicted,
    plot_dataset_samples,
    light_Evaluator,
)
from utils import evaluate_autoencoder
import src.diff_configs
from src.callback import EvaluateCallback
from sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance,ConsistencyGuidance   

import wandb
import random

from utils.data_utils import prepare_dataset_and_transforms
from sampler._base import explore_latent_noise

guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance, 'csm':ConsistencyGuidance}

def load_pretrained_model(model, pretrain_ckpt_path, device):
    #print('pretrain_ckpt_path',pretrain_ckpt_path)
    ckpt = torch.load(pretrain_ckpt_path, map_location=device)
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    # print("Missing keys:", missing_keys)
    # print("Unexpected keys:", unexpected_keys)
    #missing_cm_keys = [k for k in model.state_dict().keys() if k.startswith("cm.")]
    # for key in missing_cm_keys:
    #     # Map the cm key to an equivalent encoder key (modify as needed)
    #     corresponding_encoder_key = key.replace("cm.", "denoiser.")
    #     if corresponding_encoder_key in state_dict:
    #         state_dict[key] = state_dict[corresponding_encoder_key]
    #     else:
    #         raise KeyError(
    #             f"Cannot find corresponding encoder key for '{key}' in checkpoint!"
    #         )            
    #model.load_state_dict(state_dict, strict=True)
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
        print('Now we know the late was because the predictor')
        predictor = sampler.get_predictor(
            test_transform,
            batch_size=100 // num_samples,#1280 // num_samples,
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

        evaluator = light_Evaluator(calculate_owa=False,num_workers=12 )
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

        metrics = filter_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))
        # print(forecasts[0].samples.shape)
        # print(tss[0].shape)

    return results


            
            
def run_training(cfg: DictConfig):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    print('Hey, we load the datasets')

    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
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
    pretrain_epochs = cfg.get("pretrain_epochs", 100)
    load_pretrain_epochs = cfg.get("load_pretrain_epochs", 0)
    pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(load_pretrain_epochs)-1)}.ckpt"    
        # 2) If user wants pretrain stage0

    print("Hey, we just loaded the pretrained stage.")
    pretrain_loader = TrainDataLoader(
            dataset=Cached(transformed_data),  # or a subset
            batch_size=cfg["batch_size"],
            stack_fn=batchify,
            transform=training_splitter,
            # maybe no transform if you only want direct autoencoder, or same transform
            num_batches_per_epoch=cfg["num_batches_per_epoch"])
    pretrain_callbacks = [
        ModelCheckpoint(
            dirpath= save_dir,
            monitor="pretrain_loss",
            mode="min",
            filename="pretrain_{epoch}",
            save_top_k=-1,               # Save all checkpoints
            every_n_epochs=100,           # Save every 100 epochs
            save_on_train_epoch_end=True
        ),
        RichProgressBar(),
    ]
    pretrain_trainer = pl.Trainer(
        logger=wandb_logger,  # <--- important
        default_root_dir=str(save_dir),
        max_epochs=cfg.get("pretrain_epochs", 25),
        callbacks=pretrain_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=50,
        precision=32,
    )
    if cfg.get("do_pretrain", False):
        print('pretrain_ckpt_path',pretrain_ckpt_path)
        if pretrain_ckpt_path.exists():
            model=load_pretrained_model(model, pretrain_ckpt_path, device)
            if load_pretrain_epochs == pretrain_epochs:          
                evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)
            else:
                model.pretrain_mode = True
                pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader
                # Save or use best checkpoint
                best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
                model = model.to(device)
                evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)
                # Optionally load best checkpoint to continue from that
                if best_pretrain_ckpt:
                    model = model.load_from_checkpoint(best_pretrain_ckpt)
        else:
            # Enable pretrain mode
            print("Pretraining model stage")
            model.pretrain_mode = True
            # Pretrain trainer
            pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader
            # Save or use best checkpoint
            best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
            model = model.to(device)
            evaluate_autoencoder(model, pretrain_loader,save_dir,wandb_logger=wandb_logger)
            # Optionally load best checkpoint to continue from that
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)
    # Now disable pretrain
    model.pretrain_mode = False   
    diff_callbacks = []
    model = model.to(device)
    print('num_rolling_evals',num_rolling_evals)
    if cfg["use_validation_set"]:
        idx=1
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-cfg["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            cfg["prediction_length"], num_rolling_evals
        )
        print('Hey, we load the validation set')
        # diff_callbacks = [
        #     EvaluateCallback(
        #         context_length=cfg["context_length"],
        #         prediction_length=cfg["prediction_length"],
        #         sampler=cfg["sampler"],
        #         sampler_kwargs=cfg["sampler_params"],
        #         num_samples=cfg["num_samples"],
        #         model=model,
        #         transformation=transformation,
        #         test_dataset=dataset.test,
        #         val_dataset=val_data,
        #         eval_every=100,#cfg["eval_every"],
        #     )
        # ]
        subset_fraction = 0.08
        num_instances = int(len(dataset.test) * subset_fraction)
        num_val = int(len(val_data) * subset_fraction)


        # If dataset.test is indexable (like a list), you can do:
        sampled_test_dataset = random.sample(list(dataset.test), num_instances)
        sampled_val_data = random.sample(list(val_data), num_val)


        # Then pass sampled_test_dataset to your EvaluateCallback:
        diff_callbacks = [
            EvaluateCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=transformation,
                test_dataset=sampled_test_dataset,  # use the sampled subset here
                val_dataset=sampled_val_data,
                eval_every=100,
            )
        ]
    else:
        idx=0
        transformed_data = transformation.apply(training_data, is_train=True)

    #Create a process to initialize some random noise samples, and then we can use this to generate the samples on the latent, to see give the refer noise on the latent?
    
    

    dataset_name = cfg["dataset"]
    log_monitor = "diffusion_loss"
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
    print('save_dir',save_dir)
    checkpoint_callback = ModelCheckpoint(
        dirpath= str(save_dir),
        save_top_k=-1,               # Save all checkpoints
        every_n_epochs=100,           # Save every 100 epochs
        monitor=f"{log_monitor}",
        mode="min",
        filename="diff_{epoch:03d}",
        save_last=True,
        #save_weights_only=True,
    )
    diff_callbacks.append(checkpoint_callback)
    diff_callbacks.append(RichProgressBar())

    #plot_first(data_loader,wandb_logger,save_dir,name="original_test_sample")
    diff_trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=save_dir,
        check_val_every_n_epoch=100,#cfg.eval_every,
        max_epochs=cfg["max_epochs"],
        callbacks=diff_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=False,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=5,
        precision=16,
    )

    
    config_epoch = str(int(cfg["max_epochs"])-1)
    
    print('dataset_name: ',dataset_name)

    diffusion_ckpt_path = save_dir / f"diff_epoch_{config_epoch}.ckpt"
    print('diffusion_ckpt_path: ',diffusion_ckpt_path)
    
    if diffusion_ckpt_path.exists():
        logger.info(f"Loading {diffusion_ckpt_path}.")
        model=load_pretrained_model(model, diffusion_ckpt_path, device)
    else:
        diff_trainer.fit(model,  train_dataloaders=data_loader)
        best_file_path = diff_callbacks[idx].best_model_path
        if best_file_path:
            model = model.load_from_checkpoint(best_file_path)
    model = model.to(device)
    logger.info("Diffusion Training completed.")

    # if cfg.get("do_consistency", False):
    #     model.consistency_mode = True
    #     consistency_loader = data_loader
    #         # 3) Define any new trainer settings or callbacks for the consistency stage
    #     consistency_callbacks = [
    #             ModelCheckpoint(
    #                 dirpath=save_dir,
    #                 monitor="consistency_loss",
    #                 mode="min",
    #                 filename="consistency-{epoch}",
    #                 save_top_k=1,
    #                 every_n_epochs=5
    #             ),
    #             RichProgressBar(),
    #         ]
    #     consistency_trainer = pl.Trainer(
    #         default_root_dir=str(save_dir),
    #         max_epochs=cfg.get("consistency_epochs", 25),
    #         callbacks=consistency_callbacks,
    #         accelerator="gpu" if torch.cuda.is_available() else None,
    #         devices=[int(cfg["device"].split(":")[-1])],
    #         enable_progress_bar=True, )
    #     consistency_trainer.fit(model, train_dataloaders=consistency_loader)
    #     # 6) Reset flags if needed
    #     model.consistency_mode = False
    #     print("Consistency Training Complete!")
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    metrics = (evaluate_guidance(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
        if cfg.get("do_final_eval", True)
        else "Final eval not performed")
    with open( save_dir / "results.yaml", "w") as fp:
        yaml.dump(
            {
                "config": config_dict,
                "metrics": metrics,
            },
            fp,
        )


@hydra.main(version_base="1.3", config_path="./configs", config_name=None)
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
