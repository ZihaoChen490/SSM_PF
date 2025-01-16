# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import argparse
from pathlib import Path
from omegaconf import DictConfig, OmegaConf

import yaml
import torch
from tqdm.auto import tqdm
import lightning
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar

from gluonts.dataset.loader import TrainDataLoader, ValidationDataLoader
from gluonts.dataset.split import OffsetSplitter
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.dataset.field_names import FieldName


from arch.StateSpaceModel import BackboneModel
from utils.train_utils import get_lags_for_freq, create_splitter, create_transforms, filter_metrics, MaskInput, ConcatDataset
from arch.tsdiff_cond import god_dynamight_cond
import hydra
import diff_configs
from datasets import get_gts_dataset
from utils.data_utils import prepare_dataset_and_transforms
from utils.evaluator import evaluate_autoencoder

from utils import light_Evaluator

from sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance
guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance}

def create_model(config):
    model = god_dynamight_cond(
        **getattr(diff_configs, config["diffusion_config"]),
        freq=config["freq"],
        use_features=config["use_features"],
        use_lags=config["use_lags"],
        normalization=config["normalization"],
        context_length=config["context_length"],
        prediction_length=config["prediction_length"],
        lr=config["lr"],
        init_skip=config["init_skip"],
        noise_observed=config["noise_observed"],
    )
    model.to(config["device"])
    return model

# def evaluate_conditional(
#     config,
#     model: god_dynamight_cond,
#     test_dataset,
#     transformation,
#     num_samples=100,
# ):
#     logger.info(f"Evaluating with {num_samples} samples.")
#     logger.info(
#         f"Evaluating scenario '{config['missing_scenario']}' "
#         f"with {config['missing_values']:.1f} missing_values."
#     )

#     results = []

#     transformed_testdata = transformation.apply(test_dataset, is_train=False)
#     test_splitter = create_splitter(
#         past_length=config["context_length"] + max(model.lags_seq),
#         future_length=config["prediction_length"],
#         mode="test",
#     )

#     masking_transform = MaskInput(
#         FieldName.TARGET,
#         FieldName.OBSERVED_VALUES,
#         config["context_length"],
#         config["missing_scenario"],
#         config["missing_values"],
#     )
#     test_transform = test_splitter + masking_transform
#     print('Hey, we are here, before get_predictor')
#     predictor = model.get_predictor(
#         test_transform,
#         batch_size=1280,
#         device=config["device"],
#     )
#     forecast_it, ts_it = make_evaluation_predictions(
#         dataset=transformed_testdata,
#         predictor=predictor,
#         num_samples=num_samples,
#     )
    
#     forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
#     tss = list(ts_it)
#     evaluator = light_Evaluator()
#     metrics, _ = evaluator(tss, forecasts)
#     metrics = filter_metrics(metrics)
#     results.append(dict(**metrics))

#     return results

def evaluate_conditional(
    config,
    model: god_dynamight_cond,
    test_dataset,
    transformation,
    num_samples=100,
):
    logger.info(f"Evaluating with {num_samples} samples.")
    logger.info(
        f"Evaluating scenario '{config['missing_scenario']}' "
        f"with {config['missing_values']:.1f} missing_values."
    )

    results = []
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
    transformed_testdata = transformation.apply(test_dataset, is_train=False)
    test_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="test",
    )
    for missing_data_kwargs in missing_data_kwargs_list:
        sampler = Guidance(
                model=model,
                prediction_length=config["prediction_length"],
                num_samples=num_samples,
                **missing_data_kwargs,
                **sampler_kwargs,
            )

        masking_transform = MaskInput(
            FieldName.TARGET,
            FieldName.OBSERVED_VALUES,
            config["context_length"],
            config["missing_scenario"],
            config["missing_values"],
        )
        test_transform = test_splitter + masking_transform

        predictor =  sampler.get_predictor(
            test_transform,
            batch_size=360//num_samples,
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)
        evaluator = light_Evaluator()
        metrics, _ = evaluator(tss, forecasts)
        metrics = filter_metrics(metrics)
        results.append(dict(**metrics))

    return results

@hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
def main(cfg: DictConfig):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    num_rolling_evals = int(len(dataset.test) / len(dataset.train))
    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )

    if cfg["setup"] == "forecasting":
        cfg["missing_scenario"] = "none"
        cfg["missing_values"] = 0
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    masking_transform = MaskInput(
        FieldName.TARGET,
        FieldName.OBSERVED_VALUES,
        cfg["context_length"],
        cfg.get("train_missing_scenario", cfg["missing_scenario"]),
        cfg["missing_values"],
    )
    train_transform = training_splitter + masking_transform

    callbacks = []
    val_loader = None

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

        val_dataset = ConcatDataset(
            val_gen.generate_instances(
                cfg["prediction_length"], num_rolling_evals
            )
        )
        val_splitter = create_splitter(
            past_length=cfg["context_length"] + max(model.lags_seq),
            future_length=cfg["prediction_length"],
            mode="val",
        )
        transformed_valdata = transformation.apply(val_dataset, is_train=True)
        val_loader = ValidationDataLoader(
            transformed_valdata,
            batch_size=360,
            stack_fn=batchify,
            transform=val_splitter + masking_transform,
        )
        
        callbacks = []
        log_monitor = "valid_loss"
    else:
        transformed_data = transformation.apply(training_data, is_train=True)
        log_monitor = "train_loss"
    print('Hey, we load the datasets')
    dataset_name = cfg["dataset"]
    log_monitor = "diffusion_loss"

    filename = dataset_name + "-{epoch:03d}"

    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=train_transform,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath= save_dir,
        save_top_k=-1,               # Save all checkpoints
        every_n_epochs=5,           # Save every 100 epochs
        monitor=f"{log_monitor}",
        mode="min",
        filename=filename,
        save_last=True,
        save_weights_only=True,
    )

    callbacks.append(checkpoint_callback)
    callbacks.append(RichProgressBar())

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        max_epochs=cfg["max_epochs"],
        enable_progress_bar=True,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        default_root_dir=save_dir,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        check_val_every_n_epoch=5,#cfg["eval_every"],
    )
    logger.info(f"Logging to {trainer.logger.log_dir}")
    best_ckpt_path = save_dir / "best_checkpoint.ckpt"
    config_epoch = cfg["max_epochs"]
    best_file_path = dataset_name+f"-epoch={str(int(config_epoch)-1)}.ckpt"
    diffusion_ckpt_path = save_dir / best_file_path
    print('diffusion_ckpt_path: ',diffusion_ckpt_path)
    if diffusion_ckpt_path.exists():
        model.load_state_dict(torch.load(diffusion_ckpt_path)["state_dict"], strict=True)
    else:
        trainer.fit(model, train_dataloaders=data_loader, val_dataloaders=val_loader )
        if not best_ckpt_path.exists():
            print('checkpoint_callback.best_model_path: ',checkpoint_callback.best_model_path)
            torch.save(
                torch.load(checkpoint_callback.best_model_path)["state_dict"],
                best_ckpt_path,
            )
        logger.info(f"Loading {best_ckpt_path}.")
        best_state_dict = torch.load(best_ckpt_path)
        model.load_state_dict(best_state_dict, strict=True)
    logger.info("Training completed.")
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    metrics = (
        evaluate_conditional(cfg, model, dataset.test, transformation, num_samples=cfg["num_samples"])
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



if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
