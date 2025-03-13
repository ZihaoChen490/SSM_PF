import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pathlib import Path
import random
import yaml
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from utils.data_utils import prepare_dataset_and_transforms
from utils import (
    create_splitter,
    filter_metrics,
    MaskInput,
    plot_first,
    plot_past_and_predicted,
    plot_dataset_samples,
    light_Evaluator,
)

from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.dataset.field_names import FieldName
from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from train_model import load_pretrained_model
from train_cond_model import evaluate_autoencoder
import pytorch_lightning as pl
import lightning




###########################
# Training Script for RL  #
###########################
def run_training_rl(cfg: DictConfig):
    # Prepare dataset, model, and transformation
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    print('Datasets loaded.')
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Create a training splitter (for the unconditional/diffusion part)
    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )
    if cfg["setup"] == "forecasting":
        cfg["missing_scenario"] = "BM-E"
        cfg["missing_values"] = cfg["prediction_length"]
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    masking_transform = MaskInput(
        FieldName.TARGET,
        FieldName.OBSERVED_VALUES,
        cfg["context_length"],
        cfg.get("train_missing_scenario", cfg["missing_scenario"]),
        cfg["missing_values"],
    )
    train_transform = training_splitter + masking_transform

    # Prepare a TrainDataLoader for the unconditional pretraining stage.
    pretrain_loader = TrainDataLoader(
        dataset=Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=train_transform,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    wandb_logger = None
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb_logger = lightning.pytorch.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
            save_dir=str(save_dir),
        )
        print(f"Wandb ID: {wandb_logger.version}")

    # ---------------------------
    # Pretraining Stage
    # ---------------------------
    pretrain_epochs = cfg.get("pretrain_epochs", 100)
    load_pretrain_epochs = cfg.get("load_pretrain_epochs", 0)
    pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(load_pretrain_epochs)-1)}.ckpt"
    
    pretrain_callbacks = [
        ModelCheckpoint(
            dirpath=save_dir,
            monitor="pretrain_loss",
            mode="min",
            filename="pretrain_{epoch}",
            save_top_k=-1,
            every_n_epochs=100,
            save_on_train_epoch_end=True,
        ),
        RichProgressBar(),
    ]
    pretrain_trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=str(save_dir),
        max_epochs=pretrain_epochs,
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
        print('Pretraining stage:')
        if pretrain_ckpt_path.exists():
            model = load_pretrained_model(model, pretrain_ckpt_path, device)
            if load_pretrain_epochs == pretrain_epochs:
                evaluate_autoencoder(model, pretrain_loader, save_dir, wandb_logger=wandb_logger)
            else:
                model.pretrain_mode = True
                pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)
                best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
                model = model.to(device)
                evaluate_autoencoder(model, pretrain_loader, save_dir, wandb_logger=wandb_logger)
                if best_pretrain_ckpt:
                    model = model.load_from_checkpoint(best_pretrain_ckpt)
        else:
            print("Pretraining model stage")
            model.pretrain_mode = True
            pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)
            best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
            model = model.to(device)
            evaluate_autoencoder(model, pretrain_loader, save_dir, wandb_logger=wandb_logger)
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)
    
    # Now disable pretrain mode; the model is now initialized by unconditional pretraining.
    model.pretrain_mode = False

    # ---------------------------
    # Diffusion Training Stage
    # ---------------------------
    diffusion_epochs = cfg.get("diffusion_epochs", 100)
    load_diffusion_epochs = cfg.get("load_diffusion_epochs", 0)
    diffusion_ckpt_path = save_dir / f"diffusion_epoch={str(int(load_diffusion_epochs)-1)}.ckpt"
    
    diffusion_callbacks = [
        ModelCheckpoint(
            dirpath=save_dir,
            monitor="diffusion_loss",
            mode="min",
            filename="diffusion_{epoch}",
            save_top_k=-1,
            every_n_epochs=10,
            save_on_train_epoch_end=True,
        ),
        RichProgressBar(),
    ]
    diffusion_trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=str(save_dir),
        max_epochs=diffusion_epochs,
        callbacks=diffusion_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=50,
        precision=32,
    )

    if cfg.get("do_diffusion", False):
        print('Diffusion training stage:')
        if diffusion_ckpt_path.exists():
            model = load_pretrained_model(model, diffusion_ckpt_path, device)
        else:
            # Ensure RL mode is off during diffusion training.
            model.rl_mode = False
            diffusion_trainer.fit(model, train_dataloaders=pretrain_loader)
            best_diffusion_ckpt = diffusion_callbacks[0].best_model_path
            model = model.to(device)
            if best_diffusion_ckpt:
                model = model.load_from_checkpoint(best_diffusion_ckpt)
    # End diffusion stage.

    # ---------------------------
    # RL Training Stage
    # ---------------------------
    # Set the RL flag to enable the RL training_step branch.
    model.rl_mode = True

    rl_callbacks = [
        ModelCheckpoint(
            dirpath=str(save_dir),
            save_top_k=-1,
            every_n_epochs=5,
            monitor="rl_loss",
            mode="min",
            filename="rl_{epoch:03d}",
            save_last=True,
        ),
        RichProgressBar(),
    ]
    # Create a TrainDataLoader for RL training (you may reuse the same transformation)
    train_dataloader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=train_transform,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    rl_trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=save_dir,
        max_epochs=cfg["max_epochs"],
        callbacks=rl_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=5,
        precision=16,
    )

    # Start RL training.
    rl_trainer.fit(model, train_dataloaders=train_dataloader)
    model = model.to(device)
    logger.info("RL Training completed.")

    # (Optional) Final evaluation of RL policy.
    # metrics = evaluate_guidance(cfg, model, dataset.test, transformation, save_dir, wandb_logger, num_samples=cfg["num_samples"])
    # with open(save_dir / "results.yaml", "w") as fp:
    #     yaml.dump({"config": OmegaConf.to_container(cfg, resolve=True), "metrics": metrics}, fp)



@hydra.main(version_base="1.3", config_path="./configs", config_name="train_rl.yaml")
def main(cfg: DictConfig):
    run_training_rl(cfg)

if __name__ == "__main__":
    import logging
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
