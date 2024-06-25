import logging
import copy
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
import lightning
from lightning import LightningModule
import hydra
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary
import numpy as np

from data import Dataset, Compose, RandomCrop, Normalize
from transformer import CausalTransformer, LatentDiffusionTransformer
from blade_scheduler import Blade_NoiseScheduler as NoiseScheduler
from byol import DiffusionBYOL

class Trainer(LightningModule):
    def __init__(self, model, optimizer, cfg):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer"])
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg

    def configure_optimizers(self):
        return self.optimizer
    
    def training_step(self, batch, batch_idx):
        X, y = batch

        loss = self.model(X, X)

        self.log("loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        pass

def run_training(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    
    log = logging.getLogger(__name__)

    print(cfg)

    # prepare dataset
    train_dataset = Dataset(
        **cfg.dataset,
        split="train",
    )

    test_dataset = Dataset(
        **cfg.dataset,
        split="test",
    )

    mean, std = train_dataset.get_mean_std()
    transform = Compose([
        RandomCrop(cfg.encoder.sequence_len),
        Normalize(mean, std),
    ])

    train_dataset.transform = transform
    test_dataset.transform = transform

    num_classes = len(train_dataset.metadata["class_values"])
    channels = train_dataset.X.shape[1]

    encoder = CausalTransformer(**cfg.encoder, num_classes=num_classes, channels=channels)
    denoiser = LatentDiffusionTransformer(**cfg.denoiser)
    noise_scheduler = NoiseScheduler(
        num_timesteps=cfg.denoiser.steps,
        **cfg.noise_scheduler,
        )
    model = DiffusionBYOL(encoder, denoiser, noise_scheduler)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        drop_last=True,
    )

    log.info(f"Training on {len(train_loader) * cfg.batch_size} samples")

    val_loader = DataLoader(
        test_dataset,
        drop_last=False,
        shuffle=False,
        batch_size=cfg.get("eval_batch_size", cfg.batch_size), 
        num_workers=0,
    )

    lr = cfg.base_lr * cfg.batch_size * torch.cuda.device_count()
    optimizer = Adam(model.trainable_parameters(), lr=lr, weight_decay=cfg.weight_decay)

    wrapper = Trainer(
        model=model,
        optimizer=optimizer,
        cfg=OmegaConf.to_container(cfg),
    )

    wandb = None
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb = lightning.pytorch.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
        )
        print(f"Wandb ID: {wandb.version}")

    callbacks = [
        ModelCheckpoint(
            save_last=True,
            every_n_epochs=cfg.eval_epochs,
        ),
        ModelSummary(max_depth=3),
    ]

    trainer = lightning.Trainer(
        logger=wandb,
        default_root_dir=cfg.log_dir,
        check_val_every_n_epoch=cfg.eval_epochs,
        max_epochs=cfg.epochs,
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="cpu",
        gradient_clip_val=1.0,
        log_every_n_steps=10,
    )

    for logger in trainer.loggers:
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    # To resume from a checkpoint rather than training from scratch,
    # set ckpt_path on the command line.
    trainer.fit(
        wrapper,
        train_loader,
        val_loader,
        ckpt_path=cfg.ckpt_path,
    )

@hydra.main(version_base="1.3", config_path="./", config_name="train.yaml")
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    main()