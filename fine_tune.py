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

from data import Dataset,TimeSeriesPairWrapper, Compose, RandomCrop, Normalize, Jittering, Scaling, TimeWarping, WindowSlicing, Permutation, MagnitudeWarping, Reverse, TimeShift, TimeMasking, FrequencyMasking, NewTimeSeriesPairWrapper
from transformer import CausalTransformer, LatentDiffusionTransformer, CausalTransformerDecoder
from blade_scheduler import Blade_NoiseScheduler as NoiseScheduler
import utils
from byol import DiffusionBYOL
from einops import rearrange
from sklearn.decomposition import PCA
from torch.optim.lr_scheduler import StepLR, OneCycleLR
import torch
from datautils import *


from pytorch_lightning.callbacks import Callback
from src.learner import transfer_weights
import os
from src.callback.transforms import RevInCB

from train import TransposeDataset

def mse_loss(predictions, targets):
    # Calculate the squared differences
    squared_diff = (predictions - targets) ** 2
    
    # Sum over the prediction length (T) axis
    squared_diff_sum = squared_diff.sum(dim=-1)
    
    # Average over channels (M) and batch
    mse_loss = squared_diff_sum.mean(dim=-1).mean()
    
    return mse_loss

class LinearClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x)

class Trainer(LightningModule):
    def __init__(self, model, linear_classifier,optimizer,lr_scheduler, cfg):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "optimizer"])
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg
        self.train_acc_sum = []
        self.train_acc_len = []
        self.val_acc_sum = []
        self.val_acc_len = []
        self.lr_scheduler=lr_scheduler
        self.vqvae_pretraining =False
        self.vqvae_pretrain_steps = 500
        self.fc = linear_classifier


    def configure_optimizers(self):
        
        self.scheduler = {
            'scheduler': OneCycleLR(self.optimizer, max_lr=1e-2, steps_per_epoch=530, epochs=3000),#StepLR(self.optimizer,  step_size=30, gamma=0.1),
            'interval': 'step'
        }
        return [self.optimizer],[self.scheduler]
    
    def training_step(self, batch, batch_idx):
        X, y = batch # Now the X is B,parirs[1,2],step_len,dim
        show=True if self.global_step % 200 == 0 and self.local_rank == 0 else False 
        current_lr = self.optimizer.param_groups[0]["lr"]
        self.log("lr", current_lr, prog_bar=True)
        
        target_x, _ = self.model.online_encoder(X)
        pred_x = self.fc(target_x[:,-7:,:])
        #print('pred_x:',pred_x.shape)
        loss = mse_loss(pred_x, y)
        self.log("mse_loss", loss, prog_bar=True)
        
        #acc = (pred.argmax(1) == y).float().sum()
        self.train_acc_sum.append(loss)
        self.train_acc_len.append(len(y))
        self.model.update_target_network(0.9996)

        # loss.backward()
        # self.optimizer.step()
        # self.lr_scheduler.step()

        return loss
    
    def on_train_epoch_end(self):
        # if self.vqvae_pretraining:
        #     return 
        mean_train_mse_loss = sum(self.train_acc_sum) / sum(self.train_acc_len)
        self.log("mean_train_mse_loss", mean_train_mse_loss, prog_bar=True)
        self.train_acc_sum = []
        self.train_acc_len = []


    def validation_step(self, batch, batch_idx):
        X, y = batch
        # if self.vqvae_pretraining:
        #     vqvae_loss = self.model.vq_vae(X,X, y)
        #     self.log("val_vqvae_loss", vqvae_loss, prog_bar=True)
        #     return vqvae_loss
        loss, linear_eval_loss, pred,_ = self.model(X, X, label=y,show=False, logger=self.trainer.logger)
        #acc = (pred.argmax(1) == y).float().sum()
        
        acc = torch.nn.functional.mse_loss(pred, y, reduction='sum')/y.shape[1]
        self.val_acc_sum.append(acc)
        self.val_acc_len.append(len(y))

    def on_validation_epoch_end(self):
        # if not self.vqvae_pretraining:
        val_mse_loss = sum(self.val_acc_sum) / sum(self.val_acc_len)
        self.log("mean_val_mse_loss", val_mse_loss, prog_bar=True)
        self.val_acc_sum = []
        self.val_acc_len = []


def fine_tune(cfg: DictConfig):
    log = logging.getLogger(__name__)
    # Initialize the linear classifier
    linear_classifier = LinearClassifier(input_dim=cfg.encoder.mlp_dim, output_dim=cfg.target_points)
    # Prepare DataLoaders using existing configuration
    dls = get_dls(cfg)
    train_dataset = TransposeDataset(dls.train.dataset)
    test_dataset = TransposeDataset(dls.test.dataset)
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        drop_last=True,
        persistent_workers=True,
    )

    log.info(f"Training on {len(train_loader) * cfg.batch_size} samples")

    val_loader = DataLoader(
        test_dataset,
        drop_last=False,
        shuffle=False,
        batch_size=cfg.get("eval_batch_size", cfg.batch_size), 
        num_workers=2,
        persistent_workers=True,
    )
    
    
    # Determine the number of variables (channels) in the dataset
    num_channels = dls.train.dataset[0][0].shape[1]  # Assuming (seq_len, channels)
    print(f"Number of variables (channels): {num_channels}")
    
    num_classes = cfg.target_points

    encoder = CausalTransformer(**cfg.encoder, num_classes=num_classes, channels=num_channels)
    decoder =CausalTransformerDecoder(**cfg.decoder, channels=num_channels)
    denoiser = LatentDiffusionTransformer(**cfg.denoiser)
    noise_scheduler = NoiseScheduler(
        num_timesteps=cfg.denoiser.steps,
        **cfg.noise_scheduler,
        )
    model = DiffusionBYOL(encoder, decoder, denoiser, noise_scheduler)
    
    # Load pretrained weights if available
    if cfg.pretrained_model:
        model = transfer_weights(cfg.pretrained_model, model)

    # Prepare the optimizer and learning rate scheduler∂
    lr = cfg.base_lr * cfg.batch_size * torch.cuda.device_count()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_decay_epochs, gamma=cfg.lr_decay_rate)
    
    wrapper = Trainer(
        model=model,
        linear_classifier=linear_classifier,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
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
        
        
    #save_callback = SaveModelCallback(save_interval=save_interval, save_path=save_path, model=model, optimizer=optimizer)
    cbs = RevInCB(dls.vars, denorm=True)
    callbacks = [
        cbs,
        ModelCheckpoint(
            save_last=True,
            every_n_epochs=cfg.eval_epochs,
        ),
        ModelSummary(max_depth=3),
    ]
    
    trainer = Trainer(
        logger=wandb,
        default_root_dir=cfg.log_dir,
        check_val_every_n_epoch=cfg.eval_epochs,
        max_epochs=cfg.epochs,
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="gpu",
        gradient_clip_val=1.0,
        log_every_n_steps=1,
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



@hydra.main(version_base="1.3", config_path="./", config_name="patch_train.yaml")
def main(cfg: DictConfig):
    # Your training or fine-tuning logic here
    if cfg.is_finetune or cfg.is_linear_probe:
        fine_tune(cfg)
        print("Fine-tuning completed.")
    else:
        print("No fine-tuning performed.")

if __name__ == "__main__":
    main()
