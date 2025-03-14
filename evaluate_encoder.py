
import torch
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from torchvision.utils import save_image

import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from pathlib import Path
# Context FID calculation helper
import json
import numpy as np
from scipy.stats import norm
import pandas as pd
from src.test_encoder import evaluate_autoencoder
import hydra
from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
import wandb
from omegaconf import DictConfig

from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
import lightning
import pytorch_lightning as pl
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from utils.data_utils import prepare_dataset_and_transforms
from sampler._base import explore_latent_noise
import logging
import torch
from utils import (
    create_splitter,
    MaskInput,
)
from utils.data_utils import load_pretrained_model
from omegaconf import OmegaConf
import yaml



def compute_crps(forecast_samples, observed):
    """
    Compute CRPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average CRPS over the prediction length.
    """
    num_samples, prediction_length = forecast_samples.shape
    crps_list = []
    for t in range(prediction_length):
        forecast_cdf = np.sort(forecast_samples[:, t])  # Empirical CDF
        observed_indicator = forecast_cdf >= observed[t]
        crps = np.mean((forecast_cdf - observed_indicator)**2)
        crps_list.append(crps)
    return np.mean(crps_list)



def compute_lps(forecast_samples, observed):
    """
    Compute LPS for a single time series.

    Args:
        forecast_samples (np.ndarray): Samples from the forecast distribution. Shape: (num_samples, prediction_length)
        observed (np.ndarray): Observed values. Shape: (prediction_length,)

    Returns:
        float: Average LPS over the prediction length.
    """
    mean_forecast = np.mean(forecast_samples, axis=0)  # Shape: (prediction_length,)
    std_forecast = np.std(forecast_samples, axis=0)  # Shape: (prediction_length,)
    lps_list = -norm.logpdf(observed, loc=mean_forecast, scale=std_forecast)
#     return np.mean(lps_list)

# def evaluate_autoencoder(
#     model,
#     data_loader,
#     save_dir="./evaluation_results",
#     wandb_logger=None,
#     num_examples=5,
#     channels_to_plot=3,
# ):
#     from pytorch_fid.fid_score import calculate_fid_given_paths  # Ensure you've installed pytorch-fid

#     device = next(model.encoder.parameters()).device
#     model.eval()
#     real_series_dir = os.path.join(save_dir, "real_samples")
#     generated_series_dir = os.path.join(save_dir, "generated_samples")
#     os.makedirs(save_dir, exist_ok=True)
#     os.makedirs(real_series_dir, exist_ok=True)
#     os.makedirs(generated_series_dir, exist_ok=True)

#     total_loss = 0.0
#     total_samples = 0
#     examples_saved = 0

#     # Metrics to compute
#     correlation_scores = []
#     discriminator_scores = []
#     predictive_scores = []
#     num_examples = 3
#     with torch.no_grad():
#         for batch_idx, batch in enumerate(data_loader):
#             batch = {
#                 k: v.to(device) if isinstance(v, torch.Tensor) else v
#                 for k, v in batch.items()
#             }

#             x, _, features = model._extract_features(batch)
#             if features is not None:
#                 features = features.to(device)

#             # Set t=0 for pretraining (no noise)
#             t = torch.zeros(x.shape[0], device=device, dtype=torch.long)
#             # print('t', t.shape)
#             # print('x', x.shape)
#             # print('features', features.shape)
#             # Encode and Decode
#             if model.mode== 'Gaussian':
#                 z, mu, log_var = model.encoder(x, t=t, features=features)
#             else:
#                 z, pi, mu, log_var, comp_idx = model.encoder(x, t=t, features=features)
#             recon = model.decoder(z, features)
#             # Compute MSE
#             loss = F.mse_loss(recon, x, reduction="sum").item()
#             total_loss += loss
#             total_samples += x.numel()
#             # Save Reconstructions
#             if examples_saved < num_examples:
#                 for i in range(x.size(0)):
#                     if examples_saved >= num_examples:
#                         break

#                     original = x[i].cpu().numpy()
#                     reconstructed = recon[i].cpu().numpy()

#                     plt.figure(figsize=(10, 4))
#                     for channel in range(min(channels_to_plot, original.shape[1])):
#                         plt.plot(
#                             original[:, channel],
#                             label=f"Original Channel {channel+1}",
#                         )
#                         plt.plot(
#                             reconstructed[:, channel],
#                             linestyle="--",
#                             label=f"Reconstructed Channel {channel+1}",
#                         )

#                     plt.legend()
#                     plt.title(f"Reconstruction Example {examples_saved + 1}")
#                     plt.xlabel("Time Steps")
#                     plt.ylabel("Value")

#                     plot_path = os.path.join(
#                         save_dir, f"reconstruction_{examples_saved + 1}.png"
#                     )
#                     plt.savefig(plot_path)
#                     plt.close()

#             # # Compute Correlational Score
#             # for i in range(x.size(0)):
#             #     corr_real, _ = pearsonr(
#             #         x[i].cpu().numpy().flatten(),
#             #         recon[i].cpu().numpy().flatten(),
#             #     )
#             #     correlation_scores.append(corr_real)

#             # # Discriminator Scores (if available)
#             # if hasattr(model, "discriminator"):
#             #     _, real_preds = model.discriminator(x, t)
#             #     _, fake_preds = model.discriminator(recon.detach(), t)
#             #     disc_score = (
#             #         -torch.mean(torch.log(real_preds) + torch.log(1.0 - fake_preds)).item()
#             #     )
#             #     discriminator_scores.append(disc_score)

#             # # Predictive Score (if predictor available)
#             # if hasattr(model, "predictor"):
#             #     pred_real = model.predictor(x)
#             #     pred_fake = model.predictor(recon)
#             #     pred_score = mean_squared_error(
#             #         pred_real.cpu().numpy(), pred_fake.cpu().numpy()
#             #     )
#             #     predictive_scores.append(pred_score)

#                     # if wandb_logger is not None:
#                     #     wandb_logger.experiment.log(
#                     #         {
#                     #             f"Reconstruction {examples_saved + 1}": wandb.Image(
#                     #                 plot_path
#                     #             )
#                     #         }
#                     #     )

#                     examples_saved += 1

#     # Compute Final Metrics
#     mse = total_loss / total_samples

#     # 1) FID Score Calculation (note this is for images, so we are using CSV
#     #    directories, which won't work by default for `calculate_fid_given_paths`.
#     #    If you truly want FID for time series, see instructions below for adapting
#     #    a time-series feature extractor.

#     avg_corr = np.mean(correlation_scores)
#     avg_disc = np.mean(discriminator_scores) if discriminator_scores else None
#     avg_pred = np.mean(predictive_scores) if predictive_scores else None

#     metrics = {
#         "MSE": mse,
#         #"FID": fid_score,
#         "Correlational Score": avg_corr,
#         "Discriminative Score": avg_disc,
#         "Predictive Score": avg_pred,
#     }

#     # Save Metrics
#     metrics_path = os.path.join(save_dir, "metrics.json")
#     with open(metrics_path, "w") as f:
#         json.dump(metrics, f, indent=4)

#     print(f"Metrics saved to {metrics_path}")
#     return metrics
            
def run_training(cfg: DictConfig):
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    print('Hey, we load the datasets')

    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    num_rolling_evals = int(len(dataset.test) / len(dataset.train))
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )
    #dataset = Cached(transformed_data)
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
                pretrain_metrics = evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
            else:
                model.pretrain_mode = True
                pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader
                # Save or use best checkpoint
                best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
                model = model.to(device)
                pretrain_metrics = evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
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
            pretrain_metrics = evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
            # Optionally load best checkpoint to continue from that
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)
    with open( save_dir / "pretrain_res.yaml", "w") as fp:
        yaml.dump(
            {"config": config_dict, "pretrain_metrics": pretrain_metrics, },
            fp,
        )
    # Now disable pretrain
    model.pretrain_mode = False  




@hydra.main(version_base="1.3", config_path="./configs", config_name="ucr_train.yaml")
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
