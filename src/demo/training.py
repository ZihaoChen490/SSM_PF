import torch
import numpy as np
from src.utils.train_utils import load_pretrained_model  # if used for loading model weights
from src.utils.plot_utils import Figure_3_plot_diffusion, animate_diffusion_evolution

import logging
from omegaconf import DictConfig, OmegaConf

import lightning
from pathlib import Path
import hydra

from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify


import wandb
import random
from src.test_encoder import evaluate_autoencoder, evaluate_guidance
from src.utils.data_utils import  prepare_dataset_and_transforms
from src.utils import create_splitter
from src.callback import EvaluateCallback, EvalDiffusionCallback, EvalAutoregressiveDiffusionCallback
from src.sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance,ConsistencyGuidance   
from run import test_pretrain_model, prepare_test_dataloader


import torch
import sys
from src.utils.train_utils import load_pretrained_model

guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance, 'csm':ConsistencyGuidance}
import pytorch_lightning as pl



def run_training(cfg: DictConfig, model, training_data, transformation, dataset, test_loader):
    num_rolling_evals = int(len(dataset.test) / len(dataset.train)) 

    print('Hey, we load the datasets')
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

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

    
    # test_pretrain_model(cfg, model, test_loader, device, save_dir)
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
        subset_fraction = 1
        num_instances = int(len(dataset.test) * subset_fraction)
        num_val = int(len(val_data) * subset_fraction)
        # If dataset.test is indexable (like a list), you can do:
        sampled_test_dataset = random.sample(list(dataset.test), num_instances)
        #sampled_val_data = random.sample(list(val_data), num_val)
        # Then pass sampled_test_dataset to your EvaluateCallback:
        diff_callbacks = [
            EvalAutoregressiveDiffusionCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=transformation,
                test_loader = test_loader,
                val_dataset=sampled_test_dataset,
                save_dir = str(save_dir),
                eval_every=100,
            )
        ]
    else:
        idx=0
        transformed_data = transformation.apply(training_data, is_train=True)
    dataset_name = cfg["dataset"]
    log_monitor = "diffusion_loss"
    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    print('save_dir',save_dir)
    model.save_dir = save_dir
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
        log_every_n_steps=100,
        precision=16,
    )
    
    config_epoch = str(int(cfg["max_epochs"])-1)
    
    print('dataset_name: ',dataset_name)

    diffusion_ckpt_path = save_dir / f"diff_{model.diffusion_mode}_epoch_{config_epoch}.ckpt"
    print('diffusion_ckpt_path: ',diffusion_ckpt_path)
    model.train()
    if diffusion_ckpt_path.exists():
        print(f"Loading {diffusion_ckpt_path}.")
        model=load_pretrained_model(model, diffusion_ckpt_path, device)
    else:
        diff_trainer.fit(model,  train_dataloaders=data_loader)
        best_file_path = diff_callbacks[idx].best_model_path
        if best_file_path:
            model = model.load_from_checkpoint(best_file_path)
    model = model.to(device)
    print("Diffusion Training completed.")


