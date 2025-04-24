import os
import random
import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig
import hydra
from pathlib import Path
import wandb
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

# Utility imports
from src.utils import metric, create_splitter, load_pretrained_model, load_diffusion_model
from src.utils.data_utils import prepare_dataset_and_transforms, prepare_test_dataloader, prepare_train_dataloader
from src.sampler import (
    latentDDPMGuidance, latentDDIMGuidance,
    ConsistencyGuidance, latentDDPMAutoReGuidance
)
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.utils.plot_utils import plot_batch_and_reconstruction, visual
import pytorch_lightning as pl






def to_device(batch, device):
    """Move tensors in batch to the given device."""
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    return batch


# ------------------ Training Helpers ------------------ #

def train_pretrain(cfg: DictConfig):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-pretrain",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        # GluonTS-based pretraining
        train_loader, val_loader = prepare_train_dataloader(cfg, mode='pretrain')
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )
        ckpt_cb = ModelCheckpoint(
            monitor='val_loss', mode='min', save_top_k=1,
            dirpath=cfg.checkpoint_dir, filename='pretrain-{epoch:02d}-{val_loss:.4f}'
        )
        trainer = Trainer(
            logger=wandb_logger,
            callbacks=[ckpt_cb],
            max_epochs=cfg.training.epochs
        )
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-pretrain",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name, mode='pretrain')
        wandb.finish()

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


def train_diffusion(cfg: DictConfig):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-diffusion",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        train_loader = prepare_train_dataloader(cfg, mode='diffusion')
        val_loader = prepare_val_dataloader(cfg, mode='diffusion')
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=False,
            diffusion_mode=cfg.diffusion_mode
        )
        ckpt_cb = ModelCheckpoint(
            monitor='val_loss', mode='min', save_top_k=1,
            dirpath=cfg.checkpoint_dir, filename='diffusion-{epoch:02d}-{val_loss:.4f}'
        )
        trainer = Trainer(logger=wandb_logger, callbacks=[ckpt_cb], max_epochs=cfg.training.epochs)
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-diffusion",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name, mode='diffusion')
        wandb.finish()

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


def train_finetune(cfg: DictConfig):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-finetune",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        train_loader = prepare_train_dataloader(cfg, mode='finetune')
        val_loader = prepare_val_dataloader(cfg, mode='finetune')
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=False,
            joint_finetune_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )
        ckpt_cb = ModelCheckpoint(
            monitor='val_loss', mode='min', save_top_k=1,
            dirpath=cfg.checkpoint_dir, filename='finetune-{epoch:02d}-{val_loss:.4f}'
        )
        trainer = Trainer(logger=wandb_logger, callbacks=[ckpt_cb], max_epochs=cfg.training.epochs)
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-finetune",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name, mode='finetune')
        wandb.finish()

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


# ------------------ Testing Helpers ------------------ #

def test_pretrain(cfg: DictConfig, test: bool = True):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-pretrain",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        test_loader = prepare_test_dataloader(cfg, mode='pretrain')
        ckpt = os.path.join(cfg.checkpoint_dir, 'best-pretrain.ckpt')
        model = GodDynaLightningModule.load_from_checkpoint(
            ckpt, cfg, pretrain_mode=True, diffusion_mode=cfg.diffusion_mode
        )
        trainer = Trainer(logger=wandb_logger)
        results = trainer.test(model, test_loader, ckpt_path=None) if test else []
        for k, v in (results[0] if results else {}).items():
            wandb_logger.experiment.log({k: v})
        return results

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-pretrain",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='pretrain')
        wandb.log(metrics)
        wandb.finish()
        return metrics

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


def test_diffusion(cfg: DictConfig, test: bool = True):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-diffusion",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        test_loader = prepare_test_dataloader(cfg, mode='diffusion')
        ckpt = os.path.join(cfg.checkpoint_dir, 'best-diffusion.ckpt')
        model = GodDynaLightningModule.load_from_checkpoint(
            ckpt, cfg, pretrain_mode=False, diffusion_mode=cfg.diffusion_mode
        )
        trainer = Trainer(logger=wandb_logger)
        results = trainer.test(model, test_loader, ckpt_path=None) if test else []
        for k, v in (results[0] if results else {}).items():
            wandb_logger.experiment.log({k: v})
        return results

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-diffusion",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='diffusion')
        wandb.log(metrics)
        wandb.finish()
        return metrics

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


def test_finetune(cfg: DictConfig, test: bool = True):
    seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-finetune",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        test_loader = prepare_test_dataloader(cfg, mode='finetune')
        ckpt = os.path.join(cfg.checkpoint_dir, 'best-finetune.ckpt')
        model = GodDynaLightningModule.load_from_checkpoint(
            ckpt, cfg, pretrain_mode=False, joint_finetune_mode=True, diffusion_mode=cfg.diffusion_mode
        )
        trainer = Trainer(logger=wandb_logger)
        results = trainer.test(model, test_loader, ckpt_path=None) if test else []
        for k, v in (results[0] if results else {}).items():
            wandb_logger.experiment.log({k: v})
        return results

    elif cfg.model.type == 'exp_dynamight':
        wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-finetune",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='finetune')
        wandb.log(metrics)
        wandb.finish()
        return metrics

    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


# ------------------ Experiment Launcher ------------------ #

def run_experiment(cfg: DictConfig):
    if cfg.run_mode == 'pretrain':
        train_pretrain(cfg)
    elif cfg.run_mode == 'train':
        train_diffusion(cfg)
    elif cfg.run_mode == 'finetune':
        train_finetune(cfg)
    elif cfg.run_mode == 'test_pretrain':
        test_pretrain(cfg)
    elif cfg.run_mode == 'test_diffusion':
        test_diffusion(cfg)
    elif cfg.run_mode == 'test_finetune':
        test_finetune(cfg)
    else:
        raise ValueError(f"Unknown run_mode: {cfg.run_mode}")


@hydra.main(version_base="1.3", config_path="./configs", config_name=None)

def train_pretrain(cfg):
    # Set random seeds for reproducibility
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # Branch on model type
    if cfg.model.type == "god_dynamight":
        # Prepare GluonTS-style data
        train_loader, val_loader = prepare_test_dataloader(cfg)
        # Instantiate the model (defined elsewhere according to cfg.model.name)
        model = instantiate_gluonts_model(cfg.model, cfg)
        # Initialize W&B
        wandb.init(project=cfg.wandb.project, config=vars(cfg), name=cfg.model.name)
        wandb_logger = WandbLogger(project=cfg.wandb.project, name=cfg.model.name, config=vars(cfg))
        # Define callbacks
        checkpoint_dir = cfg.checkpoints or "./checkpoints"
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=cfg.training.patience, mode="min", verbose=True),
            ModelCheckpoint(dirpath=checkpoint_dir, filename="best-{epoch}-{val_loss:.2f}", save_top_k=1),
            LearningRateMonitor(logging_interval="epoch")
        ]
        # Train with Lightning Trainer
        trainer = Trainer(
            max_epochs=cfg.training.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=cfg.gpus,
            callbacks=callbacks,
            logger=wandb_logger
        )
        trainer.fit(model, train_dataloader=train_loader, val_dataloaders=val_loader)
        # Optionally test/evaluate
        # forecast_it, ts_it = make_evaluation_predictions(dataset=test_data, predictor=trainer.model, num_samples=...)
        # evaluator = Evaluator(); agg_metrics, _ = evaluator(iter(tss), iter(forecasts))
        # wandb.log({"test/CRPS": agg_metrics["mean_wQuantileLoss"], ...})

    elif cfg.model.type == "exp_dynamight":
        # Prepare TimesNet experiment
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(cfg)
        model = exp.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        setting = f"{cfg.model.name}_{cfg.dataset.name}"
        # Create output dirs
        ckpt_path = os.path.join(cfg.checkpoints, setting)
        testres_path = os.path.join("./test_results", setting)
        os.makedirs(ckpt_path, exist_ok=True)
        os.makedirs(testres_path, exist_ok=True)
        # Initialize W&B
        wandb.init(project=cfg.wandb.project, name=setting, config=vars(cfg), dir=ckpt_path)
        # Run training and testing
        exp.train(setting)  # trains and saves best model to f"{ckpt_path}/checkpoint.pth"
        exp.test(setting)   # loads model and writes test results to disk
        # Load and log evaluation metrics
        metrics = np.load(os.path.join(testres_path, "metrics.npy"))
        wandb.log({
            "test/mae": metrics[0], "test/mse": metrics[1],
            "test/rmse": metrics[2], "test/mape": metrics[3],
            "test/mspe": metrics[4]
        })
        # Save the model checkpoint to W&B
        wandb.save(os.path.join(ckpt_path, "checkpoint.pth"))
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")


def train_pretrain(cfg):
    # Set random seeds for reproducibility
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # Branch on model type
    if cfg.model.type == "god_dynamight":
        # Prepare GluonTS-style data
        train_loader, val_loader = prepare_test_dataloader(cfg)
        # Instantiate the model (defined elsewhere according to cfg.model.name)
        model = instantiate_gluonts_model(cfg.model, cfg)
        # Initialize W&B
        wandb.init(project=cfg.wandb.project, config=vars(cfg), name=cfg.model.name)
        wandb_logger = WandbLogger(project=cfg.wandb.project, name=cfg.model.name, config=vars(cfg))
        # Define callbacks
        checkpoint_dir = cfg.checkpoints or "./checkpoints"
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=cfg.training.patience, mode="min", verbose=True),
            ModelCheckpoint(dirpath=checkpoint_dir, filename="best-{epoch}-{val_loss:.2f}", save_top_k=1),
            LearningRateMonitor(logging_interval="epoch")
        ]
        # Train with Lightning Trainer
        trainer = Trainer(
            max_epochs=cfg.training.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=cfg.gpus,
            callbacks=callbacks,
            logger=wandb_logger
        )
        trainer.fit(model, train_dataloader=train_loader, val_dataloaders=val_loader)
        # Optionally test/evaluate
        # forecast_it, ts_it = make_evaluation_predictions(dataset=test_data, predictor=trainer.model, num_samples=...)
        # evaluator = Evaluator(); agg_metrics, _ = evaluator(iter(tss), iter(forecasts))
        # wandb.log({"test/CRPS": agg_metrics["mean_wQuantileLoss"], ...})

    elif cfg.model.type == "exp_dynamight":
        # Prepare TimesNet experiment
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(cfg)
        model = exp.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        setting = f"{cfg.model.name}_{cfg.dataset.name}"
        # Create output dirs
        ckpt_path = os.path.join(cfg.checkpoints, setting)
        testres_path = os.path.join("./test_results", setting)
        os.makedirs(ckpt_path, exist_ok=True)
        os.makedirs(testres_path, exist_ok=True)
        # Initialize W&B
        wandb.init(project=cfg.wandb.project, name=setting, config=vars(cfg), dir=ckpt_path)
        # Run training and testing
        exp.train(setting)  # trains and saves best model to f"{ckpt_path}/checkpoint.pth"
        exp.test(setting)   # loads model and writes test results to disk
        # Load and log evaluation metrics
        metrics = np.load(os.path.join(testres_path, "metrics.npy"))
        wandb.log({
            "test/mae": metrics[0], "test/mse": metrics[1],
            "test/rmse": metrics[2], "test/mape": metrics[3],
            "test/mspe": metrics[4]
        })
        # Save the model checkpoint to W&B
        wandb.save(os.path.join(ckpt_path, "checkpoint.pth"))
    else:
        raise ValueError(f"Unsupported model type: {cfg.model.type}")

def train_pretrain(cfg):
    # 1. Reproducibility
    pl.seed_everything(cfg.seed, workers=True)  # sets PyTorch/NumPy/Python RNGs&#8203;:contentReference[oaicite:7]{index=7}

    # 2. W&B logger
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-pretrain",
        entity=cfg.wandb.entity
    )

    # 3. Branch on model type
    if cfg.model.type == 'god_dynamight':
        # Prepare GluonTS dataloaders for training/validation
        train_loader = prepare_train_dataloader(cfg)  # implement this to load train data
        val_loader   = prepare_val_dataloader(cfg)    # and validation data

        # Initialize the Lightning module in pretrain mode
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )

        # Checkpoint callback: save best model by val_loss
        checkpoint_cb = ModelCheckpoint(
            monitor='val_loss', 
            mode='min',
            save_top_k=1,
            dirpath=cfg.checkpoint_dir,
            filename='pretrain-{epoch:02d}-{val_loss:.4f}'
        )

        # 4. Trainer setup and fit
        trainer = pl.Trainer(
            logger=wandb_logger,
            callbacks=[checkpoint_cb],
            max_epochs=cfg.epochs
        )
        trainer.fit(model, train_loader, val_loader)
        # (Optionally, we could also call trainer.test(...) after fit if needed)

    elif cfg.model.type == 'exp_dynamight':
        # Initialize W&B (non-Lightning)
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-pretrain",
            entity=cfg.wandb.entity
        )

        # Instantiate and train Exp system (TimesNet/D3VAE, etc.)
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name)  # performs the pretraining loop internally

        _wandb.finish()
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")


def train_diffusion(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-diffusion",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        # Prepare data loaders (could be same as pretrain or specialized for diffusion)
        train_loader, val_loader = prepare_train_dataloader(cfg, mode='diffusion')
        # Lightning module with diffusion mode
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=False,
            diffusion_mode=cfg.diffusion_mode  # handles 'traditional' vs 'autoregressive'
        )

        checkpoint_cb = ModelCheckpoint(
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            dirpath=cfg.checkpoint_dir,
            filename='diffusion-{epoch:02d}-{val_loss:.4f}'
        )
        trainer = pl.Trainer(
            logger=wandb_logger,
            callbacks=[checkpoint_cb],
            max_epochs=cfg.epochs
        )
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-diffusion",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name, mode='diffusion')
        _wandb.finish()
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")


def train_finetune(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-finetune",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        train_loader, val_loader = prepare_train_dataloader(cfg, mode='finetune')

        # Initialize Lightning module in finetune mode (e.g., joint_finetune_mode=True)
        model = GodDynaLightningModule(
            cfg,
            pretrain_mode=False,
            joint_finetune_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )

        checkpoint_cb = ModelCheckpoint(
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            dirpath=cfg.checkpoint_dir,
            filename='finetune-{epoch:02d}-{val_loss:.4f}'
        )
        trainer = pl.Trainer(
            logger=wandb_logger,
            callbacks=[checkpoint_cb],
            max_epochs=cfg.epochs
        )
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-finetune",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(setting=cfg.wandb.name, mode='finetune')
        _wandb.finish()
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")


def test_pretrain(cfg, test=True):
    pl.seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-pretrain",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        # Prepare test dataloader
        test_loader = prepare_test_dataloader(cfg, mode='pretrain')

        # Load the best pretrain checkpoint
        pretrain_ckpt = os.path.join(cfg.checkpoint_dir, "best-pretrain.ckpt")
        model = GodDynaLightningModule.load_from_checkpoint(
            checkpoint_path=pretrain_ckpt,
            cfg=cfg,
            pretrain_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )

        trainer = pl.Trainer(logger=wandb_logger)
        if test:
            results = trainer.test(model, test_loader, ckpt_path=None)  # uses current weights (best loaded above)
            # Log metrics to W&B
            for metric_name, value in results[0].items():
                wandb_logger.experiment.log({metric_name: value})
        return results

    elif cfg.model.type == 'exp_dynamight':
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-pretrain",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='pretrain')
        _wandb.log(metrics)
        _wandb.finish()
        return metrics
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")


def test_diffusion(cfg, test=True):
    pl.seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-diffusion",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        test_loader = prepare_test_dataloader(cfg, mode='diffusion')
        diffusion_ckpt = os.path.join(cfg.checkpoint_dir, "best-diffusion.ckpt")
        model = GodDynaLightningModule.load_from_checkpoint(
            checkpoint_path=diffusion_ckpt,
            cfg=cfg,
            pretrain_mode=False,
            diffusion_mode=cfg.diffusion_mode
        )
        trainer = pl.Trainer(logger=wandb_logger)
        if test:
            results = trainer.test(model, test_loader, ckpt_path=None)
            for name, val in results[0].items():
                wandb_logger.experiment.log({name: val})
        return results

    elif cfg.model.type == 'exp_dynamight':
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-diffusion",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='diffusion')
        _wandb.log(metrics)
        _wandb.finish()
        return metrics
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")


def test_finetune(cfg, test=True):
    pl.seed_everything(cfg.seed, workers=True)
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-test-finetune",
        entity=cfg.wandb.entity
    )

    if cfg.model.type == 'god_dynamight':
        test_loader = prepare_test_dataloader(cfg, mode='finetune')
        finetune_ckpt = os.path.join(cfg.checkpoint_dir, "best-finetune.ckpt")
        model = GodDynaLightningModule.load_from_checkpoint(
            checkpoint_path=finetune_ckpt,
            cfg=cfg,
            pretrain_mode=False,
            joint_finetune_mode=True,
            diffusion_mode=cfg.diffusion_mode
        )
        trainer = pl.Trainer(logger=wandb_logger)
        if test:
            results = trainer.test(model, test_loader, ckpt_path=None)
            for name, val in results[0].items():
                wandb_logger.experiment.log({name: val})
        return results

    elif cfg.model.type == 'exp_dynamight':
        import wandb as _wandb
        _wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}-test-finetune",
            entity=cfg.wandb.entity
        )
        exp = Exp_Long_Term_Forecast(cfg)
        metrics = exp.test(setting=cfg.wandb.name, mode='finetune')
        _wandb.log(metrics)
        _wandb.finish()
        return metrics
    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")

    
# def test_pretrain(config, test=True):
#     test_loader, model, device, save_dir=prepare_test_dataloader(config, test)

#     load_pretrain_epochs = config.get("load_pretrain_epochs", 1000)
#     if test:
#         pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(load_pretrain_epochs)-1)}.ckpt"    
#         model=load_pretrained_model(model, pretrain_ckpt_path, device)
#     test_mse, test_mae = test_pretrain_model(config, model, test_loader, device, save_dir, test)
#     return test_mse, test_mae


def test_diffusion(config, test=True):
    test_loader, model, device, save_dir=prepare_test_dataloader(config, test)

    load_pretrain_epochs = config.get("load_pretrain_epochs", 1000)
    if test:
        pretrain_ckpt_path = save_dir / f"diff_{model.diffusion_mode}_epoch_{str(int(load_pretrain_epochs)-1)}.ckpt"    
        model= load_diffusion_model(model, pretrain_ckpt_path, device)
    test_mse, test_mae = test_diffusion_model(config, model, test_loader, device, save_dir, test)
    return test_mse, test_mae

def prepare_gluonts(cfg):
    """
    Build your GluonTS‐based model, data‐loaders, device and save_dir
    from the Hydra cfg, using your existing load_model / load_datasets.
    """
    # 1) Instantiate the model and find the torch device
    model, device = load_model(cfg)

    # 2) Build the train and test DataLoaders
    #    load_datasets returns (train_loader, test_loader, transformed_data, transformation, training_data, dataset)
    train_loader, test_loader, *_ = load_datasets(cfg)

    # 3) Make sure the model has a save_dir set, and actually create it
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir  # in case downstream code expects this

    return train_loader, test_loader, model, device, save_dir


def test_pretrain_model(config, model, test_loader, device, save_dir, test=True):
    folder_path = os.path.join(save_dir,'./test_results/')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    config_dict = OmegaConf.to_container(config, resolve=True)
    preds = []
    trues = []
    ############### test ##################
    model.eval()
    # Assuming 'model' is already instantiated; you can test various settings
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            past_target = batch["past_target"]
            future_target = batch["future_target"].unsqueeze(-1).clone()
               # For instance, iterate through different settings:
            batch = to_device(batch, device)
            # print('future_target.shape', future_target.shape)
            # print('batch["future_target"]', batch["future_target"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["future_observed_values"]', batch["future_observed_values"].shape)
            #batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            #batch["future_time_feat"] = None
            batch_y, scale_params, features = model._extract_features(batch)
            batch_y_np = batch_y.detach().cpu().numpy()  # shape [B, context+future, C]
            #print(features["past_observed_values"].shape)
            #print('scale_prarams',scale_params,scale_params.shape)
            #print('batch_y.shape',batch_y.shape)
            batch_y = batch_y.to(device)
            scale_params=scale_params.detach().cpu().numpy()
            true = batch_y[:, -model.prediction_length:, :].detach().cpu().numpy()
            batch_y[:, -model.prediction_length:, :] = torch.randn(batch_y[:, -model.prediction_length:, :].shape).to(device)
            t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
            z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
            x_recon = model.decoder(z_start, features)
            outputs = x_recon[:, -model.prediction_length:, :]
            outputs = outputs.detach().cpu().numpy()
            preds.append(outputs)
            trues.append(true)

            
            if i % 20 == 0:
                sample_idx=0
                inp = batch_y[:,:model.context_length,:].detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_y[:, -model.prediction_length:, 0:] = true#.to(model.device)

                x_recon = x_recon.detach().cpu().numpy()
                gt = np.concatenate((inp[sample_idx, :, -1], true[sample_idx, :, -1]), axis=0)
                pd_series = np.concatenate((inp[sample_idx, :, -1], outputs[sample_idx, :, -1]), axis=0)
                #print('gt.shape',gt.shape)
                #print('pd_series.shape',pd_series.shape)
                plot_batch_and_reconstruction(batch_y, x_recon, i,sample_idx=sample_idx, channel=0, save_dir=folder_path)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
            # 5) compute per‐sample MSE for this batch
            mse_batch = np.mean((outputs - true) ** 2, axis=(1, 2))   # shape -> (B,)

            # 6) visualize any "bad" samples
            for j, mse_val in enumerate(mse_batch):
                if mse_val > 100.0:
                    inp_ctx = batch_y_np[j, :model.context_length, 0]
                    gt      = np.concatenate([inp_ctx, true[j, :, 0]], axis=0)
                    pd      = np.concatenate([inp_ctx, outputs[j, :, 0]], axis=0)

                    print(f"[Batch {i}, Sample {j}] High MSE={mse_val:.2f}, plotting …")
                    plot_batch_and_reconstruction(
                        batch_y,
                        x_recon,
                        idx=i,
                        sample_idx=j,
                        channel=0,
                        save_dir=folder_path,
                    )
                    visual(gt, pd, os.path.join(folder_path, f"bad_b{i}_s{j}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    mse_batch = np.mean((outputs - true) ** 2, axis=(1, 2))
    for sample_idx, this_mse in enumerate(mse_batch):
        if this_mse > 100:
            visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    print('preds.shape',preds.shape)
    print('trues.shape',trues.shape)
    # Ensure correct shape
    assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
    true_values = trues[0, :, -1]
    predicted_values = preds[0, :, -1]
    plot_performance(true_values, predicted_values, save_dir)
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    
    
    
    print('preds.shape',preds.shape,trues.shape)
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    print(f"Test MSE: {mse}, Test MAE: {mae}")
    folder_result = os.path.join(save_dir, './results/')
    if not os.path.exists(folder_result):
        os.makedirs(folder_result)
    with open(f"{save_dir}/results/result_long_term_forecast.txt", "a") as f:
        f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
        f.write(f"mse: {mse}, mae: {mae}\n\n")
    np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
    np.save(os.path.join(folder_result, 'pred.npy'), preds)
    np.save(os.path.join(folder_result, 'true.npy'), trues)
    return mse, mae



            # for key, value in batch.items():
            #     print(f"Key: {key}, value: {value}")
            # batch_sample = {}
            # for key, value in batch.items():
            #     if torch.is_tensor(value):
            #         # Convert the entire tensor to a NumPy array.
            #         batch_sample[key] = value.detach().cpu().numpy()
            #     else:
            #         batch_sample[key] = value



            # full_series_list = []
            # # Now, for example, item_id may be an array or list of IDs.
            # item_ids = batch_sample.get("item_id", None)
            # if item_ids is None:
            #     # If there's no item_id field, use a default for each sample.
            #     num_samples = batch_sample["past_target"].shape[0]
            #     item_ids = [f"item_{i}" for i in range(num_samples)]
            # for item_idx in item_ids:
            #     past_idx_dict = batch_sample.get("past_indices")
            #     future_idx_dict = batch_sample.get("future_indices")
            #     if past_idx_dict is None or future_idx_dict is None:
            #         print("Index fields are missing!")
            #         return
            #     full_series = model.full_series_dict_test.get(item_idx)
            #     full_series_list.append(full_series)
            # # To be safe, we assume they're lists of dictionaries.
            # past_indices_list = batch["past_indices"]  # e.g., [{'start': ..., 'end': ...}, ...]
            # future_indices_list = batch["future_indices"]
            # print('past_indices_list',past_indices_list)
            # print('future_indices_list',future_indices_list)
            # print('full_series_list',len(full_series_list), full_series_list[0].shape)
            # # Build a list of true future sequences for the batch:
            # true_futures = []
            # for j in range(len(item_ids)):
            #     if full_series_list[j] is None:
            #         true_futures.append(None)
            #     else:
            #         ps = past_indices_list[j]
            #         fs = future_indices_list[j]
            #         # Here, we assume that the future indices refer to positions in the full series.
            #         start_idx = ps["end"] + 1  # For example, if past_indices end at the last observed index.
            #         end_idx = fs["end"]        # Depending on how you define slicing, adjust accordingly.
            #         true_future = np.expand_dims(full_series_list[j][start_idx : end_idx + 1], axis=-1)
            #         true_futures.append(true_future)
            
            # # Print out the shape or a summary of each true future sequence:
            # for j, seq in enumerate(true_futures):
            #     if seq is not None:
            #         print(f"Sample {j}: True future sequence length: {len(seq)}")
            #     else:
            #         print(f"Sample {j}: True future sequence not found.")
            #true_futures = np.stack(true_futures, axis=0)
            # raise ValueError
            # print('batch["future_time_feat"]', batch["future_time_feat"].shape)
            # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
            # print('batch["past_time_feat"]', batch["past_time_feat"].shape)
            # print('batch["past_target"]', batch["past_target"].shape)
            

# def test_diffusion_model(config, model, test_loader, device, save_dir, test=True):
#     folder_path = os.path.join(save_dir,'./test_results/')
#     if not os.path.exists(folder_path):
#         os.makedirs(folder_path, exist_ok=True)
#     config_dict = OmegaConf.to_container(config, resolve=True)
#     preds = []
#     trues = []
#     ############### test ##################
#     model.eval()
#     with torch.no_grad():
#         for i, batch in enumerate(test_loader):
#             past_target = batch["past_target"]
#             batch["future_target"] = torch.zeros(past_target.shape[0], model.prediction_length, device=device)
#             #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
#             batch = to_device(batch, device)
#             batch_y, _, features = model._extract_features(batch)
#             batch_y = batch_y.to(device)
#             t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
#             z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
#             x_recon = model.decoder(z_start, features)
#             outputs = x_recon[:, -model.prediction_length:, 0:]
#             batch_y_slice = batch_y[:, -model.prediction_length:, 0:].to(model.device)
#             outputs = outputs.detach().cpu().numpy()
#             x_recon = x_recon.detach().cpu().numpy()
#             batch_y_slice = batch_y_slice.detach().cpu().numpy()
#             # print('outputs.shape',outputs.shape)
#             # print('batch_y_slice.shape',batch_y_slice.shape)
#             preds.append(outputs)
#             trues.append(batch_y_slice)
#             if i % 20 == 0:
#                 inp = batch_y.detach().cpu().numpy()
#                 gt = np.concatenate((inp[0, :, -1], batch_y_slice[0, :, -1]), axis=0)
#                 pd_series = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
#                 #pd_series = x_recon[0, :, -1]
#                 visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
#     preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#     trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#     # print('preds.shape',preds.shape)
#     # print('trues.shape',trues.shape)
#     # Ensure correct shape
#     assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
#     true_values = trues[0, :, -1]
#     predicted_values = preds[0, :, -1]
#     plot_performance(true_values, predicted_values, save_dir)
#     preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
#     trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
#     mae, mse, rmse, mape, mspe = metric(preds, trues)
#     print(f"Test MSE: {mse}, Test MAE: {mae}")
#     folder_result = os.path.join(save_dir, './results/')
#     if not os.path.exists(folder_result):
#         os.makedirs(folder_result)
#     with open(f"{save_dir}/results/diffusion_results.txt", "a") as f:
#         f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
#         f.write(f"mse: {mse}, mae: {mae}\n\n")
#     np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
#     np.save(os.path.join(folder_result, 'pred.npy'), preds)
#     np.save(os.path.join(folder_result, 'true.npy'), trues)
#     return mse, mae


def test_diffusion_model(config, model, test_loader, device, save_dir, test=True):
    folder_path = os.path.join(save_dir,'./test_results/')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
    config_dict = OmegaConf.to_container(config, resolve=True)
    preds = []
    trues = []
    sampler = config["sampler"]
    if sampler == "ddpm":
        Guidance = latentDDPMGuidance
    elif sampler == "ddim":
        Guidance = latentDDIMGuidance
    elif sampler == "csm":
        Guidance = ConsistencyGuidance
    elif sampler == "auto_ddpm":
        Guidance = latentDDPMAutoReGuidance
    else:
        raise ValueError(f"Unknown sampler type: {sampler}")
    prediction_length = config["prediction_length"]
    og = Guidance(
                    model,
                    prediction_length,
                    num_samples=config["num_samples"],
                    **config["sampler_params"],
                )
    total_batches = len(test_loader)
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, total=total_batches, desc="Processing batches", leave=False)):
            past_target = batch["past_target"]
            batch["future_target"] = torch.zeros(past_target.shape[0], prediction_length, device=device)
            #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
            batch = to_device(batch, device)
            batch_y, _, features = model._extract_features(batch)
            true = batch_y[:, -model.prediction_length:, :].detach().cpu().numpy()
            batch_y[:, -model.prediction_length:, :] = 0
            t = torch.randint(0, model.timesteps, (batch_y.shape[0],), device=device).long()
            z_start, pi, mu, log_var, comp_idx = model.encoder(batch_y, t=t, features=features)            
            if model.diffusion_mode == "tradition":
                outputs = og(past_target = batch["past_target"], past_observed_values = batch["past_observed_values"], feat_static_cat = batch["feat_static_cat"], 
                            feat_static_real= batch["feat_static_real"], 
                            past_time_feat = batch["past_time_feat"],
                            future_time_feat = batch["future_time_feat"])
                x_recon = model.decoder(z_start, features)
                outputs = x_recon[:, -model.prediction_length:, :]
                outputs = outputs.detach().cpu().numpy()
                preds.append(outputs)
                trues.append(batch_y_slice)
            elif model.diffusion_mode == "autoregressive":
                
                
                outputs = outputs.detach().cpu().numpy()
            preds.append(outputs)
            trues.append(true)
            
            #print(features["past_observed_values"].shape)
            
            batch_y_slice = batch_y[:, -prediction_length:, :].to(model.device)
            
            #x_recon = x_recon.detach().cpu().numpy()
            batch_y_slice = batch_y_slice.detach().cpu().numpy()
            # print('outputs.shape',outputs.shape)
            # print('batch_y_slice.shape',batch_y_slice.shape)

            if i % 20 == 0:
                inp = batch_y.detach().cpu().numpy()
                gt = np.concatenate((inp[0, :, -1], batch_y_slice[0, :, -1]), axis=0)
                pd_series = np.concatenate((inp[0, :, -1], outputs[0, :, -1]), axis=0)
                #pd_series = x_recon[0, :, -1]
                visual(gt, pd_series, os.path.join(folder_path, f"{i}.pdf"))
    preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
    # print('preds.shape',preds.shape)
    # print('trues.shape',trues.shape)
    # Ensure correct shape
    assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
    true_values = trues[0, :, -1]
    predicted_values = preds[0, :, -1]
    plot_performance(true_values, predicted_values, save_dir)
    preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
    trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    print(f"Test MSE: {mse}, Test MAE: {mae}")
    folder_result = os.path.join(save_dir, './results/')
    if not os.path.exists(folder_result):
        os.makedirs(folder_result)
    with open(f"{save_dir}/results/diffusion_results.txt", "a") as f:
        f.write(str(config_dict) + "\n")  # Convert the dictionary to a string
        f.write(f"mse: {mse}, mae: {mae}, load epoch: {config['max_epochs']}\n\n")
    np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
    np.save(os.path.join(folder_result, 'pred.npy'), preds)
    np.save(os.path.join(folder_result, 'true.npy'), trues)
    return mse, mae

def plot_performance(true_values, predicted_values, save_dir):
    # Calculate errors
    errors = predicted_values - true_values
    squared_errors = errors ** 2
    absolute_errors = np.abs(errors)
    print("Mean absolute error:", np.mean(np.abs(errors)))
    print("Mean squared error:", np.mean(errors**2))
    print("Max error:", np.max(np.abs(errors)))
    print("Error quantiles:", np.percentile(np.abs(errors), [50, 75, 90, 95, 99]))
    # Calculate MSE and MAE
    mse = np.mean(squared_errors)
    mae = np.mean(absolute_errors)
    
    # Create subplots for visualization
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # Plot true vs predicted
    axs[0, 0].plot(true_values, label='True Values', color='blue', alpha=0.6)
    axs[0, 0].plot(predicted_values, label='Predicted Values', color='red', alpha=0.6)
    axs[0, 0].set_title('True vs Predicted')
    axs[0, 0].legend()

    # Plot error
    axs[0, 1].plot(errors, label='Prediction Errors', color='green')
    axs[0, 1].set_title('Prediction Errors')
    axs[0, 1].legend()

    # Plot squared errors for MSE
    axs[1, 0].plot(squared_errors, label='Squared Errors', color='orange')
    axs[1, 0].set_title(f'Squared Errors (MSE: {mse:.4f})')
    axs[1, 0].legend()

    # Plot absolute errors for MAE
    axs[1, 1].plot(absolute_errors, label='Absolute Errors', color='purple')
    axs[1, 1].set_title(f'Absolute Errors (MAE: {mae:.4f})')
    axs[1, 1].legend()

    # Display the plot
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, './test_results/performance.png'))
    plt.close()





def prepare_autots(cfg):
    """
    Turn the old argparse loader into exactly the same tuple
    (train_loader, test_loader, model, device, save_dir)
    that your GluonTS branch returns.
    """
    # 1) spin up the old Exp class
    Exp = Exp_Long_Term_Forecast  # or dispatch on auto_cfg.task_name
    exp = Exp(cfg)           # this will read auto_cfg.root_path, data_path, etc.

    # 2) it will create its own internal train/test loaders
    setting = cfg.model_id
    # training
    if cfg.is_training:
        exp.train(setting)
    # testing
    exp.test(setting)


    # 4) grab the model & device & a save_dir just like you're doing in the GluonTS branch
    model   = exp.model
    device  = exp.device
    save_dir = Path(exp.save_dir)  # wherever that exp put its outputs

    return model, device, save_dir

def run_experiment(config: DictConfig):
    """根据配置文件运行不同的实验模式"""
    # 设置随机种子
    if config.get("seed") is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
    
    # 根据配置选择运行模式
    if config.get("run_mode") == "train":
        from src.train import train_model
        train_model(config)
    elif config.get("run_mode") == "test":
        from src.test import test_model
        test_model(config)
    elif config.get("run_mode") == "pretrain":
        train_pretrain(config)
    elif config.get("run_mode") == "test_pretrain":
        test_pretrain(config, test=True)
    elif config.get("run_mode") == "diffusion":
        test_diffusion(config, test=False)
    elif config.get("run_mode") == "test_diffusion":
        train_diffusion(config, test=True)
    else:
        raise ValueError(f"Unknown run mode: {config.get('run_mode')}")

@hydra.main(version_base="1.3", config_path="./configs", config_name=None)
def main(cfg: DictConfig):
    run_experiment(cfg)

if __name__ == '__main__':
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    main()




