import os, random
import numpy as np
import torch
import hydra
from pathlib import Path
from omegaconf import DictConfig
import pytorch_lightning as pl
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
import lightning

from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
# from src.god_dynamight import GodDynaLightningModule  # your import here
# from src.utils.metric import metric                # if you need later

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_logger(cfg: DictConfig, suffix: str):
    return WandbLogger(
        project=cfg.wandb.project,
        name=f"{cfg.wandb.name}-{suffix}",
        entity=cfg.wandb.entity
    )

def train_pipeline(cfg: DictConfig, mode: str):
    seed_everything(cfg.seed, workers=True)
    logger = get_logger(cfg, mode)

    # pick your dataloaders

    if cfg.model.type == 'god_dynamight':
        from src.utils.data_utils import prepare_train_dataloader, prepare_test_dataloader, create_dynamight_model
        train_loader, val_loader = prepare_train_dataloader(cfg, mode=mode)
        # instantiate your LightningModule
        model = create_dynamight_model(cfg )
        ckpt = ModelCheckpoint(
            monitor = 'val_loss',
            dirpath = model.save_dir,
            filename = f"{mode}" + "-{epoch:02d}-{val_loss:.4f}",
            save_top_k = 1,
            mode='min'
        )
        callbacks = [ckpt]
        # Early stopping in finetune
        if mode == 'finetune' and cfg.train.get('patience', 0) > 0:
            callbacks.append(EarlyStopping(
                monitor='val_loss', patience=cfg.train.patience, mode='min'
            ))
        wandb_logger = None
        if cfg.wandb.enable:
            wandb_logger = lightning.pytorch.loggers.WandbLogger(
                entity=cfg.wandb.entity,
                project=cfg.wandb.project,
                name=f"{cfg.wandb.name}-{mode}",
                save_dir=str(model.save_dir)
            )
        if cfg.device_config.use_multi_gpu:
            device_name = cfg.device_config.devices
        else:
            device_name = [int(cfg.device_config.device.split(':')[-1])]
        # trainer
        trainer = pl.Trainer(
            logger=wandb_logger,
            default_root_dir=model.save_dir,
            max_epochs=cfg.train.max_epochs,
            callbacks=callbacks,
            num_sanity_val_steps=0,
            fast_dev_run=cfg.train.fast_dev_run,
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=device_name,
            strategy="ddp" if cfg.device_config.use_multi_gpu else None,  # ℹ️ :contentReference[oaicite:1]{index=1}
            enable_progress_bar=True,
            gradient_clip_val=cfg.get("gradient_clip_val", None),
            log_every_n_steps=10,
            precision=32,
            check_val_every_n_epoch=10,
            limit_train_batches=100,  # <-- ADD THIS
            limit_val_batches=50,     # optionally limit validation batches
            )
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        # use your Exp wrapper
        print('cfg.model.params')
        print('cfg.model.params.diffusion_mode',cfg.model.params.diffusion_mode)
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train( mode=mode)

    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")

def test_pipeline(cfg: DictConfig, mode: str):
    seed_everything(cfg.seed, workers=True)
    logger = get_logger(cfg, f"test-{mode}")

    if cfg.model.type == 'god_dynamight':
        from src.utils.data_utils import prepare_train_dataloader, prepare_test_dataloader, create_dynamight_model
        # pick the right checkpoint
        test_loader = prepare_test_dataloader(cfg, mode=mode.split('_')[-1])  # e.g. 'test_pretrain'→'pretrain'
        ckpt_name = {
            'test_pretrain': "pretrain",
            'test_diffusion': "diffusion",
            'test_finetune': "finetune"
        }[mode]
        ckpt_path = os.path.join(cfg.checkpoint_dir, f"best-{ckpt_name}.ckpt")
        model = create_dynamight_model.load_from_checkpoint(
            ckpt_path,
            cfg,
            pretrain_mode   = (ckpt_name=='pretrain'),
            joint_finetune_mode = (ckpt_name=='finetune'),
            diffusion_mode  = cfg.model.params.diffusion_mode
        )
        trainer = Trainer(logger=logger, devices=cfg.device.gpus, accelerator='gpu')
        results = trainer.test(model, test_loader, ckpt_path=None)
        # log into W&B
        for k,v in (results[0] if results else {}).items():
            logger.experiment.log({k:v})
        return results

    elif cfg.model.type == 'exp_dynamight':
        exp = Exp_Long_Term_Forecast(cfg)
        return exp.test( mode=mode.split('_')[-1])

    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")

@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig):
    seed_all(cfg.seed)
    rm = cfg.run_mode
    if rm in ('pretrain','diffusion','finetune'):
        train_pipeline(cfg, rm)
    elif rm in ('test_pretrain','test_diffusion','test_finetune'):
        test_pipeline(cfg, rm)
    else:
        raise ValueError(f"Unknown run_mode: {rm}")

if __name__ == '__main__':
    main()