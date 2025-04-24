import logging
from omegaconf import DictConfig
import pytorch_lightning as pl
from pathlib import Path
import torch
import wandb
import random
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar

from src.utils.data_utils import prepare_dataset_and_transforms, prepare_test_dataloader
from src.utils import create_splitter
from src.callback import (
    EvaluateCallback, 
    EvalDiffusionCallback, 
    EvalAutoregressiveDiffusionCallback, 
    EvalPretrainCallback
)
from src.sampler import (
    DDPMGuidance, 
    DDIMGuidance,
    latentDDPMGuidance, 
    latentDDIMGuidance,
    ConsistencyGuidance
)
from src.utils.train_utils import load_pretrained_model
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify

logger = logging.getLogger(__name__)

def setup_wandb_logger(cfg: DictConfig, save_dir: Path):
    """设置Wandb Logger"""
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb_logger = pl.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
            save_dir=str(save_dir)
        )
        logger.info(f"Wandb ID: {wandb_logger.version}")
        return wandb_logger
    return None

def prepare_pretrain_loader(cfg: DictConfig, transformed_data, training_splitter):
    """准备预训练数据加载器"""
    return TrainDataLoader(
        dataset=Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"]
    )

def setup_pretrain_callbacks(cfg: DictConfig, model, save_dir: Path):
    """设置预训练回调"""
    return [
        ModelCheckpoint(
            dirpath=save_dir,
            monitor="pretrain_loss",
            mode="min",
            filename="pretrain_{epoch}",
            save_top_k=-1,
            every_n_epochs=50,
            save_on_train_epoch_end=True
        ),
        RichProgressBar(),
        EvalPretrainCallback(
            context_length=cfg["context_length"],
            prediction_length=cfg["prediction_length"],
            sampler=cfg["sampler"],
            sampler_kwargs=cfg["sampler_params"],
            num_samples=cfg["num_samples"],
            model=model,
            transformation=model.transformation,
            test_loader=None,  # 将在后续设置
            val_dataset=None,  # 将在后续设置
            save_dir=str(save_dir),
            eval_every=20,
        ),
    ]

def setup_pretrain_trainer(cfg: DictConfig, wandb_logger, callbacks):
    """设置预训练Trainer"""
    return pl.Trainer(
        logger=wandb_logger,
        default_root_dir=str(cfg.save_dir),
        max_epochs=cfg.get("pretrain_epochs", 25),
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=100,
        precision=32,
    )

def setup_diffusion_callbacks(cfg: DictConfig, model, save_dir: Path):
    """设置扩散训练回调"""
    callbacks = []
    
    if cfg["use_validation_set"]:
        callbacks.append(
            EvalAutoregressiveDiffusionCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=model.transformation,
                test_loader=None,  # 将在后续设置
                val_dataset=None,  # 将在后续设置
                save_dir=str(save_dir),
                eval_every=20,
            )
        )
    
    callbacks.extend([
        ModelCheckpoint(
            dirpath=str(save_dir),
            save_top_k=-1,
            every_n_epochs=100,
            monitor="diffusion_loss",
            mode="min",
            filename="diff_{epoch:03d}",
            save_last=True,
        ),
        RichProgressBar()
    ])
    
    return callbacks

def prepare_diffusion_loader(cfg: DictConfig, transformed_data, training_splitter):
    """准备扩散训练数据加载器"""
    return TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

def setup_diffusion_trainer(cfg: DictConfig, wandb_logger, callbacks):
    """设置扩散训练Trainer"""
    return pl.Trainer(
        logger=wandb_logger,
        default_root_dir=cfg.save_dir,
        check_val_every_n_epoch=100,
        max_epochs=cfg["max_epochs"],
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=False,
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=100,
        precision=32,
    )

def train_model(cfg: DictConfig):
    """主训练函数"""
    # 准备数据和模型
    test_loader, model, device, save_dir = prepare_test_dataloader(cfg, True)
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    
    # 设置保存目录
    save_dir = Path.cwd() / 'temp' / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    
    # 设置设备
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    
    # 设置wandb logger
    wandb_logger = setup_wandb_logger(cfg, save_dir)
    
    # 创建训练分割器
    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )
    
    # 预训练阶段
    if cfg.get("do_pretrain", False):
        run_pretrain(cfg, model, transformed_data, training_splitter, wandb_logger, save_dir, device)
    
    # 扩散训练阶段
    run_diffusion_train(cfg, model, transformed_data, training_splitter, wandb_logger, save_dir, device)

def run_pretrain(cfg, model, transformed_data, training_splitter, wandb_logger, save_dir, device):
    """运行预训练阶段"""
    pretrain_loader = prepare_pretrain_loader(cfg, transformed_data, training_splitter)
    pretrain_callbacks = setup_pretrain_callbacks(cfg, model, save_dir)
    pretrain_trainer = setup_pretrain_trainer(cfg, wandb_logger, pretrain_callbacks)
    
    pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(cfg.load_pretrain_epochs)-1)}.ckpt"
    if pretrain_ckpt_path.exists():
        model = load_pretrained_model(model, pretrain_ckpt_path, device)
        if cfg.load_pretrain_epochs == cfg.pretrain_epochs:
            return
    else:
        model.pretrain_mode = True
        pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)

def run_diffusion_train(cfg, model, transformed_data, training_splitter, wandb_logger, save_dir, device):
    """运行扩散训练阶段"""
    model.pretrain_mode = False
    diff_callbacks = setup_diffusion_callbacks(cfg, model, save_dir)
    data_loader = prepare_diffusion_loader(cfg, transformed_data, training_splitter)
    diff_trainer = setup_diffusion_trainer(cfg, wandb_logger, diff_callbacks)
    
    diffusion_ckpt_path = save_dir / f"diff_{model.mode}_epoch_{str(int(cfg.max_epochs)-1)}.ckpt"
    if diffusion_ckpt_path.exists():
        model = load_pretrained_model(model, diffusion_ckpt_path, device)
    else:
        diff_trainer.fit(model, train_dataloaders=data_loader)
