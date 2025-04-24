import logging
from omegaconf import DictConfig
import pytorch_lightning as pl
from pathlib import Path
import torch
import wandb
from pytorch_lightning.callbacks import RichProgressBar

from src.utils.data_utils import prepare_dataset_and_transforms, prepare_test_dataloader
from src.utils import create_splitter
from src.callback import (
    EvaluateCallback, 
    EvalDiffusionCallback, 
    EvalAutoregressiveDiffusionCallback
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

def prepare_test_loader(cfg: DictConfig, transformed_data, test_splitter):
    """准备测试数据加载器"""
    return TrainDataLoader(
        dataset=Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=test_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"]
    )

def setup_test_callbacks(cfg: DictConfig, model, save_dir: Path):
    """设置测试回调"""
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
    
    callbacks.append(RichProgressBar())
    return callbacks

def setup_test_trainer(cfg: DictConfig, wandb_logger, callbacks):
    """设置测试Trainer"""
    return pl.Trainer(
        logger=wandb_logger,
        default_root_dir=cfg.save_dir,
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

def test_model(cfg: DictConfig):
    """主测试函数"""
    # 准备数据和模型
    test_loader, model, device, save_dir = prepare_test_dataloader(cfg, False)
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    
    # 设置保存目录
    save_dir = Path.cwd() / 'temp' / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    
    # 设置设备
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    
    # 设置wandb logger
    wandb_logger = setup_wandb_logger(cfg, save_dir)
    
    # 创建测试分割器
    test_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="test",
    )
    
    # 准备测试数据加载器
    test_loader = prepare_test_loader(cfg, transformed_data, test_splitter)
    
    # 加载预训练模型
    if cfg.get("load_pretrain_epochs", 0) > 0:
        pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(cfg.load_pretrain_epochs)-1)}.ckpt"
        if pretrain_ckpt_path.exists():
            model = load_pretrained_model(model, pretrain_ckpt_path, device)
    
    # 加载扩散训练模型
    if cfg.get("load_epochs", 0) > 0:
        diffusion_ckpt_path = save_dir / f"diff_{model.mode}_epoch_{str(int(cfg.load_epochs)-1)}.ckpt"
        if diffusion_ckpt_path.exists():
            model = load_pretrained_model(model, diffusion_ckpt_path, device)
    
    # 设置测试回调
    test_callbacks = setup_test_callbacks(cfg, model, save_dir)
    
    # 设置测试Trainer
    test_trainer = setup_test_trainer(cfg, wandb_logger, test_callbacks)
    
    # 运行测试
    test_trainer.test(model, dataloaders=test_loader)
