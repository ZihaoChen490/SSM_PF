import os, random
import numpy as np
import torch
torch.set_float32_matmul_precision("medium")  # or "medium"
import hydra
from pathlib import Path
from omegaconf import DictConfig
import pytorch_lightning as pl
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
import lightning
from pytorch_lightning.callbacks.early_stopping import EarlyStopping as PLEarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.exp.exp_classification import Exp_Classification  # add at top of file
from src.exp.exp_ETT import Exp_ETT  # add ETT experiment
from pytorch_lightning.utilities import rank_zero_info

def _is_global_rank0_env():
    # torchrun: RANK is set; PL spawn also sets LOCAL_RANK; SLURM uses SLURM_PROCID
    r = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    return r == 0

if not _is_global_rank0_env():
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_SILENT"] = "true"
    os.environ["WANDB_DISABLED"] = "true"   # strongest switch

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_logger(cfg: DictConfig, mode: str):
    save_dir = Path.cwd() / cfg.log_dir
    wandb_logger = lightning.pytorch.loggers.WandbLogger(
                entity=cfg.wandb.entity,
                mode="disabled" if not cfg.wandb.enable else "online",
                project=cfg.wandb.project,
                name=f"{cfg.wandb.name}-{mode}",
                save_dir=str(save_dir))
    return wandb_logger

def train_pipeline(cfg: DictConfig, mode: str):
    seed_everything(cfg.seed, workers=True)
    if cfg.model.type == 'god_dynamight':
        from src.utils.data_utils import prepare_train_dataloader, prepare_test_dataloader, create_dynamight_model
        train_loader, val_loader = prepare_train_dataloader(cfg, mode=mode)
        # instantiate your LightningModule
        model = create_dynamight_model(cfg )
        # set model modes
        model.save_dir = Path.cwd() / 'temp' / cfg.log_dir / cfg.wandb.project / cfg.wandb.name

        model.pretrain_mode = (mode=='pretrain')
        model.joint_finetune_mode = (mode=='finetune') or getattr(cfg.diffusion, 'joint_finetune_mode', False)
        # callbacks & epochs
        if mode == "pretrain":
            monitor = "val/classif_loss_epoch" if task_name == "classification" else "val_pretrain_loss"
            max_epochs = cfg.pretrain.get("epochs", 1000)
            ckpt_pattern = model.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            load_epoch = cfg.pretrain.get("load_pretrain_epochs")
        elif mode == "diffusion":
            monitor = "diffusion_loss"
            max_epochs = cfg.diffusion.get("epochs", 1000)
            ckpt_pattern = model.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            ckpt_pattern_dif = model.save_dir / f"diffusion_{cfg.diffusion.mode}-epoch={{:02d}}.ckpt"
            load_epoch = cfg.pretrain.get("load_pretrain_epochs") 
            load_diff_epoch = cfg.diffusion.get("load_pretrain", False)
        elif mode == "finetune":
            monitor = "val_finetune_loss"
            max_epochs = cfg.finetune.get("epochs", 1000)
            ckpt_pattern = model.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            ckpt_pattern_dif = model.save_dir / f"diffusion_{cfg.diffusion.mode}-epoch={{:02d}}.ckpt"
            load_epoch = cfg.pretrain.get("load_pretrain_epochs") 
            load_diff_epoch = cfg.diffusion.get("load_pretrain", False)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        # optional resume-from-pretrain for pretrain-mode
        print('load_epoch', load_epoch,'mode', mode)
        resume_ckpt = None
        if (mode == "pretrain" or mode=="diffusion") and load_epoch:
            resume_ckpt = str(ckpt_pattern).format(load_epoch - 1)
            print(f"[Train] will resume pretrain from: {resume_ckpt}")
        elif (mode == "diffusion" or mode=="finetune") and load_diff_epoch:
            resume_ckpt = str(ckpt_pattern_dif).format(load_diff_epoch - 1)
            print(f"[Train] will resume diffusion from: {resume_ckpt}")
        cbs =[]
        ckpt_cb = ModelCheckpoint(
            dirpath=model.save_dir,
            filename=f"{mode}-best",
            monitor=monitor, mode='min', save_top_k=1,
            verbose=True, )
        cbs += [ckpt_cb, RichProgressBar()]
        if cfg.train.use_amp:
            early_cb = PLEarlyStopping(
                monitor=monitor,
                patience=cfg.train.get('patience', 2),
                mode='min', verbose=True
            )
            cbs.append(early_cb)
        wandb_logger = None
        if cfg.wandb.enable:
            wandb_logger = get_logger(cfg, mode)
        # ─── 5) Devices & Strategy ─────────────────────────────────────────────────
        if cfg.device_config.use_multi_gpu:
            devices = len(cfg.device_config.devices.split(","))
            strategy = "ddp"
        else:
            devices = [int(cfg.device_config.device.split(":")[-1])]
            strategy = None
        trainer
        limit_train = cfg.data.get("num_batches_per_epoch", None)
        limit_val   = cfg.train.get("limit_val_batches",   20)
        # trainer
        trainer = pl.Trainer(
            logger=False,
            default_root_dir=model.save_dir,
            max_epochs=cfg.train.max_epochs,
            callbacks=cbs,
            num_sanity_val_steps=0,
            fast_dev_run=cfg.train.fast_dev_run,
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=devices,
            strategy=strategy,
            gradient_clip_val=cfg.get("gradient_clip_val", None),
            precision=16,
            check_val_every_n_epoch=10,
            limit_train_batches=limit_train,
            limit_val_batches=limit_val,
            sync_batchnorm=True,
            replace_sampler_ddp=True,
            detect_anomaly=True,
            )
        trainer.fit(model, train_loader, val_loader)

    elif cfg.model.type == 'exp_dynamight':
        # use your Exp wrapper
        print('cfg.model.params')
        is_classif = cfg.task_name == "classification" or getattr(cfg.data, "setup", "") == "classification"
        if is_classif:
            # You may want mode to be something like "classification" or reuse existing run_mode
            exp = Exp_Classification(cfg)
            # If Exp_Classification expects a mode argument, pass it; otherwise just call train()
            exp.train(mode=mode)
            return  # done
        print('cfg.model.params.diffusion_mode',cfg.model.params.diffusion_mode)
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train( mode=mode)

    elif cfg.model.type == 'dpad_imf_tree':
        # use D-PAD IMF tree model
        rank_zero_info('Using D-PAD IMF tree model')
        exp = Exp_Long_Term_Forecast(cfg)
        exp.train(mode=mode)

    elif cfg.model.type == 'exp_ETT':
        # use ETT experiment
        rank_zero_info('Using ETT experiment')
        exp = Exp_ETT(cfg)
        setting = f'{cfg.data.dataset}_{cfg.model.type}_sl{cfg.data.context_length}_pl{cfg.data.prediction_length}_ll{cfg.data.prediction_length}_bs{cfg.data.batch_size}_hd{cfg.model.params.d_model}_lv{cfg.model.params.depth}_dr{cfg.model.params.dropout}_ki{cfg.model.params.K_IMF}_rin0_s{cfg.seed}'
        exp.train(setting)
        return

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
        trainer = Trainer(logger=False, enable_checkpointing=False, default_root_dir=".",  devices=cfg.device_config.devices.split(",") if cfg.device_config.use_multi_gpu else [cfg.device_config.device.split(":")[-1]], accelerator='gpu')
        results = trainer.test(model, test_loader, ckpt_path=None)
        # log into W&B
        for k,v in (results[0] if results else {}).items():
            logger.experiment.log({k:v})
        return results

    elif cfg.model.type == 'exp_dynamight':
        is_classif = cfg.task_name == "classification" or getattr(cfg.data, "setup", "") == "classification"
        if is_classif:
            exp = Exp_Classification(cfg)
            return exp.test( mode=mode.split('_')[-1])
        exp = Exp_Long_Term_Forecast(cfg)
        return exp.test( mode=mode.split('_')[-1])

    elif cfg.model.type == 'dpad_imf_tree':
        # use D-PAD IMF tree model for testing
        rank_zero_info('Using D-PAD IMF tree model for testing')
        exp = Exp_Long_Term_Forecast(cfg)
        return exp.test(mode=mode.split('_')[-1])

    elif cfg.model.type == 'exp_ETT':
        # use ETT experiment for testing
        rank_zero_info('Using ETT experiment for testing')
        exp = Exp_ETT(cfg)
        setting = f'{cfg.data.dataset}_{cfg.model.type}_sl{cfg.data.context_length}_pl{cfg.data.prediction_length}_ll{cfg.data.prediction_length}_bs{cfg.data.batch_size}_hd{cfg.model.params.d_model}_lv{cfg.model.params.depth}_dr{cfg.model.params.dropout}_ki{cfg.model.params.K_IMF}_rin0_s{cfg.seed}'
        mse, mae = exp.test(setting, evaluate=1)
        print(f'ETT Test completed. MSE: {mse:.4f}, MAE: {mae:.4f}')
        return {'mse': mse, 'mae': mae}

    else:
        raise ValueError(f"Unknown model type: {cfg.model.type}")

@hydra.main(version_base="1.3", config_path="configs", config_name="run")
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