import os
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import optim
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar
from pytorch_lightning.callbacks.early_stopping import EarlyStopping as PLEarlyStopping
import lightning
import pandas as pd
from src.utils.metrics import metric
from src.utils.tools import adjust_learning_rate, visual
from src.data.data_factory import data_provider
from src.arch.god_dynamight import god_dynamight
from src import diff_configs
from src.exp.exp_basic import Exp_Basic
from src.arch.exp_dynamight import ExpDynamight
from src.callback import  EvalExpPretrainCallback, EvalDiffusionCallback, NanRollbackCallback
from src.utils.dtw_metric import accelerated_dtw
from src.exp.diff_validation import no_latent_vali, cond_vali, ar_vali
from typing import Union
from src.sampler.latent_guidance import LatentGuidance
from pytorch_lightning.plugins.precision import MixedPrecisionPlugin
from torch.cuda.amp import GradScaler
import wandb
from src.utils.plot_utils import create_gif_from_folder
import torch
import pathlib
from pytorch_lightning.utilities import rank_zero_only

# Tell torch.load that pathlib.PosixPath is ok to unpickle
torch.serialization.add_safe_globals([pathlib.PosixPath])
import shutil
from datetime import datetime

from lightning_utilities.core.rank_zero import rank_zero_only


class CustomNativeMixedPrecisionPlugin(MixedPrecisionPlugin):
    def __init__(self, precision: int, device: torch.device):
        # call the base constructor
        super().__init__(precision=precision, device=device)

    def init_grad_scaler(self) -> GradScaler:
        # now you can inject your own init_scale, growth_interval, backoff_factor
        return GradScaler(
            init_scale=2**10,
            growth_interval=100,
            backoff_factor=0.8
        )


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        self.precision_mode = args.train.precision_mode
        super().__init__(args)
        self.precision_map = {
            "float32": 32,     # plain fp32
            "float64": 64,     # full fp64
            "mixed16": 16,     # AMP fp16
        }
        wandb.init(
            entity=self.args.wandb.entity,
            project=self.args.wandb.project,
            mode="offline" if not self.args.wandb.enable else "online",
            name=f"{self.args.wandb.name}-{self.args.model.type}")

        
    def _build_model(self) -> torch.nn.Module:
        # build god_dynamight or fallback model
        base = getattr(diff_configs, self.args.diffusion_config).copy()
        bp = base["backbone_parameters"].copy()
        bp.update({
            "input_dim":  self.args.model.params.enc_in,
            "output_dim": self.args.model.params.c_out,
        })
        base["backbone_parameters"] = bp
        common = dict(
            **base,
            freq               = self.args.data.freq,
            context_length     = self.args.data.context_length,
            prediction_length  = self.args.data.prediction_length,
            lr                 = self.args.train.learning_rate,
            init_skip          = self.args.model.params.init_skip,
            num_components     = self.args.model.params.num_components,
            num_channels       = self.args.num_channels,
            diffusion_mode     = self.args.model.params.diffusion_mode,
            encoder_type       = self.args.model.encoder_type,
            encoder_kwargs     = self.args.model.encoder_kwargs,
            use_features       = self.args.model.params.use_features,
            normalization      = self.args.model.params.normalization,
        )
        if self.args.model in ("god_dynamight", "unconditional"):
            ModelClass = god_dynamight
            extras = dict(
                model_type = "god_dynamight",
                use_lags   = self.args.model.params.use_lags,
            )
        else:
            ModelClass = ExpDynamight
            extras = dict(
                model_type   = "exp_dynamight",
                num_features = self.args.num_features,
                use_lags     = False,
                task_feat    = self.args.data.features,
                use_warmup_padding= self.args.model.params.use_warmup_padding,
                warmup_padding_epochs=self.args.model.params.warmup_padding_epochs,
 
            )
        # 5) instantiate and send to device
        model = ModelClass(**common, **extras).to(self.device)
        model.save_dir = self.save_dir            
        return  model.double() if self.precision_mode == "float64" else model.float()


    def _get_data(self, flag: str) -> Tuple[Any, Any]:
        # returns (dataset, dataloader)
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.lr)

    def _select_criterion(self):
        return nn.MSELoss()

    def vali( self, test_data, loader, mode: str = "pretrain",) -> dict[str, float]:
        """
        Compute predictions on `loader` and return a dict of metrics (mae/mse/etc).
        Mirrors the manual test loop but for validation.
        """
        self.model.eval()
        preds, trues = [], []

        with torch.no_grad():
            for batch in loader:
                bx, by, x_mark, y_mark = [t.float().to(self.device) for t in batch]

                # build the input
                dec_inp = torch.cat([
                    by[:, : self.args.data.label_length, :],
                    torch.zeros_like(by[:, -self.args.data.prediction_length :, :])
                ], dim=1).to(self.device)
                x_in = torch.cat([bx, dec_inp], dim=1)

                B, T, C = x_in.shape
                x_flat = x_in.permute(0, 2, 1).reshape(B * C, T, 1)

                # features
                if self.args.model.params.use_features:
                    feats = torch.cat([x_mark, y_mark], dim=1)
                    feats = feats.unsqueeze(1)\
                                .expand(-1, C, -1, -1)\
                                .reshape(B * C, feats.shape[2], feats.shape[3])
                else:
                    feats = None
                if self.args.train.use_amp:
                    with torch.cuda.amp.autocast():
                        # run the right forward pass
                        if mode == "pretrain":
                            t0 = torch.zeros(x_flat.size(0), dtype=torch.long, device=self.device)
                            z, *_ = self.model.encoder(x_flat, t=t0, features=feats)
                            out = self.model.decoder(z, feats)

                        elif mode in ("diffusion", "finetune"):
                            dm = self.model.diffusion_mode
                            if dm == "conditional":
                                out = cond_vali(self.model, x_flat, feats)
                            elif dm == "autoregressive":
                                out = ar_vali(self.model, x_flat, feats)
                            elif dm == "no_latent":
                                out = no_latent_vali(self.model, x_flat, feats)
                            else:
                                raise ValueError(f"Unsupported diffusion mode: {dm}")

                        else:
                            raise ValueError(f"Unknown mode: {mode}")
                else:
                    # run the right forward pass
                    if mode == "pretrain":
                        t0 = torch.zeros(x_flat.size(0), dtype=torch.long, device=self.device)
                        z, *_ = self.model.encoder(x_flat, t=t0, features=feats)
                        out = self.model.decoder(z, feats)

                    elif mode in ("diffusion", "finetune"):
                        dm = self.model.diffusion_mode
                        if dm == "conditional":
                            out = cond_vali(self.model, x_flat, feats)
                        elif dm == "autoregressive":
                            out = ar_vali(self.model, x_flat, feats)
                        elif dm == "no_latent":
                            out = no_latent_vali(self.model, x_flat, feats)
                        else:
                            raise ValueError(f"Unsupported diffusion mode: {dm}")

                    else:
                        raise ValueError(f"Unknown mode: {mode}")
                # keep only the last prediction_length steps
                out = out[:, -self.args.data.prediction_length :, :]
                # gather the ground truth
                y_seq = torch.cat([bx, by], dim=1).permute(0, 2, 1).reshape(B * C, T, 1)
                y_true = y_seq[:, -self.args.data.prediction_length :, :]

                preds.append(out.detach().cpu().numpy())
                trues.append(y_true.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        # inverse‐scale if needed
        if test_data.scale and self.args.inverse:
            shape = trues.shape
            preds = test_data.inverse_transform(preds.reshape(-1, shape[-1])).reshape(shape)
            trues = test_data.inverse_transform(trues.reshape(-1, shape[-1])).reshape(shape)

        # compute metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        results = {
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "mspe": mspe,
        }
        print(f"Validation results ({mode}): {results}")

        self.model.train()
        return results




    def train(
        self, 
        mode: str = 'pretrain'
    ) -> Tuple[torch.nn.Module, Any, Any, torch.device, str]:
        """
        Unified training for pretrain, diffusion, and finetune modes
        """
        # ─── 1) Data ────────────────────────────────────────────────────────────────
        _, train_loader = self._get_data("train")
        val_dataset, val_loader = self._get_data("val")
        if self.args.train.use_validation_set:
            test_dataset, test_loader = self._get_data("test")
        else:
            test_loader = None
        val_loader   = val_loader if self.args.train.use_validation_set else None
        # set model modes
        self.model.pretrain_mode = (mode=='pretrain')
        self.model.joint_finetune_mode = (mode=='finetune') or getattr(self.args.diffusion, 'joint_finetune_mode', False)
        # callbacks & epochs
        if mode == "pretrain":
            monitor = "val_pretrain_loss"
            max_epochs = self.args.pretrain.get("epochs", 1000)
            ckpt_pattern = self.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            load_epoch = self.args.pretrain.get("load_pretrain_epochs")
            load_diff_epoch=None
        elif mode == "diffusion":
            monitor = "val_diffusion_loss"
            max_epochs = self.args.diffusion.get("epochs", 1000)
            ckpt_pattern = self.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            ckpt_pattern_dif = self.save_dir / f"diffusion_{self.args.diffusion.mode}-epoch={{:02d}}.ckpt"
            load_epoch = self.args.pretrain.get("load_pretrain_epochs") 
            load_diff_epoch = self.args.diffusion.get("load_pretrain", False)
        elif mode == "finetune":
            monitor = "val_finetune_loss"
            max_epochs = self.args.finetune.get("epochs", 1000)
            ckpt_pattern = self.save_dir / "pretrain" / "pretrain-epoch={:02d}.ckpt"
            ckpt_pattern_dif = self.save_dir / f"diffusion_{self.args.diffusion.mode}-epoch={{:02d}}.ckpt"
            load_epoch = self.args.pretrain.get("load_pretrain_epochs") 
            load_diff_epoch = self.args.diffusion.get("load_pretrain", False)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        # resume_ckpt = None
        if mode == "pretrain" and not self.args.pretrain.get("load_pretrain_epochs"):
            # if there's an existing pretrain directory (with best) and we're not explicitly resuming, archive it
            self._archive_pretrain_dir()

        # optional resume-from-pretrain or diffusion checkpoints
        print(f"load_epoch={load_epoch}, load_diff_epochs={load_diff_epoch}, mode={mode}")
        resume_ckpt = None
        if mode == "pretrain" and load_epoch:
            # strictly pretrain
            resume_ckpt = str(ckpt_pattern).format(load_epoch - 1)
            print(f"[Train] will resume pretrain from: {resume_ckpt}")
            self._archive_loaded_pretrain_ckpt_and_metrics(resume_ckpt, mode)

        elif mode == "diffusion":
            # try diffusion checkpoint first
            if load_diff_epoch:
                ckpt_path = str(ckpt_pattern_dif).format(load_diff_epoch - 1)
                if os.path.exists(ckpt_path):
                    resume_ckpt = ckpt_path
                    print(f"[Train] will resume diffusion from: {resume_ckpt}")
            # fallback to pretrain if diffusion ckpt not found
            if resume_ckpt is None and load_epoch:
                resume_ckpt = str(ckpt_pattern).format(load_epoch - 1)
                print(f"[Train] diffusion ckpt not found, falling back to pretrain: {resume_ckpt}")

        elif mode == "finetune" and load_diff_epoch:
            # finetune always loads a diffusion ckpt
            resume_ckpt = str(ckpt_pattern_dif).format(load_diff_epoch - 1)
            print(f"[Train] will resume diffusion (for finetune) from: {resume_ckpt}")

        # callbacks
        # cbs = [ NanRollbackCallback(
        #     warmup_epochs=3,
        #     monitor = "val_pretrain_loss" if mode=="pretrain" else "val_diffusion_loss"
        # ) ]
        cbs = []
        if self.args.train.use_validation_set:
            EvalCB = EvalDiffusionCallback if mode == "diffusion" else EvalExpPretrainCallback
            cbs.append(EvalCB(
                                test_loader=test_loader,
                                val_dataset=val_dataset,
                                context_length=self.args.data.context_length,
                                prediction_length=self.args.data.prediction_length,
                                eval_every=self.args.train.get("eval_every", 10),
                                save_dir=self.save_dir,
                                mode=mode,
                                test_data=val_dataset,))
        ckpt_cb = ModelCheckpoint(
            dirpath=self.save_dir,
            filename=f"{mode}-best",
            monitor=monitor, mode='min', save_top_k=1,
            verbose=True, )
        #cbs += [ckpt_cb, RichProgressBar()]
        cbs += [ckpt_cb]
        if self.args.train.use_amp:
            early_cb = PLEarlyStopping(
                monitor=monitor,
                patience=self.args.train.get('patience', 5),
                mode='min', verbose=True
            )
            cbs.append(early_cb)

        wandb_logger = None
        if self.args.wandb.enable:
            wandb_logger = lightning.pytorch.loggers.WandbLogger(
                entity=self.args.wandb.entity,
                project=self.args.wandb.project,
                name=f"{self.args.wandb.name}-{mode}",
                save_dir=str(self.save_dir)
            )
        # ─── 5) Devices & Strategy ─────────────────────────────────────────────────
        if self.args.device_config.use_multi_gpu:
            devices = len(self.args.device_config.devices.split(","))
            strategy = "ddp_find_unused_parameters_true"
        else:
            devices = [int(self.args.device_config.device.split(":")[-1])]
            # strategy = None
            strategy = "auto"  # use auto to allow single GPU or CPU fallback

        # trainer
        limit_train = self.args.data.get("num_batches_per_epoch", None)
        limit_val   = self.args.train.get("limit_val_batches",   None)
        precision_value = self.precision_map[self.precision_mode]
        use_native = (precision_value == 16)
        plugins = []
        if precision_value == 16:
            # plugins = [ CustomNativeMixedPrecisionPlugin(precision="16-mixed", device="cuda") ]
            plugins = []
            precision = "16-mixed"
        else:
            precision = "32-true"  # Default to full precision
        trainer = pl.Trainer(
            logger=wandb_logger,
            default_root_dir=self.save_dir,
            max_epochs=max_epochs,
            callbacks=cbs,
            accelerator="gpu" if torch.cuda.is_available() else None,
            devices=devices,
            strategy=strategy,
            precision=precision, #self.precision_map[self.precision_mode],
            # gradient_clip_val=self.args.train.get("gradient_clip_val"),
            check_val_every_n_epoch=self.args.train.get("check_val_every_n_epoch", 10) if self.args.train.use_validation_set else 0,
            detect_anomaly=False,
            # amp_level=None,
            plugins=plugins,
            limit_val_batches=limit_val,
            limit_train_batches=limit_train,
            # amp_backend = "native" if use_native else None,
            gradient_clip_algorithm="norm",
            enable_progress_bar=False,
        )
        if resume_ckpt and self._load_checkpoint(resume_ckpt):
            # resume training
            trainer.fit(self.model, train_loader, val_loader)
        else:
            # fresh training
            print(f"[Train] Starting {mode} for {max_epochs} epochs…")
            trainer.fit(self.model, train_loader, val_loader)
        best_ckpt = ckpt_cb.best_model_path
        print("🎉 best model saved at:", best_ckpt)

        if best_ckpt:
            self.model = type(self.model).load_from_checkpoint(
                best_ckpt, **vars(self.args)
            )
        if test_loader:
            trainer.test(self.model, dataloaders=test_loader)
        return self.model, train_loader, test_loader, self.device, self.save_dir


    def _manual_test(self, test_loader, test_data):
        """Your hand‐rolled loop for small datasets."""
        preds, trues = [], []
        for bx, by, x_mark, y_mark in test_loader:
            bx, by = bx.to(self.device), by.to(self.device)
            x_mark, y_mark = x_mark.to(self.device), y_mark.to(self.device)

            # build input exactly as before…
            dec_inp = torch.zeros_like(by[:, -self.args.data.prediction_length:, :])
            x_in = torch.cat([bx, dec_inp], dim=1)
            if self.model.diffusion_mode == "reconstruction":
                x_in = torch.cat([bx, by], dim=1)

            B, T, C = x_in.shape
            if self.model.num_channels == 1:
                x = x_in.permute(0,2,1).reshape(B*C, T, 1)
            else:
                x = x_in

            # assemble feats exactly as before…
            if self.model.use_features:
                feats = torch.cat([x_mark, y_mark], dim=1)
                Bf, Tf, Ff = feats.shape
                if self.args.num_features == 4:
                    if self.model.num_channels == 1:
                        feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(Bf*C, Tf, Ff)
                else:
                    ctx_mask = torch.ones((Bf, self.model.context_length, 1),
                                           device=feats.device, dtype=feats.dtype)
                    ftr_mask = torch.zeros((Bf, self.model.prediction_length, 1),
                                           device=feats.device, dtype=feats.dtype)
                    mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)  # [B, T, 1]
                    feats = torch.cat([feats, mask_feat], dim=2)       # now F+1 channels
                    if self.model.num_channels == 1:
                        feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(Bf*C, Tf, Ff+1)
            else:
                feats = None
            # — WRAP ONLY THE FORWARD PASS IN autocast() WHEN use_amp=True —
            if self.args.train.use_amp:
                with torch.cuda.amp.autocast():
                    if self.model.pretrain_mode:
                        x = x.to(self.model.dtype)
                        feats = feats.to(self.model.dtype) if feats is not None else None
                        t0 = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
                        z, *_ = self.model.encoder(x, t=t0, features=feats)
                        out   = self.model.decoder(z, feats)
                    else:
                        if self.model.diffusion_mode == "conditional":
                            out = cond_vali(self.model, x, feats)
                        elif self.model.diffusion_mode == "autoregressive":
                            out = ar_vali(self.model, x, feats)
                        else:
                            raise ValueError(f"Unsupported mode {self.model.diffusion_mode}")
            else:
                if self.model.pretrain_mode:
                    x = x.to(self.model.dtype)
                    feats = feats.to(self.model.dtype) if feats is not None else None
                    t0 = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
                    z, *_ = self.model.encoder(x, t=t0, features=feats)
                    out   = self.model.decoder(z, feats)
                else:
                    if self.model.diffusion_mode == "conditional":
                        out = cond_vali(self.model, x, feats)
                    elif self.model.diffusion_mode == "autoregressive":
                        out = ar_vali(self.model, x, feats)
                    else:
                        raise ValueError(f"Unsupported mode {self.model.diffusion_mode}")
            out = out[:, -self.args.data.prediction_length:, :]
            if self.model.num_channels == 1:
                y_seq = torch.cat([bx, by], dim=1) \
                          .permute(0,2,1).reshape(B*C, T, 1)
            else:
                y_seq = torch.cat([bx, by], dim=1)
            y_true = y_seq[:, -self.args.data.prediction_length:, :]

            preds.append(out.detach().cpu().numpy())
            trues.append(y_true.detach().cpu().numpy())
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mae, mse, _, _, _ = metric(preds, trues)
        return {"mse": mse, "mae": mae}


    def test(self, mode: str = 'pretrain') -> Dict[str, float]:
        # load data
        test_data, test_loader = self._get_data('test')        
        ds = self.args.data.dataset.lower()
        large = ds in {'traffic', 'electricity', 'weather', 'exchange'}
        # 2) find all checkpoints
        ckpts = self._find_checkpoints(mode)
        all_metrics = []
        # 3) loop over ckpts
        for ckpt in ckpts:
            epoch = int(ckpt.stem.split('=')[-1])
            print(f"→ Testing {mode} @ epoch {epoch}")
            self._load_model(ckpt)
            if large:
                metrics = self._lightning_test(test_loader)
            else:
                metrics = self._manual_test(test_loader, test_data)
            metrics['epoch'] = epoch
            all_metrics.append(metrics)
            print(f"   → results: {metrics}")
        # 4) save out
        df = pd.DataFrame(all_metrics).sort_values('epoch')
        if mode == "pretrain":
            out_csv = Path(self.save_dir) / f"{mode}-metrics.csv"
        else:
            out_csv = Path(self.save_dir) / f"{mode}_{self.model.diffusion_mode}-metrics.csv"
        df.to_csv(out_csv, index=False)
        print(f"Saved all test metrics to {out_csv}")
        try:
            vis_folder = os.path.join(self.save_dir, "visualizations")
            create_gif_from_folder(vis_folder,
                                gif_name=f"{mode}_evolution.gif",
                                duration=0.5)
        except Exception as e:
            print(f"⚠️ Skipped GIF creation: {e}")
        return all_metrics

    # def _load_checkpoint(self, path: Union[str, Path]):
    #     if Path(path).exists():
    #         ckpt_data = torch.load(path, map_location=self.device)
    #         state_dict = ckpt_data.get("state_dict", ckpt_data)
    #         self.model.load_state_dict(state_dict, strict=False)
    #         print(f"[Train] Loaded weights from {path}")
    #         return True
    #     return False

    def _load_checkpoint(self, path: Union[str, Path]):
        """
        Robustly load a Lightning checkpoint’s state_dict into self.model,
        working around the PyTorch 2.6+ safe‐unpickle default and remaining
        compatible with older 2.5.x installs.
        """
        p = Path(path)
        if not p.exists():
            return False
        # Prepare load kwargs
        load_kwargs = {"map_location": self.device}
        try:
            load_kwargs["weights_only"] = False
            ckpt_data = torch.load(str(p), **load_kwargs)
        except TypeError:
            ckpt_data = torch.load(str(p), map_location=self.device)
        # Grab either the Lightning wrapper or raw state dict
        state_dict = ckpt_data.get("state_dict", ckpt_data)
        # Load into model
        self.model.load_state_dict(state_dict, strict=False)
        print(f"[Train] Loaded weights from {p}")
        return True

    def _find_checkpoints(self, mode: str) -> list[Path]:
        base = Path(self.save_dir) / mode
        if mode == "pretrain":
            pattern = f"{mode}-epoch=*.ckpt"
        else:
            pattern = f"{mode}_{self.model.diffusion_mode}-epoch=*.ckpt"
        ckpts = sorted(base.glob(pattern))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found for {mode} in {base}")
        return ckpts

    def _load_model(self, ckpt_path: Path):
        """Load weights (non-strict) into self.model from ckpt_path."""
        ckpt_args = dict(
            model_type="exp_dynamight",
            diffusion_mode=self.args.model.params.diffusion_mode,
            prediction_length=self.args.data.prediction_length,
            context_length=self.args.data.context_length,
            encoder_type=self.args.model.encoder_type,
            num_components=self.args.model.params.num_components,
            strict=True,
            weights_only=True,
        )
        # self.model = type(self.model).load_from_checkpoint(str(ckpt_path), **ckpt_args)
        # self.model = type(self.model).load_from_checkpoint(str(ckpt_path),**ckpt_args)
        # self.model.to(self.device).eval()
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device).eval()
        
    def _lightning_test(self, test_loader):
        """Use Trainer.test for large datasets."""
        # build a short‐lived trainer
        #cbs = [RichProgressBar()]
        trainer = pl.Trainer(
            default_root_dir=self.save_dir,
            #callbacks=cbs,
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=(len(self.args.device_config.devices.split(',')) 
                     if self.args.device_config.use_multi_gpu 
                     else 1),
            strategy="ddp_find_unused_parameters_true" if self.args.device_config.use_multi_gpu else None,
            precision=self.precision_map[self.precision_mode],
            logger=False,
        )
        # returns e.g. [{'test/mse': …, 'test/mae': …, …}]
        raw = trainer.test(self.model, dataloaders=test_loader, verbose=False)
        # strip the 'test/' prefix
        return {k.replace('test/', ''): v for k, v in raw[0].items()}
    
    @rank_zero_only
    def _archive_pretrain_dir(self):
        pretrain_dir = self.save_dir / "pretrain"
        if not pretrain_dir.exists():
            return
        # Decide archive name with timestamp
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_name = f"pretrain_archive_{ts}"
        archive_dir = self.save_dir / archive_name
        shutil.move(str(pretrain_dir), str(archive_dir))
        # recreate fresh pretrain dir
        (self.save_dir / "pretrain").mkdir(parents=True, exist_ok=True)
        print(f"[Train] Archived existing pretrain directory to {archive_dir}")

    def _find_pretrain_best(self):
        # Prefer current pretrain best
        current_best = self.save_dir / "pretrain" / "pretrain-best.ckpt"
        if current_best.exists():
            return str(current_best)
        # Fallback: scan archives for any pretrain-best
        for p in sorted(self.save_dir.glob("pretrain_archive_*"), reverse=True):
            candidate = p / "pretrain-best.ckpt"
            if candidate.exists():
                return str(candidate)
        return None

    @rank_zero_only
    def _archive_loaded_pretrain_ckpt_and_metrics(self, resume_ckpt: str, mode: str):
        if not resume_ckpt:
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if mode == "pretrain" and self.args.pretrain.get("load_pretrain_epochs"):
            epoch = self.args.pretrain.get("load_pretrain_epochs") - 1
            label = f"pretrain_resume_epoch{epoch}_{ts}"
        elif mode == "diffusion":
            label = f"pretrain_for_diffusion_loaded_{ts}"
        else:
            label = f"pretrain_archive_{ts}"

        archive_dir = self.save_dir / label
        archive_dir.mkdir(parents=True, exist_ok=True)

        # 1) Move entire pretrain directory if it exists
        pretrain_dir = self.save_dir / "pretrain"
        moved_pretrain = None
        if pretrain_dir.exists() and pretrain_dir.is_dir():
            moved_pretrain = archive_dir / "pretrain_full"
            try:
                moved_pretrain.mkdir(parents=True, exist_ok=True)
                resume_path = Path(resume_ckpt).resolve() if resume_ckpt else None
                for item in pretrain_dir.iterdir():
                    try:
                        # skip the checkpoint we’re resuming from so it stays put
                        if resume_path and item.resolve() == resume_path:
                            continue
                        # move everything else into the archive
                        shutil.move(str(item), str(moved_pretrain / item.name))
                    except Exception as e_inner:
                        print(f"[Train] Warning: failed to move {item} into archive: {e_inner}")
                # if the pretrain dir is now empty (only resume_ckpt was inside), optionally remove it
                remaining = list(pretrain_dir.iterdir())
                if len(remaining) == 0:
                    pretrain_dir.rmdir()
            except Exception as e:
                print(f"[Train] Warning: failed to move pretrain contents: {e}")

        # 2) Move pretrain-metrics.csv if present
        metrics_src = self.save_dir / "pretrain-metrics.csv"
        if metrics_src.exists():
            try:
                target_metrics = archive_dir / "pretrain-metrics.csv"
                shutil.move(str(metrics_src), str(target_metrics))
            except Exception as e:
                print(f"[Train] Warning: failed to move metrics csv to archive: {e}")

        # 3) Move top-level visualizations directory into the archive.
        # Prefer putting it under pretrain_full if that exists, else root of archive.
        top_viz = self.save_dir / "visualizations"
        if top_viz.exists() and top_viz.is_dir():
            try:
                if moved_pretrain and (moved_pretrain.exists()):
                    dest_viz = moved_pretrain / "visualizations"
                else:
                    dest_viz = archive_dir / "visualizations"
                shutil.move(str(top_viz), str(dest_viz))
            except Exception as e:
                print(f"[Train] Warning: failed to move top-level visualizations dir: {e}")

        # 4) If resume_ckpt is not inside the moved pretrain_full, move it too for easy reference
        ckpt_path = Path(resume_ckpt)
        # If it still exists at its original location (i.e., was outside what we just moved), move it.
        if ckpt_path.exists():
            try:
                shutil.copy(str(ckpt_path), archive_dir / ckpt_path.name)
            except Exception as e:
                print(f"[Train] Warning: failed to move resume checkpoint to archive: {e}")

        print(f"[Train] Archived (moved) pretrain history, metrics, visuals, and checkpoint to {archive_dir}")