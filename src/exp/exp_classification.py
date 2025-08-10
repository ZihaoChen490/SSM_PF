import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping as PLEarlyStopping

from src.exp.exp_basic import Exp_Basic  # adjust import if path differs
from src.utils.data_utils import data_provider  # ensure this is the correct import
from src.utils.tools import cal_accuracy  # or wherever cal_accuracy lives

import pandas as pd
from src.utils.metrics import metric
from src.utils.tools import adjust_learning_rate, visual
from src.data.data_factory import data_provider
from src.arch.god_dynamight import god_dynamight
from src import diff_configs
from src.arch.exp_dynamight import ExpDynamight
from src.arch.exp_dynamight_classification import ExpDynamightClassification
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

# Tell torch.load that pathlib.PosixPath is ok to unpickle
torch.serialization.add_safe_globals([pathlib.PosixPath])
import shutil
from datetime import datetime
from typing import Any, Dict, Tuple


class Exp_Classification(Exp_Basic):
    def __init__(self, args):
        self.precision_mode = args.train.precision_mode
        self.args = args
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
        
        # Initialize basic attributes without building model yet
        print('Path:', Path.cwd())
        self.save_dir = Path.cwd() / self.args.log_dir
        print('Save dir:', self.save_dir)
        self.device = self._acquire_device()
        self.model = None  # Will be built after loading data

    def _acquire_device(self):
        if self.args.device_config.use_gpu and self.args.device_config.gpu_type == 'cuda':
            devices = self.args.device_config.devices
            if self.args.device_config.use_multi_gpu:              
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                device = torch.device(f'cuda:{local_rank}')
            else:
                device = torch.device('cuda:{}'.format(self.args.device_config.gpu))
            print('Use GPU: {}'.format(device))
        elif self.args.device_config.use_gpu and self.args.device_config.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    # def _build_model(self):
    #     # model input depends on data
    #     train_data, train_loader = self._get_data(flag='TRAIN')
    #     test_data, test_loader = self._get_data(flag='TEST')
    #     self.args.seq_len = max(train_data.max_seq_len, test_data.max_seq_len)
    #     self.args.pred_len = 0
    #     self.args.enc_in = train_data.feature_df.shape[1]
    #     self.args.num_class = len(train_data.class_names)
    #     # model init
    #     model = self.model_dict[self.args.model].Model(self.args).float()
    #     if self.args.use_multi_gpu and self.args.use_gpu:
    #         model = nn.DataParallel(model, device_ids=self.args.device_ids)
    #     return model

    # def _get_data(self, flag):
    #     data_set, data_loader = data_provider(self.args, flag)
    #     return data_set, data_loader

    # def _select_optimizer(self):
    #     # model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
    #     model_optim = optim.RAdam(self.model.parameters(), lr=self.args.learning_rate)
    #     return model_optim

    # def _select_criterion(self):
    #     criterion = nn.CrossEntropyLoss()
    #     return criterion

    # def vali(self, vali_data, vali_loader, criterion):
    #     total_loss = []
    #     preds = []
    #     trues = []
    #     self.model.eval()
    #     with torch.no_grad():
    #         for i, (batch_x, label, padding_mask) in enumerate(vali_loader):
    #             batch_x = batch_x.float().to(self.device)
    #             padding_mask = padding_mask.float().to(self.device)
    #             label = label.to(self.device)

    #             outputs = self.model(batch_x, padding_mask, None, None)

    #             pred = outputs.detach().cpu()
    #             loss = criterion(pred, label.long().squeeze().cpu())
    #             total_loss.append(loss)

    #             preds.append(outputs.detach())
    #             trues.append(label)

    #     total_loss = np.average(total_loss)

    #     preds = torch.cat(preds, 0)
    #     trues = torch.cat(trues, 0)
    #     probs = torch.nn.functional.softmax(preds)  # (total_samples, num_classes) est. prob. for each class and sample
    #     predictions = torch.argmax(probs, dim=1).cpu().numpy()  # (total_samples,) int class index for each sample
    #     trues = trues.flatten().cpu().numpy()
    #     accuracy = cal_accuracy(predictions, trues)

    #     self.model.train()
    #     return total_loss, accuracy

    # def train(self, setting):
    #     train_data, train_loader = self._get_data(flag='train')
    #     vali_data, vali_loader = self._get_data(flag='val')
    #     test_data, test_loader = self._get_data(flag='test')

    #     path = os.path.join(self.args.checkpoints, setting)
    #     if not os.path.exists(path):
    #         os.makedirs(path)

    #     time_now = time.time()

    #     train_steps = len(train_loader)
    #     early_stopping = PLEarlyStopping(patience=self.args.patience, verbose=True)

    #     model_optim = self._select_optimizer()
    #     criterion = self._select_criterion()

    #     for epoch in range(self.args.train_epochs):
    #         iter_count = 0
    #         train_loss = []

    #         self.model.train()
    #         epoch_time = time.time()

    #         for i, (batch_x, label, padding_mask) in enumerate(train_loader):
    #             iter_count += 1
    #             model_optim.zero_grad()

    #             batch_x = batch_x.float().to(self.device)
    #             padding_mask = padding_mask.float().to(self.device)
    #             label = label.to(self.device)

    #             outputs = self.model(batch_x, padding_mask, None, None)
    #             loss = criterion(outputs, label.long().squeeze(-1))
    #             train_loss.append(loss.item())

    #             if (i + 1) % 100 == 0:
    #                 print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
    #                 speed = (time.time() - time_now) / iter_count
    #                 left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
    #                 print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
    #                 iter_count = 0
    #                 time_now = time.time()

    #             loss.backward()
    #             nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
    #             model_optim.step()

    #         print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
    #         train_loss = np.average(train_loss)
    #         vali_loss, val_accuracy = self.vali(vali_data, vali_loader, criterion)
    #         test_loss, test_accuracy = self.vali(test_data, test_loader, criterion)

    #         print(
    #             "Epoch: {0}, Steps: {1} | Train Loss: {2:.3f} Vali Loss: {3:.3f} Vali Acc: {4:.3f} Test Loss: {5:.3f} Test Acc: {6:.3f}"
    #             .format(epoch + 1, train_steps, train_loss, vali_loss, val_accuracy, test_loss, test_accuracy))
    #         early_stopping(-val_accuracy, self.model, path)
    #         if early_stopping.early_stop:
    #             print("Early stopping")
    #             break

    #     best_model_path = path + '/' + 'checkpoint.pth'
    #     self.model.load_state_dict(torch.load(best_model_path))

    #     return self.model

    # def test(self, setting, test=0):
    #     test_data, test_loader = self._get_data(flag='TEST')
    #     if test:
    #         print('loading model')
    #         self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

    #     preds = []
    #     trues = []
    #     folder_path = './test_results/' + setting + '/'
    #     if not os.path.exists(folder_path):
    #         os.makedirs(folder_path)

    #     self.model.eval()
    #     with torch.no_grad():
    #         for i, (batch_x, label, padding_mask) in enumerate(test_loader):
    #             batch_x = batch_x.float().to(self.device)
    #             padding_mask = padding_mask.float().to(self.device)
    #             label = label.to(self.device)

    #             outputs = self.model(batch_x, padding_mask, None, None)

    #             preds.append(outputs.detach())
    #             trues.append(label)

    #     preds = torch.cat(preds, 0)
    #     trues = torch.cat(trues, 0)
    #     print('test shape:', preds.shape, trues.shape)

    #     probs = torch.nn.functional.softmax(preds)  # (total_samples, num_classes) est. prob. for each class and sample
    #     predictions = torch.argmax(probs, dim=1).cpu().numpy()  # (total_samples,) int class index for each sample
    #     trues = trues.flatten().cpu().numpy()
    #     accuracy = cal_accuracy(predictions, trues)

    #     # result save
    #     folder_path = './results/' + setting + '/'
    #     if not os.path.exists(folder_path):
    #         os.makedirs(folder_path)

    #     print('accuracy:{}'.format(accuracy))
    #     file_name='result_classification.txt'
    #     f = open(os.path.join(folder_path,file_name), 'a')
    #     f.write(setting + "  \n")
    #     f.write('accuracy:{}'.format(accuracy))
    #     f.write('\n')
    #     f.write('\n')
    #     f.close()
    #     return

    def _build_model(self) -> torch.nn.Module:
        # build god_dynamight or fallback model
        base = getattr(diff_configs, self.args.diffusion_config).copy()
        bp = base["backbone_parameters"].copy()
        # For classification, input_dim should match the feature dimension from the dataset
        if self.args.data.setup == "classification" and hasattr(self, 'train_data'):
            # Get the feature dimension from the dataset
            if hasattr(self.train_data, 'feature_df'):
                input_dim = self.train_data.feature_df.shape[1]
            else:
                input_dim = self.args.model.params.enc_in
        else:
            input_dim = self.args.model.params.enc_in
            
        # For classification, use same dimension as input for skip connection stability
        if self.args.data.setup == "classification":
            output_dim = input_dim  # Use same dimension as input for skip connection
        else:
            output_dim = self.args.model.params.c_out
            
        # For classification, keep skip connection for stability
        if self.args.data.setup == "classification":
            init_skip = True  # Keep skip connection for numerical stability
        else:
            init_skip = self.args.model.params.init_skip
            
        bp.update({
            "input_dim":  input_dim,
            "output_dim": output_dim,
            "init_skip":  init_skip,
        })
        base["backbone_parameters"] = bp
        common = dict(
            **base,
            freq               = self.args.data.freq,
            context_length     = self.args.data.context_length,
            prediction_length  = self.args.data.prediction_length,
            lr                 = self.args.train.learning_rate,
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
            ModelClass = ExpDynamightClassification
            # Get number of classes from dataset if available
            num_classes = getattr(self.args.data, 'num_classes', None)
            if num_classes is None and hasattr(self, 'train_data'):
                # Try to get from train_data if it has class_names
                if hasattr(self.train_data, 'class_names'):
                    num_classes = len(self.train_data.class_names)
                else:
                    num_classes = 2  # Default fallback
            
            extras = dict(
                model_type   = "exp_dynamight",
                num_features = self.args.num_features,
                use_lags     = False,
                task_feat    = self.args.data.features,
                use_warmup_padding= self.args.model.params.use_warmup_padding,
                warmup_padding_epochs=self.args.model.params.warmup_padding_epochs,
                num_classes  = num_classes,
            )
        # 5) instantiate and send to device
        model = ModelClass(**common, **extras).to(self.device)
        model.save_dir = self.save_dir
        
        # Convert to appropriate precision
        if self.precision_mode == "float64":
            model = model.double()
        elif self.precision_mode == "float32":
            model = model.float()
        else:
            model = model.float()
            
        return model


    def _get_data(self, flag: str):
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
    ):
        """
        Unified training for pretrain, diffusion, and finetune modes
        """
        # ─── 1) Data ────────────────────────────────────────────────────────────────
        train_dataset, train_loader = self._get_data("TRAIN")
        val_dataset, val_loader = self._get_data("TEST")
        if self.args.train.use_validation_set:
            test_dataset, test_loader = self._get_data("TEST")
        else:
            test_loader = None
        val_loader   = val_loader if self.args.train.use_validation_set else None
        
        # Store train_dataset to access class information for model building
        self.train_data = train_dataset
        
        # Build model after loading data to get correct number of classes
        if self.model is None:
            self.model = self._build_model().to(self.device)
        
        # set model modes
        self.model.pretrain_mode = (mode=='pretrain')
        self.model.joint_finetune_mode = (mode=='finetune') or getattr(self.args.diffusion, 'joint_finetune_mode', False)
        # callbacks & epochs
        if mode == "pretrain":
            monitor = "val/classif_loss_epoch"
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
        cbs += [ckpt_cb]
        if self.args.train.use_amp:
            early_cb = PLEarlyStopping(
                monitor=monitor,
                patience=self.args.train.get('patience', 15),
                mode='min', verbose=True
            )
            cbs.append(early_cb)

        wandb_logger = None
        if self.args.wandb.enable:
            wandb_logger = pl.loggers.WandbLogger(
                entity=self.args.wandb.entity,
                project=self.args.wandb.project,
                name=f"{self.args.wandb.name}-{mode}",
                save_dir=str(self.save_dir)
            )
        # ─── 5) Devices & Strategy ─────────────────────────────────────────────────
        if self.args.device_config.use_multi_gpu:
            devices = len(self.args.device_config.devices.split(","))
            strategy = "ddp"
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
            # For Lightning 2.5.2, use "16-mixed" for mixed precision
            plugins = []
            precision = "16-mixed"
        else:
            # For Lightning 2.5.2, use "32-true" for full precision
            precision = "32-true"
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


    def test(self, mode: str = 'pretrain') -> dict[str, float]:
        # load data
        test_data, test_loader = self._get_data('TEST')        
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
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=(len(self.args.device_config.devices.split(',')) 
                     if self.args.device_config.use_multi_gpu 
                     else 1),
            strategy="ddp" if self.args.device_config.use_multi_gpu else None,
            precision=self.precision_map[self.precision_mode],
            logger=False,
        )
        # returns e.g. [{'test/mse': …, 'test/mae': …, …}]
        raw = trainer.test(self.model, dataloaders=test_loader, verbose=False)
        # strip the 'test/' prefix
        return {k.replace('test/', ''): v for k, v in raw[0].items()}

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