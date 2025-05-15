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
from src.exp.diff_validation import no_latent_vali, traditional_vali, autoregressive_vali


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

        
        
    def _build_model(self) -> torch.nn.Module:
        # build god_dynamight or fallback model
        if self.args.model in ("god_dynamight", "unconditional"):
            base = getattr(diff_configs, self.args.diffusion_config).copy()
            bp = base["backbone_parameters"].copy()
            bp.update({
                "input_dim": self.args.model.params.enc_in,
                "output_dim": self.args.model.params.c_out,
            })
            base["backbone_parameters"] = bp
            self.model = god_dynamight(
                **base,
                freq=self.args.data.freq,
                model_type="god_dynamight",
                use_features=self.args.model.params.use_features,
                use_lags=self.args.model.params.use_lags,
                normalization=self.args.model.params.normalization,
                context_length=self.args.data.context_length,
                prediction_length=self.args.data.prediction_length,
                lr=self.args.lr,
                init_skip=self.args.model.params.init_skip,
                num_components=self.args.model.params.num_components,
                diffusion_mode=self.args.model.params.diffusion_mode,
                encoder_type=self.args.model.encoder_type,
                encoder_kwargs=self.args.model.encoder_kwargs).to(self.device).double()
        else:
            # fall back to the TimesNet code
            # 1) grab the dict from diff_configs and make a shallow copy
            base = getattr(diff_configs, self.args.diffusion_config)
            # 2) copy its backbone_parameters sub‐dict so we don't clobber the global
            bp = base["backbone_parameters"].copy()
            bp.update({
                "input_dim": self.args.model.params.enc_in,
                "output_dim": self.args.model.params.c_out,
            })
            base["backbone_parameters"] = bp
            self.model = ExpDynamight(
                **base,
                freq=self.args.data.freq,
                model_type="exp_dynamight",
                use_features=self.args.model.params.use_features,
                num_features = self.args.num_features,
                use_lags=False,
                normalization=self.args.model.params.normalization,
                context_length=self.args.data.context_length,
                prediction_length=self.args.data.prediction_length,
                lr=self.args.train.learning_rate,
                init_skip=self.args.model.params.init_skip,
                num_components=self.args.model.params.num_components,
                diffusion_mode=self.args.model.params.diffusion_mode,
                task_feat=self.args.data.features,
                encoder_type=self.args.model.encoder_type,
                encoder_kwargs=self.args.model.encoder_kwargs).to(self.device).double()

        self.model.save_dir = self.save_dir
        return self.model

    def _get_data(self, flag: str) -> Tuple[Any, Any]:
        # returns (dataset, dataloader)
        dataset, dataloader = data_provider(self.args, flag)
        # 确保数据使用double类型
        if dataset is not None:
            dataset.data = dataset.data.double()
        return dataset, dataloader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.lr)

    def _select_criterion(self):
        return nn.MSELoss()

    def vali(
        self, 
        test_data,
        loader, 
        criterion: nn.Module,
        mode="pretrain",
    ):
        """
        Validation step outside Lightning: computes avg loss over loader
        """
        self.model.eval()
        losses = []
        # get preds/trues
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                bx, by, x_mark, y_mark = [a.double().to(self.device) for a in batch]
                dec_inp = torch.cat([
                        by[:, : self.args.data.label_length, :],
                        torch.zeros_like(by[:, -self.args.data.prediction_length :, :])
                    ], dim=1).to(self.device)
                x_in = torch.cat([bx, dec_inp], dim=1)
                t = torch.randint(0, self.model.timesteps, (x.size(0),), device=self.device)
                B, T, C = x_in.shape
                x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
                if self.args.model.params.use_features:
                    features = torch.cat([x_mark, y_mark], dim=1)
                    features = features.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, features.shape[1], features.shape[2])
                else:
                    features = None
                t0 = torch.zeros(x.size(0), dtype=torch.long, device=self.device)               
                if mode == "pretrain":
                    z_start, *_ = self.model.encoder(x, t=t0, features=features)
                    outputs = self.model.decoder(z_start,features)
                    outputs = outputs.reshape(B, T, C)
                    outputs = outputs[:, -self.args.data.prediction_length:, :]
                    batch_y = by[:, -self.args.data.prediction_length:, :]
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                elif mode == "diffusion" or mode == "finetune":
                    diffusion_mode = self.model.diffusion_mode
                    if diffusion_mode == "no_latent":
                        outputs =no_latent_vali(self.model, x, features) 
                    elif diffusion_mode == "no_latent_auto":
                        pass
                    elif diffusion_mode == "traditional":
                        outputs = traditional_vali(self.model, x, features)
                    elif diffusion_mode == "autoregressive":
                        outputs = autoregressive_vali(self.model, x, features)
                    outputs = outputs.reshape(B, T, C)
                    outputs = outputs[:, -self.args.data.prediction_length:, :]
                    batch_y = by[:, -self.args.data.prediction_length:, :]
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                fdim = -1 if self.args.features == 'S' else 0

                pred = outputs[:, :, fdim:]
                true = batch_y[:, :, fdim:]
                preds.append(pred)
                trues.append(true)
                
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, T, C)
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # compute metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        results = { 'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe }
        print(f"Test results ({mode}): {results}")


        self.model.train()
        return np.mean(losses)




    def train(
        self, 
        mode: str = 'pretrain'
    ) -> Tuple[torch.nn.Module, Any, Any, torch.device, str]:
        """
        Unified training for pretrain, diffusion, and finetune modes
        """
        # load data
        _, train_loader = self._get_data('train')
        val_dataset, val_loader   = self._get_data('val')
        if self.args.train.use_validation_set:
            test_dataset, test_loader  = self._get_data('test')
        val_loader   = val_loader if self.args.train.use_validation_set else None

        # set model modes
        self.model.pretrain_mode = (mode=='pretrain')
        self.model.joint_finetune_mode = (mode=='finetune') or getattr(self.args.model.params, 'joint_finetune_mode', False)
        # callbacks & epochs
        os.makedirs(self.save_dir, exist_ok=True)
        ckpt_resume= None
        if mode == 'pretrain':
            monitor, max_epochs = 'val_pretrain_loss', self.args.pretrain.get('epochs', 1000)
            if self.args.pretrain.get("load_pretrain_epochs",None):
                load_epochs = self.args.pretrain.get("load_pretrain_epochs",None)
                ckpt_resume = f"{self.save_dir}/pretrain/pretrain-epoch={load_epochs-1:02d}.ckpt"
                print('we load pretrain epochs:', load_epochs)
        elif mode == 'diffusion':
            monitor, max_epochs = 'diffusion_loss', self.args.diffusion.get('epochs', 1000)
        elif mode == 'finetune': 
            monitor, max_epochs = 'val_finetune_loss', self.args.finetune.get('epochs', 1000)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        cbs = [NanRollbackCallback(warmup_epochs=3, monitor="val_pretrain_loss")]
        if self.args.train.use_validation_set:
            if mode == 'diffusion':
                eval_cb = EvalDiffusionCallback(
                    test_loader=test_loader,
                    val_dataset=val_dataset,
                    context_length=self.args.data.context_length,
                    prediction_length=self.args.data.prediction_length,
                    eval_every=5,
                    save_dir=self.save_dir,
                    mode =mode,
                    test_data = test_dataset,
                )
            else:            
                eval_cb = EvalExpPretrainCallback(
                    test_loader=test_loader,
                    val_dataset=val_dataset,                # not used here
                    context_length=self.args.data.context_length,
                    prediction_length=self.args.data.prediction_length,
                    eval_every=5,
                    save_dir=self.save_dir,
                    mode =mode,
                    test_data = test_dataset,
                )
            cbs = cbs + [eval_cb]
        ckpt_cb = ModelCheckpoint(
            dirpath=self.save_dir,
            filename=f"{mode}-best",
            monitor=monitor, mode='min', save_top_k=1,
            verbose=True, )
        prog_cb = RichProgressBar()

        cbs = cbs+[ckpt_cb, prog_cb]
        if self.args.train.use_amp:
            early_cb = PLEarlyStopping(
                monitor=monitor,
                patience=self.args.train.get('patience', 10),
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
        if self.args.device_config.use_multi_gpu:
            # Assumes CUDA_VISIBLE_DEVICES is already set externally (e.g., to "6,7")
            visible_devices = self.args.device_config.devices.split(',')
            device_count = len(visible_devices)
            device_ids = list(range(device_count))  # logical device ids, e.g., [0, 1]
        else:
            device_ids = [int(self.args.device_config.device.split(':')[-1])]
        # trainer

        trainer = pl.Trainer(
            logger=wandb_logger,
            default_root_dir=self.save_dir,
            max_epochs=max_epochs,
            callbacks=cbs,
            num_sanity_val_steps=0,
            fast_dev_run=self.args.train.fast_dev_run,
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=len(device_ids),
            strategy="ddp" if self.args.device_config.use_multi_gpu else None,  # ℹ️ :contentReference[oaicite:1]{index=1}
            enable_progress_bar=True,
            gradient_clip_val=self.args.train.get("gradient_clip_val", None),
            log_every_n_steps=100,
            precision=64,  # 使用64位精度(double)
            check_val_every_n_epoch=5 if self.args.train.use_validation_set else 0,
            limit_train_batches=1000,
            limit_val_batches=10)
        best_path = ckpt_cb.best_model_path
        print("🎉 best model saved at:", best_path)

        pretrain_epochs = int(self.args.pretrain.epochs)
        pretrain_ckpt = Path(self.save_dir) / 'pretrain' / f"pretrain-epoch={pretrain_epochs-1:02d}.ckpt"

        if mode == "pretrain":
            # 1) PRETRAIN: exactly as before
            self.model.pretrain_mode = True
            if pretrain_ckpt.exists():
                print(f"Loading pretrained checkpoint: {pretrain_ckpt}")
                self.model = type(self.model).load_from_checkpoint(str(pretrain_ckpt), model_type="exp_dynamight", strict=False)
                trainer.test(self.model, dataloaders=test_loader)
            else:
                print(f"Starting pretraining for {max_epochs} epochs…")
                if ckpt_resume:
                    print(f"Continue training after checkpoint: {ckpt_resume}")
                    # 先加载检查点
                    checkpoint = torch.load(ckpt_resume, map_location=self.device)
                    if "state_dict" in checkpoint:
                        state_dict = checkpoint["state_dict"]
                    else:
                        state_dict = checkpoint
                    # 加载状态字典
                    self.model.load_state_dict(state_dict, strict=False)
                    # 添加 model_type 属性
                    self.model.model_type = "exp_dynamight"
                    # 继续训练
                    trainer.fit(self.model, train_loader, val_loader)
                else:
                    trainer.fit(self.model, train_loader, val_loader)
                trainer.test(self.model, dataloaders=test_loader)

        elif mode == "diffusion" or mode == "finetune":
            # 2) DIFFUSION: first look for a diffusion checkpoint
            max_epochs = getattr(self.args.diffusion, f"epochs")
            ckpt_name = f"diffusion_{self.args.diffusion.mode}-epoch={max_epochs-1:02d}.ckpt"
            ckpt_file = Path(self.save_dir) / ckpt_name
            if ckpt_file.exists():
                print(f"Loading diffusion checkpoint: {ckpt_file}")
                self.model = type(self.model).load_from_checkpoint(str(ckpt_file))
                trainer.test(self.model, dataloaders=test_loader)
                if mode == "finetune":
                    print(f"Loading pretrained weights for finetuning: {ckpt_file}")
                    self.model = type(self.model).load_from_checkpoint(
                        str(ckpt_file),
                        diffusion_mode=self.args.model.params.diffusion_mode,
                        prediction_length=self.args.data.prediction_length,
                        context_length=self.args.data.context_length,
                        encoder_type=self.args.model.encoder_type,
                            num_components=self.args.model.params.num_components,
                    )
                    self.model.pretrain_mode = False
                    self.model.joint_finetune_mode = True
                    print(f"Starting finetuning for {max_epochs} epochs…")
                    trainer.fit(self.model, train_loader, val_loader)
                    trainer.test(self.model, dataloaders=test_loader)
            else:
                # if none, fall back to pretrain weights
                if not pretrain_ckpt.exists() and mode=="diffusion" and self.model.diffusion_mode not in ["no_latent","no_latent_auto"]:
                    raise FileNotFoundError(
                        f"No diffusion ckpt found and no pretrain ckpt at {pretrain_ckpt}. "
                        "Please run `pretrain` first."
                    )
                elif pretrain_ckpt.exists():
                    if mode=="finetune":
                        diffusion_ckpt = Path(self.save_dir) / 'diffusion' / f"diffusion-epoch={max_epochs-1:02d}.ckpt"
                        print(f"Loading pretrained weights for finetuning: {diffusion_ckpt}")
                        self.model = type(self.model).load_from_checkpoint(
                            str(diffusion_ckpt),
                            # any attributes you want to override
                            diffusion_mode=self.args.model.params.diffusion_mode,
                            prediction_length=self.args.data.prediction_length,
                            context_length=self.args.data.context_length,
                            encoder_type=self.args.model.encoder_type,
                            num_components=self.args.model.params.num_components,
                        )
                        self.model.pretrain_mode = False
                        self.model.joint_finetune_mode = True
                    else:
                        print(f"Initializing diffusion from pretrained weights: {pretrain_ckpt}")
                        self.model = type(self.model).load_from_checkpoint(
                            str(pretrain_ckpt),
                            model_type="exp_dynamight",
                            diffusion_mode=self.args.model.params.diffusion_mode,
                            prediction_length=self.args.data.prediction_length,
                            context_length=self.args.data.context_length,
                            encoder_type=self.args.model.encoder_type,
                            num_components=self.args.model.params.num_components,
                             strict=False,
                            # …and so on…
                        )
                        self.model.pretrain_mode = False
                        self.model.joint_finetune_mode = False
                        print(f"Starting diffusion training for {max_epochs} epochs…")
                else:
                    self.model.pretrain_mode = False
                    if mode == "finetune":
                        self.model.joint_finetune_mode = True
                
                trainer.fit(self.model, train_loader, val_loader)
                trainer.test(self.model, dataloaders=test_loader)

        else:
            raise ValueError(f"Unknown mode: {mode}")
        return self.model, train_loader, test_loader, self.device, self.save_dir

    def test(
        self, 
        mode: str = 'pretrain'
    ):
        """
        Run inference & metrics on test set, using PyTorch Lightning's test method for large datasets.
        """
        # load data
        test_data, test_loader = self._get_data('test')
        cfg_section = getattr(self.args, mode)
        
        # 检查是否是大型数据集
        dataset = None
        dataset = self.args.data.dataset
        print('dataset_name:', dataset)
        is_large_dataset = dataset in ['traffic', 'electricity','ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'exchange']
        print('is_large_dataset:', is_large_dataset)
        if mode == "train":
            num_epochs = cfg_section.max_epochs
        else:
            num_epochs = cfg_section.epochs

        # 加载检查点
        ckpt_file = Path(self.save_dir) / mode / f"{mode}-epoch={num_epochs-1:02d}.ckpt"
        if ckpt_file.exists():
            print(f"Loading {mode} checkpoint: {ckpt_file}")
            all_ckpts = [ckpt_file]
        else:
            if mode == "pretrain":
                all_ckpts = sorted((Path(self.save_dir)/ mode).glob(f"{mode}-epoch=*.ckpt"))
            else:
                all_ckpts = sorted((Path(self.save_dir)/ mode).glob(f"{mode}_{self.model.diffusion_mode}-epoch=*.ckpt"))

        assert len(all_ckpts) > 0, f"No checkpoints found for {mode} in {self.save_dir}"
        all_metrics = []

        # 加载模型
        if is_large_dataset:
            # 对于大型数据集，使用 PyTorch Lightning 的测试方法
 
            if self.args.device_config.use_multi_gpu:
                # Assumes CUDA_VISIBLE_DEVICES is already set externally (e.g., to "6,7")
                visible_devices = self.args.device_config.devices.split(',')
                device_count = len(visible_devices)
                device_ids = list(range(device_count))  # logical device ids, e.g., [0, 1]
            else:
                device_ids = [int(self.args.device_config.device.split(':')[-1])]
            # trainer
            # 配置 trainer
            trainer = pl.Trainer(
                default_root_dir=self.save_dir,
                accelerator='gpu' if torch.cuda.is_available() else None,
                devices=len(device_ids),
                strategy="ddp" if self.args.device_config.use_multi_gpu else None, 
                log_every_n_steps=100,
                precision=16,
                logger=False,  
                enable_progress_bar=True,
                gradient_clip_val=self.args.get("gradient_clip_val", None)
            )

        for ckpt_file in all_ckpts:
            print('Loading checkpoint:', ckpt_file)
            self.model = type(self.model).load_from_checkpoint(
                    str(ckpt_file),
                    model_type="exp_dynamight",
                    diffusion_mode=self.args.model.params.diffusion_mode,
                    prediction_length=self.args.data.prediction_length,
                    context_length=self.args.data.context_length,
                    encoder_type=self.args.model.encoder_type,
                    num_components=self.args.model.params.num_components,
                    strict=False
                )
            if is_large_dataset:
                print('is_large_dataset:', is_large_dataset)
                # 运行测试
                results = trainer.test(self.model, dataloaders=test_loader)
                # 收集所有设备上的指标
                if trainer.is_global_zero:  # 只在主进程上执行
                    # 聚合所有设备上的指标
                    metrics = {}
                    for key in results[0].keys():
                        if key.startswith('test/'):
                            # 计算所有设备上指标的平均值
                            values = [r[key] for r in results]
                            metrics[key.replace('test/', '')] = sum(values) / len(values)

                    # 记录结果
                    epoch = int(ckpt_file.stem.split("=")[-1])
                    all_metrics.append({"epoch": epoch, **metrics})
                    print(f"Test results ({mode}) for epoch {epoch}: {metrics}")
            else:
                # 对于小型数据集，使用原有的测试逻辑
                ckpt = torch.load(ckpt_file, map_location=self.device)
                if "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                else:
                    state_dict = ckpt
                self.model.load_state_dict(state_dict, strict=False)
                self.model.eval()
                self.model.to(self.device)
                preds, trues = [], []
                with torch.no_grad():
                    for i, batch in enumerate(test_loader):
                        bx, by, x_mark, y_mark = [a.double().to(self.device) for a in batch]
                        dec_inp = torch.cat([torch.zeros_like(by[:, -self.args.data.prediction_length :, :])], dim=1).to(self.device)
                        x_in = torch.cat([bx, dec_inp], dim=1)
                        if self.model.diffusion_mode == "reconstruction":
                            x_in = torch.cat([bx, by], dim=1)
                        B, T, C = x_in.shape
                        x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
                        
                        features = torch.cat([x_mark, y_mark], dim=1)
                        if not self.model.use_features: 
                            features = None
                        else:
                            features = features.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, features.shape[1], features.shape[2])
                            
                        if mode == "pretrain":
                            t0 = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
                            z_start, *_ = self.model.encoder(x, t=t0, features=features)
                            outputs = self.model.decoder(z_start, features)
                        elif mode == "diffusion" or mode == "finetune":
                            if self.model.diffusion_mode == "traditional":
                                outputs = traditional_vali(self.model, x, features)
                            elif self.model.diffusion_mode == "autoregressive":
                                outputs = autoregressive_vali(self.model, x, features)
                            else:
                                raise ValueError(f"Unsupported diffusion mode: {self.model.diffusion_mode}")
                        else:
                            raise ValueError(f"Unknown mode: {mode}")

                        outputs = outputs[:, -self.args.data.prediction_length:, :]
                        batch_y = torch.cat([bx, by], dim=1).permute(0, 2, 1).reshape(B * C, T, 1)
                        batch_y = batch_y[:, -self.args.data.prediction_length:, :]

                        fdim = -1 if self.args.data.features == 'S' else 0
                        pred = outputs[:, :, fdim:].detach().cpu().numpy()
                        true = batch_y[:, :, fdim:].detach().cpu().numpy()
                        
                        preds.append(pred)
                        trues.append(true)
                            # if i % 20 == 0:
                            #     input = x[:, :self.args.data.context_length,:].detach().cpu().numpy()
                            #     # move everything to numpy
                            #     tru  = true   # [B, S, C]
                            #     prd  = pred   # [B, S, C]
                            # if test_data.scale and self.args.train.inverse:
                            #     shape = input.shape
                            #     input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)                        
                            # seq_errors = np.mean( (prd[:, :, -1] - tru[:, :, -1])**2, axis=1 ) 
                            # worst_idx = int(np.argmax(seq_errors))                       
                            # gtr = np.concatenate((input[worst_idx, :, -1], tru[worst_idx, :, -1]), axis=0)
                            # prd = np.concatenate((input[worst_idx, :, -1], prd[worst_idx, :, -1]), axis=0)
                            # folder_path = Path(self.save_dir) / mode / 'visual'
                            # os.makedirs(folder_path, exist_ok=True)
                            # visual(gtr, prd, os.path.join(folder_path, str(i) + '.pdf'))
                preds = np.concatenate(preds, axis=0)
                trues = np.concatenate(trues, axis=0)
                
                # 计算指标
                mae, mse, rmse, mape, mspe = metric(preds, trues)
                metrics = {
                    'mae': mae,
                    'mse': mse,
                    'rmse': rmse,
                    'mape': mape,
                    'mspe': mspe
                }
                
                # 记录结果
                epoch = int(ckpt_file.stem.split("=")[-1])
                all_metrics.append({"epoch": epoch, **metrics})
                print(f"Test results ({mode}) for epoch {epoch}: {metrics}")

        # 只在主进程上保存结果
        if not is_large_dataset or trainer.is_global_zero:
            # 保存所有指标到 CSV
            df = pd.DataFrame(all_metrics)
            csv_path = Path(self.save_dir) / f"{mode}-metrics.csv"
            df.to_csv(csv_path, index=False)
            print(f"Saved aggregated metrics to {csv_path}")
        
        return all_metrics

