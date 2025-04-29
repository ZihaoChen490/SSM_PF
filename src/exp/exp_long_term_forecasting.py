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
from src.callback import EvaluateCallback, EvalDiffusionCallback, EvalAutoregressiveDiffusionCallback, EvalPretrainCallback, EvalExpPretrainCallback
from src.utils.dtw_metric import accelerated_dtw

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
                encoder_kwargs=self.args.model.encoder_kwargs).to(self.device).float()
        else:
            # fall back to the TimesNet code
                        # 1) grab the dict from diff_configs and make a shallow copy
            base = getattr(diff_configs, self.args.diffusion_config)
            # 2) copy its backbone_parameters sub‐dict so we don’t clobber the global
            bp = base["backbone_parameters"].copy()
            bp.update({
                "input_dim": self.args.model.params.enc_in,
                "output_dim": self.args.model.params.c_out,
            })
            base["backbone_parameters"] = bp
            self.model = ExpDynamight(
                **base,
                freq=self.args.data.freq,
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
                encoder_kwargs=self.args.model.encoder_kwargs).to(self.device).float()

        self.model.save_dir = self.save_dir
        return self.model

    def _get_data(self, flag: str) -> Tuple[Any, Any]:
        # returns (dataset, dataloader)
        return data_provider(self.args, flag)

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
    ) -> float:
        """
        Validation step outside Lightning: computes avg loss over loader
        """
        self.model.eval()
        losses = []
        # get preds/trues
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                x, y, x_mark, y_mark = batch
                x = x.float().to(self.device)
                y = y.float().to(self.device)
                x_mark = x_mark.float().to(self.device)
                y_mark = y_mark.float().to(self.device)
                dec_inp = torch.cat([
                        y[:, : self.args.data.label_length, :],
                        torch.zeros_like(y[:, -self.args.data.prediction_length :, :])
                    ], dim=1).to(self.device)
                t = torch.randint(0, self.model.timesteps, (x.size(0),), device=self.device)
                if not self.args.model.params.use_features:
                    features = None
                else:
                    features = torch.cat([x_mark, y_mark], dim=1)

                if mode == "pretrain":
                    t0 = torch.zeros(x.shape[0], dtype=torch.long, device=self.device)
                    z_start, *_ = self.model.encoder(torch.cat([x, dec_inp], dim=1), t=t0, features=features)
                    outputs = self.model.decoder(z_start)
                    outputs = outputs[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    batch_y = y[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                elif mode == "diffusion" or mode == "finetune":
                    full_x = torch.cat([x, y], dim=1)
                    x_mask = full_x.clone()
                    x_mask[:, -self.args.data.prediction_length:, :] = 0.0
                    t_rand = torch.randint(0, self.model.timesteps, (x.size(0),), device=self.device)
                    z_start, *_ = self.model.encoder(x_mask, t=t_rand, features=None)
                    outputs = self.model.decoder(z_start)
                    outputs = outputs[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    batch_y = y[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    outputs = outputs.detach().cpu().numpy()
                    batch_y = batch_y.detach().cpu().numpy()
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                fdim = -1 if self.args.features == 'MS' else 0

                pred = outputs[:, :, fdim:]
                true = batch_y[:, :, fdim:]
                preds.append(pred)
                trues.append(true)
                
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # compute metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        results = { 'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe }
        print(f"Test results ({mode}): {results}")


        self.model.train()
        return float(np.mean(losses))

    def train(
        self, 
        setting: str, 
        mode: str = 'pretrain'
    ) -> Tuple[torch.nn.Module, Any, Any, torch.device, str]:
        """
        Unified training for pretrain, diffusion, and finetune modes
        """
        # load data
        _, train_loader = self._get_data('train')
        val_dataset, val_loader   = self._get_data('val')
        test_dataset, test_loader  = self._get_data('test')
        val_loader   = val_loader if self.args.train.use_validation_set else None

        # set model modes
        self.model.pretrain_mode         = (mode == 'pretrain') if hasattr(self.model, 'pretrain_mode') else False
        self.model.joint_finetune_mode   = (mode == 'finetune') if hasattr(self.model, 'joint_finetune_mode') else False
        cbs = []
        # callbacks & epochs
        os.makedirs(self.save_dir, exist_ok=True)
        if mode == 'pretrain':
            monitor, max_epochs = 'val_pretrain_mse', self.args.pretrain.get('epochs', 1000)
            print('epochs', max_epochs)
            #print('max_epochs', max_epochs)
            eval_cb = EvalExpPretrainCallback(
                test_loader=test_loader,
                val_dataset=val_dataset,                # not used here
                context_length=self.args.data.context_length,
                prediction_length=self.args.data.prediction_length,
                eval_every=50,
                save_dir=self.save_dir,
                mode =mode,
                test_data = test_dataset,
            )
            cbs =[eval_cb]
        elif mode == 'diffusion':
            monitor, max_epochs = 'diffusion_loss', self.args.diffusion.get('epochs', 100)
            eval_cb = EvalExpPretrainCallback(
                test_loader=test_loader,
                val_dataset=val_dataset,                # not used here
                context_length=self.args.data.context_length,
                prediction_length=self.args.data.prediction_length,
                eval_every=50,
                save_dir=self.save_dir,
                mode =mode,
                test_data = test_dataset,
            )
            cbs =[eval_cb]
        elif mode == 'finetune':
            eval_cb = EvalExpPretrainCallback(
                test_loader=test_loader,
                val_dataset=val_dataset,                # not used here
                context_length=self.args.data.context_length,
                prediction_length=self.args.data.prediction_length,
                eval_every=50,
                save_dir=self.save_dir,
                mode =mode,
                test_data = test_dataset,
            )
            cbs =[eval_cb]
            monitor, max_epochs = 'joint_total', self.args.finetune.get('epochs', 100)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ckpt_cb = ModelCheckpoint(
            dirpath=self.save_dir,
            filename=f"{mode}-{{epoch:02d}}",
            monitor=monitor, mode='min', save_top_k=1,
            every_n_epochs=50,        # only save every 5 epochs
        )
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

        # trainer
        trainer = pl.Trainer(
            logger=wandb_logger,
            default_root_dir=self.save_dir,
            max_epochs=max_epochs,
            callbacks=cbs,
            num_sanity_val_steps=0,
            fast_dev_run=self.args.train.fast_dev_run,
            accelerator='gpu' if torch.cuda.is_available() else None,
            devices=[int(self.args.device_config.device.split(':')[-1])],
            enable_progress_bar=True,
            gradient_clip_val=self.args.get("gradient_clip_val", None),
            log_every_n_steps=100,
            precision=32,
            check_val_every_n_epoch=20,
            )


        pretrain_epochs = self.args.pretrain.epochs
        pretrain_ckpt = Path(self.save_dir) / 'pretrain' / f"pretrain-epoch={pretrain_epochs-1:02d}.ckpt"

        if mode == "pretrain":
            # 1) PRETRAIN: exactly as before
            self.model.pretrain_mode = True
            if pretrain_ckpt.exists():
                print(f"Loading pretrained checkpoint: {pretrain_ckpt}")
                self.model = type(self.model).load_from_checkpoint(str(pretrain_ckpt))
                trainer.test(self.model, dataloaders=test_loader)
            else:
                print(f"Starting pretraining for {max_epochs} epochs…")
                trainer.fit(self.model, train_loader, val_loader)
                trainer.test(self.model, dataloaders=test_loader)

        elif mode == "diffusion":
            # 2) DIFFUSION: first look for a diffusion checkpoint
            max_epochs = getattr(self.args.diffusion, f"epochs")
            ckpt_name = f"diffusion-epoch={max_epochs-1:02d}.ckpt"
            ckpt_file = Path(self.save_dir) / ckpt_name
            
            if ckpt_file.exists():
                print(f"Loading diffusion checkpoint: {ckpt_file}")
                self.model = type(self.model).load_from_checkpoint(str(ckpt_file))
                trainer.test(self.model, dataloaders=test_loader)
            else:
                # if none, fall back to pretrain weights

                if not pretrain_ckpt.exists():
                    raise FileNotFoundError(
                        f"No diffusion ckpt found and no pretrain ckpt at {pretrain_ckpt}. "
                        "Please run `pretrain` first."
                    )
                print(f"Initializing diffusion from pretrained weights: {pretrain_ckpt}")
                self.model = type(self.model).load_from_checkpoint(str(pretrain_ckpt))
                print(f"Starting diffusion training for {max_epochs} epochs…")
                self.model.pretrain_mode = False
                trainer.fit(self.model, train_loader, val_loader)
                trainer.test(self.model, dataloaders=test_loader)

        elif mode == "finetune":
            # 3) FINETUNE: same pattern as diffusion
            if ckpt_file.exists():
                print(f"Loading finetune checkpoint: {ckpt_file}")
                self.model = type(self.model).load_from_checkpoint(str(ckpt_file))
                trainer.test(self.model, dataloaders=test_loader)
            else:
                # require a diffusion checkpoint (we assume diffusion has run)
                diffusion_epochs = self.args.diffusion_epochs
                diffusion_ckpt = Path(self.save_dir) / f"diffusion-epoch={diffusion_epochs-1:02d}.ckpt"
                if not diffusion_ckpt.exists():
                    raise FileNotFoundError(
                        f"No finetune ckpt found and no diffusion ckpt at {diffusion_ckpt}. "
                        "Please run `diffusion` first."
                    )
                print(f"Initializing finetune from diffusion weights: {diffusion_ckpt}")
                self.model = type(self.model).load_from_checkpoint(str(diffusion_ckpt))
                print(f"Starting finetuning for {max_epochs} epochs…")
                trainer.fit(self.model, train_loader, val_loader)
                trainer.test(self.model, dataloaders=test_loader)

        else:
            raise ValueError(f"Unknown mode: {mode}")
        return self.model, train_loader, test_loader, self.device, self.save_dir

    def test(
        self, 
        setting: str, 
        mode: str = 'pretrain'
    ) -> Dict[str, float]:
        """
        Run inference & metrics on test set, using VALI for metric calculation.
        """
        # load data
        test_data, test_loader = self._get_data('test')
        cfg_section = getattr(self.args, mode)
        if mode == "train":
            num_epochs=cfg_section.max_epochs
        else:
            num_epochs = cfg_section.epochs
        # optionally load checkpoint
        ckpt_file = Path(self.save_dir) / mode / f"{mode}-epoch={num_epochs-1:02d}.ckpt"
        if ckpt_file.exists():
            print(f"Loading {mode} checkpoint: {ckpt_file}")
            all_ckpts = [ckpt_file]
        else:
            all_ckpts = sorted((Path(self.save_dir)/ mode).glob(f"{mode}-epoch=*.ckpt"))
        # get preds/trues
        assert len(all_ckpts) > 0, f"No checkpoints found for {mode} in {self.save_dir}"
        all_metrics = []
        for ckpt_file in all_ckpts:
            ckpt = torch.load(ckpt_file, map_location=self.device)
            if "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()
            print('ckpt_file', ckpt_file)
            preds, trues = [], []
            with torch.no_grad():
                for i, batch in enumerate(test_loader):
                    x, y, x_mark, y_mark = batch
                    x = x.float().to(self.device)
                    y = y.float().to(self.device)
                    x_mark = x_mark.float().to(self.device)
                    y_mark = y_mark.float().to(self.device)
                    dec_inp = torch.cat([
                            y[:, : self.args.data.label_length, :],
                            torch.zeros_like(y[:, -self.args.data.prediction_length :, :])
                        ], dim=1).to(self.device)
                    t = torch.randint(0, self.model.timesteps, (x.size(0),), device=self.device)
                    if not self.args.model.params.use_features:
                        features = None
                    else:
                        features = torch.cat([x_mark, y_mark], dim=1)

                    if mode == "pretrain":
                        t0 = torch.zeros(x.shape[0], dtype=torch.long, device=self.device)
                        z_start, *_ = self.model.encoder(torch.cat([x, dec_inp], dim=1), t=t0, features=features)
                        outputs = self.model.decoder(z_start,features)
                        outputs = outputs[:, -self.args.data.prediction_length:, :].cpu().numpy()
                        batch_y = y[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    elif mode == "diffusion" or mode == "finetune":
                        full_x = torch.cat([x, y], dim=1)
                        x_mask = full_x.clone()
                        x_mask[:, -self.args.data.prediction_length:, :] = 0.0
                        t_rand = torch.randint(0, self.model.timesteps, (x.size(0),), device=self.device)
                        z_start, *_ = self.model.encoder(x_mask, t=t_rand, features=None)
                        outputs = self.model.decoder(z_start)
                        outputs = outputs[:, -self.args.data.prediction_length:, :].cpu().numpy()
                        batch_y = y[:, -self.args.data.prediction_length:, :].cpu().numpy()
                    else:
                        raise ValueError(f"Unknown mode: {mode}")

                    if test_data.scale and self.args.train.inverse:
                        shape = batch_y.shape
                        outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                    fdim = -1 if self.args.data.features == 'MS' else 0

                    pred = outputs[:, :, fdim:]
                    true = batch_y[:, :, fdim:]
                    preds.append(pred)
                    trues.append(true)
                    if i % 20 == 0:
                        input = x.detach().cpu().numpy()
                        if test_data.scale and self.args.train.inverse:
                            shape = input.shape
                            input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                        gtr = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                        prd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                        folder_path = Path(self.save_dir) / mode / 'visual'
                        os.makedirs(folder_path, exist_ok=True)
                        visual(gtr, prd, os.path.join(folder_path, str(i) + '.pdf'))
            preds = np.concatenate(preds, axis=0)
            trues = np.concatenate(trues, axis=0)
            preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
            trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

            # compute metrics
            mae, mse, rmse, mape, mspe = metric(preds, trues)
            results = { 'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe }
            print(f"Test results ({mode}): {results}")

            # optional dtw
            if self.args.train.use_dtw:
                dtw_list = []
                for i in range(preds.shape[0]):
                    d, *_ = accelerated_dtw(
                        preds[i].reshape(-1,1),
                        trues[i].reshape(-1,1),
                        dist=lambda x,y: np.abs(x-y)
                    )
                    dtw_list.append(d)
                results['dtw'] = float(np.mean(dtw_list))
                print(f"DTW: {results['dtw']}")
            epoch = int(ckpt_file.stem.split("=")[-1])
            all_metrics.append({"epoch": epoch, **results})
        df = pd.DataFrame(all_metrics)
        csv_path = Path(self.save_dir) / f"{mode}-metrics.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved aggregated metrics to {csv_path}")
        return results


# class Exp_Long_Term_Forecast(Exp_Basic):
#     def __init__(self, args):
#         super(Exp_Long_Term_Forecast, self).__init__(args)

#     def _build_model(self):
#         if self.args.model == "god_dynamight" or self.args.model == "unconditional":
#             config = self.args

#             # 1) grab the dict from diff_configs and make a shallow copy
#             base = getattr(diff_configs, config.diffusion_config)
#             diff_kwargs = base.copy()
#             # 2) copy its backbone_parameters sub‐dict so we don’t clobber the global
#             bp = diff_kwargs["backbone_parameters"].copy()
#             # 3) override input_dim/output_dim to 7
#             bp["input_dim"] = config["enc_in"]
#             bp["output_dim"] = config["c_out"]
#             diff_kwargs["backbone_parameters"] = bp
#             model = god_dynamight(
#             **diff_kwargs,
#             freq=config["freq"],
#             use_features=config["use_features"],
#             use_lags=config["use_lags"],
#             normalization=config["normalization"],
#             context_length=config["context_length"],
#             prediction_length=config["prediction_length"],
#             lr=config["lr"],
#             init_skip=config["init_skip"],
#             num_components=config["num_components"],
#             diffusion_mode=config["diffusion_mode"]
#         )
#             self.model = model.to(self.device).float()

#         else:
#             # fall back to the TimesNet code
#                         # 1) grab the dict from diff_configs and make a shallow copy
#             base = getattr(diff_configs, config.diffusion_config)
#             diff_kwargs = base.copy()
#             # 2) copy its backbone_parameters sub‐dict so we don’t clobber the global
#             bp = diff_kwargs["backbone_parameters"].copy()
#             # 3) override input_dim/output_dim to 7
#             bp["input_dim"] = config["enc_in"]
#             bp["output_dim"] = config["c_out"]
#             diff_kwargs["backbone_parameters"] = bp
#             model = ExpDynamight(
#             **diff_kwargs,
#             freq=config["freq"],
#             use_features=config["use_features"],
#             use_lags=config["use_lags"],
#             normalization=config["normalization"],
#             context_length=config["context_length"],
#             prediction_length=config["prediction_length"],
#             lr=config["lr"],
#             init_skip=config["init_skip"],
#             num_components=config["num_components"],
#             diffusion_mode=config["diffusion_mode"]
#               )
#             self.model = model.to(self.device).float()

#         self.model.save_dir = self.save_dir
#         return self.model

#     def _get_data(self, flag):
#         data_set, data_loader = data_provider(self.args, flag)
#         return data_set, data_loader

#     def _select_optimizer(self):
#         model_optim = optim.Adam(self.model.parameters(), lr=self.args.lr)
#         return model_optim

#     def _select_criterion(self):
#         criterion = nn.MSELoss()
#         return criterion
    
#     # def self.vae():
#     #     # VAE model
#     #     self.model = self.model_dict[self.args.model].Model(self.args)
#     #     # load pretrain model
#     #     if self.args.load_pretrain:
#     #         pretrain_path = os.path.join(self.save_dir, self.args.pretrain_model)
#     #         print('loading pretrained model from {}'.format(pretrain_path))
#     #         self.model.load_state_dict(torch.load(pretrain_path))
#     #     else:
#     #         print('no pretrained model')
#     #     return self.model
 

#     def vali(self, vali_data, vali_loader, criterion):
#         total_loss = []
#         self.deivce = self.model.device
#         self.model.eval()
#         with torch.no_grad():
#             for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
#                 batch_x = batch_x.float().to(self.device)
#                 batch_y = batch_y.float().to(self.device)
#                 batch_x_mark = batch_x_mark.float().to(self.device)
#                 batch_y_mark = batch_y_mark.float().to(self.device)

#                 # decoder input
#                 dec_inp = torch.zeros_like(batch_y[:, -self.args.data.prediction_length:, :]).float().to(self.device)
#                 dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
#                 # encoder - decoder
#                 if self.args.train.use_amp:
#                     with torch.cuda.amp.autocast():
#                         outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark).to(self.device)
#                 else:
#                     batch = torch.cat([batch_x, dec_inp], dim=1).to(self.device)
#                     #print('batch.shape', batch.shape)
#                     t = torch.randint(0, self.model.timesteps, (batch.size(0),), device=self.device)
#                     z_start, pi, mu, log_var, comp_idx = self.model.encoder(batch, t=t, features=None)
#                     outputs = self.model.decoder(z_start)
#                 f_dim = -1 if self.args.features == 'MS' else 0
#                 outputs = outputs[:, -self.args.data.prediction_length:, f_dim:].to(self.device)
#                 batch_y = batch_y[:, -self.args.data.prediction_length:, f_dim:].to(self.device)

#                 pred = outputs.detach().cpu()
#                 true = batch_y.detach().cpu()

#                 loss = criterion(pred, true)

#                 total_loss.append(loss)
#         total_loss = np.average(total_loss)
#         self.model.train()
#         return total_loss
    
 

#     # def data_2_batch(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
#     #     batch = {}
#     #     batch["past_target"] = batch_x.squeeze(-1).float()
#     #     batch["future_target"] = dec_inp.squeeze(-1).float()
#     #     batch["past_observed_values"]  = torch.ones_like(batch["past_target"], dtype=torch.float32)
#     #     batch["future_observed_values"] = torch.zeros_like(batch["future_target"], dtype=torch.float32)
#     #     batch["past_time_feat"]   = batch_x_mark.float()
#     #     batch["future_time_feat"] = batch_y_mark.float()
#     #     mean = batch["past_target"].mean(dim=1, keepdim=True)
#     #     std  = batch["past_target"].std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-5)
#     #     batch["stats"] = torch.cat([mean, std], dim=1).float()
#     #     return batch

#     def train(self, setting):
#         # 1) prepare data
#         train_data, train_loader = self._get_data(flag='train')
#         vali_data,  vali_loader  = self._get_data(flag='val')
#         test_data,  test_loader  = self._get_data(flag='test')
#         # for loader_name, loader in [("train", train_loader),                            ("val",   vali_loader),                            ("test",  test_loader)]:
#         #     batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(loader))
#         #     dec_inp = torch.cat([
#         #         batch_y[:, : self.args.label_len, :],
#         #         torch.zeros_like(batch_y[:, -self.args.data.prediction_length :, :])
#         #     ], dim=1)
#         #     print(f"--- {loader_name} batch shapes ---")
#         #     print(" batch_x:",        batch_x.shape)
#         #     print(" batch_x_mark:",   batch_x_mark.shape)
#         #     print(" batch_y:",        batch_y.shape)
#         #     print(" batch_y_mark:",   batch_y_mark.shape)
#         #     print(" dec_inp:",        dec_inp.shape)
#         # 2) set up callbacks
#         #ckpt_dir = os.path.join(self.save_dir, setting)
#         os.makedirs(self.save_dir, exist_ok=True)
        
#         checkpoint_cb = ModelCheckpoint(
#             dirpath=self.save_dir,
#             filename="pretrain_epoch={epoch:02d}", 
#             monitor="pretrain_loss",         # make sure your LightningModule logs 'val_loss'
#             mode="min",
#             save_top_k=1
#         )
#         early_stop_cb = PLEarlyStopping(
#             monitor="pretrain_loss",
#             patience=self.args.patience,
#             mode="min",
#             verbose=True,
#         )
#         # 3) instantiate Trainer
        

#         wandb_logger = None
#         if self.args.wandb.enable and not self.args.fast_dev_run:
#             wandb_logger = lightning.pytorch.loggers.WandbLogger(
#                 entity=self.args.wandb.entity,
#                 name=self.args.wandb.name,
#                 project=self.args.wandb.project,
#                 log_model=False,
#                 save_dir = str(self.save_dir)
#             )
#             print(f"Wandb ID: {wandb_logger.version}")
#         pretrain_trainer = pl.Trainer(
#             logger=wandb_logger,  # <--- important
#             default_root_dir=str(self.save_dir),
#             max_epochs=self.args.get("pretrain_epochs", 25),
#             callbacks=[checkpoint_cb, RichProgressBar(),early_stop_cb],
#             num_sanity_val_steps=self.args.num_sanity_val_steps,
#             fast_dev_run=self.args.fast_dev_run,        
#             accelerator="gpu" if torch.cuda.is_available() else None,
#             devices=[int(self.args["device"].split(":")[-1])],
#             enable_progress_bar=True,
#             gradient_clip_val=self.args.get("gradient_clip_val", None),
#             log_every_n_steps=20,
#             precision=16 if self.args.train.use_amp else 32,
#             gpus=1 if torch.cuda.is_available() else 0,
#         )

#         # 4) fit & test
#         # Check if a pretrained model exists for the specified number of epochs
#         model_filename = f"pretrain_epoch=epoch={self.args.get('pretrain_epochs', 25)-1:02d}.ckpt"
#         model_path = os.path.join(self.save_dir, model_filename)

#         if os.path.exists(model_path):
#             print(f"Model {model_filename} found, loading it for testing...")
#             # Load the pretrained model
#             self.model = self.model.load_from_checkpoint(model_path)
            
#             # 4) Execute testing
#             pretrain_trainer.test(self.model, dataloaders=test_loader)
#         else:
#             print(f"Model {model_filename} not found, training from scratch...")
#             # 4) Train the model
#             pretrain_trainer.fit(self.model, train_dataloaders=train_loader, val_dataloaders=vali_loader)
#             # After training, execute testing
#             pretrain_trainer.test(self.model, dataloaders=test_loader)
#         return self.model, train_loader, test_loader, self.device, self.save_dir

#     # def train(self, setting):
#     #     train_data, self.train_loader = self._get_data(flag='train')
#     #     vali_data, self.vali_loader = self._get_data(flag='val')
#     #     test_data, self.test_loader = self._get_data(flag='test')

#     #     load_pretrain_epochs = self.args.get("load_pretrain_epochs", 1000)
        
#     #     path = os.path.join(self.save_dir, setting)
#     #     if not os.path.exists(path):
#     #         os.makedirs(path)

#     #     time_now = time.time()

#     #     train_steps = len(self.train_loader)
#     #     early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

#     #     model_optim = self._select_optimizer()
#     #     criterion = self._select_criterion()

#     #     if self.args.train.use_amp:
#     #         scaler = torch.cuda.amp.GradScaler()

#     #     for epoch in range(self.args.pretrain_epochs):
#     #         iter_count = 0
#     #         train_loss = []

#     #         self.model.train()
#     #         epoch_time = time.time()
#     #         for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.train_loader):
#     #             iter_count += 1
#     #             model_optim.zero_grad()
#     #             batch_x = batch_x.float().to(self.device)
#     #             batch_y = batch_y.float().to(self.device)
#     #             batch_x_mark = batch_x_mark.float().to(self.device)
#     #             batch_y_mark = batch_y_mark.float().to(self.device)

#     #             # decoder input
#     #             dec_inp = torch.zeros_like(batch_y[:, -self.args.data.prediction_length:, :]).float()
#     #             dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

#     #             # encoder - decoder
#     #             if self.args.train.use_amp:
#     #                 with torch.cuda.amp.autocast():
#     #                     #outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
#     #                     batch = torch.cat([batch_x, dec_inp], dim=1)
#     #                     #print('batch.shape', batch.shape)
#     #                     t = torch.randint(0, self.model.timesteps, (batch.size(0),), device=batch.device)
#     #                     z_start, pi, mu, log_var, comp_idx = self.model.encoder(batch, t=t, features=None)
#     #                     outputs = self.model.decoder(z_start)
#     #                     f_dim = -1 if self.args.features == 'MS' else 0
#     #                     outputs = outputs[:, -self.args.data.prediction_length:, f_dim:]
#     #                     batch_y = batch_y[:, -self.args.data.prediction_length:, f_dim:].to(self.device)
#     #                     loss = criterion(outputs, batch_y)
#     #                     train_loss.append(loss.item())
#     #             else:
#     #                 # outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
#     #                 # print('batch_x.shape', batch_x.shape)
#     #                 # print('batch_x_mark.shape', batch_x_mark.shape)
#     #                 # print('batch_y.shape', batch_y.shape)
#     #                 #batch = self.data_2_batch(batch_x, batch_x_mark, dec_inp, batch_y_mark)
#     #                 #batch_y, scale_params, features = self.model._extract_features(batch)
#     #                 batch = torch.cat([batch_x, dec_inp], dim=1)
#     #                 #print('batch.shape', batch.shape)
#     #                 t = torch.randint(0, self.model.timesteps, (batch.size(0),), device=batch.device)
#     #                 z_start, pi, mu, log_var, comp_idx = self.model.encoder(batch, t=t, features=None)
#     #                 outputs = self.model.decoder(z_start)

#     #                 f_dim = -1 if self.args.features == 'MS' else 0
#     #                 outputs = outputs[:, -self.args.data.prediction_length:, f_dim:]
#     #                 batch_y = batch_y[:, -self.args.data.prediction_length:, f_dim:].to(self.device)
#     #                 loss = criterion(outputs, batch_y)
#     #                 train_loss.append(loss.item())

#     #             if (i + 1) % 20 == 0:
#     #                 ckpt_file = Path(self.save_dir) / f"pretrain_epoch={epoch}.ckpt"
#     #                 torch.save(self.model.state_dict(), ckpt_file)
#     #                 print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
#     #                 speed = (time.time() - time_now) / iter_count
#     #                 left_time = speed * ((self.args.pretrain_epochs - epoch) * train_steps - i)
#     #                 print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
#     #                 iter_count = 0
#     #                 time_now = time.time()

#     #             if self.args.train.use_amp:
#     #                 scaler.scale(loss).backward()
#     #                 scaler.step(model_optim)
#     #                 scaler.update()
#     #             else:
#     #                 loss.backward()
#     #                 model_optim.step()

#     #         print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
#     #         train_loss = np.average(train_loss)
#     #         vali_loss = self.vali(vali_data, self.vali_loader, criterion)
#     #         test_loss = self.vali(test_data, self.test_loader, criterion)

#     #         print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
#     #             epoch + 1, train_steps, train_loss, vali_loss, test_loss))
#     #         early_stopping(vali_loss, self.model, path)
#     #         if early_stopping.early_stop:
#     #             print("Early stopping")
#     #             break

#     #         adjust_learning_rate(model_optim, epoch + 1, self.args)
#     #     setting = f"pretrain_epoch={int(load_pretrain_epochs)-1}.ckpt"
#     #     desired_epoch = int(load_pretrain_epochs) - 1
#     #     desired_path = Path(self.save_dir) / f"pretrain_epoch={desired_epoch}.ckpt"

#     #     if desired_path.exists():
#     #         ckpt_to_load = desired_path
#     #     else:
#     #         # fallback: find all matching checkpoints and pick the one with the largest epoch
#     #         all_ckpts = list(Path(self.save_dir).glob("pretrain_epoch=*.ckpt"))
#     #         if not all_ckpts:
#     #             raise FileNotFoundError(f"No pretrain checkpoints found in {self.save_dir}")
#     #         # extract epoch numbers from filenames
#     #         def epoch_of(p: Path):
#     #             # filename like “pretrain_epoch=42.ckpt”
#     #             name = p.stem  # “pretrain_epoch=42”
#     #             return int(name.split("=")[1])
#     #         # pick the ckpt with max epoch
#     #         ckpt_to_load = max(all_ckpts, key=epoch_of)

#     #     print(f"Loading pretrained checkpoint from {ckpt_to_load}")
#     #     state = torch.load(ckpt_to_load, map_location=self.device)
#     #     self.model.load_state_dict(state)

#     #     return self.model

#     def test(self, setting, test=0):
#         test_data, self.test_loader = self._get_data(flag='test')
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         if test:
#             print('loading model')
#             setting = f"pretrain_epoch={int(self.args.load_pretrain_epochs)-1}.ckpt"
#             pretrain_ckpt_path = Path(self.save_dir) / setting
#             ckpt = torch.load(pretrain_ckpt_path, map_location=device)
#             self.model.load_state_dict(ckpt)

#         preds = []
#         trues = []
#         folder_path =  Path(self.save_dir) / "test_results"  / setting
#         if not os.path.exists(folder_path):
#             os.makedirs(folder_path)
#         self.model=self.model.to(device)
#         self.model.eval()
#         with torch.no_grad():
#             for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.test_loader):
#                 batch_x = batch_x.float().to(device)
#                 batch_y = batch_y.float().to(device)

#                 batch_x_mark = batch_x_mark.float().to(device)
#                 batch_y_mark = batch_y_mark.float().to(device)

#                 # decoder input
#                 dec_inp = torch.zeros_like(batch_y[:, -self.args.data.prediction_length:, :]).float().to(device)
#                 dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(device)
#                 # encoder - decoder
#                 # debug print
#                 # print(f"\n--- Loop {i} device check ---")
#                 # print(f"batch_x       : {batch_x.device}")
#                 # print(f"batch_y       : {batch_y.device}")
#                 # print(f"batch_x_mark  : {batch_x_mark.device}")
#                 # print(f"batch_y_mark  : {batch_y_mark.device}")
#                 # print(f"dec_inp       : {dec_inp.device}")
#                 batch = torch.cat([batch_x, dec_inp], dim=1).to(device)
#                 #print(f"batch         : {batch.device}")
#                 # sample timesteps
#                 t = torch.randint(0, self.model.timesteps, (batch_x.size(0),), device=device)
#                 #print(f"t             : {t.device}")

#                 if self.args.train.use_amp:
#                     with torch.cuda.amp.autocast():
#                         z_start, pi, mu, log_var, comp_idx = self.model.encoder(batch, t=t, features=None)
#                         outputs = self.model.decoder(z_start)
#                 else:
#                     #outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    
                    
#                     print('batch.shape', batch.shape)
#                     z_start, pi, mu, log_var, comp_idx = self.model.encoder(batch, t=t, features=None)
#                     outputs = self.model.decoder(z_start)
#                 f_dim = -1 if self.args.features == 'MS' else 0
#                 outputs = outputs[:, -self.args.data.prediction_length:, :]
#                 batch_y = batch_y[:, -self.args.data.prediction_length:, :].to(device)
#                 outputs = outputs.detach().cpu().numpy()
#                 batch_y = batch_y.detach().cpu().numpy()
#                 if test_data.scale and self.args.inverse:
#                     shape = batch_y.shape
#                     if outputs.shape[-1] != batch_y.shape[-1]:
#                         outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
#                     outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
#                     batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

#                 outputs = outputs[:, :, f_dim:]
#                 batch_y = batch_y[:, :, f_dim:]

#                 pred = outputs
#                 true = batch_y

#                 preds.append(pred)
#                 trues.append(true)
#                 if i % 20 == 0:
#                     input = batch_x.detach().cpu().numpy()
#                     if test_data.scale and self.args.inverse:
#                         shape = input.shape
#                         input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
#                     gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
#                     pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
#                     visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

#         preds = np.concatenate(preds, axis=0)
#         trues = np.concatenate(trues, axis=0)
#         #print('test shape:', preds.shape, trues.shape)
#         preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
#         trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
#         #print('test shape:', preds.shape, trues.shape)

#         # result save
#         folder_path =  Path(self.save_dir) / "results"  / setting
#         if not os.path.exists(folder_path):
#             os.makedirs(folder_path)

#         # dtw calculation
#         if self.args.use_dtw:
#             dtw_list = []
#             manhattan_distance = lambda x, y: np.abs(x - y)
#             for i in range(preds.shape[0]):
#                 x = preds[i].reshape(-1, 1)
#                 y = trues[i].reshape(-1, 1)
#                 if i % 100 == 0:
#                     print("calculating dtw iter:", i)
#                 d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
#                 dtw_list.append(d)
#             dtw = np.array(dtw_list).mean()
#         else:
#             dtw = 'Not calculated'

#         mae, mse, rmse, mape, mspe = metric(preds, trues)
#         print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
#         f = open("result_long_term_forecast.txt", 'a')
#         f.write(setting + "  \n")
#         f.write('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
#         f.write('\n')
#         f.write('\n')
#         f.close()

#         np.save(folder_path / 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
#         np.save(folder_path / 'pred.npy',   preds)
#         np.save(folder_path / 'true.npy',   trues)

#         return



