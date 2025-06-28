# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import torch

from pytorch_lightning import Callback

import os
import wandb
from pytorch_lightning.loggers import WandbLogger
import random
from tqdm import tqdm
from src.exp.diff_validation import no_latent_vali, cond_vali, ar_vali
from src.utils.metrics import metric
from src.sampler.latent_guidance import LatentGuidance
from src.utils import meta_pretrain, Figure_2_plot_pretrain 

from src.utils.plot_utils import plot_diffusion_outputs, autoregressive_stitching_reconstruction,plot_worst_pretrain_sample
class GradNormCallback(Callback):
    def __init__(self) -> None:
        super().__init__()

    def on_before_optimizer_step(
        self,
        trainer,
        pl_module,
        optimizer,
        opt_idx: int,
    ) -> None:
        return pl_module.log(
            "grad_norm", self.grad_norm(pl_module.parameters()), prog_bar=True
        )

    def grad_norm(self, parameters):
        parameters = [p for p in parameters if p.grad is not None]
        device = parameters[0].grad.device
        total_norm = torch.norm(
            torch.stack(
                [torch.norm(p.grad.detach(), 2).to(device) for p in parameters]
            ),
            2,
        )
        return total_norm



class NanRollbackCallback(Callback):
    def __init__(self, warmup_epochs: int = 3, monitor: str = "pretrain_loss"):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.monitor       = monitor

    def on_validation_epoch_end(self, trainer, pl_module):
        # get the last logged val metric
        metrics = trainer.callback_metrics  
        val_loss = metrics.get(self.monitor)
        # if it's NaN, roll back to last checkpoint
        if val_loss is not None and torch.isnan(val_loss):
            ckpt = trainer.checkpoint_callback.best_model_path
            if ckpt:
                print(f" NaN detected in {self.monitor}, restoring {ckpt} and enabling padding")
                # restore weights
                pl_module.load_from_checkpoint(ckpt, **pl_module.hparams)
                # tell the module to pad for the next few epochs
                pl_module._pad_epochs_left = self.warmup_epochs
                # rewind the epoch counter by 1 so we re‐run with padding
                trainer.current_epoch -= 1
        else:
            # if we are warming up, count down
            if hasattr(pl_module, "_pad_epochs_left") and pl_module._pad_epochs_left>0:
                pl_module._pad_epochs_left -= 1

        # after 5 epochs of normal training, disable padding for good
        # (you could also tie this to trainer.current_epoch)
        # if trainer.current_epoch >= 5:
        #     pl_module._pad_epochs_left = 0

class PredictiveScoreCallback(Callback):
    

    def __init__(
        self,
        context_length,
        prediction_length,
        model,
        transformation,
        train_dataloader,
        train_batch_size,
        test_dataset,
        eval_every=10,
    ):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.model = model
        self.transformation = transformation
        self.train_dataloader = train_dataloader
        self.train_batch_size = train_batch_size
        self.test_dataset = test_dataset
        self.eval_every = eval_every
        # Number of samples used to train the downstream predictor
        self.n_pred_samples = 10000

    def _generate_real_samples(
        self,
        data_loader,
        num_samples: int,
        n_timesteps: int,
        batch_size: int,
        cache_path: Path,
    ):
        if cache_path.exists():
            real_samples = np.load(cache_path)
            if len(real_samples) == num_samples:
                return real_samples

        real_samples = []
        data_iter = iter(data_loader)
        n_iters = math.ceil(num_samples / batch_size)
        for i in range(n_iters):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(data_loader)
                batch = next(data_iter)
            ts = np.concatenate(
                [batch["past_target"], batch["future_target"]], axis=-1
            )[:, -n_timesteps:]
            real_samples.append(ts)

        real_samples = np.concatenate(real_samples, axis=0)[:num_samples]
        np.save(cache_path, real_samples)

        return real_samples

    def _generate_synth_samples(
        self, model, num_samples: int, batch_size: int = 1000
    ):
        synth_samples = []

        n_iters = math.ceil(num_samples / batch_size)
        for _ in range(n_iters):
            samples = model.sample_n(num_samples=batch_size)
            synth_samples.append(samples)

        synth_samples = np.concatenate(synth_samples, axis=0)[:num_samples]
        return synth_samples

    def on_train_epoch_end(self, trainer, pl_module):
        if (pl_module.current_epoch + 1) % self.eval_every == 0:
            device = next(pl_module.denoiser.parameters()).device
            pl_module.eval()
            assert pl_module.training is False

            real_samples = self._generate_real_samples(
                self.train_dataloader,
                self.n_pred_samples,
                self.context_length + self.prediction_length,
                self.train_batch_size,
                cache_path=Path(trainer.default_root_dir) / "real_samples.npy",
            )
            synth_samples = self._generate_synth_samples(
                self.model,
                self.n_pred_samples,
            )
            from src.exp import linear_pred_score
            # Train using synthetic samples, test on test set
            synth_metrics, _, _ = linear_pred_score(
                synth_samples,
                self.context_length,
                self.prediction_length,
                self.test_dataset,
                scaling_type="mean",
            )

            # Train using real samples, test on test set
            scaled_real_samples, _ = self.model.scaler(
                torch.from_numpy(real_samples).to(device),
                torch.from_numpy(np.ones_like(real_samples)).to(device),
            )
            real_metrics, _, _ = linear_pred_score(
                scaled_real_samples.cpu().numpy(),
                self.context_length,
                self.prediction_length,
                self.test_dataset,
                scaling_type="mean",
            )

            pl_module.log_dict(
                {
                    "synth_linear_ND": synth_metrics["ND"],
                    "synth_linear_NRMSE": synth_metrics["NRMSE"],
                    "real_linear_ND": real_metrics["ND"],
                    "real_linear_NRMSE": real_metrics["NRMSE"],
                }
            )

            pl_module.train()


class EvalDiffusionCallback(Callback):
    def __init__(
        self,
        test_loader,
        val_dataset,
        context_length: int,
        prediction_length: int,
        eval_every: int = 10,
        save_dir: str = "eval",
        mode: str = "diffusion",
        test_data=None,
        label_len: int = 0,
        use_latent_guidance: bool = True,
    ):
        super().__init__()
        self.test_loader       = test_loader
        self.val_dataset       = val_dataset
        self.eval_every        = eval_every
        self.save_dir          = Path(save_dir)
        self.context_length    = context_length
        self.prediction_length = prediction_length
        self.mode              = mode
        self.test_data         = test_data
        self.max_eval_batches  = 20
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.use_latent_guidance = use_latent_guidance



    def on_train_epoch_end(self, trainer, pl_module):
        if self.use_latent_guidance:
            self.guide = LatentGuidance(
                model=pl_module,
                prediction_length=self.prediction_length,
                scale=1,
                num_samples=100,
                guidance="MSE",  # "quantile" or "MSE"
            )
        else:
            self.guide = None
        epoch = pl_module.current_epoch
        if (epoch + 1) % self.eval_every != 0:
            return

        dm = pl_module.diffusion_mode
        if dm not in ("conditional", "autoregressive"):
            return
        save_dir = self.save_dir / self.mode
        save_dir.mkdir(exist_ok=True)
        if self.mode == "diffusion":
            ckpt_path = save_dir / f"{self.mode}_{pl_module.diffusion_mode}-epoch={epoch:02d}.ckpt"
            trainer.save_checkpoint(str(ckpt_path))
        pl_module.eval()
        device = pl_module.device

        all_diff, all_pre, all_full, all_true = [], [], [], []

        for i, batch in enumerate(self.test_loader):
            if i >= self.max_eval_batches:
                break

            bx, by, x_mark, y_mark = [t.float().to(device) for t in batch]
            zero_pad = torch.zeros_like(by[:, -self.prediction_length:, :])
            x_diff   = torch.cat([bx, zero_pad], dim=1)
            x_pre    = x_diff.clone()
            x_full   = torch.cat([bx, by[:, -self.prediction_length:, :]], dim=1)

            B, T, C = x_diff.shape
            def flatten(x): return x.permute(0,2,1).reshape(B*C, T, 1)

            x_d = flatten(x_diff)
            x_p = flatten(x_pre)
            x_f = flatten(x_full)

            if pl_module.use_features:
                feats = torch.cat([x_mark, y_mark], dim=1)
                ctx_mask = torch.ones((B, self.context_length, 1), device=bx.device)
                ftr_mask = torch.zeros((B, self.prediction_length, 1), device=bx.device)
                mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)  # [B, T, 1]
                feats = torch.cat([feats, mask_feat], dim=2)  # now F+1 channels
                feats = feats.unsqueeze(1).expand(-1, C, -1, -1)
                feats = feats.reshape(B*C, feats.shape[2], feats.shape[3])
            else:
                feats = None

            t0 = torch.zeros(x_d.size(0), dtype=torch.long, device=device)

            # --- diffusion or AR prediction ---
            if dm == "conditional":
                pred_d = cond_vali(pl_module, x_d, feats,self.guide)
            elif dm == "autoregressive":
                with torch.no_grad():
                    pred_d = ar_vali(pl_module, x_d, feats)
            else:
                raise ValueError(f"Unknown diffusion mode: {dm}")
            with torch.no_grad():
                pred_d = pred_d[:, -self.prediction_length:, :].cpu().numpy()
                # --- pretrain-only AE baseline ---
                z_p, *_ = pl_module.encoder(x_p, t=t0, features=feats)
                out_p   = pl_module.decoder(z_p, feats)
                pred_p  = out_p[:, -self.prediction_length:, :].cpu().numpy()

                # --- full-input AE baseline ---
                feats_f = feats.clone()
                feats_f[:, -self.prediction_length:, -1] = 1.0
                z_f, *_ = pl_module.encoder(x_f, t=t0, features=feats_f)
                out_f   = pl_module.decoder(z_f, feats_f)
                pred_f  = out_f[:, -self.prediction_length:, :].cpu().numpy()

                # --- true values ---
                true =  by[:, -self.prediction_length:, :].permute(0,2,1).reshape(B*C, self.prediction_length, 1)
                true = true[:, -self.prediction_length:, :].cpu().numpy()

            all_diff.append(pred_d)
            all_pre.append(pred_p)
            all_full.append(pred_f)
            all_true.append(true)

        Yd = np.concatenate(all_diff, axis=0)
        Yp = np.concatenate(all_pre,  axis=0)
        Yf = np.concatenate(all_full, axis=0)
        Yt = np.concatenate(all_true,axis=0)

        def log(name, Y):
            mae, mse, *_ = metric(Y, Yt)
            print(f"[Epoch {epoch}] {name:15s} ⇒ MSE={mse:.4f}, MAE={mae:.4f}")
            if isinstance(trainer.logger, WandbLogger):
                trainer.logger.experiment.log({
                    f"{name}_mse": mse,
                    f"{name}_mae": mae,
                    "epoch": epoch,
                })

        # label for the diffusion/AR curve
        diff_label = "conditional" if dm=="conditional" else "autoregressive"
        log(diff_label, Yd)
        log("Pretrain_AE",  Yp)
        log("FullInput_AE", Yf)

        pl_module.train()
# class EvaluateCallback(Callback):
#     def __init__(
#         self,
#         context_length,
#         prediction_length,
#         sampler,
#         sampler_kwargs,
#         num_samples,
#         model,
#         transformation,
#         test_dataset,
#         val_dataset,
#         eval_every=50,
#     ):
#         super().__init__()
#         self.context_length = context_length
#         self.prediction_length = prediction_length
#         self.sampler = sampler
#         self.num_samples = num_samples
#         self.sampler_kwargs = sampler_kwargs
#         self.model = model
#         self.transformation = transformation
#         self.test_dataset = test_dataset
#         self.val_data = val_dataset
#         self.original_state_dict = {}
#         self.eval_every = eval_every
#         self.log_metrics = {
#             "CRPS",
#             "ND",
#             "NRMSE",
#         }


#         if sampler == "ddpm":
#             self.Guidance = latentDDPMGuidance
#         elif sampler == "ddim":
#             self.Guidance = latentDDIMGuidance
#         elif sampler == "csm":
#             self.Guidance = ConsistencyGuidance
#         else:
#             raise ValueError(f"Unknown sampler type: {sampler}")

#     def on_train_epoch_end(self, trainer, pl_module):
#         from gluonts.dataset.field_names import FieldName
#         from gluonts.evaluation import make_evaluation_predictions, Evaluator
#         from src.utils.train_utils import ConcatDataset, metric
#         from gluonts.transform import TestSplitSampler, InstanceSplitter
#         if (pl_module.current_epoch + 1) % self.eval_every == 0:

#             device = next(pl_module.denoiser.parameters()).device
#             self.original_state_dict = deepcopy(
#                 pl_module.denoiser.state_dict()
#             )
#             pl_module.eval()
#             assert pl_module.training is False
#             for label, state_dict in zip(
#                 [""] + [str(rate) for rate in pl_module.ema_rate],
#                 [pl_module.denoiser.state_dict()] + pl_module.ema_state_dicts,
#             ):
#                 pl_module.denoiser.load_state_dict(state_dict, strict=True)
#                 pl_module.to(device)
#                 prediction_splitter = InstanceSplitter(
#                     target_field=FieldName.TARGET,
#                     is_pad_field=FieldName.IS_PAD,
#                     start_field=FieldName.START,
#                     forecast_start_field=FieldName.FORECAST_START,
#                     instance_sampler=TestSplitSampler(),
#                     past_length=self.context_length + max(self.model.lags_seq),
#                     future_length=self.prediction_length,
#                     time_series_fields=[
#                         FieldName.FEAT_TIME,
#                         FieldName.OBSERVED_VALUES,
#                     ],
#                 )
#                 og = self.Guidance(
#                     self.model,
#                     self.prediction_length,
#                     num_samples=self.num_samples,
#                     **self.sampler_kwargs,
#                 )
#                 predictor_pytorch = og.get_predictor(
#                     prediction_splitter,
#                     batch_size=20 // self.num_samples,
#                     device=device,
#                 )
#                 evaluator = light_Evaluator()
#                 subset_fraction = 0.5
#                 sampled_val_data = random.sample(list(self.val_data), int(len(self.val_data) * subset_fraction))
#                 transformed_valdata = self.transformation.apply(ConcatDataset(sampled_val_data), is_train=False)
#                 # transformed_valdata = self.transformation.apply(
#                 #     ConcatDataset(self.val_data), is_train=False 
#                 # )

#                 forecast_it, ts_it = make_evaluation_predictions(
#                     dataset=transformed_valdata,
#                     predictor=predictor_pytorch,
#                     num_samples=self.num_samples,
#                 )

#                 # forecasts_pytorch = list(forecast_it)
#                 # tss_pytorch = list(ts_it)
#                 # Wrap the iterators with tqdm:
#                 forecasts_pytorch = []
#                 tss_pytorch = []
#                 total = len(transformed_valdata)  # assuming your generator has a known length
#                 for forecast, ts in tqdm(zip(forecast_it, ts_it), total=total, desc="Evaluating"):
#                     forecasts_pytorch.append(forecast)
#                     tss_pytorch.append(ts)
#                 metrics_pytorch, per_ts = evaluator(
#                     tss_pytorch, forecasts_pytorch
#                 )
#                 metrics_pytorch["CRPS"] = metrics_pytorch["mean_wQuantileLoss"]
#                 ckpt_path_2 = Path(trainer.default_root_dir) / f"diff_{pl_module.diffusion_mode}_epoch_{pl_module.current_epoch}.ckpt"
#                 torch.save(
#                     pl_module.state_dict(),
#                     ckpt_path_2,
#                 )
#                 if metrics_pytorch["CRPS"] < pl_module.best_crps:
#                     pl_module.best_crps = metrics_pytorch["CRPS"]
#                     ckpt_path = (
#                         Path(trainer.default_root_dir) / "best_checkpoint.ckpt"
#                     )

#                     torch.save(
#                         pl_module.state_dict(),
#                         ckpt_path,
#                     )

#                 pl_module.log_dict(
#                     {
#                         f"val_{metric}{label}": metrics_pytorch[metric]
#                         for metric in self.log_metrics
#                     }
#                 )
#                 if isinstance(trainer.logger, WandbLogger):
#                     for metric_name, metric_value in metrics_pytorch.items():
#                         trainer.logger.experiment.log({f"val_{metric_name}": metric_value})
#             pl_module.denoiser.load_state_dict(
#                 self.original_state_dict, strict=True
#             )
#             pl_module.train()

def to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device)
    elif isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    return batch



# class EvalPretrainCallback(Callback):
#     def __init__(
#         self,
#         context_length,
#         prediction_length,
#         sampler,
#         sampler_kwargs,
#         num_samples,
#         model,
#         transformation,
#         test_loader,
#         val_dataset,
#         eval_every=100,
#         save_dir=None,
#     ):
#         super().__init__()
#         self.context_length = context_length
#         self.prediction_length = prediction_length
#         self.sampler = sampler
#         self.num_samples = num_samples
#         self.sampler_kwargs = sampler_kwargs
#         self.model = model
#         self.transformation = transformation
#         #self.test_dataset = test_dataset
#         self.test_loader = test_loader
#         self.val_data = val_dataset
#         self.original_state_dict = {}
#         self.eval_every = eval_every
#         self.log_metrics = {
#             "CRPS",
#             "ND",
#             "NRMSE",
#         }
#         self.save_dir = save_dir



#     def on_train_epoch_end(self, trainer, pl_module):
#         if (pl_module.current_epoch + 1) % self.eval_every == 0:
#             device = next(pl_module.denoiser.parameters()).device
#             self.original_state_dict = deepcopy(pl_module.denoiser.state_dict())
#             #assert pl_module.training is False
#             for label, state_dict in zip(
#                 [""] + [str(rate) for rate in pl_module.ema_rate],
#                 [pl_module.denoiser.state_dict()] + pl_module.ema_state_dicts,
#             ):
#                 pl_module.denoiser.load_state_dict(state_dict, strict=True)
#                 pl_module.to(device)
#                 ckpt_path_2 = Path(trainer.default_root_dir) / f"{pl_module.mode}_epoch_{pl_module.current_epoch}.ckpt"
#                 torch.save(
#                     pl_module.state_dict(),
#                     ckpt_path_2,
#                 )
#             preds = []
#             trues = []
#             with torch.no_grad():
#                 for i, batch in enumerate(tqdm(self.test_loader)):
#                     past_target = batch["past_target"]
#                     #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
#                     batch = to_device(batch, device)
#                     batch_y, _, features = pl_module._extract_features(batch,mask=True)
#                     true = batch_y[:, -pl_module.prediction_length:, :].detach().cpu().numpy()
#                     batch_y[:, -self.prediction_length:, 0:] =  torch.zero_like(batch_y[:, -self.prediction_length:, :])
#                     #print(features["past_observed_values"].shape)
#                     t = torch.zeros(batch_y.shape[0], device=device, dtype=torch.long)  # t=0
#                     z_start, pi, mu, log_var, comp_idx  = pl_module.encoder(batch_y,t, features) 
#                     x_recon = pl_module.decoder(z_start, features)
#                     outputs = x_recon[:, -self.prediction_length:, :]

#                     outputs = outputs.detach().cpu().numpy()
#                     preds.append(outputs)
#                     trues.append(true)
#             preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#             trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#             plot_worst_pretrain_sample(preds, trues, epoch=pl_module.current_epoch, save_dir=self.save_dir, mode=pl_module.diffusion_mode,sample_idx=0)
#             # print('preds.shape',preds.shape)
#             # print('trues.shape',trues.shape)
#             # Ensure correct shape
#             assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
#             print('preds.shape',preds.shape)
#             print('trues.shape',trues.shape)
#             preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
#             trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
#             print('preds.shape',preds.shape)
#             print('trues.shape',trues.shape)
#             mae, mse, rmse, mape, mspe = metric(preds, trues)
#             print(f"Test MSE: {mse}, Test MAE: {mae}")
#             folder_result = os.path.join(self.save_dir, './results/')
#             if not os.path.exists(folder_result):
#                 os.makedirs(folder_result)
#             with open(f"{self.save_dir}/results/pretrain_results.txt", "a") as f:
#                 f.write(f"mse: {mse}, mae: {mae}\n\n")
#             np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
#             np.save(os.path.join(folder_result, 'pred.npy'), preds)
#             np.save(os.path.join(folder_result, 'true.npy'), trues)
#             if isinstance(trainer.logger, WandbLogger):
#                 trainer.logger.experiment.log({f"val_mse": mse})
#                 trainer.logger.experiment.log({f"val_mae": mae})
                
#             # pl_module.denoiser.load_state_dict(
#             #     self.original_state_dict, strict=True
#             # )
#             pl_module.train()
#             return mse, mae



class EvalExpPretrainCallback(Callback):
    def __init__(
        self,
        test_loader,
        val_dataset,
        context_length: int,
        prediction_length: int,
        eval_every: int = 10,
        save_dir: str = "eval",
        mode: str = "pretrain",
        test_data=None,
        label_len: int = 0,
    ):
        """
        A Lightning callback to run a pure pretrain‐mode evaluation
        on your ExpDynamight every `eval_every` epochs.
        """
        super().__init__()
        self.test_loader = test_loader
        self.val_dataset = val_dataset
        self.eval_every = eval_every
        self.save_dir = Path(save_dir)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.label_len = 0
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.test_data = test_data
        # self.max_eval_batches = 10  # 设置最大评估批次数为 100

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = pl_module.current_epoch
        if (epoch + 1) % self.eval_every != 0:
            return
        # 保存模型
        save_dir = self.save_dir / self.mode
        save_dir.mkdir(exist_ok=True)
        if self.mode == "diffusion":
            ckpt_path = save_dir / f"{self.mode}_{pl_module.diffusion_mode}-epoch={epoch:02d}.ckpt"
        else:
            ckpt_path = save_dir / f"{self.mode}-epoch={epoch:02d}.ckpt"
        trainer.save_checkpoint(str(ckpt_path))
        device = pl_module.device
        model_dtype = next(pl_module.encoder.parameters()).dtype
        pl_module.eval()
        torch.set_default_dtype(model_dtype)
        #print(f"Evaluating {self.mode} at epoch {epoch} on {device} with dtype {model_dtype}")
        # 检查是否是 traffic 或 electricity 数据集
        dataset_name = self.val_dataset.args.data.dataset        
        is_large_dataset = dataset_name in ['traffic', 'electricity','weather']
        if is_large_dataset:
            return
        # 推理模式与 test 保持一致
        test_loader = self.test_loader
        test_data = getattr(self, "test_data", None)
        preds, trues = [], []
        chunk_size = 64
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                # if self.max_eval_batches is not None and i >= self.max_eval_batches:
                #     break
                bx, by, x_mark, y_mark = [a.float().to(device) for a in batch]
                dec_inp = torch.cat([torch.zeros_like(by[:, -self.prediction_length :, :])], dim=1).to(device)
                x_in = torch.cat([bx, dec_inp], dim=1)
                # if pl_module.diffusion_mode == "reconstruction":
                #     x_in = torch.cat([bx, by], dim=1)
                B, T, C = x_in.shape
                if pl_module.num_channels == 1:
                    x = x_in.permute(0, 2, 1).reshape(B * C, T, 1).to(model_dtype)
                else:
                    x = x_in.to(model_dtype)                
                if not pl_module.use_features:
                    feats = None
                else:
                    feats = torch.cat([x_mark, y_mark], dim=1) 
                    if pl_module.num_features == 5:
                        ctx_mask = torch.ones((B, self.context_length, 1), device=bx.device, dtype=model_dtype)
                        ftr_mask = torch.zeros((B, self.prediction_length, 1), device=bx.device, dtype=model_dtype)
                        mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)                    
                        #features = features.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, features.shape[1], features.shape[2])
                        feats = torch.cat([feats, mask_feat], dim=2)  # now F+1 channels
                    if pl_module.num_channels == 1:
                        feats = feats.unsqueeze(1).expand(-1, C, -1, -1)
                        feats = feats.reshape(B * C, feats.shape[2], feats.shape[3])
                    feats = feats.to(model_dtype) 
                # container for this batch
                # run in channel‐chunks
                # for start in range(0, C, chunk_size):
                #     end     = min(C, start + chunk_size)
                #     B_chunk = (end - start)

                #     # slice out chunk and reshape to [B*B_chunk, seq, 1]
                #     x_chunk = x_in[..., start:end]                           # [B, seq, B_chunk]
                #     if pl_module.num_channels == 1:
                #         x_chunk = x_chunk.permute(0, 2, 1).reshape(-1, T+0, 1)    # [B*B_chunk, seq, 1]
                #     # slice true y for this chunk
                #     y_chunk = by[:, -self.prediction_length:, start:end]     # [B, pred_len, B_chunk]
                    # prepare features if needed
                    # if features is not None:
                    #     if pl_module.num_channels == 1:
                    #         feats = features.unsqueeze(1).expand(-1, B_chunk, -1, -1)
                    #         feats = feats.reshape(-1, feats.shape[2], feats.shape[3])           # [B*B_chunk, feat_seq, feat_dim]
                    #     else:
                    #         feats = features
                    # else:
                    #     feats = None
                    # time tokens
                    # Now wrap the actual “encoder→decoder” call in autocast if use_amp=True
                if trainer.precision == 16:
                    with torch.cuda.amp.autocast():
                        if self.mode == "pretrain":
                            t0 = torch.zeros(x.size(0), dtype=torch.long, device=device)
                            z, *_ = pl_module.encoder(x, t=t0, features=feats)
                            out   = pl_module.decoder(z, feats)
                        else:
                            dm = pl_module.diffusion_mode
                            if dm == "autoregressive":
                                out = ar_vali(pl_module, x, feats)
                            elif dm in ("conditional", "reconstruction"):
                                out = cond_vali(pl_module, x, feats)
                            else:  # "no_latent"
                                out = no_latent_vali(pl_module, x, feats)
                else:
                    # identical logic without autocast()
                    if self.mode == "pretrain":
                        t0 = torch.zeros(x.size(0), dtype=torch.long, device=device)
                        #print(f"x: {x.dtype}, feats: {feats.dtype}, t: {t0.dtype}")
                        p0 = next(pl_module.encoder.parameters())
                        #print(f"encoder weight dtype = {p0.dtype}")
                        z, *_ = pl_module.encoder(x, t=t0, features=feats)
                        out   = pl_module.decoder(z, feats)
                    else:
                        dm = pl_module.diffusion_mode
                        if dm == "autoregressive":
                            out = ar_vali(pl_module, x, feats)
                        elif dm in ("conditional", "reconstruction"):
                            out = cond_vali(pl_module, x, feats)
                        else:  # "no_latent"
                            out = no_latent_vali(pl_module, x, feats)
                    out = out[:, -self.prediction_length:, :]
                # reshape back to [B, pred_len, B_chunk]
                out = out.cpu().numpy().reshape(B, self.prediction_length, C)
                # out = out.transpose(0,2,1,3).reshape(-1, self.prediction_length, B)
                by = by.cpu().numpy()                         # [B, pred_len, B_chunk]
                # batch_preds.append(out)
                # batch_trues.append(by)
                # concatenate all channel‐chunks back to [B, pred_len, C]
                # batch_preds = np.concatenate(batch_preds, axis=-1)
                # batch_trues = np.concatenate(batch_trues, axis=-1)
                # inverse‐scale if needed
                # if test_data and test_data.scale and pl_module.inverse:
                #     shp = batch_trues.shape
                #     batch_preds = test_data.inverse_transform(batch_preds.reshape(-1, shp[-1])).reshape(shp)
                #     batch_trues = test_data.inverse_transform(batch_trues.reshape(-1, shp[-1])).reshape(shp)

                preds.append(out)
                trues.append(by)                

        preds = np.concatenate(preds, axis=0)   # (N_total, seq_len, 1)
        trues = np.concatenate(trues, axis=0)   # (M_total, seq_len, C)

        # number of components / features
        preds = preds.reshape(-1, self.prediction_length,  C)
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # compute metrics
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print(f"[Epoch {epoch}] {self.mode.upper()} ⇒ MSE={mse:.4f}, MAE={mae:.4f}")



        # log to WandB if available
        if isinstance(trainer.logger, WandbLogger):
            trainer.logger.experiment.log({
                f"{self.mode}_mse": mse,
                f"{self.mode}_mae": mae,
                "epoch": epoch,
            })

        pl_module.train()

# class EvalDiffusionCallback(Callback):
#     def __init__(
#         self,
#         context_length,
#         prediction_length,
#         sampler,
#         sampler_kwargs,
#         num_samples,
#         model,
#         transformation,
#         test_loader,
#         val_dataset,
#         eval_every=100,
#         save_dir=None,
#     ):
#         super().__init__()
#         self.context_length = context_length
#         self.prediction_length = prediction_length
#         self.sampler = sampler
#         self.num_samples = num_samples
#         self.sampler_kwargs = sampler_kwargs
#         self.model = model
#         self.transformation = transformation
#         #self.test_dataset = test_dataset
#         self.test_loader = test_loader
#         self.val_data = val_dataset
#         self.original_state_dict = {}
#         self.eval_every = eval_every
#         self.log_metrics = {
#             "CRPS",
#             "ND",
#             "NRMSE",
#         }
#         self.save_dir = save_dir
#         from src.sampler import DDPMGuidance, DDIMGuidance, latentDDPMGuidance, latentDDIMGuidance, ConsistencyGuidance, latentDDPMAutoReGuidance

#         if sampler == "ddpm":
#             self.Guidance = latentDDPMGuidance
#         elif sampler == "ddim":
#             self.Guidance = latentDDIMGuidance
#         elif sampler == "csm":
#             self.Guidance = ConsistencyGuidance
#         elif sampler == "auto_ddpm":
#             self.Guidance = latentDDPMAutoReGuidance
#         else:
#             raise ValueError(f"Unknown sampler type: {sampler}")

#     def on_train_epoch_end(self, trainer, pl_module):
#         if (pl_module.current_epoch + 1) % self.eval_every == 0:
#             device = next(pl_module.denoiser.parameters()).device
#             self.original_state_dict = deepcopy(pl_module.denoiser.state_dict())
#             # pl_module.eval()
#             assert pl_module.training is False
#             for label, state_dict in zip(
#                 [""] + [str(rate) for rate in pl_module.ema_rate],
#                 [pl_module.denoiser.state_dict()] + pl_module.ema_state_dicts,
#             ):
#                 pl_module.denoiser.load_state_dict(state_dict, strict=True)
#                 pl_module.to(device)
#                 ckpt_path_2 = Path(trainer.default_root_dir) / f"diff_{pl_module.diffusion_mode}_epoch_{pl_module.current_epoch}.ckpt"
#                 torch.save(
#                     pl_module.state_dict(),
#                     ckpt_path_2,
#                 )
#             preds = []
#             trues = []
#             og = self.Guidance(
#                     self.model,
#                     self.prediction_length,
#                     num_samples=self.num_samples,
#                     **self.sampler_kwargs,
#                 )
#             ############### test ##################
#             total_batches = len(self.test_loader)
#             T= pl_module.timesteps
#             with torch.no_grad():
#                 for i, batch in enumerate(tqdm(self.test_loader, total=total_batches, desc="Processing batches", leave=False)):
#                     past_target = batch["past_target"]
#                     batch["future_target"] = torch.zeros(past_target.shape[0], self.prediction_length, device=device)
#                     #torch.tensor(np.random.randn(model.prediction_length).astype(np.float32))
#                     batch = to_device(batch, device)
#                     # for key, value in batch.items():
#                     #     print(f"Key: {key}, value: {value.shape}")
#                     # raise ValueError
#                     # print('batch["future_time_feat"]', batch["future_time_feat"].shape)
#                     # print('batch["past_observed_values"]', batch["past_observed_values"].shape)
#                     # print('batch["past_time_feat"]', batch["past_time_feat"].shape)
#                     # print('batch["past_target"]', batch["past_target"].shape)
#                     # print('batch["future_target"]', batch["future_target"].shape)
#                     #batch["future_time_feat"] = None
#                     batch_y, _, features = pl_module._extract_features(batch)
#                     #print(features["past_observed_values"].shape)
#                     outputs = og(past_target = batch["past_target"], past_observed_values = batch["past_observed_values"], feat_static_cat = batch["feat_static_cat"], 
#                                  feat_static_real= batch["feat_static_real"], 
#                                  past_time_feat = batch["past_time_feat"],
#                                  future_time_feat = batch["future_time_feat"])

#                     # batch_y = batch_y.to(device)
#                     # t = torch.randint(0, pl_module.timesteps, (batch_y.shape[0],), device=device).long()
#                     # z_start, pi, mu, log_var, comp_idx = pl_module.encoder(batch_y, t=t, features=features)            
#                     # noise = torch.zero_like(z_start, device=device)
#                     # z_noisy = pl_module.q_sample(z_start=z_start, t=t, noise=noise)
#                     # predicted_noise = pl_module.denoiser(z_noisy, t, features)
#                     # sqrt_recip_alphas_t = extract(pl_module.sqrt_recip_alphas, t, z_start.shape)
#                     # betas_t =  extract(pl_module.betas, t, z_start.shape)
#                     # sqrt_one_minus_alphas_cumprod_t = extract(pl_module.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
#                     # #raise NotImplementedError()
#                     # z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
#                     # x_recon = pl_module.decoder(z_denoised, features)
#                     #outputs = x_recon[:, -pl_module.prediction_length:, 0:]
#                     batch_y_slice = batch_y[:, -self.prediction_length:, 0:].to(pl_module.device)
#                     outputs = outputs.detach().cpu().numpy()
#                     #x_recon = x_recon.detach().cpu().numpy()
#                     batch_y_slice = batch_y_slice.detach().cpu().numpy()
#                     # print('outputs.shape',outputs.shape)
#                     # print('batch_y_slice.shape',batch_y_slice.shape)
#                     preds.append(outputs)
#                     trues.append(batch_y_slice)
#             preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#             trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
#             # print('preds.shape',preds.shape)
#             # print('trues.shape',trues.shape)
#             # Ensure correct shape
#             assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
#             true_values = trues[0, :, -1]
#             predicted_values = preds[0, :, -1]
#             plot_diffusion_outputs(preds, trues, epoch=pl_module.current_epoch, save_dir=self.save_dir, sample_idx=0)
#             plot_diffusion_outputs(final_latent, z_start, epoch=pl_module.current_epoch, save_dir=self.save_dir, sample_idx=1)

#             preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
#             trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
#             mae, mse, rmse, mape, mspe = metric(preds, trues)
#             print(f"Test MSE: {mse}, Test MAE: {mae}")
#             folder_result = os.path.join(self.save_dir, './results/')
#             if not os.path.exists(folder_result):
#                 os.makedirs(folder_result)
#             with open(f"{self.save_dir}/results/diffusion_results.txt", "a") as f:
#                 f.write(f"mse: {mse}, mae: {mae}\n\n")
#             np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
#             np.save(os.path.join(folder_result, 'pred.npy'), preds)
#             np.save(os.path.join(folder_result, 'true.npy'), trues)
#             if isinstance(trainer.logger, WandbLogger):
#                 trainer.logger.experiment.log({f"val_mse": mse})
#                 trainer.logger.experiment.log({f"val_mae": mae})
                
#             # pl_module.denoiser.load_state_dict(
#             #     self.original_state_dict, strict=True
#             # )
#             pl_module.train()

#             return mse, mae
        




class EvalAutoregressiveDiffusionCallback(Callback):
    def __init__(
        self,
        context_length,
        prediction_length,
        sampler,
        sampler_kwargs,
        num_samples,
        model,
        transformation,
        test_loader,
        val_dataset,
        eval_every=100,
        save_dir=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.sampler = sampler
        self.num_samples = num_samples
        self.sampler_kwargs = sampler_kwargs
        self.model = model
        self.transformation = transformation
        #self.test_dataset = test_dataset
        self.test_loader = test_loader
        self.val_data = val_dataset
        self.original_state_dict = {}
        self.eval_every = eval_every
        self.log_metrics = {
            "CRPS",
            "ND",
            "NRMSE",
        }
        self.save_dir = save_dir
        from src.sampler import DDPMGuidance, DDIMGuidance, latentDDPMGuidance, latentDDIMGuidance, ConsistencyGuidance, latentDDPMAutoReGuidance

        if sampler == "ddpm":
            self.Guidance = latentDDPMGuidance
        elif sampler == "ddim":
            self.Guidance = latentDDIMGuidance
        elif sampler == "csm":
            self.Guidance = ConsistencyGuidance
        elif sampler == "auto_ddpm":
            self.Guidance = latentDDPMAutoReGuidance
        else:
            raise ValueError(f"Unknown sampler type: {sampler}")

    def on_train_epoch_end(self, trainer, pl_module):
        if (pl_module.current_epoch + 1) % self.eval_every == 0:
            device = next(pl_module.denoiser.parameters()).device
            self.original_state_dict = deepcopy(pl_module.denoiser.state_dict())
            #assert pl_module.training is False
            for label, state_dict in zip(
                [""] + [str(rate) for rate in pl_module.ema_rate],
                [pl_module.denoiser.state_dict()] + pl_module.ema_state_dicts,
            ):
                pl_module.denoiser.load_state_dict(state_dict, strict=True)
                pl_module.to(device)
                ckpt_path_2 = Path(trainer.default_root_dir) / f"diff_{pl_module.diffusion_mode}_epoch_{pl_module.current_epoch}.ckpt"
                torch.save(
                    pl_module.state_dict(),
                    ckpt_path_2,
                )
            preds = []
            trues = []
            og = self.Guidance(
                    self.model,
                    self.prediction_length,
                    num_samples=self.num_samples,
                    **self.sampler_kwargs,
                )
            ############### test ##################
            total_batches = len(self.test_loader)
            with torch.no_grad():
                for batch in tqdm(self.test_loader):
                    batch = to_device(batch, device)
                    x, _, features = pl_module._extract_features(batch)
                    true = x[:, -pl_module.prediction_length:, :].cpu().numpy()
                    # forecast() handles mask→encode→denoise→decode internally:
                    forecasted = pl_module.forecast(batch)
                    preds.append(forecasted.cpu().numpy())
                    trues.append(true)
                # for i, batch in enumerate(tqdm(self.test_loader)):
                #     past_target = batch["past_target"]
                #     batch = to_device(batch, device)
                #     batch_y, _, features = pl_module._extract_features(batch)
                #     true = batch_y[:, -pl_module.prediction_length:, :].detach().cpu().numpy()
                #     batch_y[:, -self.prediction_length:, 0:] = 0
                #     #print(features["past_observed_values"].shape)
                #     t = torch.zeros(batch_y.shape[0], device=device, dtype=torch.long)  # t=0
                #     if pl_module.diffusion_mode =="autoregressive":
                #         z_start, pi, mu, log_var, comp_idx  = pl_module.encoder(batch_y,t, features) 
                #         reconstruction, final_latent = autoregressive_stitching_reconstruction(pl_module, batch_y, z_start, features, device)
                #         outputs = reconstruction[:, -self.prediction_length:, :]
                #     elif pl_module.diffusion_mode == "conditional":
                #         batch_y[:, -self.prediction_length:, 0:] =  torch.zero_like(batch_y[:, -self.prediction_length:, :])
                #         z_start, pi, mu, log_var, comp_idx  = pl_module.encoder(batch_y,t, features) 
                #         z_estimate = pl_module.fast_denoise(z_start, t, features)
                #         x_recon = pl_module.decoder(z_estimate, features)
                #         outputs = x_recon[:, -self.prediction_length:, :]
                #     else:
                #         raise ValueError(f"Unknown diffusion mode: {pl_module.diffusion_mode}")
                #     outputs = outputs.detach().cpu().numpy()
                #     preds.append(outputs)
                #     trues.append(true)
            preds = np.concatenate(preds, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
            trues = np.concatenate(trues, axis=0)  # Shape will be (num_samples, prediction_length, feature_dim)
            plot_diffusion_outputs(preds, trues, epoch=pl_module.current_epoch, save_dir=self.save_dir, mode=pl_module.diffusion_mode,sample_idx=0)
            # print('preds.shape',preds.shape)
            # print('trues.shape',trues.shape)
            # Ensure correct shape
            assert preds.shape == trues.shape, f"Shape mismatch! preds: {preds.shape}, trues: {trues.shape}"
            print('preds.shape',preds.shape)
            print('trues.shape',trues.shape)
            preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
            trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
            print('preds.shape',preds.shape)
            print('trues.shape',trues.shape)
            mae, mse, rmse, mape, mspe = metric(preds, trues)
            print(f"Test MSE: {mse}, Test MAE: {mae}")
            folder_result = os.path.join(self.save_dir, './results/')
            if not os.path.exists(folder_result):
                os.makedirs(folder_result)
            with open(f"{self.save_dir}/results/diffusion_results.txt", "a") as f:
                f.write(f"mse: {mse}, mae: {mae}\n\n")
            np.save(os.path.join(folder_result, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
            np.save(os.path.join(folder_result, 'pred.npy'), preds)
            np.save(os.path.join(folder_result, 'true.npy'), trues)
            if isinstance(trainer.logger, WandbLogger):
                trainer.logger.experiment.log({f"val_mse": mse})
                trainer.logger.experiment.log({f"val_mae": mae})
                
            # pl_module.denoiser.load_state_dict(
            #     self.original_state_dict, strict=True
            # )
            pl_module.train()
            return mse, mae