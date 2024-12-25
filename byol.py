import copy
import utils
import torch
import numpy as np
from einops import rearrange
import wandb
from sklearn.decomposition import PCA
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from blade_scheduler import Blade_NoiseScheduler as NoiseScheduler
from gluonts.torch.util import lagged_sequence_values
from gluonts.time_feature import time_features_from_frequency_str
from utils import get_lags_for_freq, extract
from gluonts.torch.modules.scaler import MeanScaler, NOPScaler
from gluonts.torch.modules.feature import FeatureEmbedder
from arch.StateSpaceModel import BackboneModel
from typing import Optional

import pandas as pd



class BasedFrame(pl.LightningModule):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        cardinalities=None,
        freq=None,
        normalization="none",
        use_features=False,
        use_lags=True,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.timesteps = timesteps
        self.betas = diffusion_scheduler(timesteps)
        self.sqrt_one_minus_beta = torch.sqrt(1.0 - self.betas)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(
            self.alphas_cumprod[:-1], (1, 0), value=1.0
        )
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - self.alphas_cumprod
        )
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )
        self.logs = {}
        self.normalization = normalization
        if normalization == "mean":
            self.scaler = MeanScaler(dim=1, keepdim=True)
        else:
            self.scaler = NOPScaler(dim=1, keepdim=True)
        if cardinalities is None:
            cardinalities = [1]
        self.embedder = FeatureEmbedder(
            cardinalities=cardinalities,
            embedding_dims=[min(50, (cat + 1) // 2) for cat in cardinalities],
        )
        self.time_features = (
            time_features_from_frequency_str(freq) if freq is not None else []
        )

        self.num_feat_dynamic_real = (
            1 + num_feat_dynamic_real + len(self.time_features)
        )
        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)

        self.use_features = use_features
        self.use_lags = use_lags

        self.context_length = context_length
        self.prediction_length = prediction_length
        self.losses_running_mean = torch.ones(timesteps, requires_grad=False)
        self.lr = lr
        self.best_crps = np.inf

    def _extract_features(self, data):
        raise NotImplementedError()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=int(1e12)
        )
        return [optimizer], {"scheduler": scheduler, "monitor": "train_loss"}

    def log(self, name, value, **kwargs):
        super().log(name, value, **kwargs)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if name not in self.logs:
            self.logs[name] = [value]
        else:
            self.logs[name].append(value)

    def get_logs(self):
        logs = self.logs
        logs["epochs"] = list(range(self.current_epoch))
        return pd.DataFrame.from_dict(logs)

    def q_sample(self, x_start, t, noise=None):
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)
        sqrt_alphas_cumprod_t = extract(
            self.sqrt_alphas_cumprod, t, x_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return (
            sqrt_alphas_cumprod_t * x_start
            + sqrt_one_minus_alphas_cumprod_t * noise
        )

    def p_losses(
        self,
        x_start,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
    ):
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.backbone(x_noisy, t, features)

        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(
                noise, predicted_noise, reduction=reduction
            )
        else:
            raise NotImplementedError()

        return loss, x_noisy, predicted_noise

    @torch.no_grad()
    def p_sample(self, x, t, t_index, features=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        predicted_noise = self.backbone(x, t, features)

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_ddim(self, x, t, features=None, noise=None):
        if noise is None:
            noise = self.backbone(x, t, features)
        sqrt_alphas_cumprod_prev_t = extract(
            self.alphas_cumprod_prev, t, x.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_prev_t = extract(
            1 - self.alphas_cumprod_prev, t, x.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x.shape)
        x0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (x - sqrt_one_minus_alphas_cumprod_t * noise)
            / sqrt_alphas_cumprod_t
        )
        xtpointer = sqrt_one_minus_alphas_cumprod_prev_t * noise
        return x0pointer + xtpointer

    @torch.no_grad()
    def p_sample_genddim(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
        t_prev: Optional[torch.Tensor] = None,
        eta: float = 0.0,
        features=None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generalized DDIM step that interpolates between
        DDPM (eta=1) and DDIM (eta=0).

        Args:
            x (torch.Tensor): _description_
            t (torch.Tensor): _description_
            features (_type_, optional): _description_. Defaults to None.
            noise (Optional[torch.Tensor], optional): _description_. Defaults to None.

        Returns:
            torch.Tensor: _description_
        """
        if noise is None:
            noise = self.backbone(x, t, features)
        if t_prev is None:
            t_prev = t - 1

        alphas_cumprod_t = extract(self.alphas_cumprod, t, x.shape)
        alphas_cumprod_prev_t = (
            extract(self.alphas_cumprod, t_prev, x.shape)
            if t_index > 0
            else torch.ones_like(alphas_cumprod_t)
        )
        sqrt_alphas_cumprod_prev_t = alphas_cumprod_prev_t.sqrt()

        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x.shape)

        x0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (x - sqrt_one_minus_alphas_cumprod_t * noise)
            / sqrt_alphas_cumprod_t
        )
        c1 = (
            eta
            * (
                (1 - alphas_cumprod_t / alphas_cumprod_prev_t)
                * (1 - alphas_cumprod_prev_t)
                / (1 - alphas_cumprod_t)
            ).sqrt()
        )
        c2 = ((1 - alphas_cumprod_prev_t) - c1**2).sqrt()
        return x0pointer + c1 * torch.randn_like(x) + c2 * noise

    @torch.no_grad()
    def sample(self, noise, features=None):
        device = next(self.backbone.parameters()).device
        batch_size, length, ch = noise.shape
        seq = noise
        seqs = [seq.cpu()]

        for i in reversed(range(0, self.timesteps)):
            seq = self.p_sample(
                seq,
                torch.full((batch_size,), i, device=device, dtype=torch.long),
                i,
                features,
            )
            seqs.append(seq.cpu().numpy())

        return np.stack(seqs, axis=0)

    def fast_denoise(self, xt, t, features=None, noise=None):
        if noise is None:
            noise = self.backbone(xt, t, features)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, xt.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, xt.shape)
        return (
            xt - sqrt_one_minus_alphas_cumprod_t * noise
        ) / sqrt_alphas_cumprod_t

    def forward(self, x, mask):
        raise NotImplementedError()

    def training_step(self, data, idx):
        assert self.training is True
        device = next(self.backbone.parameters()).device
        if isinstance(data, dict):
            x, _, features = self._extract_features(data)
        else:
            x, _ = self.scaler(data, torch.ones_like(data))

        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
        return {
            "loss": elbo_loss,
            "elbo_loss": elbo_loss,
        }

    def training_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("train_loss", epoch_loss)
        self.log("train_elbo_loss", elbo_loss)

    def validation_step(self, data, idx):
        device = next(self.backbone.parameters()).device
        if isinstance(data, dict):
            x, _, features = self._extract_features(data)
        else:
            x, features = data, None
        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
        return {
            "loss": elbo_loss,
            "elbo_loss": elbo_loss,
        }

    def validation_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("valid_loss", epoch_loss)
        self.log("valid_elbo_loss", elbo_loss)
    
    













class TSDiffBYOL(BasedFrame):
    def __init__(self, 
                 encoder, 
                 decoder, 
                 denoiser, 
                backbone_parameters,
                beta_start,
                beta_end,
                beta_schedule,
                timesteps,
                diffusion_scheduler,
                context_length,
                prediction_length,
                num_feat_dynamic_real: int = 0,
                num_feat_static_cat: int = 0,
                num_feat_static_real: int = 0,
                cardinalities=None,
                freq=None,
                normalization="none",
                use_features=False,
                use_lags=True,
                init_skip=True,
                noise_observed=True,
                lr: float = 1e-3,):
        super().__init__(
                backbone_parameters,
                timesteps=timesteps,
                diffusion_scheduler=diffusion_scheduler,
                context_length=context_length,
                prediction_length=prediction_length,
                num_feat_dynamic_real=num_feat_dynamic_real,
                num_feat_static_cat=num_feat_static_cat,
                num_feat_static_real=num_feat_static_real,
                cardinalities=cardinalities,
                freq=freq,
                normalization=normalization,
                use_features=use_features,
                use_lags=use_lags,
                lr=lr,
            )
        self.save_hyperparameters()
        # online network
        self.online_encoder = encoder
        self.denoiser = denoiser
        self.noise_scheduler = NoiseScheduler(timesteps,beta_start, beta_end, beta_schedule)
        self.noise_scheduler =self.noise_scheduler.to(next(self.online_encoder.parameters()).device)
        self.decoder = decoder   

        ##############################
        self.freq = freq
        if use_lags:
            self.lags_seq = get_lags_for_freq(freq)
            backbone_parameters = backbone_parameters.copy()
            backbone_parameters["input_dim"] += len(self.lags_seq)
            backbone_parameters["output_dim"] += len(self.lags_seq)
        else:
            self.lags_seq = [0]
        self.input_dim = backbone_parameters["input_dim"]
        self.backbone = BackboneModel(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            ),
            init_skip=init_skip,
        )
        self.ema_rate = []  # [0.9999]
        self.ema_state_dicts = [
            copy.deepcopy(self.backbone.state_dict())
            for _ in range(len(self.ema_rate))
        ]



    def configure_optimizers(self):
        #lr = cfg.base_lr * cfg.batch_size * torch.cuda.device_count()
        #lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_decay_epochs, gamma=cfg.lr_decay_rate)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=int(1e12)
        )
        return [optimizer], {"scheduler": scheduler, "monitor": "train_loss"}


    @torch.no_grad()
    def update_target_network(self, mm):
        r"""Performs a momentum update of the target network's weights.

        Args:
            mm (float): Momentum used in moving average update.
        """
        assert 0.0 <= mm <= 1.0, "Momentum needs to be between 0.0 and 1.0, got %.5f" % mm
        for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(mm).add_(param_q.data, alpha=1. - mm)


    # def step(self, x, t, features, loss_mask):
    #     noise = torch.randn_like(x)
    #     if not self.noise_observed:
    #         noise = (1 - loss_mask) * x + noise * loss_mask

    #     num_eval = loss_mask.sum()
    #     sq_err, _, _ = self.p_losses(
    #         x,
    #         t,
    #         features,
    #         loss_type="l2",
    #         reduction="none",
    #         noise=noise,
    #     )

    #     if self.noise_observed:
    #         elbo_loss = sq_err.mean()
    #     else:
    #         sq_err = sq_err * loss_mask
    #         elbo_loss = sq_err.sum() / (num_eval if num_eval else 1)
    #     return elbo_loss
    
    # def training_step(self, data, idx,features=None):
    #     assert self.training is True
    #     print(data.keys())

    #     device = next(self.parameters()).device

    #     if isinstance(data, dict):
    #         x, _, features = self._extract_features(data)
    #     else:
    #         x, _ = self.scaler(data, torch.ones_like(data))

    #     # Last dim of features has the observation mask
    #     observation_mask = features[..., -1:]
    #     loss_mask = 1 - observation_mask

    #     t = torch.randint(
    #         0, self.timesteps, (x.shape[0],), device=device
    #     ).long()
    #     elbo_loss = self.step(x, t, features, loss_mask)
    #     return {
    #         "loss": elbo_loss,
    #         "elbo_loss": elbo_loss,
    #     }

    def training_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("train_loss", epoch_loss)
        self.log("train_elbo_loss", elbo_loss)

    def validation_step(self, data, idx):
        device = next(self.backbone.parameters()).device
        if isinstance(data, dict):
            x, _, features = self._extract_features(data)
        else:
            x, features = data, None
        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
        return {
            "loss": elbo_loss,
            "elbo_loss": elbo_loss,
        }

    def validation_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("valid_loss", epoch_loss)
        self.log("valid_elbo_loss", elbo_loss)
        
    def forward(self, online_x_input, target_x_input,noise_ratio=5, label=None,show=True,logger=None):
        if online_x_input.shape[2]> online_x_input.shape[1]:
            online_x_input=online_x_input.transpose(1,2)
            target_x_input=target_x_input.transpose(1,2)    
        
        #print('online_x', online_x.shape, target_x.shape)
        online_y, pred = self.online_encoder(online_x_input)
        with torch.no_grad():
            target_y, _ = self.target_encoder(target_x_input)
            target_y = target_y.detach()
        b, n, c = target_y.shape
        kernel_size = self.denoiser.num_tokens - 1
        target_y_rearrange = rearrange(target_y[:, 1:], "b n c -> b c n ()")
        unfolded_future = torch.nn.functional.unfold(target_y_rearrange, kernel_size=(kernel_size, 1))
        unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)
        noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)/(kernel_size)
        timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
        noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)
        online_y_rearrange = rearrange(online_y[:, :-kernel_size], "b n c -> (b n) () c")
        denoiser_input = torch.cat((online_y_rearrange, noisy_future), dim=1)
        pred_noise = self.denoiser(denoiser_input, timesteps) # 128,5,256
        loss = torch.nn.functional.mse_loss(pred_noise[:, 1:], noise)
        reconstructed_online_x = self.decoder(online_y)
        reconstructed_target_x = self.decoder(target_y)
        decoder_loss = torch.nn.functional.mse_loss(reconstructed_online_x, online_x_input.detach()) + torch.nn.functional.mse_loss(target_y, target_x_input.detach())
        #loss = diffusion_loss + decoder_loss
        # noise = torch.eye(c).to(noise.device).unsqueeze(0).unsqueeze(0).expand(noise.shape[0], noise.shape[1], c, c)
        #if verbose:
            # print('online_x', online_x.shape, target_x.shape)
            # print('online_y', online_y.shape, 'target_y', target_y.shape,'online_x', online_x.shape, 'target_x', target_x.shape)
            # print('target_y_after_rearrange', target_y.shape)
            # print('unfolded_future want', unfolded_future.shape)
            # print('timesteps', timesteps.shape)
            # print('unfolded_future_pre', unfolded_future.shape, 'noise', noise.shape, 'timesteps', timesteps.shape)
            # print('reshape_online_y', reshape_online_y.shape)
            # print('noisy_future', noisy_future.shape)
            # print('denoiser_input', denoiser_input.shape)
            # print('pred_noise', pred_noise.shape)
            # print('denoiser_input', denoiser_input.shape)
            # logger.experiment.log({"diffusion_loss":loss, "decoder_loss": decoder_loss})
        time_features = []
        self.time_features = None
        # if data["past_time_feat"] is not None:
        #     time_features.append(
        #         data["past_time_feat"][:, -self.context_length :]
        #     )
        # if data["future_time_feat"] is not None:
        #     time_features.append(data["future_time_feat"])
        if show and logger is not None:
            forward_frame, backward_frame, reconstruct_forward_frame, reconstruct_backward_frame =[], [], [], []
            #reconstructed = F.fold(unfolded_future, output_size=(32, 1), kernel_size=(kernel_size, 1))

            with torch.inference_mode():
                selected_sample=target_y_rearrange[0]
                sample_online_y_rearrange = rearrange(online_y[0, :-kernel_size], "n c -> ( n) () c")
                first_token= target_y[0, 0].unsqueeze(-1)
                select_feature = F.unfold(selected_sample, kernel_size=(kernel_size, 1)).unsqueeze(0)
                select_feature = rearrange(select_feature, "1 (c k) n -> (1 n) k c", k=kernel_size)
                recover_feature = torch.cat((first_token, selected_sample.squeeze().squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                
                #_, vq_feature_recover,_,_,_ = self.vq_layer(recover_feature) 
                reconstructed_line =(self.decoder(recover_feature)).cpu().detach().numpy().squeeze()
                #print('reconstructed_line', reconstructed_line.shape)
                #input_pca = PCA(n_components=2)
                combined_lines = np.vstack([reconstructed_line, target_x_input[0].cpu().detach().numpy().squeeze()]).transpose(0,1)
                #input_combined_pca = input_pca.fit_transform(combined_lines)
                #print('combined_lines', combined_lines.shape)
                reconstruct_img=utils.trajectory_to_image(combined_lines[:combined_lines.shape[0]//2],f'Reconstructed line')
                original_img=utils.trajectory_to_image(combined_lines[combined_lines.shape[0]//2:],f'Original line')                
                # print('reconstructed_line_final', reconstructed_line.shape)
                # print('select_feature', select_feature.shape)
                all_latent_features = []
                noise=torch.randn_like(select_feature, device=select_feature.device)
                for tau in range(self.noise_scheduler.num_timesteps):
                    tau_idx=torch.tensor([tau]).to(select_feature.device)
                    noisy_future_tau = self.noise_scheduler.add_noise(select_feature, noise, tau_idx)*noise_ratio#/(kernel_size)
                    denoiser_sample_input = torch.cat((sample_online_y_rearrange, noisy_future_tau), dim=1)                  
                    #print('denoiser_sample_input',denoiser_sample_input.shape)
                    tau_idx = tau_idx.expand(denoiser_sample_input.shape[0])
                    pred_noise_tau = self.denoiser(denoiser_sample_input, tau_idx)
                    #print('pred_noise_tau_12',pred_noise_tau.shape)
                    noisy_future_tau=rearrange(noisy_future_tau, "n k c -> 1 (k c) n", k=kernel_size)
                    folded_feature=F.fold(noisy_future_tau, output_size=(n-1, 1), kernel_size=(kernel_size, 1)).squeeze().squeeze()
                    #print('noisy_future_tau1',folded_feature.shape,'first_token',first_token.shape)                    
                    recover_feature_forward = torch.cat((first_token, folded_feature.squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                    #_, vq_feature_forward,_,_,_  = self.vq_layer(recover_feature_forward)
                    reconstructed_forward =self.decoder(recover_feature_forward)
                    all_latent_features.append(recover_feature_forward.detach().cpu().numpy())
                    #print('yes,forward features done')
                    #print('pred_noise_tau_13',pred_noise_tau.shape)
                    pred_noise_tau = rearrange(pred_noise_tau[:,1:,:], "n k c -> 1 (k c) n", k=kernel_size)
                    #print('pred_noise_tau_14',pred_noise_tau.shape)
                    folded_pred=F.fold(pred_noise_tau, output_size=(32, 1), kernel_size=(kernel_size, 1))
                    # print('folded_pred',folded_pred.shape)
                    recover_feature_backward = torch.cat((first_token,folded_pred.squeeze()), dim=1).transpose(0, 1).unsqueeze(0)
                    #_, vq_feature_backward,_,_,_  = self.vq_layer(recover_feature_backward)
                    reconstructed_backward =self.decoder(recover_feature_backward)
                    all_latent_features.append(recover_feature_backward.detach().cpu().numpy())

                        #print('reconstructed_forward', reconstructed_forward.shape)
                    reconstruct_forward_frame.append(utils.trajectory_to_image(reconstructed_forward.cpu().detach().numpy().squeeze(),f'Reconstructed Forward step: {tau}'))
                    reconstruct_backward_frame.append(utils.trajectory_to_image(reconstructed_backward.cpu().detach().numpy().squeeze(),f'Reconstructed Backward step: {50-tau}'))
                
                # Combine all latent features for PCA
                all_latent_features_np = np.vstack(all_latent_features)
                n_samples, seq_length, n_features = all_latent_features_np.shape
                all_latent_features_2d = all_latent_features_np.reshape(-1, n_features)  # Shape (100*5, 256)
                latent_pca = PCA(n_components=2)
                all_latent_features_pca = latent_pca.fit_transform(all_latent_features_2d)  # Shape (100*5, 2)
                latent_combined_pca = all_latent_features_pca.reshape(n_samples, seq_length, -1)  # Shape (100, 5, 2)

                forward_indices = np.arange(0, len(latent_combined_pca), 2)
                backward_indices = np.arange(1, len(latent_combined_pca), 2)

                for tau in range(self.noise_scheduler.num_timesteps):
                    # For forward trajectory
                    image_forward = latent_combined_pca[forward_indices[tau]]
                    forward_frame.append(utils.latent_trajectory_to_image(image_forward, f'Forward step: {tau}'))

                    # For backward trajectory
                    image_backward = latent_combined_pca[backward_indices[tau]]
                    backward_frame.append(utils.latent_trajectory_to_image(image_backward, f'Backward step: {50 - tau}'))
                
                backward_frame.reverse()
                reconstruct_backward_frame.reverse()
                forward_frame_np=np.stack(forward_frame, axis=0)
                backward_frame_np=np.stack(backward_frame, axis=0)
                forward_video = utils.images_to_video(forward_frame_np)
                backward_video = utils.images_to_video(backward_frame_np)

                reconstruct_forward_frame_np=np.stack(reconstruct_forward_frame, axis=0)
                reconstruct_backward_frame_np=np.stack(reconstruct_backward_frame, axis=0)
                reconstruct_forward_video = utils.images_to_video(reconstruct_forward_frame_np)
                reconstruct_backward_video = utils.images_to_video(reconstruct_backward_frame_np)
                logger.experiment.log({"Latent and reconstructed path":[forward_video,backward_video, reconstruct_forward_video,reconstruct_backward_video]})
                logger.log_image("Input path", caption=["Original","Reconstructed"], images=[original_img,reconstruct_img])
        
        if label is not None:
            #print('recon_x', recon_x.shape, 'label', label.shape)
            loss_linear_eval = torch.nn.functional.cross_entropy(pred, label)
            return loss, loss_linear_eval, pred,decoder_loss

            #loss_linear_eval = torch.nn.functional.mse_loss(recon_x[:,-label.shape[1]:,:], label)
            #return loss, loss_linear_eval, recon_x[:,-label.shape[1]:,:],decoder_loss
        return loss

    @torch.no_grad()
    def sample_n(
        self,
        num_samples: int = 1,
        return_lags: bool = False,
    ):
        device = next(self.backbone.parameters()).device
        seq_len = self.context_length + self.prediction_length

        samples = torch.randn(
            (num_samples, seq_len, self.input_dim), device=device
        )

        for i in reversed(range(0, self.timesteps)):
            
            
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            #samples = self.p_sample(samples, t, i, features=None)
            samples = self.backbone(samples, t, i,features=None)

        samples = samples.cpu().numpy()

        if return_lags:
            return samples

        return samples[..., 0]

    def q_sample(self, x_start, t, noise=None):
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)
        # print('x_start', x_start.shape, 'noise', noise.shape)
        # print('t', t)
        sqrt_alphas_cumprod_t = extract(
            self.sqrt_alphas_cumprod, t, x_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return (
            sqrt_alphas_cumprod_t * x_start
            + sqrt_one_minus_alphas_cumprod_t * noise
        )
        
    def p_losses(
        self,
        x_start,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
    ):
        # print('x_start', x_start.shape, 't', t)
        # print('features', features.shape)
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.backbone(x_noisy, t, features)

        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(
                noise, predicted_noise, reduction=reduction
            )
        else:
            raise NotImplementedError()

        return loss, x_noisy, predicted_noise
    
    def _extract_features(self, data):
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][
            :, -self.context_length :
        ]
        if self.normalization == "zscore":
            scaled_context, scale = self.scaler(
                context, context_observed, data["stats"]
            )
        else:
            scaled_context, scale = self.scaler(context, context_observed)
        features = []

        scaled_prior = prior / scale
        scaled_future = data["future_target"] / scale
        features.append(scale.log())

        x = torch.cat([scaled_context, scaled_future], dim=1)
        if data["feat_static_cat"] is not None:
            features.append(self.embedder(data["feat_static_cat"]))
        if data["feat_static_real"] is not None:
            features.append(data["feat_static_real"])
        static_feat = torch.cat(
            features,
            dim=1,
        )
        expanded_static_feat = static_feat.unsqueeze(1).expand(
            -1, x.shape[1], -1
        )

        features = [expanded_static_feat]

        time_features = []
        if data["past_time_feat"] is not None:
            time_features.append(
                data["past_time_feat"][:, -self.context_length :]
            )
        if data["future_time_feat"] is not None:
            time_features.append(data["future_time_feat"])
        features.append(torch.cat(time_features, dim=1))
        features = torch.cat(features, dim=-1)

        if self.use_lags:
            lags = lagged_sequence_values(
                self.lags_seq,
                scaled_prior,
                torch.cat([scaled_context, scaled_future], dim=1),
                dim=1,
            )
            x = torch.cat([x[:, :, None], lags], dim=-1)
        else:
            x = x[:, :, None]
        if not self.use_features:
            features = None

        return x, scale[:, :, None], features
    
    
    
    @torch.no_grad()
    def p_sample(self, x, t, t_index, features=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        predicted_noise = self.backbone(x, t, features)

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_ddim(self, x, t, features=None, noise=None):
        if noise is None:
            noise = self.backbone(x, t, features)
        sqrt_alphas_cumprod_prev_t = extract(
            self.alphas_cumprod_prev, t, x.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_prev_t = extract(
            1 - self.alphas_cumprod_prev, t, x.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x.shape)
        x0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (x - sqrt_one_minus_alphas_cumprod_t * noise)
            / sqrt_alphas_cumprod_t
        )
        xtpointer = sqrt_one_minus_alphas_cumprod_prev_t * noise
        return x0pointer + xtpointer

    @torch.no_grad()
    def p_sample_genddim(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
        t_prev: Optional[torch.Tensor] = None,
        eta: float = 0.0,
        features=None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generalized DDIM step that interpolates between
        DDPM (eta=1) and DDIM (eta=0).

        Args:
            x (torch.Tensor): _description_
            t (torch.Tensor): _description_
            features (_type_, optional): _description_. Defaults to None.
            noise (Optional[torch.Tensor], optional): _description_. Defaults to None.

        Returns:
            torch.Tensor: _description_
        """
        if noise is None:
            noise = self.backbone(x, t, features)
        if t_prev is None:
            t_prev = t - 1

        alphas_cumprod_t = extract(self.alphas_cumprod, t, x.shape)
        alphas_cumprod_prev_t = (
            extract(self.alphas_cumprod, t_prev, x.shape)
            if t_index > 0
            else torch.ones_like(alphas_cumprod_t)
        )
        sqrt_alphas_cumprod_prev_t = alphas_cumprod_prev_t.sqrt()

        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x.shape)

        x0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (x - sqrt_one_minus_alphas_cumprod_t * noise)
            / sqrt_alphas_cumprod_t
        )
        c1 = (
            eta
            * (
                (1 - alphas_cumprod_t / alphas_cumprod_prev_t)
                * (1 - alphas_cumprod_prev_t)
                / (1 - alphas_cumprod_t)
            ).sqrt()
        )
        c2 = ((1 - alphas_cumprod_prev_t) - c1**2).sqrt()
        return x0pointer + c1 * torch.randn_like(x) + c2 * noise

    @torch.no_grad()
    def sample(self, noise, features=None):
        device = next(self.backbone.parameters()).device
        batch_size, length, ch = noise.shape
        seq = noise
        seqs = [seq.cpu()]

        for i in reversed(range(0, self.timesteps)):
            seq = self.p_sample(
                seq,
                torch.full((batch_size,), i, device=device, dtype=torch.long),
                i,
                features,
            )
            seqs.append(seq.cpu().numpy())

        return np.stack(seqs, axis=0)

    def fast_denoise(self, xt, t, features=None, noise=None):
        if noise is None:
            noise = self.backbone(xt, t, features)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, xt.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, xt.shape)
        return (
            xt - sqrt_one_minus_alphas_cumprod_t * noise
        ) / sqrt_alphas_cumprod_t