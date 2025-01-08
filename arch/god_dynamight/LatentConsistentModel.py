import torch
from torch import nn
from einops import rearrange
from torch.nn import functional as F


# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import torch
from gluonts.torch.util import lagged_sequence_values
from utils.train_utils import get_lags_for_freq, extract
import numpy as np

from typing import Optional

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from gluonts.time_feature import time_features_from_frequency_str
from gluonts.torch.modules.feature import FeatureEmbedder
from gluonts.torch.modules.scaler import MeanScaler, NOPScaler

from .TimeSeriesTransformer import TimeSeriesTransformer
from arch.StateSpaceModel import BackboneModel, DynamightDisciminator, DynamightEncoder


def update_ema(target_state_dict, source_state_dict, rate=0.99):
    with torch.no_grad():
        for key, value in source_state_dict.items():
            ema_value = target_state_dict[key]
            ema_value.copy_(
                rate * ema_value + (1.0 - rate) * value.cpu(),
                non_blocking=True,
            )



PREDICTION_INPUT_NAMES = [
    "past_target",
    "past_observed_values",
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "future_time_feat",
]


class god_dynamight(pl.LightningModule):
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
        init_skip=True,
        pretrain_mode=True,
    ):
        super().__init__()
        self.pretrain_mode=pretrain_mode
        self.regularization = 'kl'
        self.adv_weight =0.5 
        self.regularization_weight = 0.2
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
        if use_lags:
            self.lags_seq = get_lags_for_freq(freq)
            backbone_parameters = backbone_parameters.copy()
            backbone_parameters["input_dim"] += len(self.lags_seq)
            backbone_parameters["output_dim"] += len(self.lags_seq)
        else:
            self.lags_seq = [0]
        self.input_dim = backbone_parameters["input_dim"]

        self.context_length = context_length
        self.prediction_length = prediction_length
        self.losses_running_mean = torch.ones(timesteps, requires_grad=False)
        self.lr = lr
        self.best_crps = np.inf
        
        self.encoder = BackboneModel(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            ),
            init_skip=init_skip,
        )
        print('encoder_input_features', (self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            ))
        self.decoder = TimeSeriesTransformer(
            input_size=backbone_parameters["input_dim"],                   # Dimension of the input
            context_length=self.context_length,    # Length of the past context
            prediction_length=self.prediction_length,  # Length of the prediction horizon
            latent_dim=64,                   # Embedding dimension
            depth=6,                         # Transformer depth
            heads=8,                         # Number of attention heads
            mlp_dim=128,                     # MLP hidden dimension
            freq=freq,
            dropout=0.2,                     # Dropout rate
            emb_dropout=0.2,                 # Embedding dropout
            num_feat_dynamic_real=self.num_feat_dynamic_real,
            num_feat_static_cat=self.num_feat_static_cat,
            num_feat_static_real=self.num_feat_static_real,
        )

        self.denoiser = BackboneModel(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            ),
            init_skip=init_skip,
        )
        self.discriminator = DynamightDisciminator(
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
            copy.deepcopy(self.denoiser.state_dict())
            for _ in range(len(self.ema_rate))
        ]


    def configure_optimizers(self):
        if self.pretrain_mode:
            monitor = "pretrain_loss"
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
            scheduler = ReduceLROnPlateau( optimizer, mode="min", factor=0.5, patience=int(1e12)  )
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}
        else:
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
            scheduler = ReduceLROnPlateau( optimizer, mode="min", factor=0.5, patience=int(1e12)  )
            monitor = "train_loss"
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}
    # def configure_optimizers(self):
    #     if self.pretrain_mode:
    #         # Schedulers
    #         #optimizer_G = torch.optim.Adam(self.encoder.parameters(), lr=1e-3)
    #         optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=1e-4)
    #         #scheduler_G = ReduceLROnPlateau( optimizer_G, mode="min", factor=0.5, patience=10, verbose=True)
    #         scheduler_D = ReduceLROnPlateau( optimizer_D, mode="min", factor=0.5, patience=10, verbose=True)
    #         #return [optimizer_G, optimizer_D],  {'scheduler': scheduler_G, 'monitor': 'pretrain_loss', 'scheduler': scheduler_D, 'monitor': 'pretrain_loss'}  
    #         return [optimizer_D],  {'scheduler': scheduler_D, 'monitor': 'pretrain_loss'}  
    #     else:
    #         # Optimizer for Denoiser
    #         optimizer = torch.optim.Adam(self.denoiser.parameters(),
    #             lr=self.lr_G,  # Reuse lr_G or define a separate lr if needed
    #             betas=(0.5, 0.999) )
    #         scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, verbose=True  )
    #         return [optimizer], {'scheduler': scheduler,
    #             'monitor': 'train_loss'  }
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

    def q_sample(self, z_start, t, noise=None):
        device = next(self.encoder.parameters()).device
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        sqrt_alphas_cumprod_t = extract(
            self.sqrt_alphas_cumprod, t, z_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, z_start.shape
        )

        return (
            sqrt_alphas_cumprod_t * z_start
            + sqrt_one_minus_alphas_cumprod_t * noise
        )

    def p_losses(
        self,
        x,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
    ):
        device = next(self.denoiser.parameters()).device
        z_start = self.encoder(x, t, features)
        
        if noise is None:
            noise = torch.randn_like(z_start, device=device)

        
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)
        
        predicted_noise = self.denoiser(z_noisy, t, features)

        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z_start.shape)
        betas_t =  extract(self.betas, t, z_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
        #raise NotImplementedError()
        z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction) 
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise, reduction=reduction) 
        else:
            raise NotImplementedError()

        return loss, z_denoised, predicted_noise

    @torch.no_grad()
    def p_sample(self, z, t, t_index, features=None):
        
        betas_t = extract(self.betas, t, z.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, z.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z.shape)
        #z_embed = self.encoder(x, t, features)
        
        predicted_noise = self.denoiser(z, t, features)
        
        model_mean = sqrt_recip_alphas_t * (
            z - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean #self.decoder(model_mean, features)
        else:
            posterior_variance_t = extract(self.posterior_variance, t, z.shape)
            noise = torch.randn_like(z)
            return model_mean+torch.sqrt(posterior_variance_t) * noise #self.decoder(model_mean + torch.sqrt(posterior_variance_t) * noise, features)

    @torch.no_grad()
    def p_sample_ddim(self, z, t, features=None, noise=None):
        if noise is None:
            noise = self.denoiser(z, t, features)
        sqrt_alphas_cumprod_prev_t = extract(
            self.alphas_cumprod_prev, t, z.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_prev_t = extract(
            1 - self.alphas_cumprod_prev, t, z.shape
        ).sqrt()
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, z.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, z.shape)
        z0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (z - sqrt_one_minus_alphas_cumprod_t * noise)
            / sqrt_alphas_cumprod_t
        )
        ztpointer = sqrt_one_minus_alphas_cumprod_prev_t * noise
        return z0pointer + ztpointer

    @torch.no_grad()
    def p_sample_genddim(
        self,
        z: torch.Tensor,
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
            noise = self.denoiser(z, t, features)
        if t_prev is None:
            t_prev = t - 1

        alphas_cumprod_t = extract(self.alphas_cumprod, t, z.shape)
        alphas_cumprod_prev_t = (
            extract(self.alphas_cumprod, t_prev, z.shape)
            if t_index > 0
            else torch.ones_like(alphas_cumprod_t)
        )
        sqrt_alphas_cumprod_prev_t = alphas_cumprod_prev_t.sqrt()

        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, z.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, z.shape)

        z0pointer = (
            sqrt_alphas_cumprod_prev_t
            * (z - sqrt_one_minus_alphas_cumprod_t * noise)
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
        return z0pointer + c1 * torch.randn_like(z) + c2 * noise

    @torch.no_grad()
    def sample(self, noise, features=None):
        device = next(self.denoiser.parameters()).device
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
            print('seq', seq.shape)
            seq = self.decoder(seq, features)
            seqs.append(seq.cpu().numpy())

        return np.stack(seqs, axis=0)

    def fast_denoise(self, zt, t, features=None, noise=None):
        if noise is None:
            noise = self.denoiser(zt, t, features)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, zt.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, zt.shape)
        return (
            zt - sqrt_one_minus_alphas_cumprod_t * noise
        ) / sqrt_alphas_cumprod_t

    def forward(self, x, mask):
        raise NotImplementedError()

    def training_step(self, data, idx):
        assert self.training is True
        device = next(self.encoder.parameters()).device
        if self.pretrain_mode:
            # 1) Extract x from data
            pretrain_loss = self.autoencoder_training_step(data,idx)
            self.log("pretrain_loss", pretrain_loss)
            return pretrain_loss
        else:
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

    def autoencoder_training_step(self, batch, batch_idx):
        device = next(self.encoder.parameters()).device
        x, _, features = self._extract_features(batch)
        t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # t=0
        # Encode
        z = self.encoder(x, t=t, features=features)
        
        # Decode
        x_recon = self.decoder(z, features)
        #print('x_recon', x_recon.shape, 'x', x.shape)
        # Reconstruction Loss
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        # Adversarial Loss (Assuming you have a discriminator `self.discriminator`)
        D_real = self.discriminator(x, t)
        D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real) + torch.log(1. - D_fake))
        # print('adv_loss', adv_loss)
        # print('recon_loss', recon_loss)
        # # # Regularization Loss
        # if self.regularization == 'kl':
        #     mu, log_var = self.encoder.get_mu_logvar(x,t,features)  # Define method to get mu, log_var
        #     kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        # elif self.regularization == 'vq':
        #     # Implement Vector Quantization loss if using VQ
        #     vq_loss = 0.0  # Your VQ loss implementation
        # else:
        #     kl_loss = 0.0
        
        # Total Autoencoder Loss
        total_loss = recon_loss + self.adv_weight * adv_loss #+ self.regularization_weight * kl_loss
        
        # Log losses
        self.log("autoencoder_recon_loss", recon_loss)
        self.log("autoencoder_adv_loss", adv_loss)
        # if self.regularization == 'kl':
        #     self.log("autoencoder_kl_loss", kl_loss)
        
        return total_loss

    def training_epoch_end(self, outputs):
        if not self.pretrain_mode:            
            epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
            elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
            self.log("train_loss", epoch_loss)
            self.log("train_elbo_loss", elbo_loss)

    def validation_step(self, data, idx):
        device = next(self.denoiser.parameters()).device
        if isinstance(data, dict):
            x, _, features = self._extract_features(data)
        else:
            x, features = data, None
        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        elbo_loss, xt, noise = self.p_losses( x, t, features, loss_type="l2")
        return {
            "loss": elbo_loss,
            "elbo_loss": elbo_loss,
        }

    def validation_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("valid_loss", epoch_loss)
        self.log("valid_elbo_loss", elbo_loss)

    def _extract_features(self, data):
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][:, -self.context_length : ]
        # print('prior', prior.shape)
        # print('context', context.shape)
        # print('context_observed', context_observed.shape)

        if self.normalization == "zscore":
            scaled_context, scale = self.scaler(context, context_observed, data["stats"])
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
        static_feat = torch.cat(features, dim=1,)
        expanded_static_feat = static_feat.unsqueeze(1).expand(-1, x.shape[1], -1)
        features = [expanded_static_feat]
        time_features = []
        if data["past_time_feat"] is not None:
            time_features.append(data["past_time_feat"][:, -self.context_length :])
            #print('data["past_time_feat"]', data["past_time_feat"].shape)
        if data["future_time_feat"] is not None:
            time_features.append(data["future_time_feat"])
            # print('data["future_time_feat"]', data["future_time_feat"].shape)
        features.append(torch.cat(time_features, dim=1))
        # print('features', len(features))
        features = torch.cat(features, dim=-1)
        # print('features', features.shape)
        self.use_features=True
        if self.use_lags:
            lags = lagged_sequence_values(self.lags_seq,  scaled_prior,  torch.cat([scaled_context, scaled_future], dim=1),   dim=1, )
            x = torch.cat([x[:, :, None], lags], dim=-1)
        else:
            x = x[:, :, None]
        if not self.use_features:
            features = None
        # print('x', x.shape)
        # print('scale', scale.shape)
        # if features is not None:
        #     print('features', features.shape)
        return x, scale[:, :, None], features

    @torch.no_grad()
    def sample_n(
        self,
        num_samples: int = 1,
        return_lags: bool = False,
    ):
        device = next(self.denoiser.parameters()).device
        seq_len = self.context_length + self.prediction_length

        samples = torch.randn(
            (num_samples, seq_len, self.input_dim), device=device
        )

        for i in reversed(range(0, self.timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            samples = self.p_sample(samples, t, i, features=None)
            samples = self.decoder(samples)
        samples = samples.cpu().numpy()

        if return_lags:
            return samples

        return samples[..., 0]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        for rate, state_dict in zip(self.ema_rate, self.ema_state_dicts):
            update_ema(state_dict, self.denoiser.state_dict(), rate=rate)



