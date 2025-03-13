import torch
from torch import nn
from einops import rearrange
from torch.nn import functional as F

from gluonts.torch.model.predictor import PyTorchPredictor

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
import functools
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from gluonts.time_feature import time_features_from_frequency_str
from gluonts.torch.modules.feature import FeatureEmbedder
from gluonts.torch.modules.scaler import MeanScaler, NOPScaler

from .TimeSeriesTransformer import TimeSeriesTransformer
from arch.StateSpaceModel import BackboneModel, DynamightDisciminator, DynamightEncoder, DynamightDenoiser, DynamightDecoder
#from .flowBlock import ConditionalFlow
from .model_utils import update_ema, compute_sample_weights, select_interesting_sample, safe_check
#from mamba_ssm import Mamba

from src import pad_frame_to_multiple
import matplotlib.pyplot as plt
from pathlib import Path
import wandb
import imageio
import tempfile
from matplotlib.animation import FuncAnimation, PillowWriter

from src import debug_plot


PREDICTION_INPUT_NAMES = [
    "past_target",
    "past_observed_values",
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "future_time_feat",
]
def kl_divergence_mixture(chosen_mu, chosen_log_var, pi, eps=1e-8):
    """
    chosen_mu, chosen_log_var: [B, T, latent_dim]，对应选中组件的参数
    pi: [B, T, num_components]，混合权重
    计算：
      KL = KL( q(z|x)_{chosen} || N(0,I) ) + KL( pi(x) || Uniform )
    对于每个时间步，分别计算 KL，然后对 batch 和时间平均
    """
    # 对于每个时间步，计算高斯 KL：对隐变量维度求和
    kl_gaussian = -0.5 * torch.sum( 1 + chosen_log_var - chosen_mu.pow(2) - torch.exp(chosen_log_var), dim=-1).squeeze(-1)  # 形状 [B, T, 1]
    # 混合权重与均匀分布的 KL：对最后一个维度（组件维度）求和
    K = pi.shape[-1]
    kl_pi = torch.sum(pi * torch.log(pi * K + eps), dim=-1)  # 形状 [B, T]
    kl = torch.mean(kl_gaussian + kl_pi)    # 将两部分相加，然后对 batch 和时间维度取平均
    return kl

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
        consistency_mode=False,
        num_components =5,
    ):
        super().__init__()
        self.pretrain_mode=pretrain_mode
        self.consistency_mode=consistency_mode
        self.regularization = 'kl'
        self.adv_weight =0.2
        self.regularization_weight = 0.2
        self.save_hyperparameters()
        self.timesteps = prediction_length
        self.betas = diffusion_scheduler(self.timesteps)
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
        self.freq=freq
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
        num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  
            )
        self.encoder = DynamightEncoder(
            **backbone_parameters,
            num_features=num_features,
            init_skip=True,
            num_components = num_components,
        )

        self.decoder = TimeSeriesTransformer(
            input_size=backbone_parameters["input_dim"],                   # Dimension of the input
            context_length=self.context_length,    # Length of the past context
            prediction_length=self.prediction_length,  # Length of the prediction horizon
            latent_dim=32,                   # Embedding dimension
            depth=3,                         # Transformer depth
            heads=4,                         # Number of attention heads
            mlp_dim=64,                     # MLP hidden dimension
            freq=freq,
            dropout=0.2,                     # Dropout rate
            emb_dropout=0.2,                 # Embedding dropout
            num_feat_dynamic_real=self.num_feat_dynamic_real,
            num_feat_static_cat=self.num_feat_static_cat,
            num_feat_static_real=self.num_feat_static_real,
            num_time_features=num_features,
        )

        self.denoiser = DynamightDenoiser(**backbone_parameters, num_features=num_features,init_skip=init_skip,)
        self.discriminator = DynamightDisciminator(**backbone_parameters,num_features=num_features,init_skip=init_skip,    )
        self.ema_rate = []  # [0.9999]
        self.ema_state_dicts = [copy.deepcopy(self.denoiser.state_dict())
            for _ in range(len(self.ema_rate))]
        self.full_series_dict = {}
        self.save_dir=None
        self.wandb_logger= None
        self.visualization_frames = {}  # Initialize the dictionary for accumulating frames
        self.mode= ''


    def configure_optimizers(self):
        if self.pretrain_mode:
            monitor = "pretrain_loss"
            stage1_params = list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.discriminator.parameters())
            self.lr=1e-3
            optimizer = torch.optim.Adam(stage1_params, lr=self.lr)
            total_steps = int(128) * int(self.trainer.max_epochs) //2
            scheduler = torch.optim.lr_scheduler.OneCycleLR( optimizer, max_lr=0.5 * self.lr, total_steps=total_steps)
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}
        else:
            # Stage 2: Diffusion training where you optimize the denoiser only.
            monitor = "diffusion_loss"
            stage2_params = list(self.denoiser.parameters())+ list(self.encoder.parameters()) + list(self.decoder.parameters())
            optimizer = torch.optim.Adam(stage2_params, lr=self.lr)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=int(1e12))
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}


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
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, z_start.shape )
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape )
        return (sqrt_alphas_cumprod_t * z_start + sqrt_one_minus_alphas_cumprod_t * noise )

    def p_losses(self,   z_start, t,        features=None,   noise=None,        loss_type="l2",  reduction="mean",    ):
        device = next(self.denoiser.parameters()).device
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

        return loss, z_denoised, z_noisy

    def p_losses_forecast(self, z_start, t, features, noise=None, loss_type="l2", reduction="mean"):
        device = next(self.denoiser.parameters()).device
        B = z_start.shape[0]
        
        # Create mask and future_mask
        mask = torch.zeros_like(z_start, device=device)
        future_mask = torch.zeros_like(z_start, device=device)
        rearranged_z_start = []
        for i in range(B):
            current_t = t[i].item() if isinstance(t, torch.Tensor) else t
            mask_end = self.context_length + int((current_t / self.timesteps) * self.prediction_length)
            mask_start = current_t
            mask[i, mask_start:mask_end, :] = 1.0
            future_mask[i, mask_start + 1:mask_end + 1, :] = 1.0
            rearranged_part = torch.cat([z_start[i, mask_start:, :], z_start[i, :mask_start, :]], dim=0)
            rearranged_z_start.append(rearranged_part)

        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        
        # Stack the rearranged z_start back into a tensor
        rearranged_z_start = torch.stack(rearranged_z_start, dim=0)

        # Now use this rearranged z_start for q_sample and further processing
        z_noisy = self.q_sample(z_start=rearranged_z_start, t=t, noise=noise)
        predicted_noise = self.denoiser(z_noisy, t, features)
        predicted_future_state = z_start + predicted_noise  # Predict the future state directly

        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z_start.shape)
        betas_t = extract(self.betas, t, z_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)

        z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
        
        # Compute loss based on the mask
        if loss_type == "l1":
            loss = F.l1_loss(noise[mask], predicted_noise[future_mask], reduction=reduction)
        elif loss_type == "l2":
            #loss = F.mse_loss(noise[mask.bool()], predicted_noise[future_mask.bool()], reduction=reduction)
            loss = F.mse_loss(predicted_future_state[future_mask.bool()], z_start[future_mask.bool()], reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise * mask, predicted_noise * future_mask, reduction=reduction)
        else:
            raise NotImplementedError()

        return loss, z_denoised, z_noisy





        

    @torch.no_grad()
    def p_sample(self, z, t, t_index, features=None):
        
        betas_t = extract(self.betas, t, z.shape)
        sqrt_one_minus_alphas_cumprod_t = extract( self.sqrt_one_minus_alphas_cumprod, t, z.shape    )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z.shape)
        predicted_noise = self.denoiser(z, t, features)
        model_mean = sqrt_recip_alphas_t * (z - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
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
            seq = self.p_sample(seq,torch.full((batch_size,), i, device=device, dtype=torch.long),i,  features,)
            seqs.append(seq.cpu().numpy())
        return np.stack(seqs, axis=0)

    def fast_denoise(self, zt, t, features=None, noise=None):
        if noise is None:
            noise = self.denoiser(zt, t, features)
        # print('noise', noise.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, zt.shape)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, zt.shape)
        return (
            zt - sqrt_one_minus_alphas_cumprod_t * noise
        ) / sqrt_alphas_cumprod_t

    def forward(self, x, mask):
        raise NotImplementedError()

    def training_step(self, data, idx):
        if self.pretrain_mode:
            assert self.training is True
            pretrain_loss = self.autoencoder_training_step(data, idx)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}
        else:
            assert self.training is True
            return self.diffusion_training_step(data, idx)
        
        
    def plot_noise_interpolation(self, x, t, features=None, sample_idx=0, num_steps=6):
        # Ensure sample_idx is valid
        if sample_idx >= x.shape[0]:
            sample_idx = 0

        # Run the encoder to get the latent distribution parameters.
        if self.mode == 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
            chosen_mu = mu  # shape: [B, T, latent_dim]
            chosen_std = torch.exp(0.5 * log_var)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
            chosen_mu = torch.gather(mu, 2, comp_idx).squeeze(2)
            std_full = torch.exp(0.5 * log_var)
            chosen_std = torch.gather(std_full, 2, comp_idx).squeeze(2)

        # Create a tensor for random noise with the same shape as one sample's latent standard deviation.
        z_rand = torch.randn_like(chosen_std[sample_idx])

        # Create interpolation coefficients between 0 and 1.
        alphas = np.linspace(0, 1, num_steps)
        reconstructions = []
        for alpha in alphas:
            eps = torch.randn_like(chosen_std[sample_idx])
            z_est = chosen_mu[sample_idx] + chosen_std[sample_idx] * eps
            z_interp = (1 - alpha) * z_rand + alpha * z_est
            x_recon_interp = self.decoder(z_interp.unsqueeze(0), features)
            rec_np = x_recon_interp[sample_idx, :, 0].detach().cpu().numpy()
            reconstructions.append(rec_np)

        # Plot the reconstruction curves.
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 6))
        time_axis = np.arange(reconstructions[0].shape[0])
        for i, rec in enumerate(reconstructions):
            ax.plot(time_axis, rec, label=f'α = {alphas[i]:.2f}')
        ax.set_title("Reconstruction Interpolation: Random Noise vs Estimated Latent")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Reconstructed Value")
        ax.legend(fontsize="small")
        return fig

    def animate_noise_interpolation(self, x, t, features=None, sample_idx=0, num_steps=10, baseline_mode="random"):
        """
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter

        device = next(self.encoder.parameters()).device

        # Run the encoder to get latent parameters.
        if self.mode == 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
            chosen_mu_full = mu[sample_idx]  # shape: [T, latent_dim]
            chosen_std_full = torch.exp(0.5 * log_var)[sample_idx]  # shape: [T, latent_dim]
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
            chosen_mu_full = torch.gather(mu, 2, comp_idx).squeeze(2)[sample_idx]  # shape: [T, latent_dim]
            std_full = torch.exp(0.5 * log_var)
            chosen_std_full = torch.gather(std_full, 2, comp_idx).squeeze(2)[sample_idx]  # shape: [T, latent_dim]

        T_val = chosen_mu_full.shape[0]

        # For reconstruction baseline, decode chosen_mu (without noise).
        x_recon_baseline = self.decoder(chosen_mu_full.unsqueeze(0), features[sample_idx].unsqueeze(0))[0, :, 0].detach().cpu().numpy()
        # For latent subplot background, use the original latent representation (first dimension from z_start).
        original_latent = z_start[sample_idx, :, 0].detach().cpu().numpy()
        # For reconstruction, use the original input as background.
        x_original = x[sample_idx, :, 0].detach().cpu().numpy()

        # Compute the estimated latent sample.
        eps_fixed = torch.randn_like(chosen_std_full)
        z_est = chosen_mu_full + chosen_std_full * eps_fixed  # shape: [T, latent_dim]

        # Determine the baseline latent based on the mode.
        if baseline_mode == "random":
            noise = torch.randn_like(z_start)
            z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)
            baseline_latent = z_noisy[sample_idx]  # shape: [T, latent_dim]
        elif baseline_mode == "chosen":
            baseline_latent = chosen_mu_full
        else:
            raise ValueError(f"Unknown baseline_mode: {baseline_mode}")

        # Precompute interpolation coefficients.
        alphas = np.linspace(0, 1, num_steps)
        recon_list = []         # List to store decoded reconstructions for each α.
        latent_interp_list = [] # List to store interpolated latent vectors.
        for alpha in alphas:
            # Interpolate between baseline and estimated latent.
            z_interp = (1 - alpha) * baseline_latent + alpha * z_est  # [T, latent_dim]
            latent_interp_list.append(z_interp.detach().cpu().numpy())
            # Decode the interpolated latent.
            x_recon_interp = self.decoder(z_interp.unsqueeze(0), features[sample_idx].unsqueeze(0))[0, :, 0].detach().cpu().numpy()
            recon_list.append(x_recon_interp)

        # Create a figure with three subplots.
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        time_axis = np.arange(T_val)

        # ---- Subplot 0: Reconstruction.
        # Plot original input (background) and add a red dashed vertical line for forecast region.
        axs[0].plot(time_axis, x_original, color="black", lw=2, label="Original Input")
        axs[0].axvline(self.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
        line_recon, = axs[0].plot([], [], color="red", lw=2, label="Animated Reconstruction")
        axs[0].set_xlabel("Time Step")
        axs[0].set_ylabel("Signal Value")
        axs[0].legend(fontsize="small")
        axs[0].set_title("Reconstruction (Time Step: 0)")

        # ---- Subplot 1: Latent interpolation.
        axs[1].plot(time_axis, original_latent, color="black", lw=2, label="Original Latent")
        axs[1].axvline(self.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
        line_latent, = axs[1].plot([], [], color="blue", lw=2, label="Animated Latent")
        axs[1].set_xlabel("Time Step")
        axs[1].set_ylabel("Latent Value")
        axs[1].legend(fontsize="small")
        axs[1].set_title("Latent (Time Step: 0)")

        # ---- Subplot 2: Noise distribution.
        z_rand_hist = np.random.randn(1000)
        axs[2].hist(z_rand_hist, bins=30, color="gray", alpha=0.5, label="Noise Distribution")
        init_val = latent_interp_list[0][T_val//2, 0]
        vline = axs[2].axvline(x=init_val, color="red", lw=2, label="Current Latent")
        axs[2].set_xlabel("Value")
        axs[2].set_ylabel("Frequency")
        axs[2].legend(fontsize="small")
        axs[2].set_title("Noise Dist. (Time Step: 0)")

        # Animation functions.
        def init():
            line_recon.set_data([], [])
            line_latent.set_data([], [])
            vline.set_xdata([latent_interp_list[0][T_val//2, 0]])
            for ax in axs:
                ax.set_title(ax.get_title().split(" (Time Step:")[0] + " (Time Step: 0)")
            return line_recon, line_latent, vline

        def update(frame):
            # Update subplot 0: Animated reconstruction.
            line_recon.set_data(time_axis, recon_list[frame])
            axs[0].set_title(f"Reconstruction (Time Step: {frame})")
            # Update subplot 1: Animated latent.
            line_latent.set_data(time_axis, latent_interp_list[frame][:, 0])
            axs[1].set_title(f"Latent (Time Step: {frame})")
            # Update subplot 2: Vertical line position.
            current_val = latent_interp_list[frame][T_val//2, 0]
            vline.set_xdata([current_val])
            axs[2].set_title(f"Noise Dist. (Time Step: {frame})")
            return line_recon, line_latent, vline

        ani = FuncAnimation(fig, update, frames=num_steps, init_func=init, blit=True, interval=500)

        # Save the animation as a GIF.
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=2)
        save_dir_anim = Path(self.save_dir) / "diffusion_visualizations"
        save_dir_anim.mkdir(parents=True, exist_ok=True)
        gif_path = save_dir_anim / f"noise_interpolation_{baseline_mode}_epoch_{self.current_epoch:04d}.gif"
        ani.save(str(gif_path), writer=writer)

        # Log the GIF to wandb.
        import wandb
        wandb.log({
            "noise_interpolation_gif": wandb.Video(str(gif_path), caption=f"Noise Interpolation ({baseline_mode}) at epoch {self.current_epoch}")
        })

        plt.close(fig)
        return ani

    def animate_diffusion_evolution(self, x, batch, t, features=None, sample_idx=0):
        """
        Animate the evolution of the diffusion process over self.timesteps.
        The animation displays four subplots:
        1. Reconstruction: Original input (background, gray) and the evolving reconstruction (royalblue).
        2. Latent Evolution: Original latent (background, gray) and the evolving noisy latent (mediumseagreen).
        3. Noise Distribution: A histogram of a baseline noise sample with a vertical red line showing the current latent value.
        4. Latent Signals: Original latent (background, gray dashed) plus evolving noisy latent (darkorange) and denoised latent (forestgreen).
        The animation is saved as an MP4 and logged to wandb.
        
        Args:
            x (torch.Tensor): Input batch [B, T, input_dim].
            t (torch.Tensor): Time tensor (not directly used since we compute t dynamically).
            features (torch.Tensor, optional): Additional features.
            sample_idx (int): Which sample to visualize.
            
        Returns:
            ani (FuncAnimation): The matplotlib animation object.
        """
        self.eval()
        device = next(self.encoder.parameters()).device
        B, T, _ = x.shape
        num_steps = self.timesteps

        # Containers for the evolving signals.
        recon_sequence = []          # Decoded reconstructions.
        noisy_latent_sequence = []   # Noisy latent (first channel).
        denoised_latent_sequence = []  # Denoised latent (first channel).



        t_index = self.timesteps - 1
        batch_sample = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                batch_sample[key] = value[sample_idx].detach().cpu().numpy()
            else:
                batch_sample[key] = value[sample_idx] if isinstance(value, (list, tuple)) else value

        item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
        save_dir = Path(self.save_dir) / "visualizations"
        save_dir.mkdir(parents=True, exist_ok=True)

        past_idx_dict = batch_sample.get("past_indices")
        future_idx_dict = batch_sample.get("future_indices")
        if past_idx_dict is None or future_idx_dict is None:
            print("Index fields are missing!")
            return
        full_series = self.full_series_dict.get(item_id)
        if full_series is None:
            print(f"Warning: No full series found for item_id: {item_id}")
            return

        # Background signals.
        x_original = x[sample_idx, :, 0].detach().cpu().numpy()
        if self.mode == 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)      

        original_latent = z_start[sample_idx, :, 0].detach().cpu().numpy()


        predicted_noise = self.denoiser(z_start, t, features)
        x_sample = x[sample_idx, :, 0].detach().cpu().numpy()


        
        if self.mode == 'Gaussian':
            latent_noise = (z_start - mu) / torch.exp(0.5 * log_var)
        else:
            chosen_mu = torch.gather(mu, 2, comp_idx).squeeze(2)
            std_full = torch.exp(0.5 * log_var)
            chosen_std = torch.gather(std_full, 2, comp_idx).squeeze(2)
            latent_noise = (z_start - chosen_mu) / chosen_std

        # Loop over diffusion timesteps.
        for cur_t in range(num_steps):
            # Create dynamic binary masks (sliding window mask).
            current_mask = torch.zeros_like(z_start, device=device)
            current_future_mask = torch.zeros_like(z_start, device=device)
            current_mask[:, cur_t:self.context_length + cur_t, :] = 1.0
            current_future_mask[:, cur_t + 1:self.context_length + cur_t + 1, :] = 1.0

            # Apply current mask to starting latent.
            z_start_masked = z_start * current_mask

            # Create time tensor for current step.
            t_cur = torch.full((B,), cur_t, device=device, dtype=torch.long)
            z_noisy = self.q_sample(z_start=z_start_masked, t=t_cur)

            # Denoise.
            predicted_noise = self.denoiser(z_noisy*current_mask, t=t_cur, features=features)
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_cur, z_start.shape)
            betas_t = extract(self.betas, t_cur, z_start.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_cur, z_start.shape)
            z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / sqrt_one_minus_alphas_cumprod_t
            z_denoised = z_denoised * current_future_mask

            # Decode reconstruction.
            z_dec = z_denoised[sample_idx].detach()
            if z_dec.dim() == 1:
                z_dec = z_dec.unsqueeze(-1)
            z_dec = z_dec.unsqueeze(0)
            x_recon_current = self.decoder(z_dec, features[sample_idx].unsqueeze(0))
            recon_sample = x_recon_current[0, :, 0].detach().cpu().numpy()
            recon_sequence.append(recon_sample)

            # Save noisy and denoised latent signals (first channel).
            noisy_latent = z_noisy[sample_idx, :, 0].detach().cpu().numpy()
            denoised_latent = z_denoised[sample_idx, :, 0].detach().cpu().numpy()
            noisy_latent_sequence.append(noisy_latent)
            denoised_latent_sequence.append(denoised_latent)
 
        time_axis = np.arange(len(recon_sequence[0]))
        z_rand_hist = np.random.randn(1000)
        ref_idx = T // 2

        # Create figure with 1x4 subplots.
        fig, axs = plt.subplots(1, 6, figsize=(32, 6))




        # Subplot 0: Reconstruction.
        axs[0].plot(time_axis, x_original, color="gray", lw=2, label="Original Input")
        axs[0].axvline(self.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
        line_recon, = axs[0].plot(time_axis, recon_sequence[0], color="royalblue", lw=2, alpha=0.8, label="Reconstruction")
        axs[0].set_xlabel("Time Step")
        axs[0].set_ylabel("Signal Value")
        axs[0].set_title("Reconstruction (t=0)")
        axs[0].legend(fontsize="small")

        # Subplot 1: Latent Evolution.
        axs[1].plot(time_axis, original_latent, color="gray", lw=2, label="Original Latent")
        axs[1].axvline(self.context_length, color="red", linestyle="--", lw=2, label="Forecast Region")
        line_latent, = axs[1].plot(time_axis, noisy_latent_sequence[0], color="mediumseagreen", lw=2, alpha=0.8, label="Noisy Latent")
        axs[1].set_xlabel("Time Step")
        axs[1].set_ylabel("Latent Value")
        axs[1].set_title("Noisy Latent (t=0)")
        axs[1].legend(fontsize="small")

        # Subplot 2: Noise Distribution.
        axs[2].hist(z_rand_hist, bins=30, color="lightgray", alpha=0.7, label="Noise Distribution")
        init_val = noisy_latent_sequence[0][ref_idx]
        vline = axs[2].axvline(x=init_val, color="red", lw=2, label="Current Latent")
        axs[2].set_xlabel("Value")
        axs[2].set_ylabel("Frequency")
        axs[2].set_title("Noise Dist. (t=0)")
        axs[2].legend(fontsize="small")

        # Subplot 3: Latent Signals.
        # Background: plot the original latent as a dashed gray line.
        axs[3].plot(time_axis, original_latent, color="gray", lw=2, linestyle="--", label="Original Latent")
        line_noisy, = axs[3].plot(time_axis, noisy_latent_sequence[0], color="darkorange", lw=2, alpha=0.8, label="Noisy Latent")
        line_denoised, = axs[3].plot(time_axis, denoised_latent_sequence[0], color="forestgreen", lw=2, alpha=0.8, label="Denoised Latent")
        axs[3].set_xlabel("Time Step")
        axs[3].set_ylabel("Latent Value")
        axs[3].set_title("Latent Signals (t=0)")
        axs[3].legend(fontsize="small")


        x_recon_current = self.decoder(z_dec, features[sample_idx].unsqueeze(0))
        x_recon_current = x_recon_current.detach().cpu().numpy()
        x_recon_current = x_recon_current[0, :, 0]
        plot_frequency_spectrum(x_sample, axs[4], color="purple", label="origin")
        plot_frequency_spectrum(x_recon_current, axs[4], color="darkorange", label="recon")
        axs[4].legend()

        # Subplot 6: Additional Frequency Spectrum or Plot (optional)
        plot_frequency_spectrum(noisy_latent_sequence[0], axs[5], color="darkorange", label="Noisy")
        plot_frequency_spectrum(denoised_latent_sequence[0], axs[5], color="forestgreen", label="recon")
        axs[5].legend()

        fig.suptitle(f"Diffusion Meta Plot for item {item_id} at t={t_index} (epoch {self.current_epoch})")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # Save the plot
        meta_plot_path = save_dir / f"meta_diffusion_epoch_{self.current_epoch:04d}_t_{t_index}.png"
        fig.savefig(str(meta_plot_path))
        plt.close(fig)

        # Subplot 4: Frequency Spectrum for Noisy Latent
        def update_freq_spectrum(frame):
            axs[4].clear()
            plot_frequency_spectrum(x_sample, axs[4], color="purple", label="Original")
            plot_frequency_spectrum(noisy_latent_sequence[frame], axs[4], color="darkorange", label="Noisy Latent")
            axs[4].set_title(f"Frequency Spectrum (Noisy Latent) at t={frame}")
        
        # Subplot 5: Frequency Spectrum for Denoised Latent
        def update_freq_spectrum_denoised(frame):
            axs[5].clear()
            plot_frequency_spectrum(noisy_latent_sequence[0], axs[5], color="purple", label="Original")
            plot_frequency_spectrum(denoised_latent_sequence[frame], axs[5], color="forestgreen", label="Denoised Latent")
            axs[5].set_title(f"Frequency Spectrum (Denoised Latent) at t={frame}")


        def init():
            line_recon.set_data([], [])
            line_latent.set_data([], [])
            vline.set_xdata([noisy_latent_sequence[0][ref_idx]])
            line_noisy.set_data([], [])
            line_denoised.set_data([], [])
            for ax in axs:
                title_base = ax.get_title().split(" (t=")[0]
                ax.set_title(f"{title_base} (t=0)")
            return line_recon, line_latent, vline, line_noisy, line_denoised

        def update(frame):
            # Update Subplot 0: Reconstruction.
            line_recon.set_data(time_axis, recon_sequence[frame])
            axs[0].set_title(f"Reconstruction (t={frame})")
            # Update Subplot 1: Noisy Latent evolution.
            line_latent.set_data(time_axis, noisy_latent_sequence[frame])
            axs[1].set_title(f"Noisy Latent (t={frame})")
            # Update Subplot 2: Noise Distribution vertical line.
            current_val = noisy_latent_sequence[frame][ref_idx]
            vline.set_xdata([current_val])
            axs[2].set_title(f"Noise Dist. (t={frame})")
            # Update Subplot 3: Latent Signals.
            line_noisy.set_data(time_axis, noisy_latent_sequence[frame])
            line_denoised.set_data(time_axis, denoised_latent_sequence[frame])
            combined = np.concatenate([noisy_latent_sequence[frame], denoised_latent_sequence[frame]])
            y_min = np.min(combined)
            y_max = np.max(combined)
            margin = 0.1 * (y_max - y_min) if (y_max - y_min) > 0 else 1.0
            axs[3].set_ylim(y_min - margin, y_max + margin)
            axs[3].set_title(f"Latent Signals (t={frame})")
            update_freq_spectrum(frame)
            update_freq_spectrum_denoised(frame)

            return line_recon, line_latent, vline, line_noisy, line_denoised

        ani = animation.FuncAnimation(fig, update, init_func=init, frames=num_steps, interval=200, blit=True)

        # Save the animation as an MP4 file
        video_path = Path(self.save_dir) / "visualizations" / f"diffusion_evolution_epoch_{self.current_epoch}_sample_{sample_idx}.gif"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        ani.save(str(video_path), writer="ffmpeg", dpi=150)
        plt.close(fig)

        wandb.log({
            f"diffusion_evolution_sample_{sample_idx}": wandb.Video(str(video_path), caption=f"Diffusion evolution at epoch {self.current_epoch}")
        })
        
        
        self.train()
        return ani



        




    def training_epoch_end(self, outputs):
        # Check which stage is being run based on the keys in outputs.
        if "pretrain_loss" in outputs[0]:
            # Stage 1: Pretraining stage
            pretrain_loss = sum(x["pretrain_loss"] for x in outputs) / len(outputs)
            self.log("pretrain_loss", pretrain_loss)
            #self.log("stage", "pretrain")
        elif "rl_loss" in outputs[0]:
            # Stage 2: RL stage (for latent policy training)
            rl_loss = sum(x["rl_loss"] for x in outputs) / len(outputs)
            self.log("rl_loss", rl_loss)
            #self.log("stage", "RL")
        else:
            # Stage 3: Diffusion training stage
            epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
            elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
            self.log("diffusion_loss", epoch_loss)
            self.log("train_elbo_loss", elbo_loss)
            #self.log("stage", "diffusion")


    def diffusion_training_step(self, data, idx):
        # (Optionally) freeze the encoder and decoder:
        #self.freeze_encoder_decoder()
        # Extract features from the batch.
        x, _, features = self._extract_features(data)
        device = next(self.encoder.parameters()).device
        # Sample diffusion time steps randomly for each example.
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        # Compute diffusion loss, latent (denoised) output, and noise
        if self.mode== 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)      
        elbo_loss, zt, noise = self.p_losses(z_start, t, features  ,loss_type="l2")
        #elbo_loss, zt, noise = self.p_losses_forecast(z_start, t, features)
        self.log("diffusion_loss", elbo_loss)
        # Optionally, every few epochs, produce a meta-visualization.
        if self.current_epoch % 5 == 0 and idx == 0:
            # Create both animations for comparison.
            ani_random = self.animate_diffusion_evolution(x, data, t, features=features)
            #ani_chosen = self.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="chosen")
        return {"loss": elbo_loss, "elbo_loss": elbo_loss}
    
    # def diffusion_training_step(self, data, idx):
    #     """
    #     Diffusion training stage for forecasting:
    #     - Freeze the encoder/decoder.
    #     - Extract features and run the encoder.
    #     - Add noise only to the forecast portion (i.e. indices [context_length:context_length+prediction_length])
    #     - Compute the diffusion loss (using p_losses_forecast) on only the forecast part.
    #     - Optionally, visualize the noise interpolation.
    #     - Return the loss.
    #     """
    #     # Freeze encoder and decoder parameters.
    #     self.freeze_encoder_decoder()

    #     # Extract features (x shape: [B, T, ...] with T = context_length + prediction_length).
    #     x, _, features = self._extract_features(data)
    #     device = next(self.encoder.parameters()).device

    #     # Sample a time step for the diffusion process.
    #     # (t can be different per sample; here we sample one per batch.)
    #     t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()

    #     # Run the encoder to get latent representations.
    #     if self.mode == 'Gaussian':
    #         z_start, mu, log_var = self.encoder(x, t=t, features=features)
    #     else:
    #         z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)

    #     # Get latent shape and forecast parameters.
    #     B, T, latent_dim = z_start.shape
    #     context_length, prediction_length = self.context_length, self.prediction_length

    #     # Compute standard deviation (and expected_std if using a mixture).
    #     std = torch.exp(0.5 * log_var)  # shape: [B, T, ...]
    #     if self.mode != 'Gaussian':
    #         expected_std = (pi.unsqueeze(-1) * std).sum(dim=2)  # [B, T, latent_dim]
    #     else:
    #         expected_std = std

    #     # Create a noise schedule (for example, linearly decaying over timesteps).
    #     noise_schedule = (1 - t.float() / self.timesteps).unsqueeze(1).unsqueeze(2)  # shape: [B, 1, 1]

    #     # Create a noise tensor that is zero for the context and random for the forecast part.
    #     noise = torch.zeros_like(z_start)
    #     # For indices corresponding to the forecast portion, sample random noise.
    #     noise[:, context_length:, :] = torch.randn(B, prediction_length, latent_dim, device=device)
    #     # Scale the noise according to the expected standard deviation and schedule.
    #     noise = noise * expected_std * noise_schedule

    #     # Compute the diffusion loss (only applied to the forecast portion) via your p_losses_forecast function.
    #     elbo_loss, zt, noise = self.p_losses_forecast(z_start, t, features, noise, loss_type="l2")
    #     self.log("diffusion_loss", elbo_loss)

    #     # Optionally, every few epochs, produce noise interpolation animations.
    #     if self.current_epoch % 5 == 0 and idx == 0:
    #         ani_random = self.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="random")
    #         ani_chosen = self.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="chosen")

    #     return {"loss": elbo_loss, "elbo_loss": elbo_loss}

    
    def autoencoder_training_step(self, batch, batch_idx):
        device = next(self.encoder.parameters()).device
        x, _, features = self._extract_features(batch)
        safe_check(x, "input_x")
        t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # t=0

        # Encode, decode, etc.
        if self.mode== 'Gaussian':
            z, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
        safe_check(z, "z after encoder")
        safe_check(mu, "mu")
        safe_check(log_var, "log_var")
        x_recon = self.decoder(z, features)
        safe_check(x_recon, "x_recon")
        
        mse_loss_sample = torch.nn.functional.mse_loss(x_recon, x, reduction='none')
        mse_loss_sample = mse_loss_sample.mean(dim=(-1, -2))
        
        weight_mask = compute_sample_weights(x, window=x.shape[1] // 2, power=1.5)
        self.weighted_loss = (mse_loss_sample * weight_mask).mean()
        recon_loss = self.weighted_loss

        eps = 1e-22
        real_logits, D_real = self.discriminator(x, t)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real.clamp(min=eps)) + torch.log((1 - D_fake).clamp(min=eps)))
        safe_check(adv_loss, "adv_loss")
        
        if self.regularization == 'kl':
            if self.mode== 'Gaussian':
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            else:
                chosen_mu = torch.gather(mu, 1, comp_idx)       # [B, latent_dim]
                chosen_log_var = torch.gather(log_var, 1, comp_idx)  # [B, latent_dim]
                kl_loss = kl_divergence_mixture(chosen_mu, chosen_log_var, pi)
        else:
            kl_loss = 0.0
        total_loss = recon_loss + self.adv_weight * adv_loss + 0.8 * kl_loss

        if self.current_epoch % 2  == 1 and batch_idx==0:
            self.meta_pretrain(x, x_recon,recon_loss , batch, batch_idx, t=torch.zeros(x.shape[0], device=next(self.encoder.parameters()).device, dtype=torch.long), features=features)
        safe_check(total_loss, "total_loss")
        self.log("autoencoder_recon_loss", recon_loss)
        self.log("autoencoder_adv_loss", adv_loss)
        self.log("autoencoder_kl_loss", kl_loss)
        return total_loss


    def meta_pretrain(self, x, x_recon, recon_loss, batch, batch_idx, t, features=None, zt=None, x_noisy=None):
        sample_idx = 0
        self.eval()
        with torch.no_grad():
            device = next(self.encoder.parameters()).device
            # Obtain latent representations at t=0 for pretraining.
            t0 = torch.zeros(x.shape[0], device=device, dtype=torch.long)
            if self.mode == 'Gaussian':
                z, mu, log_var = self.encoder(x, t=t0, features=features)
            else:
                z, pi, mu, log_var, comp_idx = self.encoder(x, t=t0, features=features)
            B, T, num_components, latent_dim = mu.shape
            if num_components == 0:
                print("No latent components found. Skipping meta_pretrain visualization.")
                return

            # Build a simple batch_sample dictionary.
            batch_sample = {}
            for key, value in batch.items():
                if torch.is_tensor(value):
                    batch_sample[key] = value[sample_idx].detach().cpu().numpy()
                elif isinstance(value, (list, tuple)):
                    try:
                        batch_sample[key] = value[sample_idx]
                    except Exception:
                        batch_sample[key] = value
                else:
                    batch_sample[key] = value

            # Get item_id and ensure it is a hashable string.
            item_id = batch_sample.get("item_id", f"item_{batch.get('start', 'unknown')}")
            #print('item_id', item_id)
            # Create save directory.
            save_dir = Path(self.save_dir) / "visualizations" / str(item_id)
            save_dir.mkdir(parents=True, exist_ok=True)

            # Extract indices and full series.
            past_idx = batch_sample.get("past_indices")
            future_idx = batch_sample.get("future_indices")
            
            if past_idx is None or future_idx is None:
                print("Index fields are missing!")
                return
            past_start, past_end = past_idx["start"], past_idx["end"]
            future_start, future_end = future_idx["start"], future_idx["end"]
            #print('forecast length', future_end - future_start)
            #print('context length', past_end - past_start)
            full_series = self.full_series_dict.get(item_id)
            if full_series is None:
                print(f"Warning: No full series found for item_id: {item_id}")
                return

            # Define time axes.
            time_axis_full = np.arange(len(full_series))   # For subplots 1 and 2.
            time_axis_signal = np.arange(x.shape[1])         # For subplot 3.

            # Pre-assign colors for each latent component.
            colors = plt.cm.Set2.colors[:num_components]  # Set2 provides distinct colors for categorical data



            # Create one figure with 5 vertical subplots.
            fig, axs = plt.subplots(1, 5, figsize=(24, 6))
            
            # Subplot 1: Full time series with past and future windows.
            axs[0].plot(time_axis_full, full_series, color="black", label="Full Series")
            axs[0].axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
            axs[0].axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
            axs[0].set_title("Full Time Series with Windows")
            axs[0].legend()

            # Subplot 2: Frequency Spectrum Comparison.
            # Original spectrum (gray background).
            x_sample = x[0, :, 0].detach().cpu().numpy()
            fft_input = np.fft.fft(x_sample)
            fft_input_shift = np.fft.fftshift(fft_input)
            magnitude_input = np.abs(fft_input_shift)
            # Plot the background (original) spectrum as a solid black line.
            axs[1].plot(np.log1p(magnitude_input), color="black", lw=2, linestyle='-', label="Original Spectrum")
            
            # Plot each component's reconstruction spectrum with thin dotted lines.
            for k in range(num_components):
                chosen_mu = mu[sample_idx, :, k, :]
                chosen_log_var = log_var[sample_idx, :, k, :]
                sigma = torch.exp(0.5 * chosen_log_var)
                eps = torch.randn_like(sigma)
                z_component = chosen_mu + sigma * eps
                x_recon_comp = self.decoder(z_component.unsqueeze(0), features[sample_idx].unsqueeze(0))
                x_recon_comp = x_recon_comp[0, :, 0].detach().cpu().numpy()
                fft_recon = np.fft.fft(x_recon_comp)
                fft_recon_shift = np.fft.fftshift(fft_recon)
                magnitude_recon = np.abs(fft_recon_shift)
                axs[1].plot(np.log1p(magnitude_recon), 
                    color=colors[k], 
                    linestyle='--',  # Dashed line
                    lw=0.6, 
                    marker='.', 
                    markersize=2,
                    alpha=0.6,  # Shallow color by adjusting transparency
                    label=f"Recon comp {k}")
            axs[1].set_title("Frequency Spectrum Comparison")
            axs[1].legend(fontsize="small")

            # Subplot 3: Noisy vs. Denoised Latent Signal.
            # Use x as the noisy signal.
            noisy_signal = x[0, :, 0].detach().cpu().numpy()
            axs[2].plot(time_axis_signal, noisy_signal, color="gray", alpha=0.5, label="Noisy (orig)")
            for k in range(num_components):
                chosen_mu = mu[sample_idx, :, k, :]
                chosen_log_var = log_var[sample_idx, :, k, :]
                sigma = torch.exp(0.5 * chosen_log_var)
                eps = torch.randn_like(sigma)
                z_component = chosen_mu + sigma * eps
                x_recon_comp = self.decoder(z_component.unsqueeze(0), features[sample_idx].unsqueeze(0))
                denoised_signal = x_recon_comp[0, :, 0].detach().cpu().numpy()
                axs[2].plot(time_axis_signal, denoised_signal, color=colors[k], linestyle='--',  # Dashed line
                    lw=0.6, 
                    marker='.', 
                    markersize=2,
                    alpha=0.6,  # Shallow color by adjusting transparency
                    label=f"Denoised comp {k}")
            axs[2].set_title("Noisy vs. Denoised Latent Signal")
            axs[2].legend()

            # Subplot 3: Latent Means Histogram
            for k in range(num_components):
                # Flatten data to plot histogram
                mean_comp = mu[sample_idx, :, k, :].flatten().detach().cpu().numpy()
                axs[3].hist(mean_comp, bins=20, color=colors[k], alpha=0.7, label=f"Mean comp {k}")
            axs[3].set_title("Latent Means Distribution")
            axs[3].legend()

            # Subplot 4: Latent Log Variances Histogram
            for k in range(num_components):
                logvar_comp = log_var[sample_idx, :, k, :].flatten().detach().cpu().numpy()
                axs[4].hist(logvar_comp, bins=20, color=colors[k], alpha=0.7, label=f"log_var comp {k}")
            axs[4].set_title("Latent Log Variances Distribution")
            axs[4].legend()

            fig.suptitle(f"Meta Pretrain for item {item_id} at epoch {self.current_epoch}", fontsize=16)
            fig.tight_layout(rect=[0, 0.03, 1, 0.95])
            combined_plot_path = save_dir / f"meta_pretrain_epoch_{self.current_epoch:04d}_{item_id}.png"
            fig.savefig(str(combined_plot_path))
            

            wandb.log({f"meta_pretrain_{item_id}": wandb.Image(str(combined_plot_path),
                        caption=f"Meta Pretrain for {item_id} at epoch {self.current_epoch}")})
            plt.close(fig)
            #print(f"Saved meta pretrain plot for item {item_id} to {combined_plot_path}")
        self.train()


    # def meta_pretrain(self, x, x_recon,recon_loss, batch, batch_idx, t, features=None, zt=None, x_noisy=None):
    #     self.eval()
    #     sample_idx =0
    #     with torch.no_grad():
    #         z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
    #         B, T, num_components, latent_dim = mu.shape
    #         for k in range(num_components):
    #             pi_sample = pi[sample_idx]  # shape: [T, num_components]
    #             pi_masked = pi_sample.clone()
    #             pi_masked[:, k] = 0.0
    #             pi_masked = pi_masked / (pi_masked.sum(dim=-1, keepdim=True) + 1e-8)
    #             # chosen_mu_masked = torch.gather(mu_sample, 1, masked_comp_idx_exp).squeeze(1)       # [T, latent_dim]
    #             # chosen_log_var_masked = torch.gather(log_var_sample, 1, masked_comp_idx_exp).squeeze(1)  # [T, latent_dim]
    #             chosen_mu_masked = mu[sample_idx, :, k, :]  # use k directly
    #             chosen_log_var_masked = log_var[sample_idx, :, k, :]
    #             sigma_masked = torch.exp(0.5 * chosen_log_var_masked)
    #             eps = torch.randn_like(sigma_masked)
    #             z_masked = chosen_mu_masked + sigma_masked * eps  # [T, latent_dim]
    #             # Decode the masked latent sample
    #             x_recon_mask = self.decoder(z_masked.unsqueeze(0), features[sample_idx].unsqueeze(0))
    #             sample_idx = 0  # choose a sample from the batch
    #             batch_sample = {}
    #             for key, value in batch.items():
    #                 if torch.is_tensor(value):
    #                     batch_sample[key] = value[sample_idx].detach().cpu().numpy()
    #                 elif isinstance(value, (list, tuple)):
    #                     try:
    #                         batch_sample[key] = value[sample_idx]
    #                     except Exception:
    #                         batch_sample[key] = value
    #                 else:
    #                     batch_sample[key] = value
    #             # Get the item_id; if not provided, create one from the "start" key.
    #             item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
    #             # Create a directory for this item_id under self.save_dir/visualizations/
    #             save_dir = Path(self.save_dir) / "visualizations" / str(item_id)
    #             save_dir.mkdir(parents=True, exist_ok=True)

    #             # ----------------------------
    #             # 2. Extract window indices and full series from the batch sample
    #             # ----------------------------
    #             past_idx_dict = batch_sample.get("past_indices")
    #             future_idx_dict = batch_sample.get("future_indices")
    #             if past_idx_dict is None or future_idx_dict is None:
    #                 print("Index fields are missing!")
    #                 return
    #             past_start, past_end = past_idx_dict["start"], past_idx_dict["end"]
    #             future_start, future_end = future_idx_dict["start"], future_idx_dict["end"]
    #             full_series = self.full_series_dict.get(item_id)
    #             if full_series is None:
    #                 print(f"Warning: No full series found for item_id: {item_id}")
    #                 return

    #             _, _, features = self._extract_features(batch)
    #             device = next(self.encoder.parameters()).device
    #             t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # use t=0 for pretraining
    #             #
    #             if self.mode== 'Gaussian':
    #                 z, mu, log_var = self.encoder(x, t=t, features=features)
    #             else:
    #                 z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)   

    #             fig, axs = plt.subplots(2, 2, figsize=(14, 14))
                
    #             # Subplot 1: Full time series with past/future windows
    #             time_axis = np.arange(len(full_series))
    #             axs[0, 0].plot(time_axis, full_series, color="black", label="Full Series")
    #             axs[0, 0].axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
    #             axs[0, 0].axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
    #             axs[0, 0].set_title("Input Time Series with Windows")
    #             axs[0, 0].legend()
    #             # 假设 full_series 为输入信号，recon_series 为重构信号（均为1D数组）
    #             x_sample = x[0, :, 0].detach().cpu().numpy()       # 1D array, length T
    #             x_recon_sample = x_recon[0, :, 0].detach().cpu().numpy()

    #             # 对 x_sample 进行 FFT
    #             fft_input = np.fft.fft(x_sample)
    #             fft_input_shift = np.fft.fftshift(fft_input)
    #             magnitude_input = np.abs(fft_input_shift)

    #             # 对 x_recon_sample 进行 FFT
    #             fft_recon = np.fft.fft(x_recon_sample)
    #             fft_recon_shift = np.fft.fftshift(fft_recon)
    #             magnitude_recon = np.abs(fft_recon_shift)

    #             # 在 subplot2 中绘制对数幅度谱对比图
    #             axs[0, 1].plot(np.log1p(magnitude_input), color="purple", label="Input")
    #             axs[0, 1].plot(np.log1p(magnitude_recon), color="orange", label="Reconstruction")
    #             axs[0, 1].set_title("Frequency Spectrum")
    #             axs[0, 1].legend()
    #             debug_plot(x, x_recon, batch_idx=batch_idx, recon_loss=recon_loss.item(), sample_idx=sample_idx, ax=axs[1, 0], max_channels=1)

    #             # Subplot 4: Latent distribution histograms (mu and log_var)
    #             plot_latent_distributions(axs[1, 1], mu, log_var, sample_idx, [k])

    #             # (2,0): Time domain plot: Noisy vs Denoised latent signal
    #             # Here we assume that x_recon is the denoised latent signal and x (or x_noisy) is the original noisy latent signal.
    #             # For demonstration, we use x_recon[0, :, 0] and x[0, :, 0]. Adjust as needed.
    #             x_noisy_sample = x[0, :, 0].detach().cpu().numpy()
    #             x_denoised_sample = x_recon[0, :, 0].detach().cpu().numpy()
    #             x_indices = np.arange(len(x_denoised_sample))

    #             fig.suptitle(f"Meta Plot for item {item_id} at epoch {self.current_epoch}_component_{key}")
    #             fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    #             meta_plot_path = save_dir / f"meta_plot_epoch_{self.current_epoch:04d}_component_{k}.png"
    #             fig.savefig(str(meta_plot_path))
    #             plt.close(fig)

    #             wandb.log({f"meta_plot_{item_id}": wandb.Image(str(meta_plot_path), caption=f"Meta Plot for {item_id} at epoch {self.current_epoch}_component_{k}" )})




    def log_video_for_item(self, item_id, image_dir="./visualizations"):
        """Combine saved images for an item_id into a video file and log it to wandb."""
        from glob import glob
        import os
        # Get sorted list of image file paths in the directory
        image_files = sorted(glob(os.path.join(str(image_dir), "*.png")))
        if not image_files:
            print(f"No images found in {image_dir} for {item_id}")
            return

        # Read the images into a list of numpy arrays, ensuring each is RGB and padded.
        frames = []
        for img_path in image_files:
            img = imageio.imread(img_path)
            # Ensure the image has 3 channels (convert grayscale or RGBA if necessary)
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)
            elif img.shape[-1] == 4:
                img = img[..., :3]
            # Pad the image so that dimensions are divisible by 16
            img = pad_frame_to_multiple(img, multiple=16)
            frames.append(img)
        
        # Define the video file path (a single file)
        video_path = os.path.join(str(image_dir), f"{item_id}_video.mp4")
        
        # Write frames to the video file (adjust fps as needed)
        imageio.mimwrite(video_path, frames, fps=2)
        
        # Log the video file to wandb (wandb.Video expects a single video file path)
        wandb.log({f"video_{item_id}": wandb.Video(video_path, caption=f"Visualization Video for {item_id}")})
        
        
            
    def validation_step(self, data, idx):
        device = next(self.denoiser.parameters()).device
        x, _, features = self._extract_features(data)
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        if self.mode== 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)      
        elbo_loss, zt, noise = self.p_losses(z_start, t, features, loss_type="l2")
        self.log("diffusion_loss", elbo_loss)
        return {"diffusion_loss": elbo_loss, "elbo_loss": elbo_loss, }

    def validation_epoch_end(self, outputs):
        if not self.pretrain_mode:
            epoch_loss = sum(x["diffusion_loss"] for x in outputs) / len(outputs)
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

    def get_predictor(self, input_transform, batch_size=40, device=None):
        return PyTorchPredictor(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )

    def freeze_encoder_decoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False

    def generate_noise(self, z_start, mu=None, log_var=None, mode='random', device=None, dp_mode_params=None):
        """
        Generate noise for the diffusion process.
        
        Args:
            z_start (torch.Tensor): The starting latent tensor [B, T, input_dim].
            mu (torch.Tensor, optional): The mean of the latent distribution (used in 'chosen' mode).
            log_var (torch.Tensor, optional): The log variance of the latent distribution (used in 'chosen' mode).
            mode (str): The mode for noise generation. Options:
                        'random' - Generate noise from a standard Gaussian.
                        'chosen' - Generate noise from a Gaussian with provided mu and log_var.
                        'dp'     - Generate noise conditioned on Dirichlet process parameters.
            device (torch.device, optional): The device to run the operation on.
            dp_mode_params (dict, optional): Parameters for the DP mode. Expected keys:
                        'pi'      : Tensor of mixing weights of shape [K].
                        'atoms'   : Tensor of atom means of shape [K, T, input_dim] (or [K, ...] matching one sample).
                        Optionally, 'log_vars': Tensor of log variances for each atom, shape [K, T, input_dim].
            
        Returns:
            noise (torch.Tensor): The generated noise [B, T, input_dim].
        """
        if mode == 'random':
            # Random mode: Generate noise from a standard Gaussian distribution.
            noise = torch.randn_like(z_start, device=device)
            
        elif mode == 'chosen':
            # Chosen mode: Use mu and log_var to sample noise from a Gaussian distribution.
            if mu is None or log_var is None:
                raise ValueError("For 'chosen' mode, mu and log_var must be provided.")
            std = torch.exp(0.5 * log_var)  # Compute standard deviation.
            noise = mu + std * torch.randn_like(z_start, device=device)
            
        elif mode == 'dp':
            # DP mode: Generate noise conditioned on Dirichlet process parameters.
            if dp_mode_params is None:
                raise ValueError("For 'dp' mode, dp_mode_params must be provided.")
            pi = dp_mode_params.get('pi', None)
            atoms = dp_mode_params.get('atoms', None)
            if pi is None or atoms is None:
                raise ValueError("dp_mode_params must contain 'pi' and 'atoms'.")
            # Assume 'pi' is a tensor of mixing weights of shape [K].
            # Sample a categorical index for each sample in the batch.
            B = z_start.shape[0]
            # Multinomial sampling: Each sample chooses one atom index.
            indices = torch.multinomial(pi, num_samples=B, replacement=True)
            # Assume 'atoms' is of shape [K, T, input_dim] so that selected atoms have shape [B, T, input_dim].
            chosen_mu = atoms[indices]
            # Optionally use atom-specific variances.
            if 'log_vars' in dp_mode_params:
                log_vars = dp_mode_params['log_vars']
                chosen_log_var = log_vars[indices]
                std = torch.exp(0.5 * chosen_log_var)
            else:
                std = torch.ones_like(chosen_mu, device=device)
            noise = chosen_mu + std * torch.randn_like(z_start, device=device)
            
        else:
            raise ValueError("Mode must be 'random', 'chosen', or 'dp'.")
        
        return noise

def plot_frequency_spectrum(signal, ax, color, label):
    fft_signal = np.fft.fft(signal)
    fft_input_shift = np.fft.fftshift(fft_signal)
    magnitude_input = np.abs(fft_input_shift)
    
    fft_freq = np.fft.fftfreq(len(signal))
    ax.plot(np.log1p(magnitude_input), color=color, label=label)
    ax.set_title(f"Frequency Spectrum")
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Amplitude")
        # 对 x_sample 进行 FFT
        # 在 subplot2 中绘制对数幅度谱对比图
# def plot_latent_distributions(ax, mu, log_var, sample_idx=0, mask_components=None):
#     """
#     Plot latent distribution histograms (for μ and log_var) on the given axis, 
#     for all components except those specified in mask_components.
    
#     Args:
#         ax (matplotlib.axes.Axes): The axis to plot on.
#         mu (torch.Tensor): The μ tensor from the encoder, assumed shape [B, T, num_components, latent_dim].
#         log_var (torch.Tensor): The log variance tensor, same shape as mu.
#         sample_idx (int): Which sample in the batch to use.
#         mask_components (list, optional): List of component indices to mask (ignore). 
#             The function plots the distributions for the remaining (unmasked) components.
#     """
#     num_components = mu.shape[2]
#     if mask_components is None:
#         # If no mask is provided, plot all components.
#         unmasked_components = list(range(num_components))
#     else:
#         unmasked_components = [i for i in range(num_components) if i not in mask_components]
    
#     if len(unmasked_components) == 0:
#         ax.text(0.5, 0.5, "No unmasked components", horizontalalignment='center', verticalalignment='center')
#         return

#     # Use a colormap to assign distinct colors to each unmasked component.
#     cmap = plt.cm.get_cmap('viridis', num_components)
    
#     for idx, comp in enumerate(mask_components):
#         # Extract μ and log_var for this component, flatten over time and latent dimensions.
#         mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
#         log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
#         color = cmap(comp)
#         ax.hist(mu_comp, bins=20, alpha=0.8, color=color, label=f"μ comp {comp}")
#         ax.hist(log_var_comp, bins=20, alpha=0.3, color=color, label=f"log_var comp {comp}")
        
#     ax.set_title("Unmasked Latent Distribution")
#     ax.legend()


def plot_latent_distributions(ax, mu, log_var, sample_idx=0, highlight_components=None):
    """
    Plot latent distribution histograms (for μ and log_var) on the given axis.
    All components are plotted in muted gray (without labels), and then the highlighted components
    are overplotted with distinct colors and labeled so they stand out.

    Args:
        ax (matplotlib.axes.Axes): The axis to plot on.
        mu (torch.Tensor): The μ tensor from the encoder, assumed shape [B, T, num_components, latent_dim].
        log_var (torch.Tensor): The log variance tensor, same shape as mu.
        sample_idx (int): Which sample in the batch to use.
        highlight_components (list, optional): List of component indices to highlight.
                                               If None, all components are highlighted.
    """
    import matplotlib.pyplot as plt

    num_components = mu.shape[2]
    if highlight_components is None:
        highlight_components = list(range(num_components))
    
    # First, plot all components in muted gray without labels.
    for comp in range(num_components):
        # Flatten data over time and latent dims.
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        ax.hist(mu_comp, bins=20, alpha=0.4, color="gray", zorder=1)
        ax.hist(log_var_comp, bins=20, alpha=0.3, color="gray", zorder=1)
    
    # Then, overplot only the highlighted components with distinct colors and labels.
    for comp in highlight_components:
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        log_var_comp = log_var[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        color_mu = plt.cm.viridis(comp / num_components)
        color_logvar = plt.cm.plasma(comp / num_components)
        ax.hist(mu_comp, bins=20, alpha=0.8, color=color_mu, label=f"μ comp {comp}", zorder=2)
        ax.hist(log_var_comp, bins=20, alpha=0.8, color=color_logvar, label=f"log_var comp {comp}", zorder=2)
    
    ax.set_title("Latent Distributions (μ and log_var)")
    ax.legend(fontsize="small")






import matplotlib.pyplot as plt
import matplotlib.animation as animation

def animate_full_latent_evolution_v2(x_original, x_recon, chosen_mu, mu, pi, log_var, sample_idx=0, highlight_component=0):
    # Ensure inputs are 1D numpy arrays.
    x_original = np.asarray(x_original).flatten()
    x_recon = np.asarray(x_recon).flatten()
    chosen_mu = np.asarray(chosen_mu).flatten()
    # Assume that T is defined as the length of the time dimension.
    T = len(x_original)

    # Compute expected latent from the full mixture:
    # expected_mu = sum_{k} π_k * μ_k, where μ has shape [B, T, num_components, latent_dim].
    expected_mu_tensor = (pi.unsqueeze(-1) * mu).sum(dim=2)  # shape: [B, T, latent_dim]
    expected_mu = expected_mu_tensor[sample_idx, :, 0].detach().cpu().numpy().flatten()
    # Create a figure with three subplots side by side.
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    # ---- Ax[0]: Original signal + animated reconstruction ----
    axs[0].plot(np.arange(T), x_original, color="black", lw=2, label="Original")
    axs[0].set_title("Original Signal with Reconstruction")
    axs[0].set_xlabel("Time Step")
    axs[0].set_ylabel("Signal Value")
    line_recon, = axs[0].plot([], [], color="red", lw=2, label="Reconstruction")
    axs[0].legend()

    # ---- Ax[1]: Expected latent (background) + animated chosen latent ----
    axs[1].plot(np.arange(T), expected_mu, color="gray", lw=2, label="Expected Latent")
    axs[1].set_title("Expected vs Animated Chosen Latent")
    axs[1].set_xlabel("Time Step")
    axs[1].set_ylabel("Latent Value")
    line_chosen, = axs[1].plot([], [], color="blue", lw=2, label="Sampled Chosen μ")

    # Adjust y-limits so both expected and chosen latents are visible.
    min_val = min(np.min(expected_mu), np.min(chosen_mu))
    max_val = max(np.max(expected_mu), np.max(chosen_mu))
    margin = 0.1 * (max_val - min_val)
    axs[1].set_ylim(min_val - margin, max_val + margin)
    axs[1].legend()

    # ---- Ax[2]: Latent distribution histograms with moving vertical line ----
    num_components = mu.shape[2]
    # Plot all components' μ in muted gray.
    for comp in range(num_components):
        mu_comp = mu[sample_idx, :, comp, :].detach().cpu().numpy().flatten()
        ax_hist = axs[2]
        ax_hist.hist(mu_comp, bins=20, alpha=0.3, color="lightgray", zorder=1)
    # Overplot the highlighted component in distinct color.
    mu_highlight = mu[sample_idx, :, highlight_component, :].detach().cpu().numpy().flatten()
    color_highlight = plt.cm.viridis(highlight_component / num_components)
    ax_hist.hist(mu_highlight, bins=20, alpha=0.8, color=color_highlight, zorder=2, label=f"μ comp {highlight_component}")
    # Initialize a vertical line to indicate the current chosen latent value.
    vline = axs[2].axvline(x=mu_highlight[0], color="red", lw=2, zorder=3, label="Current μ")
    axs[2].set_title("Latent Distribution (μ)")
    axs[2].set_xlabel("Value")
    axs[2].set_ylabel("Frequency")
    axs[2].legend(fontsize="small")

    # ---- Define animation functions ----
    def init():
        line_recon.set_data([], [])
        line_chosen.set_data([], [])
        vline.set_xdata([mu_highlight[0]])  # Ensure it's a sequence
        return line_recon, line_chosen, vline

    def update(frame):
        # Update Ax[0]: Reconstruction line.
        xdata = np.arange(frame + 1)
        ydata_recon = x_recon[:frame + 1]
        line_recon.set_data(xdata, ydata_recon)
        
        # Update Ax[1]: Animated chosen latent.
        ydata_chosen = chosen_mu[:frame + 1]
        line_chosen.set_data(xdata, ydata_chosen)
        
        # Update Ax[2]: Move the vertical line to the current chosen latent value.
        current_val = chosen_mu[frame]
        vline.set_xdata([current_val])
        
        return line_recon, line_chosen, vline

    ani = animation.FuncAnimation(fig, update, frames=T, init_func=init, blit=True, interval=100)
    plt.close(fig)
    return ani