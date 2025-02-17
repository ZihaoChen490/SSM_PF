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
from utils import debug_plot
from mamba_ssm import Mamba

from utils.data_visualization import plot_full_series_with_batch_segments, plot_series_with_windows, pad_frame_to_multiple
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import wandb
import imageio
import tempfile
import os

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
    kl_gaussian = -0.5 * torch.sum(
        1 + chosen_log_var - chosen_mu.pow(2) - torch.exp(chosen_log_var), 
        dim=-1).squeeze(-1)  # 形状 [B, T, 1]
    
    # 混合权重与均匀分布的 KL：对最后一个维度（组件维度）求和
    K = pi.shape[-1]
    kl_pi = torch.sum(pi * torch.log(pi * K + eps), dim=-1)  # 形状 [B, T]
    #print('kl_pi.shape',kl_pi.shape)
    #print('kl_gaussian',kl_gaussian.shape)
    # 将两部分相加，然后对 batch 和时间维度取平均
    kl = torch.mean(kl_gaussian + kl_pi)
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
    ):
        super().__init__()
        self.pretrain_mode=pretrain_mode
        self.consistency_mode=consistency_mode
        self.regularization = 'kl'
        self.adv_weight =0.2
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
        )
        #self.flow = ConditionalFlow(latent_dim=13, num_flows=5)

        print('encoder_input_features', (self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1   
            ))
        print('input_dim', backbone_parameters["input_dim"])
        print('output_dim', backbone_parameters["output_dim"])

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

        self.denoiser = DynamightDenoiser(
            **backbone_parameters,
            num_features=num_features,
            init_skip=init_skip,
        )
        self.discriminator = DynamightDisciminator(
            **backbone_parameters,
            num_features=num_features,
            init_skip=init_skip,
            )
        # self.decoder = DynamightDecoder(
        #     **backbone_parameters,
        #     num_features=num_features,
        #     init_skip=init_skip,
        # )
        self.ema_rate = []  # [0.9999]
        self.ema_state_dicts = [
            copy.deepcopy(self.denoiser.state_dict())
            for _ in range(len(self.ema_rate))
        ]
        self.full_series_dict = {}
        self.save_dir=None
        self.wandb_logger= None
        self.visualization_frames = {}  # Initialize the dictionary for accumulating frames
        self.mode= 'Gaussian'
        # self.cm = BackboneModel(
        #     **backbone_parameters,
        #     num_features=(
        #         self.num_feat_static_real
        #         + self.num_feat_static_cat
        #         + self.num_feat_dynamic_real
        #         + 1  
        #     ),
        #     init_skip=init_skip,
        # )
        # self.sigma_max = 80.0 #self.get_sigmas().max().item()
        # self.sigma_min = 0.002#self.sqrt_one_minus_alphas_cumprod[0] / self.sqrt_alphas_cumprod[0]
        # self.rho = 1.0
        # self.weight_schedule = "karras"
        # self.sigma_data=0.5
        # self.loss_norm = "l1"   


    def get_sigmas(self):
        return self.sqrt_one_minus_alphas_cumprod / self.sqrt_alphas_cumprod

    def configure_optimizers(self):
        if self.pretrain_mode:
            monitor = "pretrain_loss"
            # Stage 1: Optimize only the encoder, decoder, and discriminator parameters.
            stage1_params = list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.discriminator.parameters())
            # You can choose to use SGD or Adam here; using SGD as in your original snippet:
            self.lr=1e-3
            optimizer = torch.optim.Adam(stage1_params, lr=self.lr)
            total_steps = int(128) * int(self.trainer.max_epochs) //2
            scheduler = torch.optim.lr_scheduler.OneCycleLR( optimizer, max_lr=0.5 * self.lr, total_steps=total_steps)
            #scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=int(1e12))
            return [optimizer], {"scheduler": scheduler, "monitor": monitor}
        else:
            # Stage 2: Diffusion training where you optimize the denoiser only.
            monitor = "diffusion_loss"
            optimizer = torch.optim.Adam(self.denoiser.parameters(), lr=self.lr)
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
        #z_start, mu, log_var = self.encoder(x, t, features)
        z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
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

        return loss, z_denoised, (predicted_noise, log_var)


    def meta_diffusion(self, x, x_recon, batch, batch_idx, t, features=None):
        """
        Visualize the diffusion process for one sample:
        1. Plot the evolution of the noisy sample at time t and its reconstruction.
        2. Compare the true noise (used in q_sample) with the predicted noise.
        3. Optionally, plot frequency spectra for these quantities.
        """
        sample_idx = 0  # choose a sample from the batch
        t_index =self.timesteps - 1

        # Extract one sample from the batch
        batch_sample = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                batch_sample[key] = value[sample_idx].detach().cpu().numpy()
            else:
                batch_sample[key] = value[sample_idx] if isinstance(value, (list, tuple)) else value

        item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
        save_dir = Path(self.save_dir) / "visualizations" / str(item_id)
        save_dir.mkdir(parents=True, exist_ok=True)

        past_idx_dict = batch_sample.get("past_indices")
        future_idx_dict = batch_sample.get("future_indices")
        if past_idx_dict is None or future_idx_dict is None:
            print("Index fields are missing!")
            return
        past_start, past_end = past_idx_dict["start"], past_idx_dict["end"]
        future_start, future_end = future_idx_dict["start"], future_idx_dict["end"]
        full_series = self.full_series_dict.get(item_id)
        if full_series is None:
            print(f"Warning: No full series found for item_id: {item_id}")
            return        
        
        #z_start, mu, log_var = self.encoder(x, t, features)
        z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
        predicted_noise = self.denoiser(z_start, t, features)

        # Compute the noised sample at time t and the corresponding denoised sample.
        # For instance, use self.q_sample to get x_noisy and then self.p_sample to get x_denoised.
        z_noisy = self.q_sample(z_start, t=t)
        z_denoised = self.p_sample(z_noisy, t, t_index=0, features=features)
        z_recon = self.decoder(z_denoised, features)

        # Convert to numpy for plotting (select one sample and one channel)
        x_noisy_sample = x[sample_idx, :, 0].detach().cpu().numpy()
        z_recon_sample = z_recon[sample_idx, :, 0].detach().cpu().numpy()

        # Create a 1x2 figure for this diffusion visualization
        fig, axs = plt.subplots(1, 4, figsize=(12, 4))

        # Subplot 1: Time series evolution
        full_time_axis = np.arange(len(full_series))
        axs[0].plot(full_time_axis, full_series, color="black", label="Full Series")
        axs[0].axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
        axs[0].axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
        axs[0].set_title("Input Time Series with Windows")
        axs[0].legend()

        # Subplot 2: Noise comparison via FFT (if applicable)
        # Compute FFT of true noise and predicted noise
        # Assume you have stored the true noise and predicted noise during p_losses
        # (If not, you can recompute them or plot their difference in time domain)

        # 子图2：绘制原始信号与重构信号
        axs[1].plot(x_noisy_sample, color="purple", label="Original x")
        axs[1].plot(z_recon_sample, color="orange", label="Reconstruction x")
        axs[1].set_title("Original vs Reconstruction Signal")
        axs[1].legend()
        # 子图3：展示隐变量 z_denoised 与原始噪声的关系
        # 取第一个样本第一通道的隐变量表示
        z_denoised_sample = z_denoised[0, :, 0].detach().cpu().numpy()
        z_noised_sample = z_noisy[0, :, 0].detach().cpu().numpy()
        x_indices = np.arange(len(z_denoised_sample))
        #axs[2].plot(z_noised_sample, color="purple", label="z_denoised")
        #axs[2].plot(z_denoised_sample, color="green", label="Latent (z_denoised)")
        axs[2].scatter(x_indices, z_noised_sample, color="purple", label="noisy latent", marker='x')
        axs[2].scatter(x_indices, z_denoised_sample, color="green", label="Denoised latent", marker='o')

        axs[2].set_title("Window: Original vs Latent")
        axs[2].legend()





        # Subplot 3: log_var vs Predicted Noise
        # Also extract log_var and predicted_noise for the chosen sample and channel.
        #print('log_var', log_var.shape,predicted_noise.shape)
        log_var_sample = np.exp(log_var[sample_idx, :, 0].detach().cpu().numpy())
        predicted_noise_sample = predicted_noise[sample_idx, :, 0].detach().cpu().numpy()
        x_indices = np.arange(len(log_var_sample))


        axs[3].plot(x_indices, log_var_sample, color="blue", label="vae_var")
        axs[3].plot(x_indices, predicted_noise_sample, color="red", label="Predicted Noise")
        axs[3].set_title("Encoder Uncertainty vs Denoiser Noise")
        #axs[3].legend()




        fig.suptitle(f"Diffusion Meta Plot for item {item_id} at t={t_index} (epoch {self.current_epoch})")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        meta_plot_path = save_dir / f"meta_diffusion_epoch_{self.current_epoch:04d}_t_{t_index}.png"
        fig.savefig(str(meta_plot_path))


        plt.close(fig)
        wandb.log({f"meta_diffusion_{item_id}": wandb.Image(str(meta_plot_path), 
                                                            caption=f"Diffusion Meta Plot for {item_id} at t={t_index} (epoch {self.current_epoch})")})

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
            #print('seq', seq.shape)
            # seq = self.decoder(seq, features)
            seqs.append(seq.cpu().numpy())

        return np.stack(seqs, axis=0)

    def fast_denoise(self, zt, t, features=None, noise=None):
        if noise is None:
            noise = self.denoiser(zt, t, features)
        # print('noise', noise.shape)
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
            pretrain_loss = self.autoencoder_training_step(data, idx)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}
        else:
            x, _, features = self._extract_features(data)
            t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
            #t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
            elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
            self.log("diffusion_loss", elbo_loss)
            if self.current_epoch % 5 == 0 and idx == 0:
                # 假设你选择 t 中的一个固定时刻进行可视化，例如 t=some_t
                self.meta_diffusion(x, xt, data, idx, t, features)

            return {
                "loss": elbo_loss,
                "elbo_loss": elbo_loss,
            }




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

        eps = 1e-14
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
            # print('chosen_mu', chosen_mu.shape)
            # print('chosen_log_var', chosen_log_var.shape)
            # print('pi', pi[0].shape)
                kl_loss = kl_divergence_mixture(chosen_mu, chosen_log_var, pi)
        else:
            kl_loss = 0.0
        total_loss = recon_loss + self.adv_weight * adv_loss + 0.8 * kl_loss

        if self.current_epoch % 5 == 0:
            self.meta_pretrain(x, x_recon, recon_loss, batch, batch_idx)
        safe_check(total_loss, "total_loss")
        self.log("autoencoder_recon_loss", recon_loss)
        self.log("autoencoder_adv_loss", adv_loss)
        self.log("autoencoder_kl_loss", kl_loss)
        return total_loss


    def meta_pretrain(self, x, x_recon, recon_loss, batch, batch_idx):
        """
        For one sample in the batch, this function:
        1. Plots the full time series with past/future windows.
        2. Computes and plots the frequency spectrum (via FFT) of the input time series.
        3. Creates a 2D scatter plot comparing the input time series and the latent feature (first channel of z).
        4. Overlays histograms of the latent distribution (mu and log_var).
        The combined figure is saved in a folder organized by item_id and logged to wandb.
        """
        sample_idx = 0  # choose a sample from the batch

        # ----------------------------
        # 1. Extract one sample from the batch
        # ----------------------------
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

        # Get the item_id; if not provided, create one from the "start" key.
        item_id = batch_sample.get("item_id", f"item_{batch_sample.get('start', 'unknown')}")
        
        # Create a directory for this item_id under self.save_dir/visualizations/
        save_dir = Path(self.save_dir) / "visualizations" / str(item_id)
        save_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------
        # 2. Extract window indices and full series from the batch sample
        # ----------------------------
        past_idx_dict = batch_sample.get("past_indices")
        future_idx_dict = batch_sample.get("future_indices")
        if past_idx_dict is None or future_idx_dict is None:
            print("Index fields are missing!")
            return
        past_start, past_end = past_idx_dict["start"], past_idx_dict["end"]
        future_start, future_end = future_idx_dict["start"], future_idx_dict["end"]
        full_series = self.full_series_dict.get(item_id)
        if full_series is None:
            print(f"Warning: No full series found for item_id: {item_id}")
            return

        # ----------------------------
        # 3. Run the encoder to get latent representations
        # ----------------------------
        # We use _extract_features to get additional inputs if needed.
        _, _, features = self._extract_features(batch)
        device = next(self.encoder.parameters()).device
        t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # use t=0 for pretraining
        #
        if self.mode== 'Gaussian':
            z, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)   
        
        # Choose the sample from the batch
        z_np = z[sample_idx].detach().cpu().numpy()       # latent feature map; assume shape (C, T) or (T, C)
        mu_np = mu[sample_idx].detach().cpu().numpy()
        log_var_np = log_var[sample_idx].detach().cpu().numpy()

        # For our 2D scatter plot, assume the input full_series and the latent feature time series have the same length.
        # If not, you might need to interpolate.
        # Assume the latent representation z_np is of shape (C, T) (channels first); use the first channel.
        if z_np.ndim == 2:
            latent_ts = z_np[0, :]  # first channel
        elif z_np.ndim == 3:
            # If shape is (B, C, T) then adjust accordingly (but we already selected sample_idx)
            latent_ts = z_np[0, 0, :]  
        else:
            latent_ts = z_np

        # ----------------------------
        # 4. Create a combined 2x2 figure
        # ----------------------------
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        
        # Subplot 1: Full time series with past/future windows
        time_axis = np.arange(len(full_series))
        axs[0, 0].plot(time_axis, full_series, color="black", label="Full Series")
        axs[0, 0].axvspan(past_start, past_end + 1, color="blue", alpha=0.3, label="Past Window")
        axs[0, 0].axvspan(future_start, future_end + 1, color="red", alpha=0.3, label="Future Window")
        axs[0, 0].set_title("Input Time Series with Windows")
        axs[0, 0].legend()
        
        # # Subplot 2: Frequency spectrum of the input time series
        # fft_input = np.fft.fft(full_series)
        # fft_shift = np.fft.fftshift(fft_input)
        # magnitude_input = np.abs(fft_shift)
        # axs[0, 1].plot(np.log1p(magnitude_input), color="purple")
        # axs[0, 1].set_title("Frequency Spectrum of Input")
        # 子图1：完整时间序列及窗口
        # 假设 full_series 为输入信号，recon_series 为重构信号（均为1D数组）
        # Subplot 2: Frequency spectrum comparison
        # 选取第一个样本的第一个通道
        x_sample = x[0, :, 0].detach().cpu().numpy()       # 1D array, length T
        x_recon_sample = x_recon[0, :, 0].detach().cpu().numpy()

        # 对 x_sample 进行 FFT
        fft_input = np.fft.fft(x_sample)
        fft_input_shift = np.fft.fftshift(fft_input)
        magnitude_input = np.abs(fft_input_shift)

        # 对 x_recon_sample 进行 FFT
        fft_recon = np.fft.fft(x_recon_sample)
        fft_recon_shift = np.fft.fftshift(fft_recon)
        magnitude_recon = np.abs(fft_recon_shift)

        # 在 subplot2 中绘制对数幅度谱对比图
        axs[0, 1].plot(np.log1p(magnitude_input), color="purple", label="Input")
        axs[0, 1].plot(np.log1p(magnitude_recon), color="orange", label="Reconstruction")
        axs[0, 1].set_title("Frequency Spectrum")
        axs[0, 1].legend()

        # Subplot 3: 2D scatter plot: Input vs latent feature (first channel)
        # This visualizes the correlation between the input sequence and the latent representation.
        # If lengths differ, you might need to interpolate latent_ts to match full_series length.
        debug_plot(x, x_recon, batch_idx=batch_idx, recon_loss=recon_loss.item(), sample_idx=sample_idx, ax=axs[1, 0], max_channels=1)

        # if len(full_series) == len(latent_ts):
        #     axs[1, 0].scatter(full_series, latent_ts, s=5, alpha=0.7)
        #     corr_coef = np.corrcoef(full_series, latent_ts)[0, 1]
        #     axs[1, 0].set_title(f"Input vs Latent (Corr: {corr_coef:.2f})")
        #     axs[1, 0].set_xlabel("Input Value")
        #     axs[1, 0].set_ylabel("Latent Feature Value")
        # else:
        #     axs[1, 0].text(0.5, 0.5, "Length mismatch", ha="center", va="center")
        #     axs[1, 0].set_title("Input vs Latent")
        
        # Subplot 4: Latent distribution histograms (mu and log_var)
        axs[1, 1].hist(mu_np.flatten(), bins=50, alpha=0.7, label="mu", color="blue")
        axs[1, 1].hist(log_var_np.flatten(), bins=50, alpha=0.7, label="log_var", color="red")
        axs[1, 1].set_title("Latent Distribution")
        axs[1, 1].legend()
        
        fig.suptitle(f"Meta Plot for item {item_id} at epoch {self.current_epoch}")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # ----------------------------
        # 5. Save and log the combined figure
        # ----------------------------
        meta_plot_path = save_dir / f"meta_plot_epoch_{self.current_epoch:04d}.png"
        fig.savefig(str(meta_plot_path))
        plt.close(fig)
        
        wandb.log({f"meta_plot_{item_id}": wandb.Image(str(meta_plot_path), 
                                                        caption=f"Meta Plot for {item_id} at epoch {self.current_epoch}")})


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



    # You can then continue with the rest of your meta_pretrain logic...



    # def autoencoder_training_step(self, batch, batch_idx):
    #     device = next(self.encoder.parameters()).device
    #     x, _, features = self._extract_features(batch)
    #     t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # t=0
    #     # Encode
    #     z, mu, log_var = self.encoder(x, t=t, features=features)
        
    #     # Decode
    #     x_recon = self.decoder(z, features)
    #     #print('x_recon', x_recon.shape, 'x', x.shape)
    #     # Reconstruction Loss
    #     recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
    #     # Adversarial Loss (Assuming you have a discriminator `self.discriminator`)
    #     D_real = self.discriminator(x, t)
    #     D_fake = self.discriminator(x_recon.detach(), t)
    #     adv_loss = -torch.mean(torch.log(D_real) + torch.log(1. - D_fake))
    #     # print('adv_loss', adv_loss)
    #     # print('recon_loss', recon_loss)
    #     # # Regularization Loss
    #     if self.regularization == 'kl':
    #         kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    #     elif self.regularization == 'vq':
    #         # Implement Vector Quantization loss if using VQ
    #         vq_loss = 0.0  # Your VQ loss implementation
    #     else:
    #         kl_loss = 0.0
        
    #     # Total Autoencoder Loss
    #     total_loss = recon_loss + self.adv_weight * adv_loss + self.regularization_weight * kl_loss
        
    #     # Log losses
    #     self.log("autoencoder_recon_loss", recon_loss)
    #     self.log("autoencoder_adv_loss", adv_loss)
    #     if self.regularization == 'kl':
    #         self.log("autoencoder_kl_loss", kl_loss)
        
    #     return total_loss


    def training_epoch_end(self, outputs):
        
        if not self.pretrain_mode:            
            epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
            elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
            self.log("diffusion_loss", epoch_loss)
            self.log("train_elbo_loss", elbo_loss)
        else:
            
            pretrain_loss =  sum(x["pretrain_loss"] for x in outputs) / len(outputs)
            # print('pretrain_loss',pretrain_loss)
            # print('weight', self.weighted_loss)
            self.log("pretrain_loss", pretrain_loss)
    def validation_step(self, data, idx):
        device = next(self.denoiser.parameters()).device
        x, _, features = self._extract_features(data)
        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        elbo_loss, xt, noise = self.p_losses( x, t, features, loss_type="l2")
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



