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
from arch.StateSpaceModel import BackboneModel, DynamightDisciminator, DynamightEncoder
#from .flowBlock import ConditionalFlow

from .model_utils import debug_plot, update_ema, compute_sample_weights, select_interesting_sample, safe_check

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
        
        self.encoder = DynamightEncoder(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1   
            ),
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
            input_size=backbone_parameters["output_dim"],                   # Dimension of the input
            context_length=self.context_length,    # Length of the past context
            prediction_length=self.prediction_length,  # Length of the prediction horizon
            latent_dim=64,                   # Embedding dimension
            depth=8,                         # Transformer depth
            heads=4,                         # Number of attention heads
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
                + 1  
            ),
            init_skip=init_skip,
        )
        self.discriminator = DynamightDisciminator(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  
            ),
            init_skip=init_skip,
            )
        self.ema_rate = []  # [0.9999]
        self.ema_state_dicts = [
            copy.deepcopy(self.denoiser.state_dict())
            for _ in range(len(self.ema_rate))
        ]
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
        z_start, mu, log_var = self.encoder(x, t, features)
        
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
            #print('seq', seq.shape)
            # seq = self.decoder(seq, features)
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
            pretrain_loss = self.autoencoder_training_step(data, idx)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}
        else:
            x, _, features = self._extract_features(data)
            t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
            elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2")
            self.log("diffusion_loss", elbo_loss)
            return {
                "loss": elbo_loss,
                "elbo_loss": elbo_loss,
            }




    def autoencoder_training_step(self, batch, batch_idx):
        device = next(self.encoder.parameters()).device
        x, _, features = self._extract_features(batch)
        safe_check(x, "input_x")
        t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # t=0

        # Encode
        z, mu, log_var = self.encoder(x, t=t, features=features)
        safe_check(z, "z after encoder")
        safe_check(mu, "mu")
        safe_check(log_var, "log_var")
        #z, log_det = self.flow(z, condition=features)  # condition can be chosen as needed

        # Decode
        x_recon = self.decoder(z,features)
        #print('x_recon', x_recon.shape, 'x', x.shape)
        # Reconstruction Loss
        #recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        safe_check(x_recon, "x_recon")
        #weight_mask = compute_change_weights(x, window=x.shape[1] // 2).mean(dim=-1)  # [B]
        #recon_loss = (recon_loss * weight_mask).sum()
        mse_loss_sample = F.mse_loss(x_recon, x, reduction='none')  # shape [B, T, C]
        mse_loss_sample = mse_loss_sample.mean(dim=(-1, -2))  # Average over T and C --> [B]

        # Compute sample weights based on change energy. For example, using a window equal to half the sequence length.
        weight_mask = compute_sample_weights(x, window=x.shape[1] // 2, power=1.5)  # Shape: [B]
        # You might experiment with the power parameter (e.g., 1.5 or 2.0) to emphasize differences.
    
        # Apply weights: weighted_loss is a scalar reflecting per-sample loss weighted by the interestingness.
        self.weighted_loss = (mse_loss_sample * weight_mask).mean()  # averaged over batch.
        recon_loss = self.weighted_loss
        #base_kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        # Adjust KL divergence with the flow transformation (Change of variables)
        # The final KL becomes:
        #    KL(q(z|x) || p(z)) = KL(q(z0|x) || p(z)) - log_det
        #kl_loss = base_kl - log_det  # Depending on your sign conventions, you might add instead
        # Adversarial Loss (Assuming you have a discriminator `self.discriminator`)
        real_logits, D_real = self.discriminator(x, t)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        # D_real = torch.clamp(D_real, 1e-32, 1.0 - 1e-32)
        # D_fake = torch.clamp(D_fake, 1e-32, 1.0 - 1e-32)
        # # Create target tensors
        # real_targets = torch.ones_like(real_logits)  # shape same as real_logits, filled with 1's
        # fake_targets = torch.zeros_like(fake_logits)  # filled with 0's

        # # Compute the BCE loss with logits for real and fake samples
        # adv_loss_real = F.binary_cross_entropy_with_logits(real_logits, real_targets)
        # adv_loss_fake = F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
        # adv_loss =  adv_loss_real + adv_loss_fake
        # # print('D_real', D_real)
        # # print('D_fake', D_fake)
        # safe_check(D_real, "D_real")
        # safe_check(D_fake, "D_fake")

        adv_loss = -torch.mean(torch.log(D_real) + torch.log(1 - D_fake))
        # print('adv_loss', adv_loss)
        safe_check(adv_loss, "adv_loss")

        # print('recon_loss', recon_loss)
        # #Regularization Loss
        # print('mu', mu.max())
        # print('log_var', log_var.max())
        if self.regularization == 'kl':
            kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
        elif self.regularization == 'vq':
            # Implement Vector Quantization loss if using VQ
            vq_loss = 0.0  # Your VQ loss implementation
        else:
            kl_loss = 0.0
        # Total Autoencoder Loss
        warmup_epochs = 10
        #kl_weight = min(0.8, self.current_epoch / warmup_epochs)
        total_loss = recon_loss + self.adv_weight * adv_loss + 0.8 * kl_loss
        if self.current_epoch % 5 == 0 and batch_idx == 0:
            
            interesting_sample_idx = select_interesting_sample(x, window=x.shape[1] // 2)
            debug_plot(
                x,
                x_recon,
                batch_idx=batch_idx,
                recon_loss=recon_loss.item(),
                sample_idx=interesting_sample_idx,      # plot first sample of the batch
                wandb_log=True,
                max_channels=4
            )


        # print("recon_loss =", recon_loss, "total_loss =", total_loss)
        # print('adv_loss',adv_loss)
        # print('kl_loss', kl_loss)
        safe_check(total_loss, "total_loss")
        # Log losses
        self.log("autoencoder_recon_loss", recon_loss)
        self.log("autoencoder_adv_loss", adv_loss)
        self.log("autoencoder_kl_loss", kl_loss)
        # if self.regularization == 'kl':
        #     self.log("autoencoder_kl_loss", kl_loss)
        
        return total_loss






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







# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from gluonts.torch.model.predictor import PyTorchPredictor
from gluonts.torch.util import lagged_sequence_values

from arch.StateSpaceModel import BackboneModel, DynamightEncoder
from arch.god_dynamight.LatentConsistentModel import god_dynamight,PREDICTION_INPUT_NAMES

from utils import get_lags_for_freq

PREDICTION_INPUT_NAMES = PREDICTION_INPUT_NAMES + ["orig_past_target"]
import torch.nn.functional as F

class god_dynamight_cond(god_dynamight):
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
        lr=1e-3,
        init_skip=True,
        noise_observed=True,
    ):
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
            pretrain_mode=False,
        )
        num_features = (
            (
                self.num_feat_dynamic_real
                + self.num_feat_static_cat
                + self.num_feat_static_real
                + 1
            )
            if use_features
            else 0
        )
        self.freq = freq
        self.lags_seq = get_lags_for_freq(freq) if use_lags else [0]
        self.encoder = DynamightEncoder(
            **backbone_parameters,
            num_features=(
                num_features + 2 + (len(self.lags_seq) if use_lags else 0)
            ),
            init_skip=init_skip,
        )
        self.denoiser = BackboneModel(
            **backbone_parameters,
            num_features=(
                num_features + 2 + (len(self.lags_seq) if use_lags else 0)
            ),
            init_skip=init_skip,
        )
        self.noise_observed = noise_observed
        
        
    def _extract_features(self, data):
        device = next(self.parameters()).device
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][
            :, -self.context_length :
        ]
        scaled_context, scale = self.scaler(context, context_observed)
        features = []

        scaled_prior = prior / scale
        scaled_future = data["future_target"] / scale
        scaled_orig_context = (
            data["orig_past_target"][:, -self.context_length :]
        ) / scale

        x = torch.cat([scaled_orig_context, scaled_future], dim=1)
        observation_mask = torch.zeros_like(x, device=device)
        observation_mask[:, : -self.prediction_length] = data[
            "past_observed_values"
        ][:, -self.context_length :].data
        x_past = torch.cat(
            [scaled_context, torch.zeros_like(scaled_future)], dim=1
        ).clone()

        assert x.size() == x_past.size()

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
        features = []
        if self.use_features:
            features.append(expanded_static_feat)

            time_features = []
            if data["past_time_feat"] is not None:
                time_features.append(
                    data["past_time_feat"][:, -self.context_length :]
                )
            if data["future_time_feat"] is not None:
                time_features.append(data["future_time_feat"])
            features.append(torch.cat(time_features, dim=1))
        lags = lagged_sequence_values(
            self.lags_seq,
            scaled_prior,
            torch.cat([scaled_context, scaled_future], dim=1),
            dim=1,
        )
        if self.use_lags:
            features.append(lags)
        features.append(x_past[..., None])
        features.append(observation_mask[..., None])
        features = torch.cat(features, dim=-1)
        return x[..., None], scale[..., None], features

    def step(self, x, t, features, loss_mask):
        noise = torch.randn_like(x)
        if not self.noise_observed:
            noise = (1 - loss_mask) * x + noise * loss_mask

        num_eval = loss_mask.sum()
        sq_err, _, _ = self.p_losses(
            x,
            t,
            features,
            loss_type="l2",
            reduction="none",
            noise=noise,
        )

        if self.noise_observed:
            elbo_loss = sq_err.mean()
        else:
            sq_err = sq_err * loss_mask
            elbo_loss = sq_err.sum() / (num_eval if num_eval else 1)
        return elbo_loss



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

            # Last dim of features has the observation mask
            observation_mask = features[..., -1:]
            loss_mask = 1 - observation_mask
            t = torch.randint( 0, self.timesteps, (x.shape[0],), device=device ).long()

            elbo_loss = self.step(x, t, features, loss_mask)
            return {
                "loss": elbo_loss,
                "elbo_loss": elbo_loss,
            }

    def validation_step(self, data, idx):
        device = next(self.parameters()).device

        x, _, features = self._extract_features(data)

        # Last dim of features has the observation mask
        observation_mask = features[..., -1:]
        loss_mask = 1 - observation_mask

        val_loss = 0.0
        for i in range(self.timesteps):
            t = torch.full((x.shape[0],), i, device=device).long()

            val_loss += self.step(x, t, features, loss_mask)

        val_loss /= self.timesteps

        return {
            "loss": val_loss,
            "elbo_loss": val_loss,
        }

    @torch.no_grad()
    def forecast(self, observation, observation_mask, features=None):
        device = next(self.denoiser.parameters()).device
        batch_size, length, ch = observation.shape

        seq = torch.randn_like(observation)

        for i in reversed(range(0, self.timesteps)):
            if not self.noise_observed:
                seq = observation_mask * observation + seq * (
                    1 - observation_mask
                )

            seq = self.p_sample(
                seq,
                torch.full((batch_size,), i, device=device, dtype=torch.long),
                i,
                features,
            )
        seq=self.decoder(seq, i, features)
        return seq

    def forward(
        self,
        past_target: torch.Tensor,
        past_observed_values: torch.Tensor,
        feat_static_cat: torch.Tensor = None,
        feat_static_real: torch.Tensor = None,
        past_time_feat: torch.Tensor = None,
        future_time_feat: torch.Tensor = None,
        orig_past_target: torch.Tensor = None,
    ):
        # This is only used during prediction
        device = next(self.denoiser.parameters()).device
        data = dict(
            feat_static_cat=feat_static_cat.to(device)
            if feat_static_cat is not None
            else None,
            feat_static_real=feat_static_real.to(device)
            if feat_static_real is not None
            else None,
            past_time_feat=past_time_feat.to(device)
            if past_time_feat is not None
            else None,
            past_target=past_target.to(device),
            orig_past_target=orig_past_target.to(device),
            future_target=torch.zeros(
                past_target.shape[0], self.prediction_length, device=device
            ),
            past_observed_values=past_observed_values.to(device)
            if past_observed_values is not None
            else None,
            future_time_feat=future_time_feat.to(device)
            if future_time_feat is not None
            else None,
        )

        observation, scale, features = self._extract_features(data)
        observation = observation.to(device)
        batch_size, length, ch = observation.shape
        observation_mask = features[..., -1:]

        pred = self.forecast(
            observation=observation,
            observation_mask=observation_mask,
            features=features,
        )

        pred = pred * scale

        return pred[:, None, length - self.prediction_length :, 0]

    def get_predictor(self, input_transform, batch_size=40, device=None):
        return PyTorchPredictor(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )


