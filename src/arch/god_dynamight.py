import torch

import copy
import torch
from src.utils import meta_pretrain, Figure_2_plot_pretrain 
from src.utils.tools import get_lags_for_freq, extract
import numpy as np

from typing import Optional

import numpy as np
import pandas as pd

import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.utils.tools import lagged_sequence_values, FeatureEmbedder, time_features_from_frequency_str
from src.arch.discriminator import DynamightDisciminator, TransformerDiscriminator, LightweightDiscriminatorHead
from src.arch.normalization import ReversibleInstanceNormalization
from src.arch.encoder import DynamightEncoder , DPVAEEncoder, DynamightGaussianEncoder, TransformerEncoder
from src.arch.denoiser import DynamightDenoiser
from src.arch.decoder import TimeSeriesTransformer

from src.utils.model_utils import update_ema, compute_sample_weights, select_interesting_sample, safe_check
from typing import Any, Dict
from src.diff_configs import backbone_map, encoder_default_kwargs
import math
registry = {
    "mixture":    DynamightEncoder,
    "dpvae":      DPVAEEncoder,
    "dpvae1":    EnhancedDPVAEEncoder,
    "transformer": TransformerEncoder,
}

PREDICTION_INPUT_NAMES = [
    "past_target",
    "past_observed_values",
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "future_time_feat",
]

# import os
# # Restore more complex decoder for better performance
# decoder_latent_dim = int(os.getenv('DECODER_LATENT_DIM', 32))  # Default: 32 (was 16)
# decoder_depth = int(os.getenv('DECODER_DEPTH', 3))             # Default: 3 (was 1)
# decoder_heads = int(os.getenv('DECODER_HEADS', 4))             # Default: 4 (was 2)
# decoder_mlp_dim = int(os.getenv('DECODER_MLP_DIM', 64))        # Default: 64 (was 32)
# decoder_dropout = float(os.getenv('DECODER_DROPOUT', 0.2))     # Default: 0.2 (was 0.1)

# def kl_divergence_mixture(chosen_mu: torch.Tensor,   chosen_log_var: torch.Tensor,  pi: torch.Tensor,     eps: float = 1e-32) -> torch.Tensor:
#     """
#     Compute, per time-step and per batch:
#       KL[ N(mu, σ²) ‖ N(0,I) ] + KL[ Cat(pi) ‖ Uniform ]
#     Then average over batch & time.

#     chosen_mu:      [B, T, D]    — component-selected mean
#     chosen_log_var: [B, T, D]    — component-selected log-variance
#     pi:             [B, T, K]    — mixture weights (sum to 1)
#     """
#     # 1) clamp for stability
#     log_var = torch.clamp(chosen_log_var, min=-10.0, max=10.0)
#     # 2) Gaussian KL: ½ ∑ (μ² + exp(logσ²) − 1 − logσ²)
#     kl_gauss = 0.5 * torch.sum(log_var.exp() + chosen_mu.pow(2) - 1.0 - log_var,  dim=-1 ).squeeze(-1)
#     # 3) Mixture-weight KL to uniform: ∑ πᵢ log(πᵢ · K)
#     K = pi.size(-1)
#     kl_pi = torch.sum(pi * torch.log(pi * K + eps), dim=-1)  # [B, T]
#     # 4) mean over batch & time
#     return torch.mean(kl_gauss + kl_pi)

def kl_divergence_mixture(pi, mu_all, logvar_all, eps=1e-8):
    """
    pi:         [B, T, K]
    mu_all:     [B, T, K, D]
    logvar_all: [B, T, K, D]
    """
    B, T, K, D = mu_all.shape

    # 1) Gaussian‐to‐N(0,I) KL per component → [B,T,K]
    sigma2   = logvar_all.exp()
    kl_gauss = 0.5 * (
        sigma2 + mu_all.pow(2) - 1 - logvar_all
    ).sum(dim=-1)

    # 2) Cat(pi) -> Uniform(K) KL → [B,T]
    # kl_pi = (pi * (torch.log(pi + eps) + math.log(K))).sum(dim=-1)

    # 3) mean over everything
    return kl_gauss.mean() #+ kl_pi.mean()



class god_dynamight(pl.LightningModule):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        model_type: str,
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
        diffusion_mode="conditional",
        joint_finetune_mode=False,
        num_components =5,
        num_features = None,
        num_channels=1,
        encoder_type: str="mixture", 
        encoder_kwargs: dict=None,
        noise_observed: bool=True,
    ):
        super().__init__()
        # save raw configs
        self.save_hyperparameters()
        self._init_diffusion(timesteps, prediction_length, diffusion_scheduler)
        self.num_channels = num_channels
        self.pretrain_mode=pretrain_mode
        self.diffusion_mode=diffusion_mode
        self.joint_finetune_mode=joint_finetune_mode
        self.weight_decay = 1e-5
        self.adam_betas = (0.9, 0.999)
        self.noise_observed = noise_observed
        self.regularization = 'kl'
        self.kl_weight = 0.8
        self.adv_weight =0.2
        self.diff_weight = 0.2
        self.regularization_weight = 1.0

        self.logs = {}
        self.normalization = normalization
        if cardinalities is None:
            cardinalities = [1]
        if model_type == "glunots":
            from gluonts.torch.modules.scaler import MeanScaler, NOPScaler
            if normalization == "mean":
                self.scaler = MeanScaler(dim=1, keepdim=True)
            else:
                self.scaler = NOPScaler(dim=1, keepdim=True)

            self.freq=freq
            self.lags_seq = get_lags_for_freq(freq)
            if use_lags:                
                backbone_parameters = backbone_parameters.copy()
                backbone_parameters["input_dim"] += len(self.lags_seq)
                backbone_parameters["output_dim"] += len(self.lags_seq)
            else:
                self.lags_seq = [0]
        self.time_features = (time_features_from_frequency_str(freq) if freq is not None else [])
        self.embedder = FeatureEmbedder(
                cardinalities=cardinalities,
                embedding_dims=[min(50, (cat + 1) // 2) for cat in cardinalities],
            )
        self.num_feat_dynamic_real = (
            1 + num_feat_dynamic_real + len(self.time_features)
        )
        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)
        self.use_features = use_features
        self.use_lags = use_lags
        self.encoder_type=encoder_type
        self.input_dim = backbone_parameters["input_dim"]
        print('self.input_dim', self.input_dim)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.losses_running_mean = torch.ones(timesteps, requires_grad=False)
        self.lr = lr
        self.best_crps = np.inf
        if num_features is None:
            num_features=(
                    self.num_feat_static_real
                    + self.num_feat_static_cat
                    + self.num_feat_dynamic_real
                    + 1  
                )
        print('num_features', num_features)
        # 2) pick default encoder kwargs
        enc_kwargs = encoder_default_kwargs[encoder_type].copy()
        # 3) allow YAML to override defaults:
        enc_kwargs.update(encoder_kwargs or {})
        enc_kwargs["input_dim"] = backbone_parameters["input_dim"]
        # 4) choose the class
        if encoder_type == "mixture":
            Enc = DynamightEncoder
            self.encoder = Enc(
                **backbone_parameters,
                num_features=num_features,
                init_skip=True,
                num_components = num_components)
        elif encoder_type == "gaussian":
            Enc = DynamightGaussianEncoder
            self.encoder = Enc(
                **backbone_parameters,
                num_features=num_features,
                init_skip=True)
        elif encoder_type == "dpvae":
            Enc = DPVAEEncoder
            self.encoder = Enc(
                **backbone_parameters,
                num_features=num_features,
                num_components = num_components,)
        elif encoder_type == "dpvae1":
            Enc = EnhancedDPVAEEncoder
            self.encoder = Enc(
                **backbone_parameters,
                num_features=num_features,
                init_skip=True,
                num_components = num_components,)
        else:  # transformer
            Enc = TransformerEncoder
            self.encoder = Enc(**enc_kwargs)
        # Use strong state space model discriminator for joint distribution analysis
        self.discriminator = DynamightDisciminator(**backbone_parameters,num_features=num_features,init_skip=True)
        # self.discriminator = TransformerDiscriminator(
        #     input_size=self.num_channels,                   # Dimension of the input
        #     context_length=self.context_length,    # Length of the past context
        #     prediction_length=self.prediction_length,  # Length of the prediction horizon
        #     latent_dim=32,                   # Embedding dimension
        #     mlp_dim=64,                     # MLP hidden dimension
        #     depth=3,                         # Transformer depth
        #     heads=4,                         # Number of attention heads
        #     dropout=0.2,                     # Dropout rate
        #     emb_dropout=0.2,                 # Embedding dropout
        #     num_time_features=num_features,
        #     )
        # data_input_dim = self.encoder.input_dim
        # backbone_parameters["input_dim"] = self.encoder.output_dim
        print('self.encoder is',encoder_type)
        # Lightweight decoder parameters - can be overridden by environment variables
        self.decoder = TimeSeriesTransformer(
            input_size=self.num_channels,                   # Dimension of the input
            output_size=self.num_channels,                 # Dimension of the output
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


        # Comment out denoiser and ema_denoiser for pretrain mode - they're not used
        # self.denoiser = DynamightDenoiser(**backbone_parameters, num_features=num_features)        
        # self.ema_rate = [0.9999]
        # self.ema_state_dicts = [copy.deepcopy(self.denoiser.state_dict())
        #     for _ in range(len(self.ema_rate))]
        
        # Initialize as None for pretrain mode
        self.denoiser = None
        self.ema_rate = [0.9999]
        self.ema_state_dicts = []
        
        # Add RIN normalization for better training stability
        self.input_norm = ReversibleInstanceNormalization(self.num_channels, affine=True)
        self.output_norm = ReversibleInstanceNormalization(self.num_channels, affine=True)
        self.full_series_dict = {}
        self.full_series_dict_test = {}
        self.save_dir=None
        self.wandb_logger= None
        self.visualization_frames = {}  # Initialize the dictionary for accumulating frames
        self.mode= ''
        self.freeze_epochs = 40


    def _init_diffusion(self, timesteps, prediction_length, scheduler_fn):
        # limit timesteps to prediction horizon
        T = min(timesteps, prediction_length)
        self.timesteps = T
        self.betas = scheduler_fn(T)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1,0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )

    def mask_by_t(self,z,t):
        device = z.device  # Use z's device instead of denoiser
        mask = torch.zeros_like(z, device=device)
        future_mask = torch.zeros_like(z, device=device)
        B= mask.shape[0]
        total_length= self.prediction_length+ self.context_length
        T = self.timesteps
        L_float = (total_length) // (T-1)  # state slice length as float
        L = int(round(L_float))
        for i in range(B):
            current_t = t[i].item() if isinstance(t, torch.Tensor) else t
            mask_end = L*current_t+ L
            if mask_end > total_length:
                mask_end = min(mask_end, total_length)
            future_mask[i,:mask_end+L,:] = 1.0
            mask[i,:mask_end,:] = 1.0
        return mask, future_mask
    # def test_epoch_end(self, outputs):
    #     avg_mse = torch.stack([x["test_mse"] for x in outputs]).mean()
    #     avg_mae = torch.stack([x["test_mae"] for x in outputs]).mean()
    #     self.log("test_mse", avg_mse)
    #     self.log("test_mae", avg_mae)
    
    def test_step(self, batch, batch_idx):
        # 1) pre‑train mode → reconstruct and report MSE, MAE on auto‑encoder
        if self.pretrain_mode:
            # extract inputs → run VAE encode/decode
            x, _, features = self._extract_features(batch)
            t=torch.full(x.size(0), dtype=torch.long, device=x.device)
            x_masked = x.clone()
            x_masked[:, -self.prediction_length:, :] = torch.zeros_like(x_masked[:, -self.prediction_length:, :])
            z_start, pi, mu, log_var, comp_idx = self.encoder(x_masked, t=t, features=features)   
            recon = self.decoder(z_start, features)
            target = x  # full sequence
            mse = F.mse_loss(recon, target)
            mae = F.l1_loss(recon, target)
            self.log("test_mse", mse, prog_bar=True, on_epoch=True)
            self.log("test_mae", mae, prog_bar=True, on_epoch=True)
            return {"test_mse": mse, "test_mae": mae}

        # 2) pure‑diffusion mode → run your diffusion evaluator
        elif not self.joint_finetune_mode:
            # here you can pull out exactly what you do in your standalone `test_diffusion_model`
            # for simplicity let’s do a single one‑step denoise + decode:
            x, _, features = self._extract_features(batch)
            # mask out future
            x[:, -self.prediction_length:, :] = 0
            t0 = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            z0, pi, mu, log_var, comp_idx = self.encoder(x, t=t0, features=features)
            # one‐step denoise
            eps_pred = self.denoiser(z0, t0, features)
            alpha = extract(self.sqrt_recip_alphas, t0, z0.shape)
            beta  = extract(self.betas,            t0, z0.shape)
            one_m  = extract(self.sqrt_one_minus_alphas_cumprod, t0, z0.shape)
            z1 = alpha * (z0 - beta * eps_pred) / one_m
            pred = self.decoder(z1, features)[:, -self.prediction_length:, :]
            true = batch["future_target"].unsqueeze(-1).to(pred)
            mse  = F.mse_loss(pred, true)
            mae  = F.l1_loss(pred, true)
            self.log("test_mse", mse, prog_bar=True, on_epoch=True)
            self.log("test_mae", mae, prog_bar=True, on_epoch=True)
            return {"test_mse": mse, "test_mae": mae}

        # 3) joint‑finetune mode → combine all losses if you like
        else:
            out = self.joint_training_step(batch, batch_idx)
            self.log("test_joint_total", out["loss"], prog_bar=True, on_epoch=True)
            return {"test_joint_total": out["loss"]}

    @torch.no_grad()
    def p_sample_autoregressive(self, z, t, t_index, features=None):
        mask, future_mask = self.mask_by_t(z, t)
        betas_t = extract(self.betas, t, z.shape)
        sqrt_one_minus_alphas_cumprod_t = extract( self.sqrt_one_minus_alphas_cumprod, t, z.shape    )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z.shape)
        predicted_noise = self.denoiser(z, t, features)
        z_denoised = sqrt_recip_alphas_t * (z*mask - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
        if t_index == 0:
            return z_denoised #self.decoder(model_mean, features)
        else:
            posterior_variance_t = extract(self.posterior_variance, t, z.shape)
            noise = torch.randn_like(z)
            return (z_denoised+torch.sqrt(posterior_variance_t) * noise)*mask #self.decoder(model_mean + torch.sqrt(posterior_variance_t) * noise, features)



    def configure_optimizers(self):
        if self.pretrain_mode:
            # 1) optimizer over encoder/decoder/discriminator
            stage1_params = (list(self.encoder.parameters()) + list(self.decoder.parameters())+ list(self.discriminator.parameters())  )
            #    estimated_stepping_batches is num_train_batches * max_epochs
            optimizer = torch.optim.Adam(stage1_params, lr=self.lr, weight_decay=1e-2)
            # return [optimizer]
            # total_steps = int(32) * int(self.trainer.max_epochs) //2
            #total_steps = self.trainer.estimated_stepping_batches
            # scheduler = torch.optim.lr_scheduler.OneCycleLR( optimizer, max_lr=self.lr, total_steps=total_steps)
            return [optimizer]

        # ===== Finetune or Diffusion mode =====
        monitor = "val_finetune_loss" if self.joint_finetune_mode else "diffusion_loss"
        params = (
            list(self.denoiser.parameters()) +
            list(self.encoder.parameters()) +
            list(self.decoder.parameters())
            )
        optimizer = torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        disc_params = list(self.discriminator.parameters())
        # you might want a smaller LR for D, so I default to self.lr here but feel free to change
        opt_disc = torch.optim.Adam(
            disc_params,
            lr=self.lr * 0.1,
        )
        # Cosine annealing with restarts
        scheduler_cosine = {
            'scheduler': torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=max(1, self.trainer.max_epochs // 4),
                T_mult=2,
            ),
            'interval': 'epoch',
            'monitor': monitor
        }
        # Reduce on plateau of the same metric
        scheduler_plateau = {
            'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=1e-6,     ),
            'interval': 'epoch',
            'monitor': monitor     }
        return [optimizer, opt_disc], [scheduler_cosine, scheduler_plateau]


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

    def q_sample_autoregressive(self, z_start, t, noise=None):
        device = next(self.encoder.parameters()).device
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        mask, future_mask = self.mask_by_t(z_start, t)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, z_start.shape )
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape )
        return (sqrt_alphas_cumprod_t * z_start + sqrt_one_minus_alphas_cumprod_t * noise )



    def q_sample_dirchelet(self, z_start, t, pi, mu, log_var, noise=None):
        device = z_start.device
        B, T, latent_dim = z_start.shape
        num_components = pi.shape[-1]

        if noise is None:
            # Convert log_var to std
            std = torch.exp(0.5 * log_var)

            # Sample component indices from pi
            pi_flat = pi.view(-1, num_components)
            comp_idx = torch.multinomial(pi_flat, num_samples=1).view(B, T)
            # right before your gather on mixture components:
            assert comp_idx.min().item() >= 0,  "comp_idx has negative entries!"
            assert comp_idx.max().item() < mu.size(1), (f"comp_idx out of range: max {comp_idx.max().item()}, "
            f"but num_components = {mu.size(1)}" )
            # Gather chosen mu and std using the sampled indices
            comp_idx_expanded = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
            chosen_mu = torch.gather(mu, 2, comp_idx_expanded).squeeze(2)       # [B, T, latent_dim]
            chosen_std = torch.gather(std, 2, comp_idx_expanded).squeeze(2)     # [B, T, latent_dim]

            # Sample structured noise from chosen Gaussian components
            noise = chosen_mu + chosen_std * torch.randn_like(chosen_std, device=device)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, z_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
        
        return sqrt_alphas_cumprod_t * z_start + sqrt_one_minus_alphas_cumprod_t * noise

            
                
    def p_losses_cond(
        self,
        z_start:  torch.Tensor,       # [B,T,C], encoder output on masked input
        t:        torch.Tensor,       # [B], diffusion times
        z_true:   torch.Tensor,       # [B,T,C], encoder output on the *full* input
        features: Optional[torch.Tensor],
        noise:    Optional[torch.Tensor] = None,
        *,
        loss_type:       str   = "l2",
        reduction:      str   = "mean",
        guidance_scale: float = 0.0,       # 0=no guidance term (pure DSM)
    ):
        """
        If guidance_scale=0, this is just a plain one‐step DSM loss.
        Otherwise it adds a second MSE loss on the difference
        between z_denoised and z_true in the forecast window.
        """
        B,T,C = z_start.shape
        device = z_start.device

        # 1) mask for forecast region only
        mask = torch.zeros_like(z_start)
        mask[:, self.context_length:, :] = 1.0

        # 2) sample forward‐step noise if needed
        if noise is None:
            noise = torch.randn_like(z_start, device=device)

        # 3) q_sample
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)

        # 4) predict noise
        ε_pred = self.denoiser(z_noisy, t, features)

        # 5) pick out the scalars for this t
        def _gather(arr):
            v = arr.gather(0, t.cpu()).view(B,1,1).to(device)
            return v
        α_t  = _gather(self.alphas)
        β_t  = _gather(self.betas)
        αc_t = _gather(self.alphas_cumprod)
        σ_t  = (1-αc_t).sqrt()

        # 6) reverse mean
        z_denoised = (z_noisy - β_t*ε_pred) / α_t.sqrt()

        # 7) DSM (denoising) loss over *all* timesteps or optionally masked
        if loss_type == "l1":
            dsm = F.l1_loss(ε_pred, noise, reduction=reduction)
        elif loss_type == "l2":
            dsm = F.mse_loss(ε_pred, noise, reduction=reduction)
        else:
            dsm = F.smooth_l1_loss(ε_pred, noise, reduction=reduction)

        # 8) optional guidance term (reconstruction in latent)
        if guidance_scale > 0:
            rec = F.mse_loss(z_denoised*mask, z_true*mask, reduction=reduction)
            total = dsm + guidance_scale * rec
        else:
            total = dsm

        return total, z_denoised, z_noisy


    def p_losses(self,   
                 z_start, t,        
                 features=None,   noise=None,        loss_type="l2",  reduction="mean",    ):
        device = next(self.denoiser.parameters()).device
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)
        predicted_noise = self.denoiser(z_noisy, t, features)
       #raise NotImplementedError()
        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction) 
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise, reduction=reduction) 
        else:
            raise NotImplementedError()
        return loss, z_noisy, predicted_noise


    def p_losses_forecast(self, z_start, t, features, noise=None, loss_type="l2", reduction="mean", x=None):
        import torch.nn.functional as F
        device = next(self.denoiser.parameters()).device

        mask, future_mask = self.mask_by_t(z_start, t)
        if features is not None:
            feature_mask,_ = self.mask_by_t(z_start, t)
            features = features * feature_mask
        else:
            feature_mask = None
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        # Sample noisy latent.
        z_noisy = self.q_sample_autoregressive(z_start=z_start, t=t, noise=noise)
        predicted_noise = self.denoiser(z_noisy, t, features)
        #print("NaN count in predicted_noise:", torch.isnan(predicted_noise).sum().item())
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, z_start.shape)
        betas_t = extract(self.betas, t, z_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
        z_denoised = sqrt_recip_alphas_t * (z_noisy - betas_t * predicted_noise) / (sqrt_one_minus_alphas_cumprod_t)
        #print("NaN count in z_denoised after division:", torch.isnan(z_denoised).sum().item())
        # z_denoised = z_denoised * future_mask
        # Compute loss using the future mask.
        if loss_type == "l1":
            loss = F.l1_loss(noise , predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise*future_mask, predicted_noise*future_mask, reduction=reduction) 
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise * future_mask, predicted_noise * future_mask, reduction=reduction)
        else:
            raise NotImplementedError()
            
        # Print the number of NaNs in loss as well.
        if torch.isnan(loss):
            print("Loss is NaN!")
        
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
        if self.diffusion_mode=="conditional":
            if noise is None:
                noise = self.denoiser(zt, t, features)
            # print('noise', noise.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, zt.shape)
            sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, zt.shape)
            return (
                zt - sqrt_one_minus_alphas_cumprod_t * noise
            ) / sqrt_alphas_cumprod_t
        elif self.diffusion_mode=="autoregressive":
            B, L, C = zt.shape
            # Compute state slice length (a fraction of prediction_length per diffusion step)
            # Here L_state is the amount of forecast “unlocked” per diffusion step.
            L_float = (self.prediction_length+self.context_length) / (self.timesteps - 1)
            L_state = int(round(L_float))
            current_t = int(t[0])
            mask_end = current_t * L_state + L_state
            # Clamp mask_end so that it does not exceed the sequence length
            # Create the mask: 1 for positions that should be updated (forecast region), 0 elsewhere.
            # Here we assume that the context tokens (typically at the beginning) remain fixed.
            mask = torch.zeros_like(zt)
            mask[:, :mask_end, :] = 1.0
            # Multiply the latent with the mask before sending it to the denoiser.
            # This way, the denoiser focuses its prediction on the forecast part.
            zt_masked = zt * mask
            # Predict noise on the masked region (if not provided).
            if noise is None:
                noise = self.denoiser(zt_masked, t, features)
            # Extract the necessary scaling factors.
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, zt.shape)
            betas_t = extract(self.betas, t, zt.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, zt.shape)
            # Update only the masked (forecast) portion, using the standard DDPM update:
            # z_{t-1} = sqrt_recip_alphas_t * (zt_masked - betas_t * noise) / sqrt_one_minus_alphas_cumprod_t
            z_denoised = sqrt_recip_alphas_t * (zt_masked - betas_t * noise) / sqrt_one_minus_alphas_cumprod_t
            # Combine the denoised forecast region with the unchanged context.
            # For positions in the mask, use the denoised value, elsewhere keep the original zt.
            z_denoised = zt.clone()
            return z_denoised


    def forward(self, x, mask):
        raise NotImplementedError()


    def _cast_batch(self, data: Any) -> Dict[str,torch.Tensor]:
        # unify if tuple, then
        for k,v in data.items():
            if torch.is_tensor(v):
                data[k] = v.to(self.device).float()
        return data
    def training_step(self, batch, batch_idx):
        
        if self.pretrain_mode:
            assert self.training is True
            batch = self._cast_batch(batch)
            pretrain_loss = self.pretrain_step(batch, batch_idx)
            return {"loss": pretrain_loss, "pretrain_loss": pretrain_loss}
        if not self.joint_finetune_mode:
            assert self.training is True
            print('diffusion training step')
            out = self.diffusion_training_step(batch, batch_idx)
            return {"loss": out["loss"], "diffusion_loss": out["elbo_loss"]}
        # Stage 3: joint fine-tuning
        # both VAE and diffusion losses are optimized together
        # reuse existing steps to compute each loss
        out = self.joint_training_step(batch, batch_idx)
        return {"loss": out["loss"], "finetune_loss": out["elbo_loss"]}

    def mask_prob(self):
        E = float(self.current_epoch)
        T = float(self.trainer.max_epochs)  # e.g. 200

        # parameters
        no_mask_end   = 0.15 * T   #  0–30: no mask
        ramp_end      = 0.7 * T   # 30–90: ramp 0→end_mask
        plateau_end   = 0.95 * T   # 90–180: hold at end_mask
        end_mask      = 0.8
        warmdown_end  = T          # 180–200: ramp end_mask→0.3
        warmdown_min  = 0.6

        if E < no_mask_end:
            return 0.3
        elif E < ramp_end:
            return min(0.3,(E - no_mask_end) / (ramp_end - no_mask_end) * end_mask)
        elif E < plateau_end:
            return end_mask +  (warmdown_min - end_mask) * ((E - plateau_end) / (warmdown_end - ramp_end))
        else:
            return end_mask #+ (warmdown_min - end_mask) * ((E - plateau_end) / (warmdown_end - plateau_end))

            
    def joint_training_step(self, batch, batch_idx):
        # 1. VAE encode
        x, _, features = self._extract_features(batch)
        x_unmasked = x.clone()
        device = x.device
        t_zero = torch.zeros(x.size(0), device=device, dtype=torch.long)

        # Optionally mask future inputs as in pretrain
        mask_prob = self.mask_prob()
        if torch.rand(1).item() < mask_prob:
            x[:, -self.prediction_length:, :] = torch.zeros_like(x[:, -self.prediction_length:, :])

        # Encode to latent z
        if self.encoder_type== 'gaussian':
            z_start, mu, log_var = self.encoder(x, t=t_zero, features=features)
            comp_idx = None; pi = None
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t_zero, features=features)

        # 2. Apply diffusion to masked latent
        # sample random timestep for diffusion
        t = torch.randint(0, self.timesteps, (x.size(0),), device=device)
        # mask latent forecast region
        z_masked = z_start.clone()
        z_masked[:, -self.prediction_length:, :] = torch.zeros_like(z_masked[:, -self.prediction_length:, :]) 
        # get noise prediction
        noise_pred = self.denoiser(z_masked, t, features)
        # denoise one step
        sqrt_recip_alphas = extract(self.sqrt_recip_alphas, t, z_start.shape)
        betas = extract(self.betas, t, z_start.shape)
        sqrt_one_minus_acp = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
        z_denoised = sqrt_recip_alphas * (z_masked - betas * noise_pred) / sqrt_one_minus_acp

        # 3. Decode denoised latent back to sample space
        x_recon = self.decoder(z_denoised, features)

        # 4. Compute losses
        # reconstruction on final decoded
        recon_loss = torch.nn.functional.l1_loss(x_recon, x_unmasked, reduction='mean')
        # adversarial - using strong state space model discriminator
        eps = 1e-10
        real_logits, D_real = self.discriminator(x_unmasked, t)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real.clamp(min=eps)) + torch.log((1 - D_fake).clamp(min=eps)))
        # KL
        if self.regularization == 'kl':
            if self.encoder_type== 'gaussian':
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
            else:
                chosen_mu = torch.gather(mu, 1, comp_idx)
                chosen_lv = torch.gather(log_var, 1, comp_idx)
                kl_loss = kl_divergence_mixture(chosen_mu, chosen_lv, pi)
        else:
            kl_loss = torch.tensor(0., device=device)
        # diffusion consistency (optional)
        diff_loss = torch.nn.functional.mse_loss(z_denoised, z_start, reduction='mean')

        # weighted sum
        total_loss = (
            recon_loss
            + self.adv_weight * adv_loss
            + self.kl_weight * kl_loss
            + self.diff_weight * diff_loss
        )

        # log metrics
        self.log_dict({
            'joint_recon': recon_loss,
            'joint_adv': adv_loss,
            'joint_kl': kl_loss,
            'joint_diff': diff_loss,
            'finetune_loss': total_loss
        }, on_step=True, on_epoch=True)

        return {"loss": total_loss, "finetune_loss": total_loss}

    def on_train_epoch_start(self) -> None:
        # Reset all the buffers at the start of each epoch
        self._pre_losses    = []
        self._diff_losses   = []
        self._disc_losses   = []
        self._finetune_stats = {
            "finetune_loss": [],
            "joint_recon":   [],
            "joint_adv":     [],
            "joint_kl":      [],
            "joint_diff":    [],
        }

    def on_train_epoch_end(self) -> None:
        # Now compute epoch‐level metrics and log them.
        if self.pretrain_mode:
            if self._pre_losses:
                avg = torch.stack(self._pre_losses).mean()
                self.log("pretrain_loss_epoch", avg, prog_bar=True)
            opt = self.trainer.optimizers[0]
            lr = opt.param_groups[0]["lr"]
            print(f"==> End of epoch {self.current_epoch}, LR = {lr:.2e}")
            self.log("epoch_lr", lr, prog_bar=True)

        elif not self.pretrain_mode and not self.joint_finetune_mode:
            # diffusion epoch loss
            if self._diff_losses:
                avg = torch.stack(self._diff_losses).mean()
                self.log("diffusion_loss_epoch", avg, prog_bar=True)
            # discriminator epoch loss
            if self._disc_losses:
                avg = torch.stack(self._disc_losses).mean()
                self.log("d_loss_epoch", avg, prog_bar=True)

        else:  # joint finetune
            stats = {k: torch.stack(v).mean() for k, v in self._finetune_stats.items() if v}
            if stats:
                self.log_dict({
                    "finetune_loss_epoch": stats["finetune_loss"],
                    "joint_recon_epoch":   stats["joint_recon"],
                    "joint_adv_epoch":     stats["joint_adv"],
                    "joint_kl_epoch":      stats["joint_kl"],
                    "joint_diff_epoch":    stats["joint_diff"],
                }, prog_bar=True)

    # def training_epoch_end(self, outputs):
    #     """
    #     outputs is a list with one entry per optimizer:
    #     outputs[0] = list of outputs from optimizer_idx==0 (pretrain/diffusion/gen steps)
    #     outputs[1] = list of outputs from optimizer_idx==1 (discriminator steps)
    #     """

    #     if self.pretrain_mode:
    #         gen_outs = outputs
    #         disc_outs = []
    #         # pretrain mode: expect each gen_out to be a dict with "pretrain_loss"
    #         if gen_outs and isinstance(gen_outs[0], dict) and "pretrain_loss" in gen_outs[0]:
    #             epoch_pre = torch.stack([o["pretrain_loss"] for o in gen_outs]).mean()
    #             self.log("pretrain_loss_epoch", epoch_pre, prog_bar=True)

    #     elif not self.pretrain_mode and not self.joint_finetune_mode:
    #         gen_outs = outputs[0]

    #         # pure diffusion mode: look for "diffusion_loss" or fallback to "loss"
    #         diffs = []
    #         for o in gen_outs:
    #             if isinstance(o, dict):
    #                 diffs.append(o.get("diffusion_loss", o.get("loss")))
    #             else:
    #                 diffs.append(o)
    #         if diffs:
    #             epoch_diff = torch.stack(diffs).mean()
    #             self.log("diffusion_loss_epoch", epoch_diff, prog_bar=True)

    #         # ── 2) Discriminator side ────────────────────────────────────────
    #         if len(outputs) > 1:
    #             disc_outs = outputs[1]
    #             d_losses = []
    #             for o in disc_outs:
    #                 # either you returned a scalar, or a dict with "d_loss" / "loss"
    #                 if isinstance(o, dict):
    #                     d_losses.append(o.get("d_loss", o.get("loss")))
    #                 else:
    #                     d_losses.append(o)
    #             if d_losses:
    #                 epoch_d = torch.stack(d_losses).mean()
    #                 self.log("d_loss_epoch", epoch_d, prog_bar=True)
    #     else:  # joint finetune mode
    #         # each gen_out should be a dict with keys "loss","joint_recon","joint_adv","joint_kl","joint_diff"
    #         if gen_outs and isinstance(gen_outs[0], dict) and "finetune_loss" in gen_outs[0]:
    #             losses    = torch.stack([o["finetune_loss"] for o in gen_outs]).mean()
    #             recon     = torch.stack([o["joint_recon"]    for o in gen_outs]).mean()
    #             adv       = torch.stack([o["joint_adv"]      for o in gen_outs]).mean()
    #             kl        = torch.stack([o["joint_kl"]       for o in gen_outs]).mean()
    #             diff      = torch.stack([o["joint_diff"]     for o in gen_outs]).mean()

    #             self.log_dict({
    #                 "finetune_loss_epoch": losses,
    #                 "joint_recon_epoch":   recon,
    #                 "joint_adv_epoch":     adv,
    #                 "joint_kl_epoch":      kl,
    #                 "joint_diff_epoch":    diff,
    #             }, prog_bar=True)



    def diffusion_training_step(self, data, idx):
        x, _, features = self._extract_features(data)

        device = next(self.encoder.parameters()).device
        # Sample diffusion time steps randomly for each example.
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
        # Compute diffusion loss, latent (denoised) output, and noise
        #print('x', x.shape)
        #print('features', features.shape)
        x_masked = x.clone()
        last_val = x_masked[:, self.context_length-1:self.context_length, :]
        x_masked[:, -self.prediction_length:, :] = torch.zeros_like(x_masked[:, -self.prediction_length:, :]) #+ last_val
        if  self.encoder_type== 'Gaussian':
            z_start, mu, log_var = self.encoder(x_masked, t=t, features=features)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x_masked, t=t, features=features)      

        # print('z_start', z_start.shape)
        # print('features', features.shape)
        #print('self.diffusion_mode', self.diffusion_mode)
        if self.diffusion_mode == "autoregressive":
            elbo_loss, zt, noise = self.p_losses_forecast(z_start, t, features, x=x)
        elif self.diffusion_mode == "conditional":
            z_true, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
            elbo_loss, zt, noise = self.cond_step(z_start, t,z_true,  features, loss_type="l2")
        else:
            raise NotImplementedError()
        self.log("diffusion_loss", elbo_loss)
        # # Optionally, every few epochs, produce a meta-visualization.
        #if self.current_epoch % 10 == 0 and idx == 1:
        #     # Call the refactored visualization function.
            #Figure_3_plot_diffusion(self, x, z_start, features, device, vis_dir=self.save_dir,final_step=self.timesteps-1, step_interval=5)            
            #animate_diffusion_evolution(self, x, data, t, features=features, save_dir = self.save_dir)
            #ani_chosen = self.animate_noise_interpolation(x, t, features=features, sample_idx=0, num_steps=6, baseline_mode="chosen")
        return {"loss": elbo_loss, "elbo_loss": elbo_loss}
    

    
    def pretrain_step(self, batch, batch_idx):
        device = next(self.encoder.parameters()).device
        x, _, features = self._extract_features(batch)
        if x.dim() > 3:
            x = x.squeeze(2)
        #print('x', x.shape)
        x_unmasked = x.clone()
        
        # Apply RIN normalization to input
        x = self.input_norm(x, reverse=False)
        x_unmasked = self.input_norm(x_unmasked, reverse=False)
        
        safe_check(x, "input_x")
        t = torch.zeros(x.shape[0], device=device, dtype=torch.long)  # t=0
        # Encode, decode, etc.
        mask_prob = self.mask_prob()
        # --- apply stochastic masking of the future window ---
        if torch.rand(1, device=device).item() < mask_prob:
            x[:, -self.prediction_length:, :] = torch.zeros_like(
                x[:, -self.prediction_length:, :]
            )
        if  self.encoder_type== 'Gaussian':
            z, mu, log_var = self.encoder(x, t=t, features=features)
        else:
            z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
        # safe_check(z, "z after encoder")
        # safe_check(mu, "mu")
        # safe_check(log_var, "log_var")
        x_recon = self.decoder(z, features)
        
        # Denormalize the output for loss computation
        x_recon = self.output_norm(x_recon, reverse=True)
        x_unmasked = self.output_norm(x_unmasked, reverse=True)
        
        # safe_check(x_recon, "x_recon")
        recon_loss = torch.nn.functional.mse_loss(x_recon, x_unmasked, reduction='mean')
        #recon_loss = mse_loss_sample.mean()
        # weight_mask = compute_sample_weights(x, window=x.shape[1] // 2, power=1.5)
        # self.weighted_loss = (mse_loss_sample * weight_mask).mean()
        # recon_loss = self.weighted_loss
        # Use strong state space model discriminator
        real_logits, D_real = self.discriminator(x_unmasked, t)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real) + torch.log((1 - D_fake)))
        safe_check(adv_loss, "adv_loss")
        
        if self.regularization == 'kl':
            if  self.encoder_type== 'Gaussian':
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            else:
                chosen_mu = torch.gather(mu, 1, comp_idx)       # [B, latent_dim]
                chosen_log_var = torch.gather(log_var, 1, comp_idx)  # [B, latent_dim]
                kl_loss = kl_divergence_mixture(chosen_mu, chosen_log_var, pi)
        else:
            kl_loss = 0.0
        total_loss = recon_loss + self.adv_weight * adv_loss + 0.8 * kl_loss

        if self.current_epoch % 10  == 1 and batch_idx==0:
            #compare_encoder_modes(self, batch, self.save_dir, mask_prob=0.3,  device=device)
            t=torch.zeros(x.shape[0], device=next(self.encoder.parameters()).device, dtype=torch.long)
            #meta_pretrain(self, x_unmasked, x_recon,recon_loss , batch, batch_idx, t, features=features)
            #Figure_2_plot_pretrain(self, x_unmasked, x_recon, batch, batch_idx, t, features=features)
        safe_check(total_loss, "total_loss")
        self.log("ae_recon_loss", recon_loss)
        self.log("ae_adv_loss", adv_loss)
        self.log("ae_kl_loss", kl_loss)
        return total_loss


    @torch.no_grad()
    def forecast(self, batch):
        # 1. extract and mask inputs
        x, _, features = self._extract_features(batch)
        # zero‑out the future window
        #x[:, -self.prediction_length:, :] = 0  

        # 2. encode
        t0 = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if self.encoder_type== 'Gaussian':
            z_start, mu, log_var = self.encoder(x, t=t0, features=features)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t0, features=features)

        # 3. denoise masked latent one step
        #    (you can also roll your full reverse‑diffusion loop here)
        noise_pred = self.denoiser(z_start, t0, features)
        α_rec     = extract(self.sqrt_recip_alphas, t0, z_start.shape)
        β_t       = extract(self.betas,              t0, z_start.shape)
        one_m_acp = extract(self.sqrt_one_minus_alphas_cumprod, t0, z_start.shape)
        z_denoised = α_rec * (z_start - β_t * noise_pred) / one_m_acp

        # 4. decode
        x_rec = self.decoder(z_denoised, features)
        # return just the forecast window
        return x_rec[:, -self.prediction_length:, :]
            
    def validation_step(self, batch, batch_idx):
        device = next(self.denoiser.parameters()).device

        # 1) unpack & build features
        x, _, features = self._extract_features(batch)
        if x.dim() > 3:
            x = x.squeeze(2)
        batch_size = x.size(0)

        # ground‐truth future (B, H, 1)
        true_future = batch["future_target"].unsqueeze(-1).to(device)

        # pretrain mode: full‐sequence reconstruction
        if self.pretrain_mode:
            # mask out the future
            x_mask = x.clone()
            x_mask[:, -self.prediction_length :, :] = 0.0

            # encode & decode
            t0 = torch.zeros(batch_size, dtype=torch.long, device=device)
            if self.mode == "Gaussian":
                z, mu, log_var = self.encoder(x_mask, t=t0, features=features)
            else:
                z, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t0, features=features)
            recon = self.decoder(z, features)

            # compute metrics over the *entire* sequence
            mse = F.mse_loss(recon, x)
            mae = F.l1_loss(recon, x)

            self.log("val_pretrain_mse", mse,    prog_bar=True, on_epoch=True)
            self.log("val_pretrain_mae", mae,    prog_bar=True, on_epoch=True)
            return {"val_pretrain_mse": mse, "val_pretrain_mae": mae}

        # pure-diffusion mode
        if not self.joint_finetune_mode:
            # 1) mask input for diffusion
            x_mask = x.clone()
            x_mask[:, -self.prediction_length :, :] = 0.0

            # 2) encode masked → latent
            t_rand = torch.randint(0, self.timesteps, (batch_size,), device=device)
            if self.encoder_type == "gaussian":
                z_start, mu, log_var = self.encoder(x_mask, t=t_rand, features=features)
            else:
                z_start, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t_rand, features=features)

            # 3a) conditional: one‐step ELBO + decode forecast
            if self.diffusion_mode == "conditional":
                # need z_true to compute ELBO
                if self.encoder_type == "gaussian":
                    z_true, _, _ = self.encoder(x, t=t_rand, features=features)
                else:
                    z_true, pi2, mu2, log_var2, _ = self.encoder(x, t=t_rand, features=features)

                elbo, z_denoised, noise = self.cond_step(
                    z_start, t_rand, z_true, features, loss_type="l2"
                )
                # decode forecast
                full_recon = self.decoder(z_denoised, features)
                pred_future = full_recon[:, -self.prediction_length :, :]

            # 3b) autoregressive: roll your own loop + decode
            else:  # "autoregressive"
                z = z_start
                for i in reversed(range(self.timesteps)):
                    t_i = torch.full((batch_size,), i, device=device, dtype=torch.long)
                    z = self.p_sample_autoregressive(z, t_i, t_index=i, features=features)
                full_recon   = self.decoder(z, features)
                pred_future  = full_recon[:, -self.prediction_length :, :]
                elbo = torch.tensor(0.0, device=device)  # or skip ELBO logging if you like

            # 4) metric on forecast region only
            mse = F.mse_loss(pred_future, true_future)
            mae = F.l1_loss(pred_future, true_future)

            self.log("val_diffusion_elbo", elbo,    prog_bar=False, on_epoch=True)
            self.log("val_diffusion_mse", mse,     prog_bar=True,  on_epoch=True)
            self.log("val_diffusion_mae", mae,     prog_bar=True,  on_epoch=True)
            return {
                "val_diffusion_elbo": elbo,
                "val_diffusion_mse":  mse,
                "val_diffusion_mae":  mae,
            }

        # joint-finetune mode: combine everything
        # here we simply reconstruct the full sequence *and* forecast
        # and report both sets of metrics
        # mask with some stochasticity as in train
        x_joint = x.clone()
        mask_prob = self.mask_prob()
        if torch.rand(1).item() < mask_prob:
            x_joint[:, -self.prediction_length :, :] = 0.0

        # encode+denoise as in your joint_training_step, then decode full
        # (for brevity reuse joint_training_step to get losses)
        out = self.joint_training_step(batch, batch_idx)
        full_recon = self.decoder(out["z_denoised"], features) if "z_denoised" in out else None

        # if you stored z_denoised there; otherwise re‐encode & decode
        # then split forecast vs context:
        if full_recon is None:
            # fallback: just do one‐step autoencoder
            t0 = torch.zeros(batch_size, dtype=torch.long, device=device)
            z0, *_ = self.encoder(x_joint, t=t0, features=features)
            full_recon = self.decoder(z0, features)

        pred_full   = full_recon
        pred_future = pred_full[:, -self.prediction_length :, :]

        mse_full = F.mse_loss(pred_full, x)
        mae_full = F.l1_loss(pred_full, x)
        mse_fut  = F.mse_loss(pred_future, true_future)
        mae_fut  = F.l1_loss(pred_future, true_future)

        self.log("val_finetune_mse_full", mse_full, prog_bar=False, on_epoch=True)
        self.log("val_finetune_mae_full", mae_full, prog_bar=False, on_epoch=True)
        self.log("val_finetune_mse_fut",  mse_fut,  prog_bar=True,  on_epoch=True)
        self.log("val_finetune_mae_fut",  mae_fut,  prog_bar=True,  on_epoch=True)

        return {
            "val_finetune_mse_full": mse_full,
            "val_finetune_mae_full": mae_full,
            "val_finetune_mse_fut":  mse_fut,
            "val_finetune_mae_fut":  mae_fut,
        }

    # def validation_epoch_end(self, outputs):
    #     """
    #     outputs is a list of dicts returned by validation_step.
    #     We average the relevant metrics depending on mode.
    #     """
    #     if self.pretrain_mode:
    #         # each output has “val_pretrain_mse” & “val_pretrain_mae”
    #         mse_vals = torch.stack([o["val_pretrain_mse"] for o in outputs])
    #         mae_vals = torch.stack([o["val_pretrain_mae"] for o in outputs])
    #         avg_mse = mse_vals.mean()
    #         avg_mae = mae_vals.mean()
    #         self.log("val_pretrain_mse_epoch", avg_mse, prog_bar=True)
    #         self.log("val_pretrain_mae_epoch", avg_mae, prog_bar=True)

    #     elif not self.joint_finetune_mode:
    #         # pure-diffusion: each output has “val_diffusion_mse” & “val_diffusion_mae”
    #         mse_vals = torch.stack([o["val_diffusion_mse"] for o in outputs])
    #         mae_vals = torch.stack([o["val_diffusion_mae"] for o in outputs])
    #         # optionally also average ELBO
    #         if "val_diffusion_elbo" in outputs[0]:
    #             elbo_vals = torch.stack([o["val_diffusion_elbo"] for o in outputs])
    #             self.log("val_diffusion_elbo_epoch", elbo_vals.mean())
    #         self.log("val_diffusion_loss", mse_vals.mean(), prog_bar=True)
    #         self.log("val_diffusion_mse_epoch", mse_vals.mean(), prog_bar=True)
    #         self.log("val_diffusion_mae_epoch", mae_vals.mean(), prog_bar=True)

    #     else:
    #         # joint-finetune: each output has four keys
    #         mse_full = torch.stack([o["val_finetune_mse_full"] for o in outputs]).mean()
    #         mae_full = torch.stack([o["val_finetune_mae_full"] for o in outputs]).mean()
    #         mse_fut  = torch.stack([o["val_finetune_mse_fut"]  for o in outputs]).mean()
    #         mae_fut  = torch.stack([o["val_finetune_mae_fut"]  for o in outputs]).mean()
    #         self.log("val_finetune_mse_full_epoch", mse_full)
    #         self.log("val_finetune_mae_full_epoch", mae_full)
    #         self.log("val_finetune_mse_fut_epoch",  mse_fut, prog_bar=True)
    #         self.log("val_finetune_mae_fut_epoch",  mae_fut, prog_bar=True)


    def _extract_features(self, data):
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][:, -self.context_length : ]
        if self.normalization == "zscore":
            scaled_context, scale = self.scaler(context, context_observed, data["stats"])
        else:
            scaled_context, scale = self.scaler(context, context_observed)
        # if past_target is univariate it will be [B, T], scaler will have made scale [B,1,1]
        # if past_target is multivariate [B,T,C], scaler gave you [B,1,C] already
        # either way, we want scale to end up [B,1,C] when target is [B,T,C],
        # or [B,1,1] when target is [B,T].
        if context.dim() == 3:
            # multivariate case: want scale shape [B,1,C]
            C = context.size(-1)
            if scale.size(-1) != C:
                scale = scale.expand(-1, -1, C)
        else:
            # univariate case: collapse to [B,1,1]
            scale = scale.mean(dim=-1, keepdim=True)
        features = []
        scaled_prior = prior / scale
        # print('scaled_prior', scaled_prior.shape)
        # print('scale,', scale.shape)
        # print('data["future_target"]', data["future_target"].shape)
        scaled_future = data["future_target"] / scale
        features.append(scale.log())
        x = torch.cat([scaled_context, scaled_future], dim=1)
        # print('scaled_context', scaled_context.shape)
        # print('scaled_future', scaled_future.shape)
        #print('x', x.shape)
        if data["feat_static_cat"] is not None:
            data["feat_static_cat"] = data["feat_static_cat"].long()
            features.append(self.embedder(data["feat_static_cat"]))
        if data["feat_static_real"] is not None:
            features.append(data["feat_static_real"])
        # print('len(features)', len(features))
        static_feat = torch.cat(features, dim=1,)
        #print('static_feat', static_feat.shape)
        if static_feat.dim()<=2:
            expanded_static_feat = static_feat.unsqueeze(1).expand(-1, x.shape[1], -1)
        else:
            expanded_static_feat = static_feat.expand(-1, x.shape[1], -1)
        #print('expanded_static_feat', expanded_static_feat.shape)
        features = [expanded_static_feat]
        time_features = []
        #print('self.context_length', self.context_length)
        if data["past_time_feat"] is not None:
            time_features.append(data["past_time_feat"][:, -self.context_length :])
            #print('data["past_time_feat"]', data["past_time_feat"].shape)
        if data["future_time_feat"] is not None:
            time_features.append(data["future_time_feat"])
            #print('data["future_time_feat"]', data["future_time_feat"].shape)
        features.append(torch.cat(time_features, dim=1))
        #print('features', len(features))
        #print("Feature sizes:", [f.shape for f in features])

        features = torch.cat(features, dim=-1)
        #print('features', features.shape)
        if self.use_lags:
            lags = lagged_sequence_values(self.lags_seq,  scaled_prior,  torch.cat([scaled_context, scaled_future], dim=1),   dim=1, )
            x = torch.cat([x[:, :, None], lags], dim=-1)
        else:
            x = x[:, :, None]
        #print('self.use_features', self.use_features)
        if not self.use_features:
            features = None
        #print('x', x.shape)
        #print('scale', scale.shape)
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
        samples = samples.cpu().numpy()

        if return_lags:
            return samples

        return samples[..., 0]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        for rate, state_dict in zip(self.ema_rate, self.ema_state_dicts):
            update_ema(state_dict, self.denoiser.state_dict(), rate=rate)

    def get_predictor(self, input_transform, batch_size=40, device=None):
        from gluonts.torch.model.predictor import PyTorchPredictor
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

    def unfreeze_encoder_decoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = True
        for param in self.decoder.parameters():
            param.requires_grad = True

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


