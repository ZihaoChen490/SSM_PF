import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
import copy
from typing import Optional, Dict, Any

from src.arch.discriminator import DynamightDisciminator
from src.arch.denoiser import DynamightDenoiser
from src.arch.decoder import TimeSeriesTransformer
from src.arch.encoder import  DPVAEEncoder
from src.diff_configs import encoder_default_kwargs


def extract(tensor, timestep, shape):
    """Extract value at timestep from tensor."""
    batch_size = timestep.shape[0]
    out = tensor.gather(-1, timestep.cpu())
    return out.reshape(batch_size, *((1,) * (len(shape) - 1))).to(timestep.device)


class god_dynamight(pl.LightningModule):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        model_type: str,
        cardinalities=None,
        freq=None,
        normalization="none",
        use_features=False,
        use_lags=True,
        lr: float = 1e-3,
        init_skip=True,
        pretrain_mode=True,
        diffusion_mode="conditional",
        num_components =5,
        num_features = None,
        num_channels=1,
        encoder_type: str="mixture", 
        encoder_kwargs: dict=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Core parameters
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_channels = num_channels
        self.pretrain_mode = pretrain_mode
        self.diffusion_mode = diffusion_mode
        self.lr = lr
        self.num_features = num_features
        self.automatic_optimization = False
        
        # Setup components
        self._setup_diffusion(timesteps, prediction_length, diffusion_scheduler)
        self._setup_model_components(backbone_parameters, encoder_type, num_features, num_components, 
                                   freq, use_lags, cardinalities, normalization, model_type)
        self._setup_training_config()
        self._setup_normalization()

    def _setup_diffusion(self, timesteps, prediction_length, scheduler_fn):
        """Initialize diffusion parameters."""
        self.timesteps = min(timesteps, prediction_length)
        self.betas = scheduler_fn(self.timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )

    def _setup_model_components(self, backbone_parameters, encoder_type, num_features, num_components,
                              freq, use_lags, cardinalities, normalization, model_type):
        """Setup encoder, decoder, and discriminator."""
        # Simple embedder (no GluonTS dependency)

        # Simple encoder
        self.input_dim = backbone_parameters["input_dim"]
        self.encoder = DPVAEEncoder(**backbone_parameters, num_features=num_features, init_skip=True)
        
        # Simple discriminator and decoder
        self.discriminator = DynamightDisciminator(**backbone_parameters, num_features=num_features, init_skip=True)
        self.decoder = TimeSeriesTransformer(
            input_size=self.num_channels, output_size=self.num_channels,
            context_length=self.context_length, prediction_length=self.prediction_length,
            latent_dim=32, depth=3, heads=4, mlp_dim=64, freq=freq, dropout=0.2, emb_dropout=0.2,
            num_time_features=num_features,
        )

    def _setup_training_config(self):
        """Setup training configuration."""
        self.weight_decay = 1e-5
        self.adam_betas = (0.9, 0.999)
        self.regularization = 'kl'
        self.kl_weight = 0.8
        self.adv_weight = 0.2
        self.diff_weight = 0.2
        self.regularization_weight = 1.0
        self.losses_running_mean = torch.ones(self.timesteps, requires_grad=False)
        self.best_crps = np.inf
        self.logs = {}
        self.mask_patience = 4
        self._best_val = float('inf')
        self._epochs_since_improve = 0
        self.latent_consistency_weight = 0.1

    def _setup_normalization(self):
        """Setup normalization layers."""
        # Initialize denoiser
        if not self.pretrain_mode:
            self.denoiser = DynamightDenoiser(**self.hparams.backbone_parameters, num_features=self.hparams.num_features)
        else:
            self.denoiser = None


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




    def configure_optimizers(self):
        """Configure optimizers based on training mode."""
        if self.pretrain_mode:
            params = (list(self.encoder.parameters()) + 
                     list(self.decoder.parameters()) + 
                     list(self.discriminator.parameters()))
            optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=1e-2)
            return [optimizer]
        else:
            params = (list(self.denoiser.parameters()) + 
                     list(self.encoder.parameters()) + 
                     list(self.decoder.parameters()))
            optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
            
            disc_params = list(self.discriminator.parameters())
            opt_disc = torch.optim.Adam(disc_params, lr=self.lr * 0.1)
            
            return [optimizer, opt_disc]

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



            

    def p_losses(self, z_start, t, features=None, noise=None, loss_type="l2", reduction="mean"):
        """Compute diffusion loss."""
        device = next(self.denoiser.parameters()).device
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)
        predicted_noise = self.denoiser(z_noisy, t, features)
        
        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction) 
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise, reduction=reduction) 
        else:
            raise NotImplementedError()
        return loss, z_noisy, predicted_noise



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
    def p_sample_genddim(self, z, t, t_index, t_prev=None, eta=0.0, features=None, noise=None):
        """Simplified generalized DDIM step."""
        return self.p_sample(z, t, t_index, features, noise)

    @torch.no_grad()
    def sample(self, noise, features=None):
        """Simplified sampling."""
        device = next(self.denoiser.parameters()).device
        batch_size = noise.shape[0]
        seq = noise
        for i in reversed(range(0, self.timesteps)):
            seq = self.p_sample(seq, torch.full((batch_size,), i, device=device, dtype=torch.long), i, features)
        return seq

    def fast_denoise(self, zt, t, features=None, noise=None):
        """Simplified fast denoising."""
        if noise is None:
            noise = self.denoiser(zt, t, features)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, zt.shape)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, zt.shape)
        return (zt - sqrt_one_minus_alphas_cumprod_t * noise) / sqrt_alphas_cumprod_t


            
    def on_train_epoch_start(self) -> None:
        """Reset training metrics."""
        pass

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


    @torch.no_grad()
    def forecast(self, batch):
        """Simplified forecasting."""
        x, _, features = self._extract_features(batch)
        t = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        latent, *_ = self.encoder(x, t=t, features=features)
        recon = self.decoder(latent, features)
        return recon[:, -self.prediction_length:, :]
            
    def validation_step(self, batch, batch_idx):
        """Simple validation step."""
        return self.test_step(batch, batch_idx)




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

    def _extract_features(self, batch, mask: bool = False):
        """Simplified feature extraction without GluonTS dependencies."""
        model_dtype = next(self.encoder.parameters()).dtype
        bx, by, bxm, bym = (b.to(self.device).to(model_dtype) for b in batch)
        
        # Simple feature extraction without complex masking
        if not self.use_features or bxm is None:
            return bx, by, None
        
        # Simple concatenation
        feats = torch.cat([bxm, bym], dim=1)
        return bx, by, feats
    def training_step(self, batch, batch_idx):
        """Simple training step dispatch based on mode."""
        if self.pretrain_mode:
            return self._pretrain_step(batch, batch_idx)
        else:
            return self._diffusion_step(batch, batch_idx)




    def q_sample_autoregressive(self, z_start, t, noise=None):
        """Simplified autoregressive sampling."""
        if noise is None:
            noise = torch.randn_like(z_start)
        return self.q_sample(z_start, t, noise), None

    def validation_step(self, batch, batch_idx):
        """Simple validation step."""
        return self.test_step(batch, batch_idx)

    def test_step(self, batch, batch_idx):
        """Simple test step - just run forward pass and compute metrics."""
        x, _, features = self._extract_features(batch)
        t = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Encode and decode
        latent, *_ = self.encoder(x, t=t, features=features)
        recon = self.decoder(latent, features)
        
        # Compute metrics
        mse = F.mse_loss(recon, x)
        mae = F.l1_loss(recon, x)
        
        self.log("test_mse", mse, prog_bar=True, on_epoch=True)
        self.log("test_mae", mae, prog_bar=True, on_epoch=True)
        return {"test_mse": mse, "test_mae": mae}

    

    

    def _pretrain_step(self, x, feats, batch_idx):
        """Simplified pretrain step."""

        x_masked = x.clone()
        if torch.rand(1).item() < 0.3:
            x_masked[:, -self.prediction_length:, :] = 0.0
        
        t = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        latent, *_ = self.encoder(x_masked, t=t, features=feats)
        recon = self.decoder(latent, features=feats)
        
        # Compute losses with proper weighting
        recon_loss = F.mse_loss(x_recon_k, x, reduction="mean")
        
        # Latent consistency loss (optional)
        z_rec, *_ = self.encoder(x, t=tk, features=feats)
        
        # Adversarial loss
        adv = self._adv_loss(x, x_recon_k, tk, feats)
        
        # Combined loss: forecast-heavy weighting
        # 0.3 * recon + 0.7 * forecast + 0.1 * latent_consistency + 0.1 * adv
        loss = (0.3 * recon_loss + 
                0.7 * forecast_loss + 
                0.1 * adv)
        
        # Log individual components
        self.log("ae_recon_loss", recon_loss)
        self.log("ae_forecast_loss", forecast_loss)
        self.log("ae_adv_loss", adv)
        self.log("ae_total_loss", loss)
        
        return loss


    def _diffusion_step(self, x, feats, batch_idx):
        """Simplified diffusion step."""
        if self.num_channels == 1:
            x = x.unsqueeze(-1)
        
        x_masked = x.clone()
        x_masked[:, -self.prediction_length:, :] = 0.0
        
        timestep = torch.randint(0, self.timesteps, (x.size(0),), device=x.device)
        latent_start, *_ = self.encoder(x_masked, t=timestep, features=feats)
        
        if self.diffusion_mode == "conditional":
            latent_true, *_ = self.encoder(x, t=timestep, features=feats)
            loss, _, _ = self._conditional_loss(latent_start, timestep, latent_true, feats)
        else:
            loss, _, _ = self._diffusion_loss(latent_start, timestep, feats)
        
        self.log("diffusion_loss", loss)
        return loss



    def _adv_loss(self, real, fake, t, feats=None):
        # D-step: no gradients to G
        fake = fake.detach()
        B = real.size(0)

        x   = torch.cat([real, fake], dim=0)
        t2  = torch.cat([t, t], dim=0)
        f2  = torch.cat([feats, feats], dim=0) if feats is not None else None

        logits, _ = self.discriminator(x, t2, f2)  # shape: (2B, ..., 1 or C)

        # Split back
        lr, lf = logits[:B], logits[B:]

        # -(log σ(lr) + log (1-σ(lf))) == softplus(-lr) + softplus(lf)
        return (F.softplus(-lr) + F.softplus(lf)).mean()



    def _compute_metrics(
        self, preds: torch.Tensor, true: torch.Tensor, prefix: str = "val"
    ) -> dict:
        mae = F.l1_loss(preds, true)
        mse = F.mse_loss(preds, true)
        return {
            f"{prefix}_mse": mse,
            f"{prefix}_mae": mae,
        }

