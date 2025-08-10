import copy
import math
import random
from typing import Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torchtyping import TensorType

from src.arch.god_dynamight import god_dynamight, kl_divergence_mixture
from src.exp.diff_validation import ar_vali, cond_vali, no_latent_ar, no_latent_vali
from src.utils.plot_utils import (
    Figure_2_plot_pretrain,
    Figure_3_plot_diffusion,
    meta_pretrain,
)
from src.utils.tools import extract
from src.arch.exp_dynamight import ExpDynamight

def check_nan(name, tensor):
    torch.cuda.synchronize()  # Make sure CUDA has finished
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"[NaN/Inf Alert] {name} contains invalid values!")
        print(
            f"  max: {tensor.max().item()}, min: {tensor.min().item()}, mean: {tensor.mean().item()}"
        )
        import pdb

        pdb.set_trace()


class EMA:
    def __init__(self, beta):
        self.beta = beta
        self.step = 0

    def update_average(self, old, new):
        return self.beta * old + (1 - self.beta) * new

    def update_model_average(self, ema_model, model):
        for current_param, ema_param in zip(model.parameters(), ema_model.parameters()):
            old_weight, new_weight = ema_param.data, current_param.data
            ema_param.data = self.update_average(old_weight, new_weight)

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

# def kl_per_component(mu_all, logvar_all):
#     """
#     mu_all:     [B, T, K, D]
#     logvar_all: [B, T, K, D]
#     returns:    scalar = mean over (b,t,k) of 
#                 KL( N(mu,btk, σ²_btk ) ‖ N(0,I) )
#     """
#     # # KL for each (b,t,k):
#     # kl = 0.5 * (
#     #     logvar_all.exp()       # σ²
#     #     + mu_all.pow(2)        # μ²
#     #     - 1.0                  # −1
#     #     - logvar_all           # −logσ²
#     # ).sum(dim=-1)             # → [B, T, K]
#     # average over batch, time, and components
#     var = logvar_all.exp()
#     kl_var = 0.5 * torch.sum(var - 1 - logvar_all, dim=-1)   # (...), per time & component
#     loss_kl = kl_var.mean()

#     return loss_kl #kl.mean()

def kl_per_component(mu_all, logvar_all, mean_bound=10.0, var_target=1.0, lambda_mean=1e-2, lambda_var=1e-2):
    """
    KL divergence from N(mu, sigma^2) to N(0, I) + codebook-style regularization.

    Args:
        mu_all:     [B, T, K, D] - learned means
        logvar_all: [B, T, K, D] - learned log-variances
        mean_bound: float - bound for mean values (e.g., [-10, 10])
        var_target: float - target variance for regularization
        lambda_mean: float - weight for mean penalty
        lambda_var: float - weight for variance penalty

    Returns:
        scalar loss: average KL + bounded mean + weak variance penalty
    """
    var_all = logvar_all.exp()

    # === KL Divergence ===
    kl = 0.5 * torch.sum(var_all + mu_all ** 2 - 1 - logvar_all, dim=-1)  # [B, T, K]
    kl_mean = kl.mean()

    # === Regularize Mean to Stay in [-mean_bound, mean_bound] ===
    mean_penalty = torch.clamp(torch.abs(mu_all) - mean_bound, min=0.0)
    mean_loss = lambda_mean * mean_penalty.pow(2).mean()  # squared overflow

    # === Regularize Variance to Stay Near 1 ===
    var_loss = lambda_var * ((var_all - var_target) ** 2).mean()

    # === Total Loss ===
    loss = kl_mean + mean_loss + var_loss
    return loss

class ExpDynamightClassification(ExpDynamight):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        model_type,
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
        num_components=5,
        num_features=None,
        num_channels=1,
        task_feat="M",
        inverse=False,
        encoder_type: str = "mixture",
        encoder_kwargs: Optional[dict] = None,
        noise_observed: bool = True,
        use_warmup_padding: bool = False,
        warmup_padding_epochs: int = 3,
        num_classes: int = 2,  # Add num_classes parameter
    ):
        super().__init__(
            backbone_parameters=backbone_parameters,
            timesteps=timesteps,
            diffusion_scheduler=diffusion_scheduler,
            context_length=context_length,
            prediction_length=prediction_length,
            model_type="exp_dynamight",
            num_feat_dynamic_real=num_feat_dynamic_real,
            num_feat_static_cat=num_feat_static_cat,
            num_feat_static_real=num_feat_static_real,
            cardinalities=cardinalities,
            freq=freq,
            normalization=normalization,
            use_features=use_features,
            use_lags=use_lags,
            lr=lr,
            init_skip=init_skip,
            pretrain_mode=pretrain_mode,
            diffusion_mode=diffusion_mode,
            joint_finetune_mode=joint_finetune_mode,
            num_components=num_components,
            num_features=num_features,
            num_channels=num_channels,
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            noise_observed=noise_observed,
        )
        self.num_features = num_features
        self.num_channels = num_channels
        self.task_feat = task_feat
        self.inverse = inverse
        self.diffusion_mode = diffusion_mode
        self.num_classes = num_classes  # Store num_classes
        
        print(f"Diffusion mode is: {self.diffusion_mode}")
        print(f"Classification task with {self.num_classes} classes")
        
        # Add classifier head
        # Get the latent dimension from the encoder output dimension
        latent_dim = backbone_parameters.get('output_dim', 3)  # Use the actual output dimension (same as input for classification)
        
        # Create classifier head
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, self.num_classes)
        )
        
        self.ema = EMA(beta=0.9999)
        self.ema_denoiser = copy.deepcopy(self.denoiser).eval()

        for p in self.ema_denoiser.parameters():
            p.requires_grad_(False)
        self.use_warmup_padding = use_warmup_padding
        self._pad_epochs_left = warmup_padding_epochs if use_warmup_padding else 0
        self._warmup_padding_epochs = warmup_padding_epochs
        self.mask_patience = 3
        self._best_val = float('inf')
        self._epochs_since_improve = 0
        self.current_mask_prob = 0.0
        self.ar_mode = "fixed"  # default AR mode
        self._selected_val_batch = 1  
        self._worst_logged = False
        # Use automatic optimization for classification tasks
        self.automatic_optimization = True
        
        # Initialize lists for epoch-level logging
        self._train_classif_losses = []
        self._train_classif_accs = []

    def get_dtype(self):
        """Get the dtype of the model parameters."""
        return next(self.parameters()).dtype

    def on_train_epoch_start(self) -> None:
        # Reset training metrics for new epoch
        self._train_classif_losses = []
        self._train_classif_accs = []
        
    def on_train_epoch_end(self) -> None:
        # Log training epoch-level metrics
        if self._train_classif_losses and self._train_classif_accs:
            avg_train_loss = torch.stack(self._train_classif_losses).mean()
            avg_train_acc = torch.stack(self._train_classif_accs).mean()
            
            self.log("train/classif_loss_epoch", avg_train_loss, prog_bar=True)
            self.log("train/classif_acc_epoch", avg_train_acc, prog_bar=True)
            
            print(f"Epoch {self.current_epoch}: Training - Loss = {avg_train_loss:.4f}, Acc = {avg_train_acc:.4f}")

    def configure_optimizers(self):
        """Override configure_optimizers to include classifier parameters for classification tasks."""
        if self.pretrain_mode:
            # Include classifier parameters in pretrain mode
            stage1_params = (
                list(self.encoder.parameters()) + 
                list(self.decoder.parameters()) + 
                list(self.discriminator.parameters()) +
                list(self.classifier.parameters())  # Add classifier parameters
            )
            optimizer = torch.optim.Adam(stage1_params, lr=self.lr, weight_decay=1e-2)
            return [optimizer]

        # For diffusion/finetune modes, also include classifier
        monitor = "val_finetune_loss" if self.joint_finetune_mode else "diffusion_loss"
        params = (
            list(self.denoiser.parameters()) +
            list(self.encoder.parameters()) +
            list(self.decoder.parameters()) +
            list(self.classifier.parameters())  # Add classifier parameters
        )
        optimizer = torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        disc_params = list(self.discriminator.parameters())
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
                min_lr=1e-6,
            ),
            'interval': 'epoch',
            'monitor': monitor
        }
        return [optimizer, opt_disc], [scheduler_cosine, scheduler_plateau]


    def _extract_features(self, batch, mask: bool = False) -> Tuple[
        TensorType["bs", "ctx_len", "chan"],
        TensorType["bs", "pred_len", "chan"],
        Optional[TensorType["bs", "pred_len", "f_dim"]],
    ]:
        if len(batch) == 4:
            bx, by, bxm, bym = (b.to(self.device) for b in batch)
            base_feats = torch.cat([bxm, bym], dim=1)
            P = bym.shape[1]
        elif len(batch) == 3:
            bx, by, base_feats = (b.to(self.device) for b in batch)
            model_dtype = next(self.parameters()).dtype
            bx = bx.to(model_dtype)
            by = by.to(model_dtype)
            base_feats = base_feats.to(model_dtype)
            return bx, by, base_feats
        # 2) if no extra "mask-channel" features are needed, return early
        if not self.use_features or bxm is None:
            return bx, by, None
        # 3) concatenate dynamic features along sequence lenght dimension
        
        B, CTX, _ = bxm.shape
        
        if mask:
            # context = 1, future = 0
            ctx_mask = torch.ones((B, CTX, 1), device=bx.device)
            ftr_mask = torch.zeros((B, P, 1), device=bx.device)
            mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)
        else:
            L = CTX + P
            mask_feat = torch.ones((B, L, 1), device=bx.device)
        if self.num_features == 4:
            feats = base_feats
        else:  # num_features == 5
            feats = torch.cat([base_feats, mask_feat], dim=2)
        return bx, by, feats


    def training_step(self, batch, batch_idx):
        # detect classification mode (adjust to your actual config)
        # Check if this is a classification batch (3 elements: batch_x, label, padding_mask)
        is_classification = len(batch) == 3

        if is_classification:
            # classification batch: (batch_x, label, padding_mask)
            batch_x, label, padding_mask = batch
            batch_x = batch_x.to(self.device).to(self.get_dtype())
            label = label.to(self.device).long().squeeze()
            padding_mask = padding_mask.to(self.device).to(self.get_dtype())

            # prepare input
            x = batch_x  # [B, T, C]
            if self.num_channels == 1:
                x = rearrange(x, "B L C -> (B C) L 1")  # match encoder expected shape

            # optional features: use padding mask as one feature (expand if needed)
            if self.use_features:
                feats = padding_mask.unsqueeze(-1)  # [B, T, 1]
                if self.num_features > 1:
                    extra = torch.zeros(
                        feats.shape[0], feats.shape[1], self.num_features - 1,
                        device=feats.device, dtype=feats.dtype
                    )
                    feats = torch.cat([feats, extra], dim=2)  # [B, T, num_features]
            else:
                feats = None

            # forward through encoder
            t0 = torch.zeros((x.size(0),), dtype=torch.long, device=x.device).to(self.get_dtype())
            z, *rest = self.encoder(x, t0, features=feats)  # assume z: [B*, T, D]

            # pool to fixed-size rep
            if z.ndim == 3:
                rep = z.mean(1)  # [B*, D]
            else:
                rep = z  # fallback

            logits = self.classifier(rep)  # [B*, num_classes]
            loss = F.cross_entropy(logits, label)

            preds = torch.argmax(logits, dim=1)
            acc = (preds == label).float().mean()

            # For classification, use automatic optimization
            self.log("train/classif_loss", loss, on_step=True, prog_bar=True)
            self.log("train/classif_acc", acc, on_step=True, prog_bar=True)
            self.log("train/epoch", self.current_epoch, on_step=False, on_epoch=True)
            
            # Collect for epoch-level aggregation
            self._train_classif_losses.append(loss)
            self._train_classif_accs.append(acc)
            
            return loss

        # --- existing logic for pretrain / joint / diffusion below ---
        bx, by, feats = self._extract_features(batch)
        x = bx

        opts = self.optimizers()

        if self.pretrain_mode:
            self.toggle_optimizer(opts)
            loss = self._pretrain_step(x, feats, batch_idx)
            self.manual_backward(loss)
            opts.step()
            opts.zero_grad()
            self.untoggle_optimizer(opts)
            return loss
    
    # def training_step(self, batch, batch_idx):
    #     bx, by, feats = self._extract_features(batch)
    #     x = bx
        
    #     # if self.use_features and self.num_channels == 1:
    #     #     feats = repeat(feats, "B L F -> (B C) L F", C=x.size(2))
    #     opts = self.optimizers()
    #     # ————————————— pretrain —————————————
    #     if self.pretrain_mode:
    #         self.toggle_optimizer(opts)
    #         loss = self._pretrain_step(x, feats, batch_idx)
    #         self.manual_backward(loss)
    #         opts.step()
    #         opts.zero_grad()
    #         self.untoggle_optimizer(opts)
    #         return loss
    #     if self.joint_finetune_mode:
    #         opt_g, opt_d = opts
    #         # ——— Generator update ———
    #         self.toggle_optimizer(opt_g)
    #         if self.num_channels == 1:
    #             x_proc = rearrange(x, "B L chan -> (B chan) L 1")
    #         else:
    #             x_proc = x

    #         B = x_proc.size(0)
    #         t0 = torch.zeros((B,), dtype=torch.long, device=x_proc.device)

    #         # Pretrain-style loss (recon + internal adv + KL)
    #         pretrain_loss = self._pretrain_step(x_proc, feats, batch_idx)

    #         # Diffusion/AR loss depending on mode
    #         if self.diffusion_mode == "autoregressive":
    #             # need the backbone features for AR
    #             with torch.inference_mode():
    #                 x_masked = x_proc.clone()
    #                 x_masked[:, -self.prediction_length :, :] = 0
    #                 all_feats = feats
    #                 feats_masked = feats.clone()
    #                 feats_masked[:, -self.prediction_length:, -1] = 0
    #                 f0_real = self.encoder.main_backbone(x_proc, t0, features=all_feats)
    #                 f0_masked = self.encoder.main_backbone(x_masked, t0, features=feats_masked)
    #             ar_loss = self._ar_step_fixed(f0_real, f0_masked, feats, batch_idx)
    #         else:
    #             # fallback to conditional / other diffusion
    #             ar_loss = self._diffusion_step(x_proc, feats, batch_idx)

    #         # External adversarial loss on generator output: e.g., reconstruction x_hat
    #         # Build fake sample: here using the autoencoder reconstruction as example
    #         with torch.inference_mode():
    #             x_masked_for_adv = x_proc.clone()
    #             x_masked_for_adv[:, -self.prediction_length :, :] = 0
    #             if self.num_channels == 1:
    #                 feats_for_adv = feats.clone()
    #                 feats_for_adv[:, -self.prediction_length:, -1] = 0
    #             else:
    #                 feats_for_adv = feats
    #         z_rec, *enc = self.encoder(x_masked_for_adv, t0, features=feats_for_adv)
    #         x_recon = self.decoder(z_rec, feats_for_adv)

    #         # Discriminator sees real vs fake
    #         logits_real, _ = self.discriminator(x_proc, t0, feats)          # real
    #         logits_fake, _ = self.discriminator(x_recon, t0, feats_for_adv)  # fake
    #         bce = torch.nn.BCEWithLogitsLoss()
    #         adv_gen_loss = bce(logits_real, torch.ones_like(logits_real)) + bce(logits_fake, torch.zeros_like(logits_fake))
    #         # (Optionally flip labels / use hinge / WGAN variant here)

    #         # Combine generator losses
    #         λ_pre = 1.0
    #         λ_diff = 1.0  # tune as needed
    #         λ_adv_ext = 0.1  # external adversarial weight (start small)
    #         gen_loss = λ_pre * pretrain_loss + λ_diff * ar_loss + λ_adv_ext * adv_gen_loss

    #         self.manual_backward(gen_loss)
    #         opt_g.step()
    #         opt_g.zero_grad()
    #         self.untoggle_optimizer(opt_g)

    #         # ——— Discriminator update ———
    #         self.toggle_optimizer(opt_d)
    #         # Recompute real/fake for discriminator (detach fake)
    #         logits_real, _ = self.discriminator(x_proc, t0, feats)
    #         logits_fake, _ = self.discriminator(x_recon.detach(), t0, feats_for_adv)
    #         loss_d = bce(logits_real, torch.ones_like(logits_real)) + bce(logits_fake, torch.zeros_like(logits_fake))
    #         self.manual_backward(loss_d)
    #         opt_d.step()
    #         opt_d.zero_grad()
    #         self.untoggle_optimizer(opt_d)

    #         # Logging
    #         self.log("train/joint_pretrain_loss", pretrain_loss, on_step=True)
    #         self.log("train/joint_diff_loss", ar_loss, on_step=True)
    #         self.log("train/joint_adv_gen_loss", adv_gen_loss, on_step=True)
    #         self.log("train/joint_gen_loss", gen_loss, on_step=True)
    #         self.log("train/joint_d_loss", loss_d, on_step=True)

    #         return gen_loss  # or a dict if Lightning expects
 
    #     opt_g, opt_d = opts
    #     # ————————— diffusion + discriminator —————————
    #     self.toggle_optimizer(opt_g)
    #     self.pretrain_interval = 20
    #     if self.num_channels == 1:
    #         x = rearrange(x, "B L chan -> (B chan) L 1")
    #     B, Ltot, D = x.shape
    #     if (self.current_epoch + 1) % self.pretrain_interval == 0:
    #         self.unfreeze_encoder_decoder()
    #         loss_g = self._pretrain_step(x, feats, batch_idx)
    #         self.log("train/ae_loss", loss_g, on_step=True, on_epoch=False)
    #         self.manual_backward(loss_g)
    #         opt_g.step()
    #         opt_g.zero_grad()
    #         self.untoggle_optimizer(opt_g)
    #     else:
    #         # 2) get "real" clean latents from encoder on full data
    #         self.freeze_encoder_decoder()
    #         dev        = x.device
    #         t0       = torch.full((B,), 0, dtype=torch.long, device=dev)
    #         with torch.inference_mode():
    #             x_masked = x.clone()
    #             x_masked[:, -self.prediction_length :, :] = 0
    #             all_feats = feats
    #             feats[:, -self.prediction_length:, -1] = 0  # pad (future) steps → mask=0
    #             f0_real   = self.encoder.main_backbone(x, t0, features=all_feats)  # [B, Ltot, D_feat]
    #             f0_masked = self.encoder.main_backbone(x_masked, t0, features=feats)  # same shape

    #         # 1) extract "clean" and "masked" features once via the SSM backbone
    #         loss_g = self._ar_step_fixed(f0_real, f0_masked, feats, batch_idx)
    #         self.log("train/diff_loss", loss_g, on_step=True, on_epoch=False)
    #         self.manual_backward(loss_g)
    #         opt_g.step()
    #         opt_g.zero_grad()
    #         self.untoggle_optimizer(opt_g)
    #         self._diff_losses.append(loss_g.detach())
    #         self.toggle_optimizer(opt_d)
    #         # 1) pick random diffusion times for this batch
    #         t_rand = torch.randint(low=0, high=self.timesteps, size=(B,), device=self.device).long()
    #         ft_real, mask_real = self.q_sample_autoregressive(f0_real, t_rand)
    #         ft_fake, mask_fake = self.q_sample_autoregressive(f0_masked, t_rand)
    #         zt_real, *enc_k = self.ssm_to_latent(ft_real)
    #         zt_fake, *enc_k = self.ssm_to_latent(ft_fake)
    #         xt_real = self.decoder(zt_real, all_feats)
    #         xt_fake = self.decoder(zt_fake, feats)
    #         # 6) discriminator forward
    #         t_rand = t_rand.to(next(self.encoder.parameters()).dtype)
    #         loss_d = self._adv_loss(xt_real, xt_fake, t_rand, all_feats)
    #         self._disc_losses.append(loss_d.detach())
    #         self.log("train/d_loss", loss_d, on_step=True, on_epoch=False)
    #         self.manual_backward(loss_d)
    #         opt_d.step()
    #         opt_d.zero_grad()
    #         self.untoggle_optimizer(opt_d)
    #         self._disc_losses.append(loss_d.detach())

    def q_sample_autoregressive(self, z_start, t, noise=None):
        B, T, D = z_start.shape
        device  = z_start.device
        CTX     = self.context_length
        P       = self.prediction_length
        K       = self.timesteps
        chunk   = math.ceil(P / K)

        # 1) standard DDPM noising
        if noise is None:
            noise = torch.randn_like(z_start)
        αc = extract(self.sqrt_alphas_cumprod, t, z_start.shape)
        βc = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
        noised = αc * z_start + βc * noise

        # 2) build masks
        idx = torch.arange(T, device=device)
        keep = (idx < CTX).float().unsqueeze(0).expand(B, T)            # context
        future_len = (t + 1).unsqueeze(1) * chunk                     # how many future positions
        pos = idx.unsqueeze(0).expand(B, T) - CTX
        mask_future = ((pos >= 0) & (pos < future_len)).float()      # which future tokens get noise

        # 3) combine
        out = noised * mask_future.unsqueeze(-1) + z_start * (1-mask_future).unsqueeze(-1)
        return out, mask_future

    def validation_step(self, batch, batch_idx):
        # Handle classification batch
        if len(batch) == 3:
            batch_x, label, padding_mask = batch
            batch_x = batch_x.to(self.device).to(self.get_dtype())
            label = label.to(self.device).long().squeeze()
            padding_mask = padding_mask.to(self.device).to(self.get_dtype())
            
            x = batch_x
            B, T, C = x.shape
            # For classification, don't reshape - keep original shape (B, T, C)
            # The encoder expects input_dim to match the feature dimension C
            
            # Build features if desired; here we optionally use padding_mask as a feature
            if self.use_features:
                # padding mask as a single-channel feature [B, T, 1]
                feats = padding_mask.unsqueeze(-1)  # [B, T, 1]
                # If your encoder expects num_features >1, you may need to pad or construct accordingly
                if self.num_features > 1:
                    # example: replicate or add zero features to match expected dimensionality
                    extra = torch.zeros(
                        feats.shape[0], feats.shape[1], self.num_features - 1,
                        device=feats.device, dtype=feats.dtype
                    )
                    feats = torch.cat([feats, extra], dim=2)  # [B, T, num_features]
            else:
                feats = None

            # Encoder forward: no masking logic like forecasting
            t0 = torch.zeros((x.size(0),), dtype=torch.long, device=x.device).to(self.get_dtype())
            z, *rest = self.encoder(x, t=t0, features=feats)  # assume first output is latent [B*, T, D]

            # Pool over time to get fixed-size representation
            if z.ndim == 3:
                rep = z.mean(1)  # [B*, D]
            else:
                rep = z  # fallback

            # Classification head
            logits = self.classifier(rep)  # [B*, num_classes]
            loss = F.cross_entropy(logits, label)

            # Metrics
            preds = torch.argmax(logits, dim=1)
            acc = (preds == label).float().mean()

            self.log("val_classif_loss", loss, prog_bar=True, on_epoch=True)
            self.log("val_acc", acc, prog_bar=True, on_epoch=True)
            self.log("val/epoch", self.current_epoch, on_step=False, on_epoch=True)
            
            # Collect for epoch-level aggregation
            self._val_classif_losses.append(loss)
            self._val_classif_accs.append(acc)
            
            return {"val_classif_loss": loss, "val_acc": acc}
        
        # Handle forecasting batch (fallback to parent class)
        else:
            return super().validation_step(batch, batch_idx)
        # # build full input x
        # x = batch_x
        # labels = label
        # B, T, C = x.shape
        # P = self.prediction_length
        # if self.num_channels == 1:
        #     x = rearrange(x, "B T C -> (B C) T 1")
        #     labels = rearrange(labels, "B T C -> (B C) T 1")
        #     # if self.use_features and feats is not None:
        #     #     feats = repeat(feats, "B L F -> (B C) L F", C=C)
        # # diffusion modes
        # pred_full = self._predict(x, feats)
        # # only keep last prediction_length steps
        # preds = pred_full[:, -P:, :]
        # true = labels[:, -P:, :]
        # # print(f"[DEBUG] preds shape: {preds.shape}, true shape: {true.shape}, feats shape: {feats.shape if feats is not None else None}")
        # # compute and log metrics
        # metrics = self._compute_metrics(preds, true, prefix="val")
        # self.log_dict(metrics, on_epoch=True, prog_bar=True)
        # # final_step for your diffusion is model.timesteps
        # if batch_idx == self._selected_val_batch:            
        #     Figure_3_plot_diffusion(
        #             model=self,
        #             x = y_seq,                     # your full input sequence
        #             features=feats,
        #             device=x.device,
        #             sample_idx=self._selected_val_batch,  # or pull from cfg
        #             t_steps=None,         # or pull from cfg
        #         )
        # #return metrics

    def test_step(self, batch, batch_idx):
        """
        Compute and log evaluation metrics for all modes.
        """
        # Handle classification batch
        if len(batch) == 3:
            batch_x, label, padding_mask = batch
            batch_x = batch_x.to(self.device).to(self.get_dtype())
            label = label.to(self.device).long().squeeze()
            padding_mask = padding_mask.to(self.device).to(self.get_dtype())
            
            x = batch_x
            B, T, C = x.shape
            # For classification, don't reshape - keep original shape (B, T, C)
            # The encoder expects input_dim to match the feature dimension C
            
            # Build features if desired
            if self.use_features:
                feats = padding_mask.unsqueeze(-1)  # [B, T, 1]
                if self.num_features > 1:
                    extra = torch.zeros(
                        feats.shape[0], feats.shape[1], self.num_features - 1,
                        device=feats.device, dtype=feats.dtype
                    )
                    feats = torch.cat([feats, extra], dim=2)  # [B, T, num_features]
            else:
                feats = None

            # Encoder forward
            t0 = torch.zeros((x.size(0),), dtype=torch.long, device=x.device)
            z, *rest = self.encoder(x, t=t0, features=feats)

            # Pool over time to get fixed-size representation
            if z.ndim == 3:
                rep = z.mean(1)  # [B*, D]
            else:
                rep = z  # fallback

            # Classification head
            logits = self.classifier(rep)  # [B*, num_classes]
            loss = F.cross_entropy(logits, label)

            # Metrics
            preds = torch.argmax(logits, dim=1)
            acc = (preds == label).float().mean()

            self.log("test_classif_loss", loss, prog_bar=True, on_epoch=True)
            self.log("test_acc", acc, prog_bar=True, on_epoch=True)
            return {"test_classif_loss": loss, "test_acc": acc}
        
        # Handle forecasting batch (fallback to parent class)
        else:
            if self.diffusion_mode == "reconstruction":
                bx, by, feats = self._extract_features(batch,mask=False)
                x = bx
            else:
                bx, by, feats = self._extract_features(batch,mask=True)
                x = torch.cat([bx, torch.zeros_like(by)], dim=1)
            B, L, C = x.shape
            P = self.prediction_length

            if self.use_features and self.num_channels == 1:
                feats = repeat(feats, "B L F -> (B chan) L F", chan=C)

            if self.num_channels == 1:
                x = rearrange(x, "B L chan -> (B chan) L 1")
                by = rearrange(by, "B P chan -> (B chan) P 1")
            if self.joint_finetune_mode:
                # use joint reconstruction
                # output = self._finetune_step(x, feats, batch_idx)
                # 1) Pretrain reconstruction on masked input
                pre_loss = self._pretrain_step(x, feats, batch_idx, return_loss_only=True)

                # 2) One diffusion step (e.g. conditional or AR)
                diff_loss = self._diffusion_step(x, feats, batch_idx, return_loss_only=True)

                # 3) Ramp up diffusion weight over epochs
                λ = min(1.0, self.current_epoch / self.cfg.diff_start_epoch)
                total = pre_loss + λ * diff_loss

                self.log_dict({
                    "pre_loss": pre_loss,
                    "diff_loss": diff_loss,
                    "λ": λ,
                    "joint_loss": total
                }, on_step=True, on_epoch=True)
                return  {"test_finetune_loss": total}
            # Generate predictions depending on mode
            if self.pretrain_mode:
                # autoencoder reconstructs full sequence
                t0 = torch.zeros((x.size(0),), dtype=torch.long, device=self.device)
                z = self.encoder(x, t=t0, features=feats)[0]
                preds = self.decoder(z, feats)

            elif self.diffusion_mode == "no_latent":
                seq = torch.zeros_like(x)
                for i in reversed(range(self.timesteps)):
                    mask_obs = self._mask(x)
                    if not self.noise_observed:
                        seq = mask_obs * x + (1 - mask_obs) * seq

                    t_i = torch.full((x.size(0),), i, dtype=torch.long, device=self.device)
                    seq = self.p_sample(seq, t_i, i, feats)

                preds = seq

            elif (
                self.diffusion_mode == "no_latent_auto"
                or self.diffusion_mode == "autoregressive"
            ):

                preds = ar_vali(self, x, feats)

            elif (
                self.diffusion_mode == "conditional"
                or self.diffusion_mode == "reconstruction"
            ):
                preds = cond_vali(self, x, feats)

            preds = preds[:, -P:, :]
            true = by

            # compute metrics in torch
            mae = F.l1_loss(preds, true, reduction="mean")
            mse = F.mse_loss(preds, true, reduction="mean")
            rmse = torch.sqrt(mse)
            mape = torch.mean(torch.abs((true - preds) / (true + 1e-8)))

            # log per‐batch
            self.log("test/mse", mse, prog_bar=True)
            self.log("test/mae", mae, prog_bar=True)
            self.log("test/rmse", rmse)
            self.log("test/mape", mape)
            self._test_outputs.append({
                "mse":  mse.detach(),
                "mae":  mae.detach(),
                "rmse": rmse.detach(),
                "mape": mape.detach(),
            })
            return {"test_mse": mse, "test_mae": mae, "test_rmse": rmse, "test_mape": mape}

    # def optimizer_step(
    #     self,
    #     epoch,
    #     batch_idx,
    #     optimizer,
    #     optimizer_idx,
    #     optimizer_closure,
    #     on_tpu=False,
    #     using_native_amp=False,
    #     using_lbfgs=False,
    # ):
    #     # 1) run the normal PL weight update
    #     optimizer.step(closure=optimizer_closure)
    #     # 2) zero grads
    #     optimizer.zero_grad()
    #     # 3) push the new denoiser into the EMA copy
    #     if not self.pretrain_mode:
    #         self.ema.step_ema(self.ema_denoiser, self.denoiser)

    def _pretrain_step(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        feats: Optional[TensorType["bs", "seq_len", "f_dim"]],
        batch_idx,
    ):
        B = x.shape[0]
        P = self.prediction_length

        if self.num_channels == 1:
            x = rearrange(x, "B L chan -> (B chan) L 1")


        x_masked = x.clone()
        all_feats = feats
        if torch.rand(1).item() < self.mask_prob():
            x_masked[:, -P:, :] = 0.0
            feats[:, -P:, -1] = 0  # pad (future) steps → mask=0
        tk = torch.zeros(x_masked.size(0), dtype=torch.long, device=x.device)
        z_k, *enc_k = self.encoder(x_masked, t=tk, features=feats)
        x_recon_k = self.decoder(z_k, feats)

        # if do_padding:
        #     recon = F.mse_loss(x_recon_k[:, -P:,:], x[:, -P:,:])
        # else:
        recon = F.mse_loss(x_recon_k, x) #+ F.l1_loss(x_recon_k, x)
        # print(f"[DEBUG] recon shape: {x_recon_k.shape}, x shape: {x.shape}, feats shape: {all_feats.shape if all_feats is not None else None}, tk shape: {tk.shape}")
        adv = self._adv_loss(x, x_recon_k, tk, all_feats)
        mu_k, log_var_k = enc_k[-2], enc_k[-1]
        kl = self._kl_loss(enc_k, mu_k, log_var_k)
        loss = recon + 0.1* adv + 0.01* kl
        self.log("ae_recon_loss", recon)
        self.log("ae_adv_loss", adv)
        self.log("ae_kl_loss", kl)
        return loss

    def _finetune_step(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        feats: Optional[TensorType["bs", "seq_len", "f_dim"]],
        batch_idx: int,
    ):
        B = x.shape[0]
        P = self.prediction_length

        if self.num_channels == 1:
            x = rearrange(x, "B L chan -> (B chan) L 1")

        # optionally mask the future
        if torch.rand(1).item() < self.mask_prob():
            x[:, -P:, :] = 0

        # encode at t=0
        t0 = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if self.encoder_type == "gaussian":
            z0, *enc_k = self.encoder(x, t=t0, features=feats)
        else:
            z0, *enc_k = self.encoder(x, t=t0, features=feats)

        # pick a random diffusion time for finetune
        t = torch.randint(0, self.timesteps, (B,), device=x.device)

        # choose the branch
        if self.diffusion_mode == "conditional":
            # guided single-step diffusion in latent space
            loss_diff, z_hat, z_noisy, stats = self._cond_step(x, feats, batch_idx)
            # cond_step already returns DSM + latent recon + KL
            self.log_dict(
                {f"fin_{k}": v for k, v in stats.items()}, on_step=True, on_epoch=True
            )

        elif self.diffusion_mode == "no_latent":
            mask = torch.ones_like(x)
            mask[:, :-P, :] = 0
            loss_diff = self._no_latent_step(x, t, feats, loss_mask=mask)

        elif self.diffusion_mode == "autoregressive":
            loss_diff = self._ar_step(x, feats, batch_idx)

        elif self.diffusion_mode == "no_latent_auto":
            # iterative sampling, then MSE on the final future chunk
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                if not self.noise_observed:
                    seq[:, :-P, :] = x

                t_i = torch.full((B,), i, dtype=torch.long, device=x.device)
                seq = self.p_sample(seq, t_i, i, feats)

            pred = seq[:, -P:, :]
            true = x[:, -P:, :]
            loss_diff = F.mse_loss(pred, true)

        else:
            raise ValueError(f"Unknown diffusion mode: {self.diffusion_mode}")

        z = z0
        if self.diffusion_mode == "conditional":
            z = z_hat

        # now decode back to data space
        x_recon = self.decoder(z, feats)

        # reconstruction loss on the full window
        recon_loss = F.l1_loss(x_recon, x, reduction="mean")

        # adversarial loss
        adv_loss = self._adv_loss(x, x_recon, t, feats)

        # KL if you're doing a mixture/gaussian encoder
        mu_k, log_var_k = enc_k[-2], enc_k[-1]
        kl_loss = self._kl_loss(enc_k, mu_k, log_var_k)

        # final weighted sum
        total_loss = (
            recon_loss
            + self.adv_weight * adv_loss
            + self.kl_weight * kl_loss
            + self.diff_weight * loss_diff
        )

        self.log_dict(
            {
                "finetune_recon": recon_loss,
                "finetune_adv": adv_loss,
                "finetune_kl": kl_loss,
                "finetune_diff": loss_diff,
                "finetune_loss": total_loss,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )

        return total_loss

    def _diffusion_step(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        feats: Optional[TensorType["bs", "seq_len", "f_dim"]],
        batch_idx: int,
    ) -> torch.Tensor:
        B = x.size(0)
        P = self.prediction_length

        if self.num_channels == 1:
            x = rearrange(x, "B L chan -> (B chan) L 1")

        t0 = torch.zeros(B, dtype=torch.long, device=self.device)

        # mask for no_latent & conditional modes
        if self.diffusion_mode == "no_latent":
            mask = torch.ones_like(x)
            mask[:, :-P, :] = 0.0
            t_rand = torch.randint(0, self.timesteps, (B,), device=self.device)
            loss = self._no_latent_step(x, t_rand, feats, loss_mask=mask)

        elif (
            self.diffusion_mode == "conditional"
            or self.diffusion_mode == "reconstruction"
        ):
            loss, _, _, stats = self._cond_step(x, feats, batch_idx)
            self.log_dict(stats, on_step=True, on_epoch=True, prog_bar=True)

        elif self.diffusion_mode == "autoregressive":
            B, Ltot, D = x.shape
            CTX, P, K  = self.context_length, self.prediction_length, self.timesteps
            dev        = x.device
            # 0) mask out the future tokens
            x_mask = x.clone()
            x_mask[:, -P:, :] = 0
            chunk_len  = math.ceil(P / K)
            total_loss = 0.0
            # 1) extract "clean" and "masked" features once via the SSM backbone
            t0       = torch.full((B,), 0, dtype=torch.long, device=dev)
            f0       = self.encoder.main_backbone(x,      t0, features=feats)  # [B, Ltot, D_feat]
            f_masked = self.encoder.main_backbone(x_mask, t0, features=feats)  # same shape
            loss = self._ar_step_fixed(f0, f_masked, feats, batch_idx)

        elif self.diffusion_mode == "no_latent_auto":
            # iterative p_sample
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                if not self.noise_observed:
                    seq[:, :-P, :] = x
                t_i = torch.full((B,), i, device=self.device, dtype=torch.long)
                seq = self.p_sample(seq, t_i, i, feats)

            x_0 = x.clone()
            x_0[:, -P:, :] = 0
            B, L, D = x.shape
            T, S, K = self.context_length, self.prediction_length, self.timesteps
            device = x.device

            # how many future tokens per chunk (last chunk may be smaller)
            chunk_len = math.ceil(S / K)
            t0 = torch.zeros(B, dtype=torch.long, device=device)
            total_loss = 0.0

            # 2) iterate over chunks
            for k in range(K):
                # choose a diffusion time for this chunk: decreasing from K−1→0
                t_k = torch.full((B,), K - 1 - k, dtype=torch.long, device=device)
                start = k * chunk_len
                window = x_0[:, start : start + T, :]
                feat_win = feats[:, start : start + T, :] if feats is not None else None
                feat_chunk = feats[:, T + k * chunk_len : T + (k + 1) * chunk_len, :]
                # [B, L, F]
                remaining = self.prediction_length - start

                Lk = min(chunk_len, max(0, remaining))
                if Lk == 0:
                    continue  # skip this iteration

                target = x[:, T + k * chunk_len : T + (k + 1) * chunk_len, :]
                noise = torch.randn_like(target)
                noisy = self.q_sample(target, t_k, noise)
                eps_pred = self.denoiser(noisy, t_k, features=feat_chunk)
                # slice off the predicted noise for steps T…T+L
                eps_chunk = eps_pred[:, -chunk_len:, :]  # [B, L, D]

                total_loss += F.mse_loss(eps_chunk, noise)
                sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape)
                sqrt_one_minus_alphas_cumprod_t = extract(
                    self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape
                )
                betas_t = extract(self.betas, t_k, noise.shape)
                denoised = sqrt_recip_alphas_t * (
                    noisy - betas_t * eps_chunk / sqrt_one_minus_alphas_cumprod_t
                )

                x_rec = self.denoiser(denoised, t0, feats)[0]
                x_0[:, T + k * chunk_len : T + (k + 1) * chunk_len, :] = x_rec

            # average loss over all K chunks
            loss = total_loss / K
        else:
            raise ValueError(f"Unknown diffusion mode: {self.diffusion_mode}")

        self.log("diffusion_loss", loss, prog_bar=True)
        return loss

    def _no_latent_step(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        t: TensorType["bs"],
        features: Optional[TensorType["bs", "seq_len", "f_dim"]],
        loss_mask: TensorType["bs", "seq_len", "chan"],
    ):
        noise = torch.randn_like(x)
        if not self.noise_observed:
            noise = torch.where(loss_mask.bool(), noise, x)
        loss, _, _ = self.p_losses(
            x, t, features, noise=noise, loss_type="l2", reduction="none"
        )
        # compute mean over unmasked or all
        if self.noise_observed:
            return loss.mean()
        denom = loss_mask.sum().clamp(min=1)
        return (loss * loss_mask).sum() / denom

    # def _ar_step(self, x, feats, batch_idx):
    #     if   self.ar_mode == "fixed":
    #         return self._ar_step_fixed(x, feats, batch_idx)
    #     # elif self.ar_mode == "random_chunk":
    #     #     return self._ar_step_random_chunk(x, feats, batch_idx)
    #     # elif self.ar_mode == "varied_horizon":
    #     #     return self._ar_step_varied_horizon(x, feats, batch_idx)
    #     else:
    #         raise ValueError(f"Unknown ar_mode={self.ar_mode!r}")

    def _ar_step_fixed(self, f0,f_masked, feats, batch_idx):
        CTX, P, K = self.context_length, self.prediction_length, self.timesteps
        chunk_len  = math.ceil(P / K)
        #print(f"[DEBUG] _ar_step_fixed:  chunk_len={chunk_len}")
        B, Ltot, D = f0.shape
        k = torch.randint(0, K, (B,), device=f0.device)  # chunk indices [0, K)
        #print(f"[DEBUG] _ar_step_fixed:  k={k}")
        f_curr   = f_masked.clone()  # running buffer of features
        t_k = (K - 1 - k).clamp(min=0)
        #print('[DEBUG] _ar_step_fixed:  t_k=', t_k)
        idx = torch.arange(Ltot, device=f0.device).unsqueeze(0).expand(B, Ltot)  # [B, Ltot]
        #print('[DEBUG] _ar_step_fixed:  idx=', idx)
        pos = CTX + k * chunk_len
        end = torch.minimum(torch.full_like(pos, CTX + P), pos + chunk_len)
        # print(f"[DEBUG] _ar_step_fixed:  pos={pos}, end={end}")
        mask_future = (idx >= pos.unsqueeze(1))  # positions to zero out (chunk k and beyond)
        f_curr[mask_future.unsqueeze(-1).expand_as(f_curr)] = 0.0
        if feats is not None:
            feats_mask = feats.clone()
            # mask_flag = 1 for visible positions (< pos), 0 for masked/future (>= pos)
            mask_flag = (~mask_future).float().unsqueeze(-1)  # [B, Ltot, 1]
            # replace last feature with mask_flag (preserving other feature dims)
            feats_mask[:,:,-1] = mask_flag.squeeze(-1)
        #print(f"[DEBUG] feats_mask: {feats_mask.shape if feats_mask is not None else None}")
        # a) forward noising
        noise    = torch.randn_like(f_curr)
        # print(f"[DEBUG] feats_mask:  feats_mask shape={feats_mask[:,:,-1].shape}")
        f_noisy  = self.q_sample(f_curr, t_k, noise) #sqrt_bar * f_curr + om_bar * noise
        eps_pred = self.denoiser(f_noisy, t_k, features=feats_mask)

        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape
        )
        betas_t = extract(self.betas, t_k, noise.shape)
        f_denoised_k = sqrt_recip_alphas_t * (
            f_noisy - betas_t * eps_pred / sqrt_one_minus_alphas_cumprod_t
        )
        z_denoised = self.ssm_to_latent(f_denoised_k)[0]
        # f) decode this chunk back to data space
        x_hat = self.decoder(z_denoised, feats)  # [B, Lk, D]
        # g) accumulate losses
        chunk_mask = ((idx >= pos.unsqueeze(1)) & (idx < end.unsqueeze(1))).unsqueeze(-1)  # [B, Ltot, 1]
        # prefix mask up to end (includes earlier + current chunk)
        prefix_mask = (idx < end.unsqueeze(1)).unsqueeze(-1)  # [B, Ltot, 1]
        # avoid zero division
        eps = 1e-8
        # noise prediction loss on chunk region
        noise_sq = (eps_pred - noise) ** 2  # [B, Ltot, D_feat]
        noise_loss = (noise_sq * chunk_mask).sum() / (chunk_mask.sum() * noise_sq.shape[-1] + eps)

        # feature reconstruction up to and including chunk (compare f_denoised_k to f0)
        feat_sq = (f_denoised_k - f0) ** 2  # [B, Ltot, D_feat]
        feat_loss = (feat_sq * prefix_mask).sum() / (prefix_mask.sum() * feat_sq.shape[-1] + eps)
        # print(f"[DEBUG] _ar_step_fixed:  noise_loss={noise_loss}, feat_loss={feat_loss}")
        # 8) total loss (you can tune weights if desired)
        total_loss = noise_loss + feat_loss
        # return the average loss per chunk
        return total_loss 



    def ssm_to_latent(
        self,  ssm: torch.Tensor
    ):

        B, T, D = ssm.shape
        K = self.encoder.K
        # 1) Kumaraswamy stick-breaking -> pi
        a = F.softplus(self.encoder.v_a(ssm))            # [B, T, K]
        b = F.softplus(self.encoder.v_b(ssm))            # [B, T, K]
        u = torch.rand_like(a)              # [B, T, K]
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)  # Kumar(a,b) samples
        one_minus_v = 1 - v
        cumprod = torch.cumprod(one_minus_v, dim=-1)             # [B, T, K]
        pad = torch.ones(B, T, 1, device=ssm.device, dtype=ssm.dtype)
        denom = torch.cat([pad, cumprod[..., :-1]], dim=-1)      # [B, T, K]
        pi = v * denom                                           # [B, T, K]
        pi = pi / pi.sum(dim=-1, keepdim=True)                   # normalize

        # 2) compute Gaussian params for each component
        mu_flat     = self.encoder.mu_linear(ssm).view(B, T, K, D)            # [B, T, K, D]
        logvar_flat = self.encoder.logvar_linear(ssm).view(B, T, K, D)        # [B, T, K, D]
        std_flat    = (0.5 * logvar_flat).exp()                  # [B, T, K, D]

        # 3) sample component index per position
        comp_idx = torch.multinomial(pi.view(-1, K), 1).view(B, T)      # [B, T]
        idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, D)   # [B, T, 1, D]

        # 4) gather chosen mu & std
        chosen_mu  = torch.gather(mu_flat,  2, idx).squeeze(2)   # [B, T, D]
        chosen_std = torch.gather(std_flat, 2, idx).squeeze(2)   # [B, T, D]

        # 5) reparameterize to get z
        eps = torch.randn_like(chosen_std)
        z   = chosen_mu + chosen_std * eps                       # [B, T, D]

        return z, pi, mu_flat, logvar_flat, comp_idx

    def _ar_step_random_chunk(self, x, feats, batch_idx):
        B, Ltot, D = x.shape
        CTX, P, K = self.context_length, self.prediction_length, self.timesteps
        chunk_len = math.ceil(P / K)

        # 1) zero out the future in x_mask and encode at t=K-1
        x_mask = x.clone()
        x_mask[:, -P:, :] = 0
        tk0 = torch.full((B,), 0, dtype=torch.long, device=x.device)
        z_0, *enc_k = self.encoder(x_mask, tk0, features=feats)  # [B, Ltot, D]

        # 2) sample one t_k per sample ∈ [0,K) and compute corresponding chunk‐idx
        t_k = torch.randint(0, K, (B,), dtype=torch.long, device=x.device)      # [B]
        k_idx = (K - 1 - t_k)                                                    # [B]

        # 3) get your noised latent & denoiser output for the whole batch
        noise    = torch.randn_like(z_0)                                         # [B,L,D]
        z_noisy  = self.q_sample(z_0, t_k, noise)                                # [B,L,D]
        eps_pred = self.denoiser(z_noisy, t_k, features=feats)                   # [B,L,D]

        # 4) vectorized extract of alpha/beta
        full_shape   = z_noisy.shape                                             # (B,L,D)
        sqrt_r_all   = extract(self.sqrt_recip_alphas, t_k, full_shape)          # (B,L,D)
        sqrt_om_all  = extract(self.sqrt_one_minus_alphas_cumprod, t_k, full_shape)
        beta_all     = extract(self.betas, t_k, full_shape)

        # 5) build a (B,L) mask that's 1 only over each sample's one chunk
        #    mask[b, CTX+k_idx[b]*chunk_len : CTX+k_idx[b]*chunk_len+Lk[b]] = 1
        starts = CTX + k_idx * chunk_len                                         # [B]
        # per-sample true chunk length (clamp end-of-window)
        ends   = torch.minimum(starts + chunk_len, torch.full((B,), CTX+P, device=x.device))
        # build index grid of shape (B,chunk_len)
        offs   = torch.arange(chunk_len, device=x.device).unsqueeze(0)           # (1,chunk_len)
        idxs   = starts.unsqueeze(1) + offs                                      # (B,chunk_len)
        # boolean mask of valid positions
        valid = offs < (ends - starts).unsqueeze(1)                              # (B,chunk_len)
        # scatter into (B,L)
        mask = torch.zeros(B, Ltot, device=x.device, dtype=torch.bool)
        mask[torch.arange(B).unsqueeze(1), idxs.clamp(max=Ltot-1)] = valid
        mask = mask.unsqueeze(-1).float()                                        # (B,L,1) → broadcast to D

        # 6) compute latent‐space DSM loss *and* x‐space reconstruction loss in two vector ops
        # latent DSM:
        loss_latent = F.mse_loss(eps_pred * mask, noise * mask, reduction="mean")
        # reconstruct chunk:
        z_clean = sqrt_r_all * (noise - beta_all * eps_pred / sqrt_om_all)       # (B,L,D)
        x_hat   = self.decoder(z_clean, feats)                                   # (B,L,D)
        loss_x    = F.mse_loss(x_hat * mask, x * mask, reduction="mean")

        return loss_latent + loss_x


    def _ar_step_varied_horizon(self, x, feats, batch_idx, min_horizon=1):
        """
        Auto-regressive step with a random forecasting horizon.
        Masks the last P tokens (random) and uses the remaining context for encoding.
        """
        import math
        import torch
        import torch.nn.functional as F

        B, Ltot, D = x.shape
        K = self.timesteps

        # 0) pick a random horizon P in [min_horizon, Ltot]
        P = torch.randint(min_horizon, Ltot + 1, (1,)).item()
        CTX = Ltot - P
        chunk_len = math.ceil(P / K)

        # 1) mask out the last P tokens and encode at t = CTX-1
        x_mask = x.clone()
        x_mask[:, CTX:, :] = 0
        t0 = torch.full((B,), 0, dtype=torch.long, device=x.device)
        z_0, *enc = self.encoder(x_mask, t0, features=feats)  # [B, Ltot, D]

        # 2) sample one t_k per sample and compute its chunk index
        t_k = torch.randint(0, K, (B,), dtype=torch.long, device=x.device)
        k_idx = (K - 1 - t_k)  # [B]

        # 3) noise & denoise the entire latent window
        noise = torch.randn_like(z_0)                           # [B, Ltot, D]
        z_noisy = self.q_sample(z_0, t_k, noise)                # [B, Ltot, D]
        eps_pred = self.denoiser(z_noisy, t_k, features=feats)  # [B, Ltot, D]

        # 4) extract alpha/beta schedules
        full_shape = z_noisy.shape
        sqrt_r_all  = extract(self.sqrt_recip_alphas, t_k, full_shape)
        sqrt_om_all = extract(self.sqrt_one_minus_alphas_cumprod, t_k, full_shape)
        beta_all    = extract(self.betas, t_k, full_shape)

        # 5) build a mask for each sample's one chunk
        starts = CTX + k_idx * chunk_len
        ends   = torch.minimum(starts + chunk_len, torch.full((B,), Ltot, device=x.device))
        offs   = torch.arange(chunk_len, device=x.device).unsqueeze(0)
        idxs   = starts.unsqueeze(1) + offs
        valid = offs < (ends - starts).unsqueeze(1)

        mask = torch.zeros(B, Ltot, device=x.device, dtype=torch.bool)
        mask[torch.arange(B).unsqueeze(1), idxs.clamp(max=Ltot-1)] = valid
        mask = mask.unsqueeze(-1).float()  # [B, Ltot, 1]

        # 6) compute losses
        loss_latent = F.mse_loss(eps_pred * mask, noise * mask, reduction="mean")
        z_clean = sqrt_r_all * (noise - beta_all * eps_pred / sqrt_om_all)
        x_hat   = self.decoder(z_clean, feats)
        loss_x  = F.mse_loss(x_hat, x, reduction="mean")

        return 0.01*loss_latent + loss_x

    def _cond_step(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        features: Optional[TensorType["bs", "seq_len", "f_dim"]],
        batch_idx: int,
    ):
        B = x.shape[0]
        L = self.prediction_length

        x_ctx = x.clone()
        x_ctx[:, -L:, :] = 0
        tk = torch.full((B,), self.timesteps - 1, dtype=torch.long, device=self.device)
        z_hat_0 = self.encoder(x_ctx, tk, features=features)[0]

        t_rand = torch.randint(0, self.timesteps, (B,), device=self.device)
        noise = torch.randn_like(z_hat_0)

        # TODO shouldn't z_noisy be passed to p_losses?
        z_noisy = self.q_sample(z_start=z_hat_0, t=t_rand, noise=noise)

        features_0 = features.clone()
        features_0[:, -L:, -1] = 1.0
        sq_err, z_noisy, pred_noise = self.p_losses(
            z_start=z_hat_0, t=t_rand, features=features_0, noise=noise
        )

        if self.noise_observed:
            elbo_loss = sq_err.mean()
        else:
            mask = self._mask(x)
            num_eval = mask.sum()
            sq_err = sq_err * mask
            elbo_loss = sq_err.sum() / (num_eval if num_eval else 1)
        total = elbo_loss
        return total, pred_noise, z_noisy, {"dsm": elbo_loss, "elbo_loss": elbo_loss}

    def _predict(
        self,
        x: TensorType["bs", "seq_len", "chan"],
        feats: Optional[TensorType["bs", "seq_len", "f_dim"]],
    ) -> torch.Tensor:
        # Returns full-window predictions [B*C, L, D]
        if self.diffusion_mode == "conditional":
            seq = cond_vali(self, x, feats)
        elif self.diffusion_mode == "autoregressive":
            seq = ar_vali(self, x, feats)
        elif self.diffusion_mode == "no_latent":
            seq = no_latent_vali(self, x, feats)
        else:
            seq = no_latent_ar(self, x, feats)
        return seq

    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.zeros_like(x)
        m[:, : -self.prediction_length] = 1
        return m

    def _repulsion_loss(
        self, mu_k: TensorType["bs", "seq_len", "K", "d"]
    ) -> TensorType["1"]:
        """
        Encourage the K component means to stay well separated.
        mu_k: tensor of Gaussian-mixture means.
        Returns a scalar "repulsion" penalty.
        """
        # collapse batch+time dims → [N, K, D] where N = B*T
        m = rearrange(mu_k, "B T K D -> (B T) K D")

        # average each component's mean across (B T) K D -> K, D
        m_bar = m.mean(dim=0)

        # pairwise squared distances between component means
        # diff[i,j,:] = m_bar[i,:] - m_bar[j,:]
        # K, D -> K, 1, D - [1, K, D] -> K, K, D
        diff = m_bar.unsqueeze(1) - m_bar.unsqueeze(0)
        dist2 = (diff**2).sum(-1)  # K, K

        # zero-out diagonal (ignore self-distance)
        eye = torch.eye(mu_k.shape[2], device=dist2.device)
        dist2 = dist2 + eye * 1e6

        # repulsion = mean(1 / dist^2)
        rep = (1.0 / dist2).mean()
        return rep

    def _adv_loss(
        self,
        real: TensorType["bs", "seq_len", "chan"],
        fake: TensorType["bs", "seq_len", "chan"],
        t:    TensorType["bs"],
        feats: Optional[TensorType["bs", "seq_len", "f_dim"]],
        eps=1e-8,
    ):

        # # 2) run the discriminator on masked inputs
        #try:
        # print(f"[DEBUG] _adv_loss: real={real.shape}, fake={fake.shape}, t={t.shape}, feats={feats.shape if feats is not None else None}")
        logits_real, D_real = self.discriminator(real, t, feats)
        logits_fake, D_fake = self.discriminator(fake.detach(), t, feats)
        # except:
        #     logits_real, D_real = self.discriminator(real)
        #     logits_fake, D_fake = self.discriminator(fake.detach())
        bce = torch.nn.BCEWithLogitsLoss()
        loss = bce(logits_real, torch.ones_like(logits_real)) \
            + bce(logits_fake, torch.zeros_like(logits_fake))
        # # 3) clamp to avoid log(0)/log(1)
        # D_real = D_real.clamp(min=eps, max=1.0 - eps)
        # D_fake = D_fake.clamp(min=eps, max=1.0 - eps)
        # 4) compute per-position BCE loss
        # loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        #loss_D = torch.mean(F.relu(1.0 - D_real)) + torch.mean(F.relu(1.0 + D_fake))
        return loss

    def _kl_loss(self, enc, mu, log_var):
        if not self.regularization == "kl":
            return torch.tensor(0.0, device=self.device)

        if self.encoder_type == "gaussian":
            l = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / mu.size(0)
            return l

        pi, mu_all, log_var_all, comp_idx = enc

        # chosen_mu = torch.gather(mu_all, 1, comp_idx)
        # chosen_lv = torch.gather(log_var_all, 1, comp_idx)
        return kl_per_component(mu_all, log_var_all) #kl_divergence_mixture(pi, mu_all, log_var_all)# #

    def _compute_metrics(
        self, preds: torch.Tensor, true: torch.Tensor, prefix: str = "val"
    ) -> dict:
        mae = F.l1_loss(preds, true)
        mse = F.mse_loss(preds, true)
        rmse = torch.sqrt(mse)
        mape = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
        mspe = torch.mean(((true - preds) / (true + 1e-6)) ** 2)
        diff = mae + mse
        return {
            f"{prefix}_mse": mse,
            f"{prefix}_mae": mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_mape": mape,
            f"{prefix}_mspe": mspe,
            f"{prefix}_diffusion_loss": diff,
        }



    # def validation_epoch_end(self, outputs):
    #     """
    #     Log the average of each validation metric separately.
    #     """
    #     if not outputs:
    #         return
    #     metrics = outputs[0].keys()
    #     for key in metrics:
    #         values = torch.stack([out[key] for out in outputs])
    #         self.log(f"{key}_avg", values.mean(), prog_bar=True)

    def on_validation_epoch_start(self) -> None:
        # reset any lists you used to aggregate in validation_epoch_end
        self._val_gen_losses = []
        self._val_disc_losses = []

    def on_validation_end(self) -> None:
        """Lightning hook: after each validation, update our patience counters."""
        val_loss = self.trainer.callback_metrics.get("val_pretrain_loss")
        if val_loss is None:
            return
        # if improved, reset; else increment
        self._selected_val_batch = random.randint(1, 20)
        if val_loss < self._best_val:
            self._best_val = val_loss
            self._epochs_since_improve = 0
        else:
            self._epochs_since_improve += 1

    def mask_prob(self):
        E = float(self.current_epoch)
        T = float(self.trainer.max_epochs)

        # 1) compute a base floor from your schedule
        no_mask_end = 0.30 * T
        ramp_end    = 0.90 * T
        plateau_end = 0.90 * T
        end_mask    = 0.60
        if E < no_mask_end:
            base_p = 0.0
        elif E < ramp_end:
            raw = (E - no_mask_end) / (ramp_end - no_mask_end) * end_mask
            base_p = max(0.3, raw)
        elif E < plateau_end:
            base_p = end_mask
        else:
            base_p = 0.3
        # 2) ensure your persistent p never falls below that floor
        self.current_mask_prob = 0.9*self.current_mask_prob + 0.1*base_p

        # 3) if you hit patience, bump or cut in half *that* running value
        if self._epochs_since_improve >= self.mask_patience:
            if self.current_mask_prob < 0.7:
                self.current_mask_prob = min(self.current_mask_prob + 0.07, 1.0)
            else:
                self.current_mask_prob *= 0.25
            self._epochs_since_improve = 0

        return self.current_mask_prob




    def on_validation_epoch_start(self) -> None:
        # This is guaranteed to run before any validation_step or on_validation_epoch_end
        self._val_pretrain_losses = []
        self._val_diff_losses     = []
        self._val_disc_losses     = []
        self._val_classif_losses  = []
        self._val_classif_accs    = []

    def on_validation_epoch_end(self) -> None:
        # --- Pretrain logging & transition ---
        self.diffusion_patience=5
        self.pretrain_patience =5
        if (self.pretrain_mode or self.mode == "pretrain") and self._val_pretrain_losses:
            avg_pre = torch.stack(self._val_pretrain_losses).mean()
            self.log("val_pretrain_loss_epoch", avg_pre, prog_bar=True)

            improved = avg_pre + self.pretrain_min_delta < self._best_pretrain
            if improved:
                self._best_pretrain = avg_pre
                self._pre_no_improve = 0
            else:
                self._pre_no_improve += 1

            # switch to diffusion/diffusion if pretrain stalled
            if self.mode == "pretrain" and self._pre_no_improve >= self.pretrain_patience:
                self.mode = "diffusion"
                self.pretrain_mode = False  # if your training_step logic uses this
                self.log("phase_switch", "pretrain->diffusion", prog_bar=True)
                # reset diffusion tracker so it gets a fresh start
                self._diff_no_improve = 0
                self._best_diff = float("inf")

        # --- Diffusion logging & transition ---
        if (not self.pretrain_mode and not self.joint_finetune_mode) and self._val_diff_losses:
            avg_diff = torch.stack(self._val_diff_losses).mean()
            self.log("val_diffusion_mse_epoch", avg_diff, prog_bar=True)

            improved = avg_diff + self.diffusion_min_delta < self._best_diff
            if improved:
                self._best_diff = avg_diff
                self._diff_no_improve = 0
            else:
                self._diff_no_improve += 1

            # if diffusion performance degrades, revert to pretrain
            if self.mode == "diffusion" and self._diff_no_improve >= self.diffusion_patience:
                self.mode = "pretrain"
                self.pretrain_mode = True
                self.log("phase_switch", "diffusion->pretrain", prog_bar=True)
                # reset pretrain tracker to avoid immediate flip
                self._pre_no_improve = 0
                self._best_pretrain = float("inf")

        # optional: log discriminator epoch aggregate
        if self._val_disc_losses:
            avg_d = torch.stack(self._val_disc_losses).mean()
            self.log("val_d_loss_epoch", avg_d, prog_bar=True)
            
        # Classification epoch-level logging
        if self._val_classif_losses and self._val_classif_accs:
            avg_classif_loss = torch.stack(self._val_classif_losses).mean()
            avg_classif_acc = torch.stack(self._val_classif_accs).mean()
            
            self.log("val/classif_loss_epoch", avg_classif_loss, prog_bar=True)
            self.log("val/classif_acc_epoch", avg_classif_acc, prog_bar=True)
            
            print(f"Epoch {self.current_epoch}: Classification - Val Loss = {avg_classif_loss:.4f}, Val Acc = {avg_classif_acc:.4f}")

    # def on_validation_epoch_end(self) -> None:
    #     # Pretrain
    #     if self.pretrain_mode and self._val_pretrain_losses:
    #         avg = torch.stack(self._val_pretrain_losses).mean()
    #         self.log("val_pretrain_loss_epoch", avg, prog_bar=True)

    #     # Diffusion
    #     if not self.pretrain_mode and not self.joint_finetune_mode:
    #         if self._val_diff_losses:
    #             avg = torch.stack(self._val_diff_losses).mean()
    #             self.log("val_diffusion_mse_epoch", avg, prog_bar=True)
    #         # if you also want disc losses:
    #         if self._val_disc_losses:
    #             avg = torch.stack(self._val_disc_losses).mean()
    #             self.log("val_d_loss_epoch", avg, prog_bar=True)
    def on_test_epoch_start(self) -> None:
        self._test_outputs: list[dict[str, torch.Tensor]] = []
    def on_test_epoch_end(self) -> None:
        if not self._test_outputs:
            return
        # compute mean per metric
        avg = {
            k: torch.stack([o[k] for o in self._test_outputs]).mean()
            for k in self._test_outputs[0]
        }
        # log under "test/…_avg"
        self.log_dict({f"test/{k}_avg": v for k, v in avg.items()}, prog_bar=True)
    # def test_epoch_end(self, outputs):
    #     if not outputs:
    #         return
    #     # stack them; now they're all Tensors
    #     avg = {
    #         k: torch.stack([o[k] for o in outputs]).mean() for k in outputs[0].keys()
    #     }
    #     self.log_dict({f"test/{k}_avg": v for k, v in avg.items()}, prog_bar=True)