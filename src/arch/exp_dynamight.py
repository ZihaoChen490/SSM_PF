import torch
import pytorch_lightning as pl
from src.arch.god_dynamight import god_dynamight
import torch.nn.functional as F
from src.arch.StateSpaceModel import DynamightEncoder
from src.arch.god_dynamight.model_utils import update_ema, compute_sample_weights, select_interesting_sample, safe_check
from src.utils import get_lags_for_freq, extract, meta_pretrain, animate_diffusion_evolution,Figure_3_plot_diffusion, Figure_2_plot_pretrain, compare_encoder_modes
from torch.distributions import Dirichlet, kl_divergence
from typing import Optional

from src.utils.metrics import RSE, CORR, MAE, MSE, RMSE, MAPE, MSPE
import math

def kl_divergence_mixture(chosen_mu, chosen_log_var, pi, eps=1e-32):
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

class ExpDynamight(god_dynamight):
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
        diffusion_mode="traditional",
        joint_finetune_mode=False,
        num_components=5,
        num_features=None,
        task_feat='S',
        inverse =False,
        encoder_type: str="mixture",
        encoder_kwargs: Optional[dict]=None,
        noise_observed: bool=True,
    ):
        super().__init__(
            backbone_parameters=backbone_parameters,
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
            init_skip=init_skip,
            pretrain_mode=pretrain_mode,
            diffusion_mode=diffusion_mode,
            joint_finetune_mode=joint_finetune_mode,
            num_components=num_components,
            num_features=num_features,
            encoder_type = encoder_type,
            encoder_kwargs = encoder_kwargs,
            noise_observed=noise_observed,
        )
        self.task_feat = task_feat
        self.inverse = inverse
        self.diffusion_mode = diffusion_mode
        print(f"Diffusion mode is: {self.diffusion_mode}")
        
    def _extract_features(self, batch):
        """重写特征提取方法，适配实验模式的数据结构"""
        # 实验模式下的数据结构是 (seq_x, seq_y, seq_x_mark, seq_y_mark)
        bx, by, bxm, bym = (b.float().to(self.device) for b in batch)
        feats = torch.cat([bxm, bym], dim=1) if bxm is not None else None
        #print("features.shape:", features.shape)
        return bx, by, bxm, bym, feats 

    def training_step(self, batch, batch_idx):
        bx, by, bxm, bym, feats = self._extract_features(batch)
        x = torch.cat([bx, by], dim=1)
        if self.pretrain_mode:
            #print('we are in pretrain mode')
            return self._pretrain_step(x, feats,batch_idx)
        if self.joint_finetune_mode:
            #print('we are in joint finetune mode')
            self.unfreeze_encoder_decoder()
            return self._finetune_step(x, feats, batch_idx)
        self.freeze_encoder_decoder()
        return self._diffusion_step(x, feats, batch_idx)

    def _pretrain_step(self, x, feats, batch_idx):
        B = x.size(0)
        t = torch.zeros(B, dtype=torch.long, device=self.device)
        x_masked = x.clone()
        if torch.rand(1).item() < self.mask_prob():
            x_masked[:, -self.prediction_length:, :] = 0
        # encode & reconstruct
        outputs = self.encoder(x_masked, t=t, features=feats)
        z, *enc = outputs
        mu, log_var = enc[-2], enc[-1]
        x_recon = self.decoder(z, feats)
        recon = F.mse_loss(x_recon, x)
        adv = self._adv_loss(x, x_recon, t)
        kl = self._kl_loss(enc, mu, log_var)
        loss = recon + self.adv_weight * adv + 0.8 * kl
        self._log_pretrain(recon, adv, kl)
        if self.current_epoch % 20  == 1 and batch_idx==0:
            #compare_encoder_modes(self, batch, self.save_dir, mask_prob=0.3,  device=device)
            t=torch.zeros(x.shape[0], device=next(self.encoder.parameters()).device, dtype=torch.long)
            #meta_pretrain(self, x, x_recon,recon_loss , batch, batch_idx, t, features=features)
            Figure_2_plot_pretrain(self, x, x_recon, features=feats)
        return loss

    def _log_pretrain(self, recon, adv, kl):
        self.log("ae_recon_loss", recon)
        self.log("ae_adv_loss", adv)
        self.log("ae_kl_loss", kl)

    def _adv_loss(self, real, fake, t):
        eps = 1e-10
        real_logits, D_real = self.discriminator(real, t)
        fake_logits, D_fake = self.discriminator(fake.detach(), t)
        return -torch.mean(torch.log(D_real.clamp(min=eps)) + torch.log((1 - D_fake).clamp(min=eps)))

    def _kl_loss(self, enc, mu, log_var):
        if self.regularization == 'kl':
            if self.encoder_type == 'gaussian':
                return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / mu.size(0)
            pi, mu_all, log_var_all, comp_idx = enc
            chosen_mu = torch.gather(mu_all, 1, comp_idx)
            chosen_lv = torch.gather(log_var_all, 1, comp_idx)
            return kl_divergence_mixture(chosen_mu, chosen_lv, pi)
        return torch.tensor(0.0, device=self.device)


    def _diffusion_step(self, x: torch.Tensor, feats: Optional[torch.Tensor], batch_idx: int) -> torch.Tensor:
        B = x.size(0)
        t0 = torch.zeros(B, dtype=torch.long, device=self.device)
        # mask for no_latent & traditional modes
        mask = torch.zeros_like(x)
        mask[:, :-self.prediction_length, :] = 1.0
        if self.diffusion_mode == "no_latent":
            # mask future and apply step
            loss = self.step(x, torch.randint(0, self.timesteps, (B,), device=self.device), feats, loss_mask=(1-mask))

        elif self.diffusion_mode == "traditional":
            # partial encode context only
            #print('we are in traditional mode')
            x_ctx = x * mask
            z_start, *_ = self.encoder(x_ctx, t0, features=feats)
            z_true, *_  = self.encoder(x,    t0, features=feats)
            loss, _, _, stats = self.p_losses_traditional_v2(
                z_start,
                torch.randint(0, self.timesteps, (B,), device=self.device),
                z_true,
                feats,
                x_true=x[:, -self.prediction_length:, :]
            )
            self.log_dict(stats, on_step=True, prog_bar=False)

        elif self.diffusion_mode == "autoregressive":
            #print('we are in autoregressive mode')
            loss = self._autoregressive_step(x * mask, feats, batch_idx)

        elif self.diffusion_mode == "no_latent_auto":
            # iterative p_sample
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                mask_obs = torch.zeros_like(x)
                mask_obs[:, :-self.prediction_length, :] = 1.0
                if not self.noise_observed:
                    seq = mask_obs * x + (1-mask_obs) * seq
                seq = self.p_sample(seq, torch.full((B,), i, device=self.device, dtype=torch.long), i, feats)
            pred = seq[:, -self.prediction_length:]
            true = x[:, -self.prediction_length:,:]
            loss = F.mse_loss(pred, true) + F.l1_loss(pred, true)

        else:
            raise ValueError(f"Unknown diffusion mode: {self.diffusion_mode}")

        self.log("diffusion_loss", loss, prog_bar=True)
        return loss

    def step(self, x, t, features, loss_mask):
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
    
    
    def p_losses(
        self,
        x_start,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
    ):
        noise = noise if noise is not None else torch.randn_like(x_start, device=x_start.device)
        x_noisy = self.q_sample(z_start=x_start, t=t, noise=noise)
        predicted_noise = self.denoiser(x_noisy, t, features)
        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise, reduction=reduction
            )
        else:
            raise NotImplementedError()

        return loss, x_noisy, predicted_noise


    def _finetune_step(self, x, feats, batch_idx):
        # 1) pull apart your batch
        device = x.device
        B = x.size(0)

        # 2) optionally mask your future, as before
        mask_prob = self.mask_prob()
        if torch.rand(()) < mask_prob:
            x[:, -self.prediction_length:, :] = 0

        # 3) encode at t=0
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        if self.encoder_type == "gaussian":
            z0, mu, log_var = self.encoder(x, t=t0, features=feats)
            comp_idx = pi = None
        else:
            z0, pi, mu, log_var, comp_idx = self.encoder(x, t=t0, features=feats)

        # 4) one‐step diffusion
        t = torch.randint(0, self.timesteps, (B,), device=device)
        z_masked = z0.clone()
        # fill masked region with last context step
        last_ctx = z_masked[:, self.context_length-1:self.context_length, :]
        z_masked[:, -self.prediction_length:, :] = last_ctx

        # predict noise & denoise
        noise_pred = self.denoiser(z_masked, t, feats)
        α  = extract(self.sqrt_recip_alphas,        t, z0.shape)
        β  = extract(self.betas,                    t, z0.shape)
        γ  = extract(self.sqrt_one_minus_alphas_cumprod, t, z0.shape)
        z_denoised = α * (z_masked - β * noise_pred) / γ

        # 5) decode back
        x_recon = self.decoder(z_denoised, feats)

        # 6) compute all the pieces of your joint loss
        recon_loss = F.l1_loss(x_recon, x, reduction="mean")
        D_real_logits, D_real = self.discriminator(x, t)
        D_fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real.clamp(min=1e-8)) +
                               torch.log((1 - D_fake).clamp(min=1e-8)))
        if self.regularization == "kl":
            if self.encoder_type == "gaussian":
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / B
            else:
                chosen_mu   = torch.gather(mu,      1, comp_idx)
                chosen_lv   = torch.gather(log_var, 1, comp_idx)
                kl_loss     = kl_divergence_mixture(chosen_mu, chosen_lv, pi)
        else:
            kl_loss = torch.zeros((), device=device)

        diff_loss = F.mse_loss(z_denoised, z0, reduction="mean")

        total_loss = (recon_loss
                      + self.adv_weight * adv_loss
                      + self.kl_weight  * kl_loss
                      + self.diff_weight* diff_loss)

        # 7) log everything at once
        self.log_dict({
            "finetune_recon": recon_loss,
            "finetune_adv":   adv_loss,
            "finetune_kl":    kl_loss,
            "finetune_diff":  diff_loss,
            "finetune_loss": total_loss
        }, on_step=True, on_epoch=True, prog_bar=True)

        return total_loss

    def p_losses_traditional_v2(
        self,
        z_start: torch.Tensor,      # [B, T, C], clean latent (context ∥ future)
        t: torch.Tensor,            # [B], timestep(s)
        z_true: torch.Tensor,       # [B, T, C], “ground-truth” latent from full sequence
        features: torch.Tensor,     # [B, T, F]
        x_true: torch.Tensor = None,           # [B, T, C] or [B, T, D] true data for reconstruction
        **kwargs ):
        """
        Single-step guided diffusion loss on the *future* region, plus
        (1) a KL penalty D_KL[q(z_future|.) || N(0,I)]
        (2) an optional reconstruction loss in data space via x_true.
        """

        L = self.context_length
        mask = torch.arange(z_start.size(1), device=z_start.device)[:, None] >= L
        mask = mask.unsqueeze(-1).float()

        noise = torch.randn_like(z_start)
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=noise)
        pred = self.denoiser(z_noisy, t, features)

        print('pred',pred.shape)
        print('z_noisy',z_noisy.shape)
        dsm = F.mse_loss(pred * mask, noise * mask, reduction='mean')

        alpha = extract(self.sqrt_recip_alphas, t, z_noisy.shape)
        beta  = extract(self.betas, t, z_noisy.shape)
        one_m  = extract(self.sqrt_one_minus_alphas_cumprod, t, z_noisy.shape)
        z_denoised = alpha * (z_noisy - beta * pred) / one_m
        # 5) DSM (denoising score matching) loss on noise (future only)
        # 6) latent‐space reconstruction: force z_denoised→z_true on future only
        rec_latent = F.mse_loss((z_denoised - z_true)*mask, torch.zeros_like(z_start), reduction='mean')
        mu_f = z_true.mean(dim=1, keepdim=True)  # or pass mu/log_var in as args
        logv = ( (z_true - mu_f)**2 ).mean(dim=1).log()  # crude estimate
        # standard formula D_KL(N(mu,σ²)‖N(0,1))
        kl = 0.5 * torch.mean(mu_f**2 + torch.exp(logv) - 1 - logv, dim=[1,2])
        kl = kl.mean()  # scalar
        # 8) data‐space reconstruction (optional)
        rec_data = torch.tensor(0., device=z_start.device)
        if x_true is not None:
            # decode only the future portion of z_denoised
            rec_pred = self.decoder(z_denoised, features)[:, L:]
            rec_data = F.mse_loss(rec_pred, x_true, reduction="mean")
        self.guidance_scale = 0.6
        # 9) total
        total = dsm + self.guidance_scale * rec_latent + kwargs.get('kl_weight',0)*0 + kwargs.get('rec_weight',1)*rec_data

        return total, z_denoised, z_noisy, {'dsm': dsm, 'rec_latent': rec_latent, 'kl': kl, 'rec_data': rec_data}
        
    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.zeros_like(x)
        m[:, :-self.prediction_length] = 1
        return m
    
    def validation_step(self, batch, batch_idx):
        bx, by, x_marks, y_marks, feats = self._extract_features(batch)
        x = torch.concat([bx,torch.zeros_like(by)],dim=1)
        
        if getattr(self, "joint_finetune_mode", False):
            fin_loss = self._finetune_step(x,feats, batch_idx)
            self.log("val_finetune_loss", fin_loss, prog_bar=True)
            return {"val_finetune_loss": fin_loss}
        
        if self.pretrain_mode:
            loss = self._pretrain_step(x, feats, batch_idx)
            self.log("val_pretrain_loss", loss)
            return {"val_pretrain_loss": loss}

        # Diffusion-mode validation
        if self.diffusion_mode == "no_latent_auto":
            # mirror training no_latent_auto
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                mask_obs = self._mask(x)
                if not self.noise_observed:
                    seq = mask_obs * x + (1-mask_obs) * seq
                seq = self.p_sample(seq,
                    torch.full((x.size(0),), i, device=self.device, dtype=torch.long), i, feats)
            preds = seq[:, -self.prediction_length:]

        elif self.diffusion_mode == "traditional":
            # one-step evaluation
            B = x.size(0)
            t0 = torch.zeros(B, dtype=torch.long, device=self.device)
            t = torch.randint(0, self.timesteps, (B,), device=self.device)
            z_start, *_ = self.encoder(self._mask(x)*x, t0, features=feats)
            z_true, *_  = self.encoder(x, t0, features=feats)
            loss_tr, z_dn, _, stats = self.p_losses_traditional_v2(
                z_start, t, z_true, feats,
                x_true=x[:, -self.prediction_length:]
            )
            self.log_dict({f"val_{k}":v for k,v in stats.items()})
            preds = self.decoder(z_dn, feats)[:, -self.prediction_length:]

        elif self.diffusion_mode == "autoregressive":
            mask = torch.zeros_like(x)
            mask[:, :-self.prediction_length, :] = 1.0
            val_loss = self._autoregressive_step(x * mask, feats, batch_idx)
            # if you want to track full-sequence metrics (MAE/MSE) you can
            # run an AR *inference* here and then compare to x[:,T:]:
            preds = self.ar_inference(x, feats)
            true  = x[:, self.context_length:, :]
            metrics = {
            'val_mae': MAE(preds, true),
            'val_mse': MSE(preds, true),
            'val_rmse': RMSE(preds, true),
            'val_rse': RSE(preds, true),
            #'val_corr': CORR(preds, true),
            'val_mape': MAPE(preds, true),
            'val_mspe': MSPE(preds, true),
            }
            for name, val in metrics.items():
                self.log(name, val, prog_bar=True)
            return {"val_loss": val_loss, "val_mae": mae, "val_mse": mse}

        else:  # no_latent
            B = x.size(0)
            t = torch.randint(0, self.timesteps, (B,), device=self.device)
            loss = self.step(x, t, feats, loss_mask=(1-self._mask(x)))
            self.log("val_elbo", loss)
            # for metrics, mask-future and decode
            z = self.encoder(self._mask(x)*x, torch.zeros(B, dtype=torch.long, device=self.device), features=feats)[0]
            full_pred = self.decoder(z, feats)
            preds = full_pred[:, -self.prediction_length:]
        true = by.detach().cpu().numpy()
        preds = preds.detach().cpu().numpy()

        # compute metrics
        mse = F.mse_loss(preds, by)
        mae = F.l1_loss(preds, by)
        self.log_dict({"val_mse": mse, "val_mae": mae})
        # compute metrics
        metrics = {
            'val_mae': MAE(preds, true),
            'val_mse': MSE(preds, true),
            'val_rmse': RMSE(preds, true),
            'val_rse': RSE(preds, true),
            #'val_corr': CORR(preds, true),
            'val_mape': MAPE(preds, true),
            'val_mspe': MSPE(preds, true),
        }
        for name, val in metrics.items():
            self.log(name, val, prog_bar=True)
        return metrics


    def _autoregressive_step(
        self,
        x: torch.Tensor,                  # [B, T+S, D]
        feats: Optional[torch.Tensor],    # [B, T+S, F] or None
        batch_idx: int,
    ) -> torch.Tensor:
        """
        One forward+loss computation for AR diffusion over K chunks.
        """
        B, Ltot, D = x.shape
        T = self.context_length
        S = self.prediction_length
        K = self.timesteps
        device = x.device

        # how many future tokens per chunk (last chunk may be smaller)
        chunk_len = math.ceil(S / K)

        # buffer for latent states: first T come from context encoding,
        # the rest we will fill chunk by chunk
        z_buf = torch.zeros(B, T + S, D, device=device)

        # 1) encode the context portion at t=0
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        z0 = self.encoder(
            x[:, :T, :], t0,
            features=(feats[:, :T, :] if feats is not None else None)
        )[0]
        z_buf[:, :T, :] = z0

        total_loss = 0.0

        # 2) iterate over chunks
        for k in range(K):
            # choose a diffusion time for this chunk: decreasing from K−1→0
            t_k = torch.full((B,), K-1-k, dtype=torch.long, device=device)

            # slice out the next future chunk in the latent buffer
            start = k * chunk_len
            end   = min(start + T, T + k*chunk_len)   # sliding window of length T
            window = z_buf[:, start : start + T, :]
            feat_win = feats[:, start : start + T, :] if feats is not None else None
            feat_chunk = feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :]  # [B, L, F]
            remaining = self.prediction_length - start
            Lk = min(chunk_len, max(0, remaining))
            if Lk == 0:
                continue   # skip this iteration
            # *forward* diffusion: sample noise and build noisy target chunk
            # here we assume you have alpha_cumprod and a helper `q_sample`
            target = x[:, T + k*chunk_len : T + (k+1)*chunk_len, :]
            noise  = torch.randn_like(target)
            
            noisy  = self.q_sample(target, t_k, noise)

            # model predicts noise conditioned on context window + noisy chunk
            # we concatenate window and noisy chunk in latent space:
            # print('noisy,',noisy.shape)
            # print('feat_chunk',feat_chunk.shape)
            
            inp = torch.cat([window, self.encoder(noisy, t_k, features=feat_chunk)[0]], dim=1)
            feat_concat = torch.cat([feat_win, feat_chunk], dim=1)  # [B, T+L, F]

            eps_pred = self.denoiser(inp, t_k, feat_concat)
            # slice off the predicted noise for steps T…T+L
            eps_chunk = eps_pred[:, -chunk_len:, :]   # [B, L, D]

            # 3) compute MSE between true noise and predicted noise
            total_loss += F.mse_loss(eps_chunk, noise)
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape )
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape )
            betas_t = extract(self.betas, t_k, noise.shape)

            # 4) “write back” the denoised chunk into the buffer for next steps
            # denoised = (noisy - torch.sqrt(1 - self.alphas_cumprod[t_k].view(-1,1,1)) * eps_pred)\
            #            / torch.sqrt(self.alphas_cumprod[t_k].view(-1,1,1))
            # print('noisy',noisy.shape)
            # print('eps_pred',eps_pred.shape)
            denoised = sqrt_recip_alphas_t * (noisy - betas_t * eps_chunk / sqrt_one_minus_alphas_cumprod_t)
            
            z_buf[:, T + k*chunk_len : T + (k+1)*chunk_len, :] = self.encoder(
                denoised, t0, features=(feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :] if feats is not None else None)
            )[0]

        # average loss over all K chunks
        return total_loss / K


    def ar_inference(self, context, feats):
        """
        Simple autoregressive inference: generate S time‐steps in chunks of size `chunk_len`.
        """
        B, T, D = context.shape
        S = self.prediction_length
        K = self.timesteps
        chunk_len = math.ceil(S / K)
        device = context.device

        # encode context to latent buffer
        z_buf = torch.zeros(B, T+S, D, device=device)
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        z0 = self.encoder(context, t0, features=feats)[0]
        z_buf[:, :T, :] = z0

        # 2) reverse‐diffuse chunk by chunk
        for k in range(K):
            Lk = min(chunk_len, S - k * chunk_len)
            if Lk <= 0:
                break

            # starting noise for this chunk
            z_chunk = torch.randn(B, Lk, D, device=device)

            # progressively denoise from timestep t_k down to 0
            t_k = K - 1 - k
            for tau in reversed(range(t_k + 1)):
                t_cur = torch.full((B,), tau, device=device, dtype=torch.long)

                # assemble the DDPM input:
                window     = z_buf[:, k*chunk_len : k*chunk_len + T, :]             # [B, T, D]
                noisy_chunk= z_chunk                                                 # [B, Lk, D]
                inp        = torch.cat([window, noisy_chunk], dim=1)                 # [B, T+Lk, D]

                # slice your features to exactly the same length
                feat_win   = feats[:, k*chunk_len : k*chunk_len + T, :]             # [B, T, F]
                feat_chunk = feats[:, T + k*chunk_len : T + k*chunk_len + Lk, :]    # [B, Lk, F]
                feat_inp   = torch.cat([feat_win, feat_chunk], dim=1)               # [B, T+Lk, F]

                # predict the noise
                eps = self.denoiser(inp, t_cur, feat_inp)                           # [B, T+Lk, D]

                # compute the DDPM step for the **last Lk** positions
                alpha = extract(self.alphas,                  t_cur, z_chunk.shape)  # [B, Lk, D]
                sigma = torch.sqrt(1 - extract(self.alphas_cumprod, t_cur, z_chunk.shape))
                pred_noise = eps[:, -Lk:, :]                                        # [B, Lk, D]
                z_chunk = (z_chunk - sigma * pred_noise) / torch.sqrt(alpha)

            # write back the denoised chunk
            z_buf[:, T + k*chunk_len : T + k*chunk_len + Lk, :] = z_chunk

        # 3) decode the **entire** latent buffer and return only the future
        full_latents = z_buf[:, : T + S, :]
        full_out = self.decoder(full_latents, feats)   # [B, T+S, D]
        return full_out[:, T:, :]
    
    def test_step(self, batch, batch_idx):
        """
        Compute and log evaluation metrics for all modes.
        """
        bx, by,_,_, feats = self._extract_features(batch)
        x = torch.cat([bx, torch.zeros_like(by)], dim=1)
        B = x.size(0)

        # Generate predictions depending on mode
        if self.pretrain_mode:
            # autoencoder reconstructs full sequence
            t0 = torch.zeros(B, dtype=torch.long, device=self.device)
            z, *_ = self.encoder(x, t=t0, features=feats)
            preds = self.decoder(z, feats)
            true = x
        elif self.joint_finetune_mode:
            # use joint reconstruction
            output = self._finetune_step(x, feats, batch_idx)
            # no direct preds available, skip metrics
            return output
        else:
            # diffusion modes: mask then decode
            mask = torch.zeros_like(x)
            mask[:, :-self.prediction_length, :] = 1
            t0 = torch.zeros(B, dtype=torch.long, device=self.device)
            z, *_ = self.encoder(x * mask, t=t0, features=feats)
            preds_full = self.decoder(z, feats)
            preds = preds_full[:, -self.prediction_length:]
            true = by


        # compute metrics in torch
        mae  = F.l1_loss(preds, true, reduction="mean")
        mse  = F.mse_loss(preds, true, reduction="mean")
        rmse = torch.sqrt(mse)
        mape = torch.mean(torch.abs((true - preds) / (true + 1e-8)))

        # log per‐batch
        self.log("test/mae",  mae,  prog_bar=True)
        self.log("test/mse",  mse)
        self.log("test/rmse", rmse)
        self.log("test/mape", mape)

        # return a dict of **Tensors**
        return {"test_mae": mae, "test_mse": mse, "test_rmse": rmse, "test_mape": mape}

    # def joint_training_step(self, batch, batch_idx):
    #     #print('we are in joint training step')
    #     # 1. VAE encode
    #     bx, by, bxm, bym, features = self._extract_features_features(batch)
        
    #     x = torch.cat([bx, by], dim=1)
    #     B = x.shape[0]
    #     x_unmasked = x.clone()
    #     device = x.device
    #     t_zero = torch.zeros(x.size(0), device=device, dtype=torch.long)

    #     # Optionally mask future inputs as in pretrain
    #     mask_prob = self.mask_prob()
    #     if torch.rand(1).item() < mask_prob:
    #         x[:, -self.prediction_length:, :] = torch.zeros_like(x[:, -self.prediction_length:, :])

    #     # Encode to latent z
    #     if self.encoder_type== 'gaussian':
    #         z_start, mu, log_var = self.encoder(x, t=t_zero, features=features)
    #         comp_idx = None; pi = None
    #     else:
    #         z_start, pi, mu, log_var, comp_idx = self.encoder(x, t=t_zero, features=features)

    #     # 2. Apply diffusion to masked latent
    #     # sample random timestep for diffusion
    #     t = torch.randint(0, self.timesteps, (x.size(0),), device=device)
    #     # mask latent forecast region
    #     z_masked = z_start.clone()
    #     last_context = z_masked[:, self.context_length-1:self.context_length, :]
    #     z_masked[:, -self.prediction_length:, :] = torch.zeros_like(z_masked[:, -self.prediction_length:, :]) + last_context
    #     # get noise prediction
    #     noise_pred = self.denoiser(z_masked, t, features)
    #     # denoise one step
    #     sqrt_recip_alphas = extract(self.sqrt_recip_alphas, t, z_start.shape)
    #     betas = extract(self.betas, t, z_start.shape)
    #     sqrt_one_minus_acp = extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape)
    #     z_denoised = sqrt_recip_alphas * (z_masked - betas * noise_pred) / sqrt_one_minus_acp

    #     # 3. Decode denoised latent back to sample space
    #     x_recon = self.decoder(z_denoised, features)

    #     # 4. Compute losses
    #     # reconstruction on final decoded
    #     recon_loss = torch.nn.functional.l1_loss(x_recon, x_unmasked, reduction='mean')
    #     # adversarial
    #     eps = 1e-22
    #     real_logits, D_real = self.discriminator(x_unmasked, t)
    #     fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
    #     adv_loss = -torch.mean(torch.log(D_real.clamp(min=eps)) + torch.log((1 - D_fake).clamp(min=eps)))
    #     # KL
    #     if self.regularization == 'kl':
    #         if self.encoder_type== 'gaussian':
    #             kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    #         else:
    #             chosen_mu = torch.gather(mu, 1, comp_idx)
    #             chosen_lv = torch.gather(log_var, 1, comp_idx)
    #             kl_loss = kl_divergence_mixture(chosen_mu, chosen_lv, pi)
    #     else:
    #         kl_loss = torch.tensor(0., device=device)
    #     # diffusion consistency (optional)
    #     diff_loss = torch.nn.functional.mse_loss(z_denoised, z_start, reduction='mean')

    #     # weighted sum
    #     total_loss = (
    #         recon_loss
    #         + self.adv_weight * adv_loss
    #         + self.kl_weight * kl_loss
    #         + self.diff_weight * diff_loss
    #     )

    #     # log metrics
    #     self.log_dict({
    #         'joint_recon': recon_loss,
    #         'joint_adv': adv_loss,
    #         'joint_kl': kl_loss,
    #         'joint_diff': diff_loss,
    #         'finetune_loss': total_loss
    #     }, on_step=True, on_epoch=True)

    #     return {"loss": total_loss, "finetune_loss": total_loss}



    def test_epoch_end(self, outputs):
        if not outputs: return
        # stack them; now they’re all Tensors
        avg = { k: torch.stack([o[k] for o in outputs]).mean() 
                for k in outputs[0].keys() }
        self.log_dict({ f"test/{k}_avg": v for k,v in avg.items() }, prog_bar=True)


    def validation_epoch_end(self, outputs):
        """
        Log the average of each validation metric separately.
        """
        if not outputs:
            return
        metrics = outputs[0].keys()
        for key in metrics:
            values = torch.stack([out[key] for out in outputs])
            self.log(f"{key}_avg", values.mean(), prog_bar=True)
