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
from src.exp.diff_validation import no_latent_vali, traditional_vali, autoregressive_vali

def kl_divergence_mixture(chosen_mu, chosen_log_var, pi, eps=1e-32):
    """
    chosen_mu, chosen_log_var: [B, T, latent_dim]，对应选中组件的参数
    pi: [B, T, num_components]，混合权重
    计算：
      KL = KL( q(z|x)_{chosen} || N(0,I) ) + KL( pi(x) || Uniform )
    对于每个时间步，分别计算 KL，然后对 batch 和时间平均
    """
    # 对于每个时间步，计算高斯 KL：对隐变量维度求和
    log_var = torch.clamp(chosen_log_var, min=-10.0, max=10.0)
    kl_gaussian = -0.5 * torch.sum( 1 + log_var - chosen_mu.pow(2) - torch.exp(log_var), dim=-1).squeeze(-1)  # 形状 [B, T, 1]
    # 混合权重与均匀分布的 KL：对最后一个维度（组件维度）求和
    K = pi.shape[-1]
    kl_pi = torch.sum(pi * torch.log(pi * K + eps), dim=-1)  # 形状 [B, T]
    kl = torch.mean(kl_gaussian + kl_pi)    # 将两部分相加，然后对 batch 和时间维度取平均
    return kl

import copy

class EMA:
    def __init__(self, beta):
        self.beta = beta
        self.step = 0
    
    def update_average(self, old, new):
        return self.beta * old + (1-self.beta) * new
    
    def update_model_average(self, ema_model, model):
        for current_param, ema_param in zip(model.parameters(), ema_model.parameters()):
            old_weight, new_weight = ema_param.data, current_param.data
            ema_param.data = self.update_average(old_weight, new_weight)
    
    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())
    
    def step_ema(self, ema_model, model, step_start_ema = 2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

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
        self.ema = EMA(beta=0.995)
        #self.ema_denoiser = copy.deepcopy(self.denoiser).eval()
        # for p in self.ema_denoiser.parameters():
        #     p.requires_grad_(False)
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
        if self.use_features:
            feats = feats.unsqueeze(1).expand(-1, x.size(2), -1, -1).reshape(x.size(0) * x.size(2), feats.shape[1], feats.shape[2])
        x = x.permute(0, 2, 1).reshape(x.size(0) * x.size(2), x.size(1), 1)
        # print('x.shape',x.shape)
        # print('feats.shape',feats.shape)
        B = x.size(0)        
        x_masked = x.clone()
        #if torch.rand(1).item() < self.mask_prob():
        x_masked[:, -self.prediction_length:, :] = torch.randn_like(x[:, -self.prediction_length:, :])
        t0 = torch.full((B,),self.timesteps - 1, dtype=torch.long,device=self.device)
        tk = torch.zeros(B, dtype=torch.long, device=self.device)
        # encode & reconstruct
        outputs_0 = self.encoder(x, t=t0, features=feats)
        z_0, *enc_0 = outputs_0
        outputs_k = self.encoder(x_masked, t=tk, features=feats)
        z_k, *enc_k = outputs_k
        mu_0, log_var_0 = enc_0[-2], enc_0[-1]
        mu_k, log_var_k = enc_k[-2], enc_k[-1]
        x_recon_0 = self.decoder(z_0, feats)
        x_recon_k = self.decoder(z_k, feats)
        recon = F.mse_loss(x_recon_0, x) + F.mse_loss(x_recon_k, x) 
        adv = self._adv_loss(x, x_recon_0, t0)
        kl = self._kl_loss(enc_k, mu_k, log_var_k)
        loss = recon + self.adv_weight * adv + 0.8 * kl
        self._log_pretrain(recon, adv, kl)
        if self.current_epoch % 2  == 1 and batch_idx==0:
            #compare_encoder_modes(self, batch, self.save_dir, mask_prob=0.3,  device=device)
            #meta_pretrain(self, x, x_recon,recon_loss , batch, batch_idx, t, features=features)
            Figure_2_plot_pretrain(self, x, x_recon_k, features=feats)
        return loss

    def _log_pretrain(self, recon, adv, kl):
        self.log("ae_recon_loss", recon)
        self.log("ae_adv_loss", adv)
        self.log("ae_kl_loss", kl)

    def _adv_loss(self, real, fake, t):
        eps = 1e-15
        real_logits, D_real = self.discriminator(real, t)
        tf = torch.zeros_like(t, device=self.device)
        fake_logits, D_fake = self.discriminator(fake.detach(), tf)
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
        #print('x.shape',x.shape)
        if self.use_features:
            feats = feats.unsqueeze(1).expand(-1, x.size(2), -1, -1).reshape(x.size(0) * x.size(2), feats.shape[1], feats.shape[2])
        x = x.permute(0, 2, 1).reshape(x.size(0) * x.size(2), x.size(1), 1)
        B = x.size(0)
        t0 = torch.zeros(B, dtype=torch.long, device=self.device)
        # mask for no_latent & traditional modes
        mask = torch.zeros_like(x)
        mask[:, :-self.prediction_length, :] = 1.0
        if self.diffusion_mode == "no_latent":
            loss = self.step(x, torch.randint(0, self.timesteps, (B,), device=self.device), feats, loss_mask=(1-mask))

        elif self.diffusion_mode == "traditional" or self.diffusion_mode == "reconstruction":
            loss, _, _, stats = self.cond_step(x , feats, batch_idx)
            self.log_dict(stats, on_step=True, prog_bar=False)

        elif self.diffusion_mode == "autoregressive":
            #print('we are in autoregressive mode')
            loss = self._ar_step(x , feats, batch_idx)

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
            x_0 = x.clone()            
            x_0[:, -self.prediction_length:,:] = 0

            B, Ltot, D = x.shape
            T = self.context_length
            S = self.prediction_length
            K = self.timesteps
            device = x.device
            # how many future tokens per chunk (last chunk may be smaller)
            chunk_len = math.ceil(S / K)
            t0 = torch.zeros(B, dtype=torch.long, device=device)
            total_loss = 0.0
            # 2) iterate over chunks
            for k in range(K):
                # choose a diffusion time for this chunk: decreasing from K−1→0
                t_k = torch.full((B,), K-1-k, dtype=torch.long, device=device)
                start = k * chunk_len
                window = x_0[:, start : start + T, :]
                feat_win = feats[:, start : start + T, :] if feats is not None else None
                feat_chunk = feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :]  # [B, L, F]
                remaining = self.prediction_length - start
                Lk = min(chunk_len, max(0, remaining))
                if Lk == 0:
                    continue   # skip this iteration
                target = x[:, T + k*chunk_len : T + (k+1)*chunk_len, :]
                noise  = torch.randn_like(target)
                noisy  = self.q_sample(target, t_k, noise)
                eps_pred = self.denoiser(noisy, t_k, features=feat_chunk)
                # slice off the predicted noise for steps T…T+L
                eps_chunk = eps_pred[:, -chunk_len:, :]   # [B, L, D]

                total_loss += F.mse_loss(eps_chunk, noise)
                sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape )
                sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape )
                betas_t = extract(self.betas, t_k, noise.shape)
                denoised = sqrt_recip_alphas_t * (noisy - betas_t * eps_chunk / sqrt_one_minus_alphas_cumprod_t)
                x_0[:, T + k*chunk_len : T + (k+1)*chunk_len, :] = self.denoiser(denoised, t0, features=(feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :] if feats is not None else None))[0]
            # average loss over all K chunks
            loss= total_loss / K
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
        z_masked[:, -self.prediction_length:, :] = 0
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


    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_idx,
        optimizer_closure,
        on_tpu=False,
        using_native_amp=False,
        using_lbfgs=False,
    ):
        # 1) run the normal PL weight update
        optimizer.step(closure=optimizer_closure)
        # 2) zero grads
        optimizer.zero_grad()
        # 3) push the new denoiser into the EMA copy
        if not self.pretrain_mode:
            self.ema.step_ema(self.ema_denoiser, self.denoiser)
        
    def cond_step(self,  x,features, batch_idx):
        """
        Single-step guided diffusion loss on the *future* region, plus
        (1) a KL penalty D_KL[q(z_future|.) || N(0,I)]
        (2) an optional reconstruction loss in data space via x_true.
        """
        B = x.size(0)
        mask = self._mask(x)
        loss_mask = 1 - mask
        x_ctx = x * mask
        t0 = torch.zeros(B, dtype=torch.long, device=self.device)
        #t = torch.full((B,),self.timesteps - 1, dtype=torch.long,device=self.device)
        t = torch.randint(0, self.timesteps, (B,), device=self.device)
        z_hat_0, *_ = self.encoder(x_ctx, t0, features=features)
        z_0, *_  = self.encoder(x,    t0, features=features)
        noise = torch.randn_like(z_hat_0)
        z_noisy = self.q_sample(z_start=z_hat_0, t=t, noise=noise)
        pred = self.denoiser(z_noisy, t, features)
        dsm = F.mse_loss(pred, noise, reduction='mean')

        alpha = extract(self.sqrt_recip_alphas, t, z_noisy.shape)
        beta  = extract(self.betas, t, z_noisy.shape)
        one_m  = extract(self.sqrt_one_minus_alphas_cumprod, t, z_noisy.shape)
        z_hat_denoised = alpha * (z_noisy - beta * pred) / one_m
        #rec_pred = self.decoder(z_denoised, features)
        #rec_data = F.mse_loss(rec_pred, x, reduction="mean")
        self.guidance_scale = 1e-3
        # 5) DSM (denoising score matching) loss on noise (future only)
        # 6) latent‐space reconstruction: force z_denoised→z_true on future only
        rec_latent = F.mse_loss(z_hat_denoised , z_0, reduction='mean')
        
        mu_f = z_hat_denoised.mean(dim=1, keepdim=True)  # or pass mu/log_var in as args
        logv = ( (z_hat_denoised - mu_f)**2 ).mean(dim=1).log()  # crude estimate
        # standard formula D_KL(N(mu,σ²)‖N(0,1))
        kl = 0.5 * torch.mean(mu_f**2 + torch.exp(logv) - 1 - logv, dim=[1,2])
        kl = kl.mean()  # scalar
        # 8) data‐space reconstruction (optional)

        # 9) total
        total = dsm + rec_latent*self.guidance_scale + 0.2*kl #* rec_latent + 

        return total, z_hat_denoised, z_noisy, {'dsm': dsm,  'rec_loss': rec_latent} #'rec_latent': rec_latent, 'kl': kl,
        
    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.zeros_like(x)
        m[:, :-self.prediction_length] = 1
        return m
    
    def validation_step(self, batch, batch_idx):
        bx, by, x_marks, y_marks, feats = self._extract_features(batch)
        x_in = torch.concat([bx,torch.zeros_like(by)],dim=1)
        B, T, C = x_in.shape
        x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
        if self.use_features:
            feats = torch.cat([x_marks, y_marks], dim=1)
            feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, feats.shape[1], feats.shape[2])
        else:
            feats = None
        if getattr(self, "joint_finetune_mode", False):
            fin_loss = self._finetune_step(x,feats, batch_idx)
            self.log("val_finetune_loss", fin_loss, prog_bar=True)
            return {"val_finetune_loss": fin_loss}
        
        if self.pretrain_mode:
            loss = self._pretrain_step(x, feats, batch_idx)
            self.log("val_pretrain_loss", loss)
            return {"val_pretrain_loss": loss}

        # Diffusion-mode validation
        if self.diffusion_mode == "no_latent":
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

            # preds = self.decoder(z_dn, feats)[:, -self.prediction_length:]
            # self.log_dict({f"val_{k}":v for k,v in stats.items()})
            preds = traditional_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
            # 4) compute all metrics in torch
            mae   = F.l1_loss(preds, true)
            mse   = F.mse_loss(preds, true)
            rmse  = torch.sqrt(mse)
            mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
            mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

            metrics = {
                "val_mae":  mae,
                "val_mse":  mse,
                "val_rmse": rmse,
                "val_mape": mape,
                "val_mspe": mspe,
            }

            # 5) log them all
            self.log_dict(metrics, on_epoch=True, prog_bar=True)
            return metrics
            # compute metrics
        elif self.diffusion_mode == "autoregressive":

            val_loss = self._ar_step(x, feats, batch_idx)
            preds = autoregressive_vali(self, x, feats)

            preds = preds[:, -self.prediction_length:, :]
            true  = by
            # print('preds',preds.shape)
            # print('by',by.shape)
            # 4) compute all metrics in torch
            mae   = F.l1_loss(preds, true)
            mse   = F.mse_loss(preds, true)
            rmse  = torch.sqrt(mse)
            mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
            mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

            metrics = {
                "val_mae":  mae,
                "val_mse":  mse,
                "val_rmse": rmse,
                "val_mape": mape,
                "val_mspe": mspe,
            }

            # 5) log them all
            self.log_dict(metrics, on_epoch=True, prog_bar=True)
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
            true  = by
            # 4) compute all metrics in torch
            mae   = F.l1_loss(preds, true)
            mse   = F.mse_loss(preds, true)
            rmse  = torch.sqrt(mse)
            mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
            mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

            metrics = {
                "val_mae":  mae,
                "val_mse":  mse,
                "val_rmse": rmse,
                "val_mape": mape,
                "val_mspe": mspe,
            }

            # 5) log them all
            self.log_dict(metrics, on_epoch=True, prog_bar=True)
            return metrics


    def _ar_step(
        self,
        x: torch.Tensor,                  # [B, T+S, D]
        feats: Optional[torch.Tensor],    # [B, T+S, F] or None
        batch_idx: int,
    ) -> torch.Tensor:
        """
        One forward+loss computation for AR diffusion over K chunks.
        """
        mask = torch.zeros_like(x)
        mask[:, :-self.prediction_length, :] = 1.0
        x_mask = x.clone()
        x_mask[:, -self.prediction_length:, :] = 0
        B, Ltot, D = x.shape
        T, S, K = self.context_length, self.prediction_length, self.timesteps
        device = x.device
        chunk_len = math.ceil(S / K)
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        total_loss = 0.0
        # 0) Initial buffer: context only (future all zero)
        xt = x.clone()
        xt[:, T:] = 0
        z_buf = self.encoder(xt, t0, features=feats)[0]  # [B, T+S, D]
        # 2) iterate over chunks
        for k in reversed(range(K)):
            t_k = torch.full((B,), K-k-1, dtype=torch.long, device=device)
            
            pos = T + k*chunk_len
            # compute end‐of‐this‐trunk by clipping at the end of the future window
            end = min(T + S, pos + chunk_len)
            Lk  = end - pos
            # 1) mask *beyond* current chunk
            noise = torch.randn_like(x)
            x_noisy = self.q_sample(x, t_k, noise)
            x_k = x_noisy.clone()
            x_k[:, pos+Lk:] = 0
            z_k = self.encoder(x_k, t_k, features=feats)[0]
            eps_pred = self.denoiser(z_k, t_k, features=feats)
            eps_chunk = eps_pred[:, pos:pos+Lk, :]      # [B, Lk, D]
            noise_chunk = noise[:, pos:pos+Lk, :]       # same shape
            
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape )
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape )
            betas_t = extract(self.betas, t_k, noise.shape)
            z_denoised = sqrt_recip_alphas_t * (z_k - betas_t * eps_pred / sqrt_one_minus_alphas_cumprod_t)
            x_hat = self.decoder(z_denoised, feats)[:, pos:pos+Lk, :]  # [B, Lk, D]

            # 5) DSM loss on just this chunk
            total_loss = F.mse_loss(eps_chunk, noise_chunk) + F.mse_loss(x_hat, x[:, pos:pos+Lk, :])
            # z_buf[:, T + k*chunk_len : T + (k+1)*chunk_len, :] = self.encoder(
            #     denoised, t0, features=(feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :] if feats is not None else None)
            # )[0]

        # average loss over all K chunks
        return total_loss / K
    # def _ar_step(self, x: torch.Tensor, feats: Optional[torch.Tensor], batch_idx: int) -> torch.Tensor:
    #     B, Ltot, D = x.shape
    #     T, S, K   = self.context_length, self.prediction_length, self.timesteps
    #     device    = x.device

    #     # 1) chunk boundaries
    #     chunk_len = math.ceil(S / K)
    #     starts    = torch.tensor([T + k*chunk_len for k in range(K)], device=device)
    #     ends      = torch.clamp(starts + chunk_len, max=T+S)

    #     # 2) masks per chunk
    #     masks = torch.zeros(K, Ltot, device=device)
    #     for i, (st, en) in enumerate(zip(starts, ends)):
    #         masks[i, :st] = 1.0

    #     # 3) expand once
    #     x_exp     = x.unsqueeze(1).expand(-1, K, -1, -1)      # [B, K, Ltot, D]
    #     noise_exp = torch.randn_like(x_exp)

    #     # 4) time indices
    #     t_chunk = torch.arange(K-1, -1, -1, device=device)    # [K]

    #     total_loss = 0.0
    #     # — pick a group size that keeps B*group_size small enough to fit —
    #     max_chunks_per_group = 8

    #     for start_chunk in range(0, K, max_chunks_per_group):
    #         end_chunk = min(K, start_chunk + max_chunks_per_group)
    #         grp_size  = end_chunk - start_chunk

    #         # flatten only this group: [B*grp_size, Ltot, D]
    #         x_flat     = x_exp[:, start_chunk:end_chunk].reshape(B*grp_size, Ltot, D)
    #         noise_flat = noise_exp[:, start_chunk:end_chunk].reshape(B*grp_size, Ltot, D)

    #         # timesteps for each of these B*grp_size
    #         t_flat = t_chunk[start_chunk:end_chunk].repeat_interleave(B)

    #         # mask & noise
    #         noisy = self.q_sample(x_flat, t_flat, noise_flat)
    #         mask_grp = masks[start_chunk:end_chunk]             # [grp_size, Ltot]
    #         mask_flat = mask_grp.unsqueeze(1).expand(-1, B, -1) \
    #                             .transpose(0,1)              # [B, grp_size, Ltot]
    #         mask_flat = mask_flat.reshape(B*grp_size, Ltot, 1)  # [B*grp_size, Ltot, 1]
    #         xk_flat = noisy * mask_flat

    #         # flatten feats if present
    #         feats_flat = None
    #         if feats is not None:
    #             feats_grp  = feats.unsqueeze(1) \
    #                             .expand(-1, K, -1, -1) \
    #                             [:, start_chunk:end_chunk]
    #             feats_flat = feats_grp.reshape(B*grp_size, Ltot, feats.shape[-1])

    #         # single pass for this group
    #         z_flat   = self.encoder(xk_flat,   t_flat, features=feats_flat)[0]
    #         eps_flat = self.denoiser(z_flat,   t_flat, features=feats_flat)

    #         # posterior-mean
    #         sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_flat, noisy.shape )
    #         sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_flat, noisy.shape )
    #         betas_t = extract(self.betas, t_flat, noisy.shape)
    #         z_den = sqrt_recip_alphas_t * (z_flat - betas_t * eps_flat / sqrt_one_minus_alphas_cumprod_t)                       # [B*K*D, Ltot, D_z]


    #         # decode
    #         xhat_flat = self.decoder(z_den, feats_flat)

    #         # un-flatten to [B, grp_size, Ltot, D]
    #         eps_u   = eps_flat.view(B, grp_size, Ltot, -1)
    #         noise_u = noise_flat.view(B, grp_size, Ltot, -1)
    #         xhat_u  = xhat_flat.view(B, grp_size, Ltot, D)
    #         x_u     = x_exp[:, start_chunk:end_chunk]           # [B, grp_size, Ltot, D]

    #         # accumulate chunkwise losses
    #         for local_i, global_i in enumerate(range(start_chunk, end_chunk)):
    #             st, en = starts[global_i], ends[global_i]
    #             total_loss += F.mse_loss(eps_u[:, local_i, st:en], noise_u[:, local_i, st:en])
    #             total_loss += F.mse_loss(xhat_u[:, local_i, st:en], x_u[:, local_i, st:en])

    #     return total_loss / K
    def test_step(self, batch, batch_idx):
        """
        Compute and log evaluation metrics for all modes.
        """
        bx, by,_,_, feats = self._extract_features(batch)
        x_in = torch.cat([bx, torch.zeros_like(by)], dim=1)
        B, T, C = x_in.shape
        x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
        if self.use_features:
            feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, feats.shape[1], feats.shape[2])
        else:
            feats = None
        by = by.permute(0, 2, 1).reshape(B * C, self.prediction_length, 1)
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
            return { 'test_finetune_loss': output }
        elif self.diffusion_mode == "no_latent":
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                mask_obs = self._mask(x)
                if not self.noise_observed:
                    seq = mask_obs * x + (1-mask_obs) * seq
                seq = self.p_sample(seq,
                    torch.full((x.size(0),), i, device=self.device, dtype=torch.long), i, feats)
            preds = seq[:, -self.prediction_length:, :]
            true = by
        elif self.diffusion_mode == "no_latent_auto":
            preds = autoregressive_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
        elif self.diffusion_mode == "traditional" or self.diffusion_mode == "reconstruction":
            preds = traditional_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
            # compute metrics
        elif self.diffusion_mode == "autoregressive":
            mask = torch.zeros_like(x)
            mask[:, :-self.prediction_length, :] = 1.0
            preds = autoregressive_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by

        # compute metrics in torch
        mae  = F.l1_loss(preds, true, reduction="mean")
        mse  = F.mse_loss(preds, true, reduction="mean")
        rmse = torch.sqrt(mse)
        mape = torch.mean(torch.abs((true - preds) / (true + 1e-8)))

        # log per‐batch
        self.log("test/mae",  mae,  prog_bar=True)
        self.log("test/mse",  mse,prog_bar=True)
        self.log("test/rmse", rmse)
        self.log("test/mape", mape)

        # return a dict of **Tensors**
        return {"test_mae": mae, "test_mse": mse, "test_rmse": rmse, "test_mape": mape}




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
