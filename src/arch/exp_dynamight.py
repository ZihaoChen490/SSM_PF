import torch
from src.arch.god_dynamight import god_dynamight, kl_divergence_mixture
from src.utils.tools import  extract
from typing import Optional

import math
from src.exp.diff_validation import no_latent_vali, cond_vali, ar_vali, no_latent_ar
import pytorch_lightning as pl
import torch.nn.functional as F
from src.utils.plot_utils import Figure_2_plot_pretrain, meta_pretrain, Figure_3_plot_diffusion
import random




import copy
def check_nan(name, tensor):
    torch.cuda.synchronize()  # Make sure CUDA has finished
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"[NaN/Inf Alert] {name} contains invalid values!")
        print(f"  max: {tensor.max().item()}, min: {tensor.min().item()}, mean: {tensor.mean().item()}")
        import pdb; pdb.set_trace()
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
        task_feat='M',
        inverse =False,
        encoder_type: str="mixture",
        encoder_kwargs: Optional[dict]=None,
        noise_observed: bool=True,
        use_warmup_padding: bool = False,
        warmup_padding_epochs: int = 3,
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
            encoder_type = encoder_type,
            encoder_kwargs = encoder_kwargs,
            noise_observed=noise_observed,
        )
        self.num_features = num_features
        self.num_channels = num_channels
        self.task_feat = task_feat
        self.inverse = inverse
        self.diffusion_mode = diffusion_mode
        print(f"Diffusion mode is: {self.diffusion_mode}")
        self.ema = EMA(beta=0.9999)
        self.ema_denoiser = copy.deepcopy(self.denoiser).eval()
        
        for p in self.ema_denoiser.parameters():
            p.requires_grad_(False)
        self.use_warmup_padding   = use_warmup_padding
        self._pad_epochs_left     = warmup_padding_epochs if use_warmup_padding else 0
        self._warmup_padding_epochs = warmup_padding_epochs


    def _extract_features(self, batch, mask: bool = False):
        bx, by, bxm, bym = (b.to(self.device) for b in batch)
        # 1) cast to model dtype
        model_dtype = next(self.parameters()).dtype
        bx = bx.to(model_dtype)
        by = by.to(model_dtype)
        # 2) if no extra “mask‐channel” features are needed, return early
        if not (self.use_features and bxm is not None):
            return bx, by, bxm, bym, None
        bxm = bxm.to(model_dtype)
        bym = bym.to(model_dtype)
        # 3) concatenate dynamic features along time
        #    base_feats shape = [B, T_ctx+T_pred, F_base]
        base_feats = torch.cat([bxm, bym], dim=1)
        B, T_ctx, _ = bxm.shape
        T_pred      = bym.shape[1]
        if mask:
            # context = 1, future = 0
            ctx_mask = torch.ones((B, T_ctx, 1), device=bx.device, dtype=model_dtype)
            ftr_mask = torch.zeros((B, T_pred, 1), device=bx.device, dtype=model_dtype)
            mask_feat = torch.cat([ctx_mask, ftr_mask], dim=1)
        else:
            T_total = T_ctx + T_pred
            mask_feat = torch.ones((B, T_total, 1), device=bx.device, dtype=model_dtype)
        # 4) append mask as an extra feature column if num_features == 5,
        #    otherwise leave base_feats as is
        if self.num_features == 4:
            feats = base_feats
        else:  # num_features == 5
            feats = torch.cat([base_feats, mask_feat], dim=2)
        return bx, by, bxm, bym, feats

    def training_step(self, batch, batch_idx):
        bx, by, bxm, bym, feats = self._extract_features(batch)
        x = torch.cat([bx, by], dim=1)
        if self.use_features:
            if self.num_channels == 1:
                feats = feats.unsqueeze(1).expand(-1, x.size(2), -1, -1).reshape(x.size(0) * x.size(2), feats.shape[1], feats.shape[2])
        if self.pretrain_mode:
            return self._pretrain_step(x, feats,batch_idx)
        if self.joint_finetune_mode:
            self.unfreeze_encoder_decoder()
            return self._finetune_step(x, feats, batch_idx)
        self.freeze_encoder_decoder()
        return self._diffusion_step(x, feats, batch_idx)


    def _pretrain_step(self, x, feats, batch_idx):
        if self.num_channels == 1:
            x = x.permute(0,2,1).reshape(x.size(0)*x.size(2), x.size(1), 1)
        B, L, _ = x.shape           # L = context + P
        # decide whether to pad or not
        P       = self.prediction_length
        do_padding = False #self.use_warmup_padding and (self._pad_epochs_left > 0)
        # if we’re _not_ in the 96→96 case, just do the old logic:
        if not do_padding:
            # — exactly your original pretrain, no extra pad —
            x_masked = x.clone()
            if torch.rand(1).item() < self.mask_prob():
                x_masked[:, -self.prediction_length:, :] = torch.zeros_like(x_masked[:, -self.prediction_length:, :])
                #feats shape is [B*L, L, F], last dim is the mask channel
                feats = feats.clone()
                feats[:, -P:, -1] = 0.0   # pad (future) steps → mask=0
            tk = torch.zeros(B,      dtype=torch.long, device=x.device)
            z_k, *enc_k = self.encoder(x_masked, t=tk, features=feats)
            check_nan("z_k", z_k)
            x_recon_k   = self.decoder(z_k,              feats)
            check_nan("x_recon_k", x_recon_k)
            recon = F.mse_loss(x_recon_k, x)
            adv   = self.adv_weight * self._adv_loss(x, x_recon_k, tk, feats)
            # warmup_epochs = 1000
            # alpha = min(0.05, self.current_epoch / warmup_epochs)
            mu_k, log_var_k = enc_k[-2], enc_k[-1]
            kl    = 0.8 * self._kl_loss(enc_k, mu_k, log_var_k)
            loss  = recon +  adv +  kl
            self._log_pretrain(recon, adv, kl)
            return loss
        # — otherwise, the 96→96 warm-up padded version —
        pad_x = torch.zeros(B, P, 1, device=x.device, dtype=x.dtype)
        x_masked = x.clone()
        if torch.rand(1).item() < self.mask_prob():
            x_masked[:, -P:, :] = torch.zeros_like(x_masked[:, -P:, :])
            feats = feats.clone()
            feats[:, -P:, -1] = 0.0   # pad (future) steps → mask=0
        x_padded        = torch.cat([x,         pad_x], dim=1)
        x_masked_padded = torch.cat([x_masked,  pad_x], dim=1)

        if self.use_features:
            pad_f       = torch.zeros(B, P, feats.size(-1), device=feats.device)
            feats_padded= torch.cat([feats, pad_f], dim=1)
        else:
            feats_padded= None
        model_dtype = next(self.encoder.parameters()).dtype
        input_dtype = x_masked.dtype
        #print(f"[DEBUG] encoder weight dtype: {model_dtype}, input tensor dtype: {input_dtype}")
        # or even assert to crash early
        assert input_dtype == model_dtype, (
            f"DType mismatch: encoder is {model_dtype} but input is {input_dtype}"
        )
        tk = torch.zeros(B, dtype=torch.long, device=x.device)
        # encode/decode on the padded sequences
        z_k, *enc_k    = self.encoder(x_masked_padded, t=tk, features=feats_padded)
        x_recon_k      = self.decoder(z_k,                feats_padded)

        start = L - P
        recon = F.mse_loss(
           x_recon_k[:, start:start+P],
           x_padded[:,    start:start+P]
        )

        adv   = self._adv_loss(x_padded, x_recon_k, tk, feats_padded)
        kl    = self._kl_loss(enc_k, *enc_k[-2:])

        loss  = recon + self.adv_weight * adv + 0.2 * kl
        self._log_pretrain(recon, adv, kl)
        return loss



    def _repulsion_loss(self, mu_k: torch.Tensor) -> torch.Tensor:
        """
        Encourage the K component means to stay well separated.
        mu_k: [B, T, K, D] tensor of Gaussian‐mixture means.
        Returns a scalar “repulsion” penalty.
        """
        # collapse batch+time dims → [N, K, D] where N = B*T
        B, T, K, D = mu_k.shape
        m = mu_k.view(B * T, K, D)       # [N, K, D]

        # average each component’s mean across N → [K, D]
        m_bar = m.mean(dim=0)            # [K, D]

        # pairwise squared distances between component means
        # diff[i,j,:] = m_bar[i,:] - m_bar[j,:]
        diff   = m_bar.unsqueeze(1) - m_bar.unsqueeze(0)  
        dist2  = (diff**2).sum(-1)        # [K, K]

        # zero‐out diagonal (ignore self‐distance)
        eye    = torch.eye(K, device=dist2.device)
        dist2  = dist2 + eye * 1e6

        # repulsion = mean(1 / dist^2)
        rep    = (1.0 / dist2).mean()
        return rep

    def _log_pretrain(self, recon, adv, kl):
        self.log("ae_recon_loss", recon)
        self.log("ae_adv_loss", adv)
        self.log("ae_kl_loss", kl)

    def _adv_loss(self, real, fake, t, feats):
        eps = 1e-8
        real_logits, D_real = self.discriminator(real, t, feats)
        fake_logits, D_fake = self.discriminator(fake.detach(), t, feats)
        D_real = D_real.clamp(min=eps, max=1.0 - eps)
        D_fake = D_fake.clamp(min=eps, max=1.0 - eps)
        loss = -(torch.log(D_real) +  torch.log(1.0 - D_fake)).mean()
        return loss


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
        if self.num_channels == 1:
            x = x.permute(0, 2, 1).reshape(x.size(0) * x.size(2), x.size(1), 1)
        B = x.size(0)
        t0 = torch.zeros(B, dtype=torch.long, device=self.device)
        # mask for no_latent & conditional modes

        if self.diffusion_mode == "no_latent":
            mask = torch.zeros_like(x)
            mask[:, :-self.prediction_length, :] = 1.0
            loss = self.step(x, torch.randint(0, self.timesteps, (B,), device=self.device), feats, loss_mask=(1-mask))
        elif self.diffusion_mode == "conditional" or self.diffusion_mode == "reconstruction":
            loss, _, _, stats = self.cond_step(x , feats, batch_idx)
            self.log_dict(stats, on_step=True, on_epoch=True, prog_bar=True)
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
            x_0[:, -self.prediction_length:, :] = torch.zeros_like(x_0[:, -self.prediction_length:, :])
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
    


    def _finetune_step(self, x, feats, batch_idx):
        if self.num_channels == 1:
            x = x.permute(0,2,1).reshape(x.size(0)*x.size(2), x.size(1), 1)
        B, L, _ = x.shape
        P        = self.prediction_length
        # optionally mask the future
        if torch.rand(1).item() < self.mask_prob():
            x[:, -P:, :] = 0
        # encode at t=0
        t0 = torch.zeros(B, dtype=torch.long, device=x.device)
        if self.encoder_type == "gaussian":
            z0, mu, log_var = self.encoder(x, t=t0, features=feats)
            pi = comp_idx = None
        else:
            z0, pi, mu, log_var, comp_idx = self.encoder(x, t=t0, features=feats)
        # pick a random diffusion time for finetune
        t  = torch.randint(0, self.timesteps, (B,), device=x.device)
        # choose the branch
        if self.diffusion_mode == "conditional":
            # guided single‐step diffusion in latent space
            loss_diff, z_hat, z_noisy, stats = self.cond_step(x, feats, batch_idx)
            # cond_step already returns DSM + latent recon + KL
            self.log_dict({ f"fin_{k}":v for k,v in stats.items() }, 
                        on_step=True, on_epoch=True)
        elif self.diffusion_mode == "no_latent":
            mask = torch.zeros_like(x)
            mask[:, :-P, :] = 1
            loss_diff = self.step(x, t, feats, loss_mask=(1-mask))
        elif self.diffusion_mode == "autoregressive":
            loss_diff = self._ar_step(x, feats, batch_idx)
        elif self.diffusion_mode == "no_latent_auto":
            # iterative sampling, then MSE on the final future chunk
            seq = torch.randn_like(x)
            for i in reversed(range(self.timesteps)):
                mask_obs = torch.zeros_like(x)
                mask_obs[:, :-P, :] = 1
                if not self.noise_observed:
                    seq = mask_obs * x + (1-mask_obs) * seq
                seq = self.p_sample(seq,
                                    torch.full((B,), i, dtype=torch.long, device=x.device),
                                    i, feats)
            pred = seq[:, -P:, :]
            true = x[:, -P:, :]
            loss_diff = F.mse_loss(pred, true)

        else:
            raise ValueError(f"Unknown diffusion mode: {self.diffusion_mode}")

        # now decode back to data space
        x_recon = self.decoder(z0 if self.diffusion_mode=="no_latent" else
                            (z_hat if self.diffusion_mode=="conditional" else z0),
                            feats)

        # reconstruction loss on the full window
        recon_loss = F.l1_loss(x_recon, x, reduction="mean")

        # adversarial loss
        real_logits, D_real = self.discriminator(x, t, feats)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t, feats)
        adv_loss = -torch.mean(torch.log(D_real.clamp(min=1e-8))
                            + torch.log((1-D_fake).clamp(min=1e-8)))

        # KL if you’re doing a mixture/gaussian encoder
        if self.regularization == "kl":
            if self.encoder_type == "gaussian":
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / B
            else:
                chosen_mu = torch.gather(mu,      1, comp_idx)
                chosen_lv = torch.gather(log_var,1, comp_idx)
                kl_loss   = kl_divergence_mixture(chosen_mu, chosen_lv, pi)
        else:
            kl_loss = torch.zeros((), device=x.device)

        # final weighted sum
        total_loss = (recon_loss
        + self.adv_weight * adv_loss
        + self.kl_weight  * kl_loss
        + self.diff_weight* loss_diff
        )

        self.log_dict({
        "finetune_recon": recon_loss,
        "finetune_adv":   adv_loss,
        "finetune_kl":    kl_loss,
        "finetune_diff":  loss_diff,
        "finetune_loss":  total_loss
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
        B, L, D = x.shape
        mask = self._mask(x)
        num_eval = mask.sum()
        x_ctx = x.clone()
        x_ctx[:, -self.prediction_length:, :] = torch.zeros_like(x_ctx[:, -self.prediction_length:, :])
        tk = torch.full((B,),self.timesteps - 1, dtype=torch.long,device=self.device)
        t = torch.randint(0, self.timesteps, (B,), device=self.device)
        z_hat_0, *_ = self.encoder(x_ctx, tk, features=features)
        features_0 = features.clone()
        features_0[:, -self.prediction_length:, -1] = 1.0
        noise = torch.randn_like(z_hat_0)        
        z_noisy = self.q_sample(z_start=z_hat_0, t=t, noise=noise)
        sq_err, z_noisy, pred_noise = self.p_losses(z_start=z_hat_0, t=t,features=features_0,
            noise=noise, loss_type="l2",      reduction="mean",   )
        if self.noise_observed:
            elbo_loss = sq_err.mean()
        else:
            sq_err = sq_err * mask
            elbo_loss = sq_err.sum() / (num_eval if num_eval else 1)
        total = elbo_loss 
        return total, pred_noise, z_noisy, {'dsm': elbo_loss,  'elbo_loss': elbo_loss}
        
    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.zeros_like(x)
        m[:, :-self.prediction_length] = 1
        return m
    
    def _compute_metrics(self, preds: torch.Tensor, true: torch.Tensor, prefix: str = "val") -> dict:
        mae = F.l1_loss(preds, true)
        mse = F.mse_loss(preds, true)
        rmse = torch.sqrt(mse)
        mape = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
        mspe = torch.mean(((true - preds) / (true + 1e-6))**2)
        return {
            f"{prefix}_mse": mse,
            f"{prefix}_mae": mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_mape": mape,
            f"{prefix}_mspe": mspe,
        }

    def _predict(self, x: torch.Tensor, feats: Optional[torch.Tensor]) -> torch.Tensor:
        # Returns full-window predictions [B*C, L, D]
        if self.diffusion_mode == "conditional":
            seq = cond_vali(self, x, feats)
        elif self.diffusion_mode == "autoregressive":
            seq = ar_vali(self, x, feats)
        elif self.diffusion_mode == "no_latent":
            seq = no_latent_vali(self, x, feats)
        else:
            seq = self.no_latent_ar(self,x, feats)
        return seq
    
    def validation_step(self, batch, batch_idx):
        bx, by, x_marks, y_marks, feats = self._extract_features(batch,mask=True)
        # build full input x
        dec_zero = torch.zeros_like(by)
        x_in = torch.cat([bx, dec_zero], dim=1)
        B, T, C = x_in.shape
        if self.num_channels == 1:
            x_flat = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
        else:
            x_flat = x_in
        # flatten features if used
        if self.use_features and feats is not None:
            if self.num_channels == 1:
                feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, feats.shape[1], feats.shape[2]) 
        if self.joint_finetune_mode:
            loss = self._finetune_step(x_flat, feats, batch_idx)
            self.log("val_finetune_loss", loss, prog_bar=True)
            return {"val_finetune_loss": loss}
        if self.pretrain_mode:
            P = self.prediction_length
            if self.num_channels == 1:
                x_unmasked = torch.cat([bx, by], dim=1) \
                               .permute(0, 2, 1) \
                               .reshape(B * C, T, 1)
            else:
                x_unmasked = torch.cat([bx, by], dim=1)  # [B, T, C]
            # b) Create a fully masked version by zeroing out the last P timesteps
            x_masked = x_unmasked.clone()
            x_masked[:, -P:, :] = 0.0
            # c) If we have features, zero out their “mask‐channel” for those P steps
            feats_masked = None
            if self.use_features and feats is not None:
                feats_masked = feats.clone()
                feats_masked[:, -P:, -1] = 0.0
            # d) Run encoder→decoder on the masked input
            tk = torch.zeros(x_masked.shape[0], dtype=torch.long, device=x_masked.device)
            #print(f"[DEBUG] pretrain_mode: {self.pretrain_mode}, x_masked.shape: {x_masked.shape}, feats_masked.shape: {feats_masked.shape if feats_masked is not None else None}")
            z_k, *enc_k = self.encoder(x_masked, t=tk, features=feats_masked)
            check_nan("z_k", z_k)
            x_recon_k   = self.decoder(z_k, feats_masked)
            check_nan("x_recon_k", x_recon_k)
            x_recon_k = torch.nan_to_num(x_recon_k, nan=0.0, posinf=1e2, neginf=-1e2)
            # e) Compute MSE *only* on the last P timesteps of the reconstruction
            #      compare x_recon_k[:, -P:, :] against x_unmasked[:, -P:, :]
            loss = F.mse_loss(x_recon_k[:, -P:, :], x_unmasked[:, -P:, :])
            #loss = self._pretrain_step(x_unmasked, feats, batch_idx)
            if batch_idx == 2:
                t = torch.zeros(x_flat.shape[0], dtype=torch.long, device=x_flat.device)
                print("[DEBUG] x_recon_k stats:", {
                    "mean": x_recon_k.mean().item(),
                    "max": x_recon_k.max().item(),
                    "min": x_recon_k.min().item(),
                    "std": x_recon_k.std().item(),
                })
                # Your existing logging utilities
                meta_pretrain(self, x_unmasked, x_recon_k, loss, batch, batch_idx, t, features=feats)
                Figure_2_plot_pretrain(self, x_unmasked, x_recon_k, feats)
            self.log("val_pretrain_loss", loss)
            return {"val_pretrain_loss": loss}    
        # diffusion modes
        pred_full = self._predict(x_flat, feats)
        # only keep last prediction_length steps
        preds = pred_full[:, -self.prediction_length:, :]
        # ground truth
        if self.num_channels == 1:
            y_seq = torch.cat([bx, by], dim=1).permute(0, 2, 1).reshape(B * C, T, 1)
        else:
            y_seq = torch.cat([bx, by], dim=1)
        true = y_seq[:, -self.prediction_length:, :]
        # compute and log metrics
        metrics = self._compute_metrics(preds, true, prefix="val")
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
        x_mask = x.clone()
        x_mask[:, -self.prediction_length:, :] =torch.zeros_like(x_mask[:, -self.prediction_length:, :])
        B, Ltot, D = x.shape
        T, S, K = self.context_length, self.prediction_length, self.timesteps
        device = x.device
        chunk_len = math.ceil(S / K)
        total_loss = 0.0
        # 0) Initial buffer: context only (future all zero)
        xt = x.clone()
        xt[:, T:] = torch.zeros_like(xt[:, T:])
        # 2) iterate over chunks
        z_0 = self.encoder(x_mask, torch.full((B,),self.timesteps - 1, dtype=torch.long, device=device), features=feats)[0]
        for k in reversed(range(K)):
            t_k = torch.full((B,), K-k-1, dtype=torch.long, device=device)
            
            pos = T + k*chunk_len
            # compute end‐of‐this‐trunk by clipping at the end of the future window
            end = min(T + S, pos + chunk_len)
            Lk  = end - pos
            # 1) mask *beyond* current chunk
            noise = torch.randn_like(z_0)
            z_noisy_k = self.q_sample(z_0, t_k, noise)
            z_noisy_k[:, pos+Lk:] = 0
            eps_pred_k = self.denoiser(z_noisy_k, t_k, features=feats)
            eps_chunk = eps_pred_k[:, pos:pos+Lk, :]      # [B, Lk, D]
            noise_chunk = noise[:, pos:pos+Lk, :]       # same shape
            
            sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t_k, noise.shape )
            sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t_k, noise.shape )
            betas_t = extract(self.betas, t_k, noise.shape)
            z_denoised_k = sqrt_recip_alphas_t * (z_noisy_k - betas_t * eps_pred_k / sqrt_one_minus_alphas_cumprod_t)
            x_hat = self.decoder(z_denoised_k, feats)  # [B, Lk, D]

            # 5) DSM loss on just this chunk
            total_loss = F.mse_loss(eps_chunk, noise_chunk) + F.mse_loss(x_hat[:, pos:pos+Lk, :], x[:, pos:pos+Lk, :])
            # z_buf[:, T + k*chunk_len : T + (k+1)*chunk_len, :] = self.encoder(
            #     denoised, t0, features=(feats[:, T + k*chunk_len : T + (k+1)*chunk_len, :] if feats is not None else None)
            # )[0]

        # average loss over all K chunks
        return total_loss / K

    def test_step(self, batch, batch_idx):
        """
        Compute and log evaluation metrics for all modes.
        """
        bx, by,_,_, feats = self._extract_features(batch)
        x_in = torch.cat([bx, torch.zeros_like(by)], dim=1)
        if self.diffusion_mode == "reconstruction":
            x_in = torch.cat([bx, by], dim=1)
        B, T, C = x_in.shape
        if self.num_channels == 1:  
            x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
        else:
            x = x_in

        if self.use_features:
            if self.num_channels == 1:
                feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, feats.shape[1], feats.shape[2])
        if self.num_channels == 1:
            by = by.permute(0, 2, 1).reshape(B * C, self.prediction_length, 1)
        else:
            by = by
        # Generate predictions depending on mode
        if self.pretrain_mode:
            # autoencoder reconstructs full sequence
            t0 = torch.zeros((x.size(0),), dtype=torch.long, device=self.device)
            z, *_ = self.encoder(x, t=t0, features=feats)
            preds = self.decoder(z, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
        elif self.joint_finetune_mode:
            # use joint reconstruction
            output = self._finetune_step(x, feats, batch_idx)
            # no direct preds available, skip metrics
            return { 'test_finetune_loss': output }
        elif self.diffusion_mode == "no_latent":
            seq = torch.zeros_like(x)
            for i in reversed(range(self.timesteps)):
                mask_obs = self._mask(x)
                if not self.noise_observed:
                    seq = mask_obs * x + (1-mask_obs) * seq
                seq = self.p_sample(seq,
                    torch.full((x.size(0),), i, device=self.device, dtype=torch.long), i, feats)
            preds = seq[:, -self.prediction_length:, :]
            true  = by
        elif self.diffusion_mode == "no_latent_auto":
            preds = ar_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
        elif self.diffusion_mode == "conditional" or self.diffusion_mode == "reconstruction":
            preds = cond_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by
            # compute metrics
        elif self.diffusion_mode == "autoregressive":
            preds = ar_vali(self, x, feats)
            preds = preds[:, -self.prediction_length:, :]
            true  = by

        # compute metrics in torch
        mae  = F.l1_loss(preds, true, reduction="mean")
        mse  = F.mse_loss(preds, true, reduction="mean")
        rmse = torch.sqrt(mse)
        mape = torch.mean(torch.abs((true - preds) / (true + 1e-8)))

        # log per‐batch
        self.log("test/mse",  mse,prog_bar=True)
        self.log("test/mae",  mae,  prog_bar=True)
        self.log("test/rmse", rmse)
        self.log("test/mape", mape)

        # return a dict of **Tensors**
        return {"test_mse": mse, "test_mae": mae,  "test_rmse": rmse, "test_mape": mape}




    def test_epoch_end(self, outputs):
        if not outputs: return
        # stack them; now they're all Tensors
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

    # def validation_step(self, batch, batch_idx):
    #     bx, by, x_marks, y_marks, feats = self._extract_features(batch)
    #     x_in = torch.concat([bx,torch.zeros_like(by)],dim=1)
    #     B, T, C = x_in.shape
    #     x = x_in.permute(0, 2, 1).reshape(B * C, T, 1)
    #     if self.use_features:
    #         feats = feats.unsqueeze(1).expand(-1, C, -1, -1).reshape(B * C, feats.shape[1], feats.shape[2])
    #     if getattr(self, "joint_finetune_mode", False):
    #         fin_loss = self._finetune_step(x,feats, batch_idx)
    #         self.log("val_finetune_loss", fin_loss, prog_bar=True)
    #         return {"val_finetune_loss": fin_loss}
        
    #     if self.pretrain_mode:
    #         loss = self._pretrain_step(x, feats, batch_idx)
    #         self.log("val_pretrain_loss", loss)
    #         return {"val_pretrain_loss": loss}

    #     # Diffusion-mode validation
    #     if self.diffusion_mode == "no_latent":
    #         # mirror training no_latent_auto
    #         seq = torch.randn_like(x)
    #         for i in reversed(range(self.timesteps)):
    #             mask_obs = self._mask(x)
    #             if not self.noise_observed:
    #                 seq = mask_obs * x + (1-mask_obs) * seq
    #             seq = self.p_sample(seq,
    #                 torch.full((x.size(0),), i, device=self.device, dtype=torch.long), i, feats)
    #         preds = seq[:, -self.prediction_length:]

    #     elif self.diffusion_mode == "conditional":

    #         # preds = self.decoder(z_dn, feats)[:, -self.prediction_length:]
    #         # self.log_dict({f"val_{k}":v for k,v in stats.items()})
    #         preds = cond_vali(self, x, feats)
    #         preds = preds[:, -self.prediction_length:, :]
    #         true  = by.permute(0, 2, 1).reshape(B * C, self.prediction_length, 1)
    #         # 4) compute all metrics in torch
    #         mae   = F.l1_loss(preds, true)
    #         mse   = F.mse_loss(preds, true)
    #         rmse  = torch.sqrt(mse)
    #         mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
    #         mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

    #         metrics = {
    #             "val_mae":  mae,
    #             "val_mse":  mse,
    #             "val_rmse": rmse,
    #             "val_mape": mape,
    #             "val_mspe": mspe,
    #         }

    #         # 5) log them all
    #         self.log_dict(metrics, on_epoch=True, prog_bar=True)
    #         return metrics
    #         # compute metrics
    #     elif self.diffusion_mode == "autoregressive":

    #         val_loss = self._ar_step(x, feats, batch_idx)
    #         preds = ar_vali(self, x, feats)

    #         preds = preds[:, -self.prediction_length:, :]
    #         true  = by.permute(0, 2, 1).reshape(B * C, self.prediction_length, 1)
    #         # print('preds',preds.shape)
    #         # print('by',by.shape)
    #         # 4) compute all metrics in torch
    #         mae   = F.l1_loss(preds, true)
    #         mse   = F.mse_loss(preds, true)
    #         rmse  = torch.sqrt(mse)
    #         mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
    #         mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

    #         metrics = {
    #             "val_mae":  mae,
    #             "val_mse":  mse,
    #             "val_rmse": rmse,
    #             "val_mape": mape,
    #             "val_mspe": mspe,
    #         }

    #         # 5) log them all
    #         self.log_dict(metrics, on_epoch=True, prog_bar=True)
    #         return {"val_loss": val_loss, "val_mae": mae, "val_mse": mse}

    #     else:  # no_latent
    #         B = x.size(0)
    #         t = torch.randint(0, self.timesteps, (B,), device=self.device)
    #         loss = self.step(x, t, feats, loss_mask=(1-self._mask(x)))
    #         self.log("val_elbo", loss)
    #         # for metrics, mask-future and decode
    #         z = self.encoder(self._mask(x)*x, torch.full((B,),self.timesteps - 1, dtype=torch.long, device=self.device), features=feats)[0]
    #         full_pred = self.decoder(z, feats)
    #         preds = full_pred[:, -self.prediction_length:]
    #         true  = by.permute(0, 2, 1).reshape(B * C, self.prediction_length, 1)
    #         # 4) compute all metrics in torch
    #         mae   = F.l1_loss(preds, true)
    #         mse   = F.mse_loss(preds, true)
    #         rmse  = torch.sqrt(mse)
    #         mape  = torch.mean(torch.abs((true - preds) / (true + 1e-6)))
    #         mspe  = torch.mean(((true - preds) / (true + 1e-6))**2)

    #         metrics = {
    #             "val_mae":  mae,
    #             "val_mse":  mse,
    #             "val_rmse": rmse,
    #             "val_mape": mape,
    #             "val_mspe": mspe,
    #         }

    #         # 5) log them all
    #         self.log_dict(metrics, on_epoch=True, prog_bar=True)
    #         return metrics

