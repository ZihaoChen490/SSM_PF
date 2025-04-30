import torch
import pytorch_lightning as pl
from src.arch.god_dynamight import god_dynamight
import torch.nn.functional as F
from src.arch.StateSpaceModel import DynamightEncoder
from src.arch.god_dynamight.model_utils import update_ema, compute_sample_weights, select_interesting_sample, safe_check
from src.utils import get_lags_for_freq, extract, meta_pretrain, animate_diffusion_evolution,Figure_3_plot_diffusion, Figure_2_plot_pretrain, compare_encoder_modes
from torch.distributions import Dirichlet, kl_divergence
from typing import Optional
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



        
    def _extract_features(self, data):
        """重写特征提取方法，适配实验模式的数据结构"""
        # 实验模式下的数据结构是 (seq_x, seq_y, seq_x_mark, seq_y_mark)
        (batch_x, batch_y, batch_x_mark, batch_y_mark) = data
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)    

        if batch_x_mark is not None:
            # 将时间特征转换为模型需要的格式
            features = torch.cat([batch_x_mark, batch_y_mark], dim=1)
        else:
            features = None
        #print("features.shape:", features.shape)
        return batch_x, batch_y, batch_x_mark, batch_y_mark, features 

    def training_step(self, batch, batch_idx):
            #print('pretrain_mode:', self.pretrain_mode)
            if self.pretrain_mode:
                return self._pretrain_step(batch, batch_idx)
            elif self.diffusion_mode:
                self.freeze_encoder_decoder()
                return self._diffusion_step(batch, batch_idx)
            elif self.joint_finetune_mode:
                return self._finetune_step(batch, batch_idx)
            else:
                raise ValueError("One of pretrain/diffusion/finetune must be True")

    def _pretrain_step(self, batch, batch_idx):
        # extract inputs & features
        batch_x, batch_y, batch_x_mark, batch_y_mark, features  = self._extract_features(batch)
        # force one‐step diffusion t=0
        x = torch.cat([batch_x, batch_y], dim=1)
        t = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        x_masked = x.clone()
        if torch.rand(1).item() < self.mask_prob():
            x_masked[:, -self.prediction_length:, :] = torch.zeros_like(x_masked[:, -self.prediction_length:, :])
        # forward & reconstruct
        z, pi, mu, log_var, comp_idx = self.encoder(x_masked, t=t, features=features)
        x_recon = self.decoder(z, features)
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        eps = 1e-15
        real_logits, D_real = self.discriminator(x, t)
        fake_logits, D_fake = self.discriminator(x_recon.detach(), t)
        adv_loss = -torch.mean(torch.log(D_real.clamp(min=eps)) + torch.log((1 - D_fake).clamp(min=eps)))
        safe_check(adv_loss, "adv_loss")

        if self.regularization == 'kl':
            if self.mode== 'Gaussian':
                kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            else:
                # print('comp_idx:', comp_idx.shape)
                # print('pi:', pi.shape)
                # print('mu:', mu.shape)
                chosen_mu = torch.gather(mu, 1, comp_idx)       # [B, latent_dim]
                chosen_log_var = torch.gather(log_var, 1, comp_idx)  # [B, latent_dim]
                kl_loss = kl_divergence_mixture(chosen_mu, chosen_log_var, pi)
        else:
            kl_loss = 0.0
        total_loss = recon_loss + self.adv_weight * adv_loss + 0.8 * kl_loss
        
        if self.current_epoch % 20  == 1 and batch_idx==0:
            #compare_encoder_modes(self, batch, self.save_dir, mask_prob=0.3,  device=device)
            t=torch.zeros(x.shape[0], device=next(self.encoder.parameters()).device, dtype=torch.long)
            meta_pretrain(self, x, x_recon,recon_loss , batch, batch_idx, t, features=features)
            Figure_2_plot_pretrain(self, x, x_recon, batch, batch_idx, t, features=features)
        #safe_check(total_loss, "total_loss")
        self.log("ae_recon_loss", recon_loss)
        self.log("ae_adv_loss", adv_loss)
        self.log("ae_kl_loss", kl_loss)
        return total_loss

    def _diffusion_step(self, batch, batch_idx):
        # unpack
        bx, by, bxm, bym, feats = self._extract_features(batch)
        x = torch.cat([bx, by], dim=1)
        B = x.shape[0]
        # pick random diffusion step
        # mask out future
        x_mask = x.clone()
        x_mask[:, -self.prediction_length:, :] = 0.0
        t_rand = torch.randint(0, self.timesteps, (B,), device=self.device)
        if self.diffusion_mode == "no_latent":
            observation_mask = torch.zeros_like(x, device=self.device)
            observation_mask[:, : -self.prediction_length,:] = 1.0
            loss_mask = 1 - observation_mask
            t = torch.randint(
                0, self.timesteps, (B,), device=self.device
            ).long()
            loss = self.step(x, t, features=feats, loss_mask=loss_mask)
        elif self.diffusion_mode == "traditional":
            t0=torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            z_start, pi, mu, log_var, _ = self.encoder(x_mask, t=t0, features=feats)
            # we need z_true *and* x_true for rec_data, so run full‐sequence encoder
            z_true, *_ = self.encoder(x, t=t0, features=feats)
            x_true = x[:, -self.prediction_length:, :]
            loss, z_dn, z_no, stats = self.p_losses_traditional_v2(
                z_start, t_rand, z_true, feats,
                x_true=x_true,
                loss_type="l2",
                kl_weight=self.kl_weight,
                rec_weight=self.regularization_weight
            )
            self.log_dict(stats, on_step=True, prog_bar=False)
        elif self.diffusion_mode=="autoregressive":
            z_start, pi, mu, log_var, _ = self.encoder(x_mask, t=t_rand, features=feats)
            # ---- single‐encode autoregressive loss ----
            # build the full sequence [context ∥ future]
            x_full = torch.cat([bx, by], dim=1)
            loss = self.p_losses_forecast_autoreg_once(x_full,
                features=feats, w_dsm=self.dsm_weight,  w_kl=self.kl_weight,
                w_rec=self.regularization_weight,)
        else:
            raise ValueError("Unknown diffusion mode: %s" % self.diffusion_mode)
        self.log("diffusion_loss", loss, prog_bar=True)
        return loss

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
    
    
    def p_losses(
        self,
        x_start,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
    ):
        device = next(self.denoiser.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)

        x_noisy = self.q_sample(z_start=x_start, t=t, noise=noise)
        predicted_noise = self.denoiser(x_noisy, t, features)

        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(
                noise, predicted_noise, reduction=reduction
            )
        else:
            raise NotImplementedError()

        return loss, x_noisy, predicted_noise


    def _finetune_step(self, batch, batch_idx):
        # joint VAE + diffusion losses
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(self.device).float()
        out = self.joint_training_step(batch, batch_idx)
        # joint_training_step already logs joint_total, joint_recon, etc.
        return out["loss"]

    def p_losses_traditional_v2(
        self,
        z_start: torch.Tensor,      # [B, T, C], clean latent (context ∥ future)
        t: torch.Tensor,            # [B], timestep(s)
        z_true: torch.Tensor,       # [B, T, C], “ground-truth” latent from full sequence
        features: torch.Tensor,     # [B, T, F]
        x_true: torch.Tensor = None,           # [B, T, C] or [B, T, D] true data for reconstruction
        loss_type: str = "l2",
        reduction: str = "mean",
        kl_weight: float = 1e-2,
        rec_weight: float = 1.0,
    ):
        """
        Single-step guided diffusion loss on the *future* region, plus
        (1) a KL penalty D_KL[q(z_future|.) || N(0,I)]
        (2) an optional reconstruction loss in data space via x_true.
        """

        device = z_start.device
        B, T, C = z_start.shape
        L = self.context_length

        # 1) mask: only future frames contribute
        mask = torch.zeros_like(z_start)
        mask[:, L:, :] = 1.0

        # 2) noise and forward
        ε = torch.randn_like(z_start)
        z_noisy = self.q_sample(z_start=z_start, t=t, noise=ε)

        # 3) predict noise
        ε_pred = self.denoiser(z_noisy, t, features)

        # 4) compute posterior mean estimate
        def _gather(arr):
            out = arr.gather(0, t.cpu())  # [B]
            return out.view(B,1,1).to(device)
        α_t  = _gather(self.alphas)
        αc_t = _gather(self.alphas_cumprod)
        σ_t  = torch.sqrt(1 - αc_t)
        z_denoised = (z_noisy - σ_t * ε_pred) / torch.sqrt(α_t)

        # 5) DSM (denoising score matching) loss on noise (future only)
        if   loss_type=="l1": dsm = F.l1_loss(ε_pred*mask,   ε*mask,   reduction=reduction)
        elif loss_type=="l2": dsm = F.mse_loss(ε_pred*mask,  ε*mask,   reduction=reduction)
        else:                dsm = F.smooth_l1_loss(ε_pred*mask, ε*mask, reduction=reduction)

        # 6) latent‐space reconstruction: force z_denoised→z_true on future only
        rec_latent = F.mse_loss((z_denoised - z_true)*mask, torch.zeros_like(z_start), reduction=reduction)

        # 7) KL penalty on the *predicted* future posterior
        #    assume encoder gave us mu, log_var (from last forward pass)
        #    we can recompute per‐component or single‐Gaussian; here single:
        mu_f = z_true.mean(dim=1, keepdim=True)  # or pass mu/log_var in as args
        logv = ( (z_true - mu_f)**2 ).mean(dim=1).log()  # crude estimate
        # standard formula D_KL(N(mu,σ²)‖N(0,1))
        kl = 0.5 * torch.mean(mu_f**2 + torch.exp(logv) - 1 - logv, dim=[1,2])
        kl = kl.mean()  # scalar

        # 8) data‐space reconstruction (optional)
        if x_true is not None:
            # decode only the future portion of z_denoised
            full = self.decoder(z_denoised, features)
            x_rec = full[:, L:, :]
            rec_data = F.mse_loss(x_rec, x_true, reduction=reduction)
        else:
            rec_data = torch.tensor(0.0, device=device)
        self.guidance_scale = 0.6
        # 9) total
        total = dsm \
              + self.guidance_scale * rec_latent \
              + kl_weight * kl \
              + rec_weight * rec_data

        return total, z_denoised, z_noisy, {'dsm': dsm, 'rec_latent': rec_latent, 'kl': kl, 'rec_data': rec_data}
        
    def validation_step(self, batch, batch_idx):
        device = next(self.denoiser.parameters()).device
        bx, by, bxm, bym, feats = self._extract_features(batch)

        # build full x = [context ∥ future]
        x = torch.cat([bx, by], dim=1)
        B = x.size(0)

        # 1) PRETRAIN‐MODE (full‐sequence AE)
        if self.pretrain_mode:
            # mask out future
            x_mask = x.clone()
            x_mask[:, -self.prediction_length :, :] = 0.0
            t0 = torch.zeros(B, dtype=torch.long, device=device)
            if self.mode == "Gaussian":
                z, mu, log_var = self.encoder(x_mask, t=t0, features=feats)
            else:
                z, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t0, features=feats)
            recon = self.decoder(z, feats)

            mse = F.mse_loss(recon, x)
            mae = F.l1_loss(recon, x)
            self.log("val_pretrain_mse", mse, prog_bar=True, on_epoch=True)
            self.log("val_pretrain_mae", mae, prog_bar=True, on_epoch=True)
            return {"val_pretrain_mse": mse, "val_pretrain_mae": mae}

        # 2) DIFFUSION‐MODE
        x_mask = x.clone()
        x_mask[:, -self.prediction_length :, :] = 0.0
        t_rand = torch.randint(0, self.timesteps, (B,), device=device)
        if self.mode == "Gaussian":
            z_start, mu, log_var = self.encoder(x_mask, t=t_rand, features=feats)
        else:
            z_start, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t_rand, features=feats)
        #print('self.diffusion_mode:', self.diffusion_mode)
        if self.diffusion_mode == "no_latent":
            # 1) mask input’s future
            x_mask = x.clone()
            x_mask[:, -self.prediction_length:, :] = 0.0

            # 2) random timestep (if your denoiser uses t)
            t0 = torch.zeros(B, dtype=torch.long, device=device)

            device = next(self.denoiser.parameters()).device
            batch_size, length, ch = x.shape
            seq = torch.randn_like(x)
            for i in reversed(range(0, self.timesteps)):
                observation_mask = torch.zeros_like(x, device=self.device)
                observation_mask[:, : -self.prediction_length,:] = 1.0
                if not self.noise_observed:
                    seq = observation_mask * x + seq * (
                        1 - observation_mask
                    )

                seq = self.p_sample(
                    seq,
                    torch.full((batch_size,), i, device=device, dtype=torch.long),
                    i,
                    feats,
            )
            pred_fut = seq[:, -self.prediction_length :, :]
            true_future = by
            mse = F.mse_loss(pred_fut, true_future)
            mae = F.l1_loss(pred_fut, true_future)
            loss_mask = 1 - observation_mask
            t = torch.randint(
                0, self.timesteps, (B,), device=self.device
            ).long()
            loss = self.step(x, t, features=feats, loss_mask=loss_mask)
            # log under a distinct name
            self.log("val_diffusion_mse", mse, prog_bar=True)
            self.log("val_diffusion_mae", mae, prog_bar=True)

            return {
                "val_diffusion_elbo": loss,
                "val_diffusion_mse":  mse,
                "val_diffusion_mae":  mae,
            }
        elif self.diffusion_mode == "traditional":
            #print('we are in traditional mode')
            # need z_true (full‐seq encode) and x_true (future data) for full loss
            if self.mode == "Gaussian":
                z_true, _, _ = self.encoder(x, t=t_rand, features=feats)
            else:
                z_true, pi2, mu2, log_var2, _ = self.encoder(x, t=t_rand, features=feats)
            # extract true future data
            x_true = x[:, -self.prediction_length :, :]
            # now get our losses + stats
            loss, z_dn, z_no, stats = self.p_losses_traditional_v2(
                z_start, t_rand, z_true, feats,
                x_true=x_true,
                loss_type="l2",
                kl_weight=self.kl_weight,
                rec_weight=self.regularization_weight
            )
            # decode forecast
            full_recon  = self.decoder(z_dn, feats)
            pred_future = full_recon[:, -self.prediction_length :, :]

            #log the DSM / KL / rec pieces
            self.log_dict({
                "val_dsm"         : stats["dsm"],
                "val_rec_latent"  : stats["rec_latent"],
                "val_kl"          : stats["kl"],
                "val_rec_data"    : stats["rec_data"],
            }, on_epoch=True, prog_bar=False)

        else:  # autoregressive
            #simple many‐step loop
            z = z_start
            for i in reversed(range(self.timesteps)):
                t_i = torch.full((B,), i, device=device, dtype=torch.long)
                z = self.p_sample_autoregressive(z, t_i, t_index=i, features=feats)
            full_recon  = self.decoder(z, feats)
            pred_future = full_recon[:, -self.prediction_length :, :]
            loss = torch.tensor(0.0, device=device)
            # no extra stats in AR mode
            self.log("val_kl", torch.tensor(0.0, device=device), on_epoch=True)
            self.log("val_dsm", torch.tensor(0.0, device=device), on_epoch=True)
            self.log("val_rec_latent", torch.tensor(0.0, device=device), on_epoch=True)
            self.log("val_rec_data", torch.tensor(0.0, device=device), on_epoch=True)
            x_full = torch.cat([bx, by], dim=1)
            loss = self.p_losses_forecast_autoreg_once(
                x_full,
                features=feats,
                w_dsm=self.dsm_weight,
                w_kl=0.0,              # you may disable KL in pure forecasting
                w_rec=0.0,             # and/or reconstruction if not needed
            )
            # log zeros for the stats that don't apply
            self.log_dict({
                "val_kl":          0.0,
                "val_dsm":         0.0,
                "val_rec_latent":  0.0,
                "val_rec_data":    0.0,
            }, on_epoch=True, prog_bar=False)
        # 3) forecast metrics (both modes)
        true_future = by
        mse = F.mse_loss(pred_future, true_future)
        mae = F.l1_loss(pred_future, true_future)

        self.log("val_diffusion_elbo", loss,    prog_bar=False, on_epoch=True)
        self.log("val_diffusion_mse",  mse,     prog_bar=True,  on_epoch=True)
        self.log("val_diffusion_mae",  mae,     prog_bar=True,  on_epoch=True)

        return {
            "val_diffusion_elbo": loss,
            "val_diffusion_mse":  mse,
            "val_diffusion_mae":  mae,
        }


    def p_losses_forecast_autoreg_once(
        self,
        x:        torch.Tensor,   # [B, T+H, F]  full sequence
        features: torch.Tensor=None,
        w_dsm:    float=1.0,
        w_kl:     float=1.0,
        w_rec:    float=1.0,
    ):
        """
        Autoregressive latent diffusion but only ENCODE ONCE:
        1) encode full [context ∥ future] → z_full, mu_full, logvar_full  
        2) split z_full into z_context (first T) and z_true_future (next H)  
        3) for i in 0..H-1: diffuse on z_true_future[:,i], denoise, decode → x_pred_i  
        4) accumulate DSM, KL, and data‐reconstruction losses  
        """
        B, total_len, _ = x.shape
        T = self.context_length
        H = total_len - T
        device = x.device

        # --- 1) single full‐sequence encode ---
        # we force t=0 here since we only need posterior params  
        t0 = torch.zeros(B, dtype=torch.long, device=device)
        if self.mode == "Gaussian":
            z_full, mu_full, logvar_full = self.encoder(x, t=t0, features=features)
            # wrap into Dirichlet‐style posterior if you actually use Dirichlet
            # here for simplicity we treat (mu, logvar) as Gaussian
        else:
            z_full, pi_full, mu_full, logvar_full, _ = self.encoder(x, t=t0, features=features)

        # split context vs true future latents
        z_context       = z_full[:, :T]      # [B, T, D]
        z_true_future   = z_full[:, T:]      # [B, H, D]
        mu_future       = mu_full[:, T:]     # [B, H, D]
        logvar_future   = logvar_full[:, T:] # [B, H, D]

        # for Dirichlet prior, define once:
        # alpha_prior = self.dirichlet_prior.to(device)  # e.g. [D]
        # pz = Dirichlet(alpha_prior)

        total_loss = 0.0

        # --- 3) roll forward in latent space ---
        for i in range(H):
            # true latent for this step
            mu_t      = mu_future[:, i]       # [B, D]
            logvar_t  = logvar_future[:, i]   # [B, D]

            # --- posterior q(z_t) (Gaussian or Dirichlet) ---
            if self.mode == "Gaussian":
                # Gaussian posterior
                std_t = torch.exp(0.5 * logvar_t)
                qz = torch.distributions.Normal(mu_t, std_t)
                z_t = qz.rsample()                        # reparameterize
                # KL vs standard normal
                kl_step = torch.distributions.kl_divergence(
                    qz, torch.distributions.Normal(0, 1)
                ).mean()
            else:
                # Dirichlet posterior
                alpha_t = torch.nn.Softplus()(mu_t) + 1e-3  # ensure positivity
                qz = Dirichlet(alpha_t)
                z_t = qz.rsample()                          # [B, D]
                # Dirichlet KL
                alpha_prior = self.dirichlet_prior.to(device)
                pz = Dirichlet(alpha_prior)
                kl_step = kl_divergence(qz, pz).mean()

            # --- DSM loss on latent noise ---
            noise    = torch.randn_like(z_t)
            z_noisy  = z_t + noise
            noise_pred = self.denoiser(z_noisy, t0, features)  # t0 since single step
            dsm_step = F.mse_loss(noise_pred, noise)

            # --- denoise & decode to data space ---
            z_dn    = z_noisy - noise_pred
            # decoder takes full latent trajectory in your design; here we pass context+this z_dn
            # assume decoder signature: decoder(z_seq, features)
            full_z_seq = torch.cat([z_context, z_dn.unsqueeze(1)], dim=1)  # [B, T+1, D]
            x_pred_seq = self.decoder(full_z_seq, features)               # [B, T+1, F]
            x_pred_t   = x_pred_seq[:, -1, :]                             # [B, F]

            # true data step
            x_true_t   = x[:, T + i, :]                                    # [B, F]
            rec_step   = F.mse_loss(x_pred_t, x_true_t)

            # accumulate
            total_loss = total_loss + (w_kl * kl_step + w_dsm * dsm_step + w_rec * rec_step)

            # append predicted latent to context for next iteration
            z_context = torch.cat([z_context, z_dn.unsqueeze(1)], dim=1)

        # average over H steps
        total_loss = total_loss / H
        return total_loss

    def test_step(self, batch, batch_idx):
        device = next(self.denoiser.parameters()).device
        bx, by, bxm, bym, feats = self._extract_features(batch)
        
        # build full x = [context ∥ future]
        x = torch.cat([bx, by], dim=1)
        B = x.size(0)

        # 1) PRETRAIN-MODE: autoencoder on full sequence
        if self.pretrain_mode:
            x_mask = x.clone()
            x_mask[:, -self.prediction_length:, :] = 0.0

            t0 = torch.zeros(B, dtype=torch.long, device=device)
            if self.mode == "Gaussian":
                z, mu, log_var = self.encoder(x_mask, t=t0, features=feats)
            else:
                z, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t0, features=feats)
            recon = self.decoder(z, feats)

            target = x
            mse = F.mse_loss(recon, target)
            mae = F.l1_loss(recon, target)
            self.log("test_pretrain_mse", mse, prog_bar=True, on_epoch=True)
            self.log("test_pretrain_mae", mae, prog_bar=True, on_epoch=True)
            return {"test_pretrain_mse": mse, "test_pretrain_mae": mae}

        # 2) PURE-DIFFUSION-MODE
        if not self.joint_finetune_mode:
            if self.diffusion_mode == "no_latent":
                device = next(self.denoiser.parameters()).device
                observation = x
                observation_mask = torch.zeros_like(x, device=self.device)
                observation_mask[:, : -self.prediction_length,:] = 1.0
                batch_size, length, ch = observation.shape

                seq = torch.randn_like(observation)

                for i in reversed(range(0, self.timesteps)):
                    if not self.noise_observed:
                        seq = observation_mask * observation + seq * (1 - observation_mask)
                    seq = self.p_sample(seq, torch.full((batch_size,), i, device=device, dtype=torch.long),
                        i,feats,)            
                t = torch.randint(0, self.timesteps, (x.shape[0],), device=device).long()
                loss_mask = 1 - observation_mask
                loss = self.step(x, t, feats, loss_mask)
                pred_future = seq[:, -self.prediction_length :, :]

            elif self.diffusion_mode == "traditional":
                x_unmask = x.clone()
                x_unmask[:, -self.prediction_length:, :] = 0.0
                # random t
                t_rand = torch.randint(0, self.timesteps, (B,), device=device)
                # get z_true
                if self.mode == "Gaussian":
                    z_true, _, _ = self.encoder(x, t=t_rand, features=feats)
                    z_start, mu, log_var = self.encoder(x_unmask, t=t_rand, features=feats)
                else:
                    z_true, pi2, mu2, log_var2, _ = self.encoder(x, t=t_rand, features=feats)
                    z_start, pi, mu, log_var, comp_idx = self.encoder(x_unmask, t=t_rand, features=feats)
                # true future data
                x_true = x[:, -self.prediction_length:, :]

                # compute one‐step ELBO + stats
                loss, z_dn, z_no, stats = self.p_losses_traditional_v2(
                    z_start, t_rand, z_true, feats,
                    x_true=x_true,
                    loss_type="l2",
                    kl_weight=self.kl_weight,
                    rec_weight=self.regularization_weight
                )
                # decode forecast
                full_recon  = self.decoder(z_dn, feats)
                pred_future = full_recon[:, -self.prediction_length:, :]

                # log breakdowns
                self.log_dict({
                    "test_dsm"        : stats["dsm"],
                    "test_rec_latent" : stats["rec_latent"],
                    "test_kl"         : stats["kl"],
                    "test_rec_data"   : stats["rec_data"],
                }, on_epoch=True, prog_bar=False)

            elif self.diffusion_mode== "autoregressive":
                x_unmask = x.clone()
                x_unmask[:, -self.prediction_length:, :] = 0.0

                # random t
                t_rand = torch.randint(0, self.timesteps, (B,), device=device)

                # encode
                if self.mode == "Gaussian":
                    z_start, mu, log_var = self.encoder(x_unmask, t=t_rand, features=feats)
                else:
                    z_start, pi, mu, log_var, comp_idx = self.encoder(x_unmask, t=t_rand, features=feats)

                x_full = torch.cat([bx, by], dim=1)
                loss = self.p_losses_forecast_autoreg_once(
                    x_full,
                    features=feats,
                    w_dsm=self.dsm_weight,
                    w_kl=0.0,
                    w_rec=0.0, )
                # stat placeholders
                self.log_dict({
                    "test_dsm":         0.0,
                    "test_rec_latent":  0.0,
                    "test_kl":          0.0,
                    "test_rec_data":    0.0,                }, on_epoch=True, prog_bar=False)
            else:
                raise ValueError("Unknown diffusion mode: %s" % self.diffusion_mode)
            # forecast metrics
            true_future = by
            mse = F.mse_loss(pred_future, true_future)
            mae = F.l1_loss(pred_future, true_future)
            self.log("test_diffusion_elbo", loss, prog_bar=False, on_epoch=True)
            self.log("test_diffusion_mse",  mse,  prog_bar=True,  on_epoch=True)
            self.log("test_diffusion_mae",  mae,  prog_bar=True,  on_epoch=True)
            return {
                "test_diffusion_elbo": loss,
                "test_diffusion_mse":  mse,
                "test_diffusion_mae":  mae,
            }

        # 3) JOINT-FINETUNE-MODE
        # delegate to your joint step if you wish
        out = self.joint_training_step(batch, batch_idx)
        self.log("test_joint_total", out["loss"], prog_bar=True, on_epoch=True)
        return {"test_joint_total": out["loss"]}



    def test_epoch_end(self, outputs):
        """
        outputs is a list of dicts, each one returned from test_step.
        We look for whichever keys are present, stack them and log the mean.
        """
        # pick the right keys
        if self.pretrain_mode:
            mse_key, mae_key = "test_pretrain_mse", "test_pretrain_mae"
        elif not self.joint_finetune_mode:
            mse_key, mae_key = "test_diffusion_mse", "test_diffusion_mae"
        else:
            # only joint_total in joint mode
            vals = torch.stack([o["test_joint_total"] for o in outputs])
            self.log("test_joint_total_avg", vals.mean(), prog_bar=True)
            return

        # stack up all the per-batch values
        mses = torch.stack([o[mse_key] for o in outputs])
        maes = torch.stack([o[mae_key] for o in outputs])

        # log their averages
        self.log(f"{mse_key}_avg", mses.mean(), prog_bar=True)
        self.log(f"{mae_key}_avg", maes.mean(), prog_bar=True)



    def validation_epoch_end(self, outputs):
        """
        For ExpDynamight we only tracked raw MSE or MAE in validation_step,
        so here we average `val_mse` / `val_mae` (or joint losses) per mode.
        """
        # assume outputs is list of { "val_pretrain_mse", "val_pretrain_mae" }
        if self.pretrain_mode:
            mses = torch.tensor([o["val_pretrain_mse"] for o in outputs], device=self.device)
            maes = torch.tensor([o["val_pretrain_mae"] for o in outputs], device=self.device)
            self.log("val_pretrain_mse_avg", mses.mean(), prog_bar=True)
            self.log("val_pretrain_mae_avg", maes.mean(), prog_bar=True)

        elif not self.joint_finetune_mode:
            # pure diffusion: outputs keys "val_diffusion_mse", "val_diffusion_mae"
            mses = torch.tensor([o["val_diffusion_mse"] for o in outputs], device=self.device)
            maes = torch.tensor([o["val_diffusion_mae"] for o in outputs], device=self.device)
            if "val_diffusion_elbo" in outputs[0]:
                elbos = torch.tensor([o["val_diffusion_elbo"] for o in outputs], device=self.device)
                self.log("val_diffusion_elbo_avg", elbos.mean())
            self.log("val_diffusion_mse_avg", mses.mean(), prog_bar=True)
            self.log("val_diffusion_mae_avg", maes.mean(), prog_bar=True)

        else:
            # finetune: same four keys as above
            mse_full = torch.tensor([o["val_finetune_mse_full"] for o in outputs], device=self.device).mean()
            mae_full = torch.tensor([o["val_finetune_mae_full"] for o in outputs], device=self.device).mean()
            mse_fut  = torch.tensor([o["val_finetune_mse_fut"]  for o in outputs], device=self.device).mean()
            mae_fut  = torch.tensor([o["val_finetune_mae_fut"]  for o in outputs], device=self.device).mean()
            self.log("val_finetune_mse_full_avg", mse_full)
            self.log("val_finetune_mae_full_avg", mae_full)
            self.log("val_finetune_mse_fut_avg",  mse_fut, prog_bar=True)
            self.log("val_finetune_mae_fut_avg",  mae_fut, prog_bar=True)
