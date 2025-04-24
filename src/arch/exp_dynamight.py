import torch
import pytorch_lightning as pl
from src.arch.god_dynamight import god_dynamight
import torch.nn.functional as F
from src.arch.StateSpaceModel import DynamightEncoder
from src.arch.god_dynamight.model_utils import update_ema, compute_sample_weights, select_interesting_sample, safe_check
from src.utils import get_lags_for_freq, extract, meta_pretrain, animate_diffusion_evolution,Figure_3_plot_diffusion, Figure_2_plot_pretrain, compare_encoder_modes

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
        num_features=None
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
            num_features=num_features
        )
        # if num_features is not None:
        #     num_features = num_features
        # # self.input_dim = backbone_parameters["input_dim"]
        # # print('self.input_dim', self.input_dim)
        # self.encoder = DynamightEncoder(
        #     **backbone_parameters,
        #     num_features=num_features,
        #     init_skip=True,
        #     num_components = num_components,
        # )

        
    def _extract_features(self, data):
        """重写特征提取方法，适配实验模式的数据结构"""
        # 实验模式下的数据结构是 (seq_x, seq_y, seq_x_mark, seq_y_mark)
        (batch_x, batch_y, batch_x_mark, batch_y_mark) = data
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)
    
        scale = torch.ones_like(batch_x)  # 实验模式下不使用缩放
        # print("batch_x.shape:", batch_x.shape)
        # print("batch_y.shape:", batch_y.shape)
        # print("batch_x_mark.shape:", batch_x_mark.shape)
        # print("batch_y_mark.shape:", batch_y_mark.shape)
        #处理时间特征
        if batch_x_mark is not None:
            # 将时间特征转换为模型需要的格式
            features = torch.cat([batch_x_mark, batch_y_mark], dim=1)
        else:
            features = None
        #print("features.shape:", features.shape)
        return batch_x, batch_y, batch_x_mark, batch_y_mark, features 

    def training_step(self, batch, batch_idx):
            if self.pretrain_mode:
                return self._pretrain_step(batch, batch_idx)
            elif self.diffusion_mode:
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
        x_unmasked = x.clone()
        mask_prob = self.mask_prob()
        if torch.rand(1).item() < mask_prob:
            x[:, -self.prediction_length:, :] = torch.zeros_like(x[:, -self.prediction_length:, :])
        # forward & reconstruct
        
        z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
        x_recon = self.decoder(z, features)
        safe_check(z, "z after encoder")
        safe_check(mu, "mu")
        safe_check(log_var, "log_var")
        # losses
        recon_loss = F.mse_loss(x_recon, x_unmasked, reduction="mean")
        eps = 1e-22
        real_logits, D_real = self.discriminator(x_unmasked, t)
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
        
        if self.current_epoch % 10  == 1 and batch_idx==0:
            #compare_encoder_modes(self, batch, self.save_dir, mask_prob=0.3,  device=device)
            t=torch.zeros(x.shape[0], device=next(self.encoder.parameters()).device, dtype=torch.long)
            meta_pretrain(self, x_unmasked, x_recon,recon_loss , batch, batch_idx, t, features=features)
            Figure_2_plot_pretrain(self, x_unmasked, x_recon, batch, batch_idx, t, features=features)
        safe_check(total_loss, "total_loss")
        self.log("autoencoder_recon_loss", recon_loss)
        self.log("autoencoder_adv_loss", adv_loss)
        self.log("autoencoder_kl_loss", kl_loss)
        return total_loss

    def _diffusion_step(self, batch, batch_idx):
        # standard one‐step DDPM or many‐step
        batch_x, batch_y, batch_x_mark, batch_y_mark, features  = self._extract_features(batch)
        # force one‐step diffusion t=0
        x = torch.cat([batch_x, batch_y], dim=1)
        t = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        x_unmasked = x.clone()
        mask_prob = self.mask_prob()
        # sample random t for each sample
        t = torch.randint(0, self.timesteps, (x.size(0),), device=self.device)
        # mask out future
        x_masked = x.clone()
        x_masked[:, -self.prediction_length:, :] = 0

        # get z_start from encoder
        z_start, pi, mu, log_var, comp_idx = self.encoder(x_masked, t=t, features=features)

        if self.diffusion_mode == "traditional":
            # need a full‐sequence encoding for "true" z
            z_true, *_ = self.encoder(x, t=t, features=features)
            elbo, _, _ = self.p_losses_traditional_v2(
                z_start, t, z_true, features, loss_type="l2"
            )
        else:  # autoregressive
            elbo, _, _ = self.p_losses_forecast(z_start, t, features)

        self.log("diffusion_loss", elbo, prog_bar=True)
        return elbo

    def _finetune_step(self, batch, batch_idx):
        # joint VAE + diffusion losses
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(self.device).float()
        out = self.joint_training_step(batch, batch_idx)
        # joint_training_step already logs joint_total, joint_recon, etc.
        return out["loss"]


    def validation_step(self, batch, batch_idx):
        device = next(self.denoiser.parameters()).device

        # 1) unpack & build features
        # extract inputs & features
        batch_x, batch_y, batch_x_mark, batch_y_mark, features  = self._extract_features(batch)
        # force one‐step diffusion t=0
        x = torch.cat([batch_x, batch_y], dim=1)
        t = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        #print('hey, this is pretrain step')
        mask_prob = self.mask_prob()
        if torch.rand(1).item() < mask_prob:
            x[:, -self.prediction_length:, :] = torch.zeros_like(x[:, -self.prediction_length:, :])
        # forward & reconstruct
        z, pi, mu, log_var, comp_idx = self.encoder(x, t=t, features=features)
        x_recon = self.decoder(z, features)
        
        
        
        if x.dim() > 3:
            x = x.squeeze(2)
        batch_size = x.size(0)

        # ground‐truth future (B, H, 1)
        true_future = batch_y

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
            if self.mode == "Gaussian":
                z_start, mu, log_var = self.encoder(x_mask, t=t_rand, features=features)
            else:
                z_start, pi, mu, log_var, comp_idx = self.encoder(x_mask, t=t_rand, features=features)

            # 3a) traditional: one‐step ELBO + decode forecast
            if self.diffusion_mode == "traditional":
                # need z_true to compute ELBO
                if self.mode == "Gaussian":
                    z_true, _, _ = self.encoder(x, t=t_rand, features=features)
                else:
                    z_true, pi2, mu2, log_var2, _ = self.encoder(x, t=t_rand, features=features)

                elbo, z_denoised, noise = self.p_losses_traditional_v2(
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


    def validation_epoch_end(self, outputs):
        """
        For ExpDynamight we only tracked raw MSE or MAE in validation_step,
        so here we average `val_mse` / `val_mae` (or joint losses) per mode.
        """
        # assume outputs is list of { "val_pretrain_mse", "val_pretrain_mae" }
        if self.pretrain_mode:
            mses = torch.tensor([o["val_pretrain_mse"] for o in outputs], device=self.device)
            maes = torch.tensor([o["val_pretrain_mae"] for o in outputs], device=self.device)
            self.log("val_pretrain_mse_epoch", mses.mean(), prog_bar=True)
            self.log("val_pretrain_mae_epoch", maes.mean(), prog_bar=True)

        elif not self.joint_finetune_mode:
            # pure diffusion: outputs keys "val_diffusion_mse", "val_diffusion_mae"
            mses = torch.tensor([o["val_diffusion_mse"] for o in outputs], device=self.device)
            maes = torch.tensor([o["val_diffusion_mae"] for o in outputs], device=self.device)
            if "val_diffusion_elbo" in outputs[0]:
                elbos = torch.tensor([o["val_diffusion_elbo"] for o in outputs], device=self.device)
                self.log("val_diffusion_elbo_epoch", elbos.mean())
            self.log("val_diffusion_mse_epoch", mses.mean(), prog_bar=True)
            self.log("val_diffusion_mae_epoch", maes.mean(), prog_bar=True)

        else:
            # finetune: same four keys as above
            mse_full = torch.tensor([o["val_finetune_mse_full"] for o in outputs], device=self.device).mean()
            mae_full = torch.tensor([o["val_finetune_mae_full"] for o in outputs], device=self.device).mean()
            mse_fut  = torch.tensor([o["val_finetune_mse_fut"]  for o in outputs], device=self.device).mean()
            mae_fut  = torch.tensor([o["val_finetune_mae_fut"]  for o in outputs], device=self.device).mean()
            self.log("val_finetune_mse_full_epoch", mse_full)
            self.log("val_finetune_mae_full_epoch", mae_full)
            self.log("val_finetune_mse_fut_epoch",  mse_fut, prog_bar=True)
            self.log("val_finetune_mae_fut_epoch",  mae_fut, prog_bar=True)
