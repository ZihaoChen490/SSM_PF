
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
# from src.arch.fast_backbone import FastBackbone
from src.arch.fast_backbone_TD import  TimeSplitBackbone



class OverlapGate(nn.Module):
    def __init__(self, C, hidden=32, k=3, t_cond=False, t_dim=128):
        super().__init__()
        pad = (k-1)//2
        self.t_cond = t_cond
        self.conv = nn.Sequential(
            nn.Conv1d(2*C, hidden, k, padding=pad, bias=True),
            nn.SiLU(),
            nn.Conv1d(hidden, 1, 1, bias=True)
        )
        if t_cond:
            self.t_proj = nn.Sequential(
                nn.Linear(t_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, 1)  # FiLM-like bias for the gate
            )

    def forward(self, left_seg, right_seg, t_emb=None):
        # left_seg/right_seg: [B,C,Lov]
        x = torch.cat([left_seg, right_seg], dim=1)    # [B,2C,Lov]
        g = self.conv(x)                               # [B,1,Lov]
        if self.t_cond and t_emb is not None:
            g = g + self.t_proj(t_emb).unsqueeze(-1)   # broadcast over time
        w = torch.sigmoid(g)                           # [B,1,Lov] in (0,1)
        return w

class god_dynamight(nn.Module):
    """
    Proper DPVAE model with mixture modeling and SSM backbone.
    Based on the original DPVAE implementation from exp_dynamight.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        step_emb: int,
        num_residual_blocks: int,
        num_features: int,
        num_components: int = 5,
        residual_block: str = "s4",
        dropout: float = 0.0,
        init_skip: bool = True,
        stick_alpha: float = 1.0,
        seq_len: int = 336,
        pred_len: int = 96,
        latent_dim: int = 32,
        pretrain_mode: bool = True,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.step_emb = step_emb
        self.num_residual_blocks = num_residual_blocks
        self.num_features = num_features
        self.num_components = num_components
        self.residual_block = residual_block
        self.dropout = dropout
        self.init_skip = init_skip
        self.latent_dim = latent_dim
        self.K = num_components
        self.alpha = stick_alpha
        self.pretrain_mode = pretrain_mode
        # Import proper components        
        # 1) Backbone: the core SSM feature extractor
        self.residual_block = "dwglu"
        self.backbone = TimeSplitBackbone(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb = self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            dropout=self.dropout,
            init_skip=self.init_skip,
            pred_len=self.pred_len,
            tree_depth=3,     # try 2–3 for ETTx
            leaf_kernel=5,
            overlap=8,
            causal=True,
        )
        # Kumaraswamy stick-breaking parameters
        hidden_dim = max(hidden_dim, 4 * self.K)
        hidden_dim = 512

        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None
        # self._init_diffusion(
        #     timesteps=max(4, min(8, self.pred_len // 16)),
        #     beta_start=1e-4,
        #     beta_end=2e-2,
        #     schedule="linear",   # or "cosine"
        # )
        self.num_pieces =4


    # def _init_diffusion(self, timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2, schedule: str = "linear"):
    #     # choose schedule
    #     T = int(max(1, timesteps))
    #     if schedule == "linear":
    #         betas = torch.linspace(beta_start, beta_end, T, device=self.backbone.class_linear.weight.device if hasattr(self.backbone, "class_linear") else None)
    #     elif schedule == "cosine":
    #         # Nichol & Dhariwal cosine schedule (often stabler)
    #         s = 0.008
    #         steps = torch.arange(T + 1, dtype=torch.float32, device=betas.device if 'betas' in locals() else None)
    #         f = torch.cos(((steps / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    #         a_bar = (f / f[0]).clamp(min=1e-8)
    #         betas = (1 - (a_bar[1:] / a_bar[:-1])).clamp(1e-8, 0.999)
    #     else:
    #         raise ValueError(f"Unknown schedule: {schedule}")

    #     # compute buffers in fp32 for stability
    #     betas  = betas.to(dtype=torch.float32)
    #     alphas = 1.0 - betas
    #     a_bar  = torch.cumprod(alphas, dim=0)
    #     a_bar_prev = F.pad(a_bar[:-1], (1, 0), value=1.0)

    #     # register buffers
    #     self.register_buffer("betas", betas)
    #     self.register_buffer("alphas", alphas)
    #     self.register_buffer("alphas_cumprod", a_bar)
    #     self.register_buffer("alphas_cumprod_prev", a_bar_prev)
    #     self.register_buffer("sqrt_alphas_cumprod", a_bar.sqrt())
    #     self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - a_bar).sqrt())
    #     self.register_buffer("sqrt_recip_alphas", (1.0 / alphas).sqrt())
    #     self.register_buffer(
    #         "posterior_variance",
    #         betas * (1.0 - a_bar_prev) / (1.0 - a_bar + 1e-8),
    #     )


    @staticmethod
    def _extract(buf: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """
        buf: [T], t: [B] long, returns [B,1,1] broadcast to x_shape
        """
        out = buf.gather(0, t.clamp_min(0).clamp_max(buf.size(0)-1))  # [B]
        return out.view(-1, 1, 1).expand(x_shape)


    def _compute_stick_breaking_weights(self, ssm, imf_bands=None, mode: str = "imf", tau: float = 1.0):
        """Compute mixture weights using Kumaraswamy stick-breaking."""
        B, T, C = ssm.shape
        ssm = ssm.transpose(1, 2)  # [B, C, T]
        # Kumaraswamy parameters
        a = F.softplus(self.v_a(ssm))
        b = F.softplus(self.v_b(ssm))
        a = a.permute(0, 2, 1).contiguous().view(B, T, C, self.K)  # [B,T,C,K]
        b = b.permute(0, 2, 1).contiguous().view(B, T, C, self.K)  # [B,T,C,K]
        # Sample from Kumaraswamy distribution
        u = torch.rand_like(a)
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)
        # Stick-breaking construction
        one_minus_v = 1 - v
        cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)
        denom = torch.cat([torch.ones_like(cumprod_1mv[..., :1]), cumprod_1mv[..., :-1]], dim=-1)
        #pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
        #denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
        pi = v * denom
        pi = pi / pi.sum(dim=-1, keepdim=True)
        return pi
        
    def encode(self, x, t=None, features=None):
        ssm = self.backbone(x, t, features)        # → [B, T, output_dim]
        ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len] 
        z, pi, mu_flat, logvar_flat, comp_idx = self.ssm_to_latent(ssm_f)  # → [B, T, K * latent_dim]
        return z, pi, mu_flat, logvar_flat, comp_idx
    


    def ssm_to_latent(self, ssm, pi=None):
        """
        Convert SSM features to latent space.
        This is a simplified version for compatibility with the original DPVAE.
        """
        B, T, C = ssm.shape
        if pi is None:
            # imf_bands = self.ssm2imf(ssm)      # → [B, T, C, K_IMP]
            pi = self._compute_stick_breaking_weights(ssm,imf_bands=None, mode="sb")  # → [B, T, K]
        # imf_bands = self.ssm2imf(ssm)  # you already have this; returns [B,T,C,K]
        # 3) Reorder to feed per-component heads: [B,T,K,C]
        # imf_kc = imf_bands.permute(0, 1, 3, 2).contiguous()
        # # 4) Run the simple heads **per k** (vectorized by reshaping)
        # x_flat = imf_kc.view(B*T*self.K, C)                 # [B*T*K, C]
        # mu_flat     = self.mu_head(x_flat).view(B, T, self.K, C)      # [B,T,K,C]
        # logvar_flat = self.logvar_head(x_flat).view(B, T, self.K, C)  # [B,T,K,C]

        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.input_dim)
        # mu_flat     = self.cbam_K_mu(mu_flat)          # [B,T,K,C] gated over K
        # logvar_flat = self.cbam_K_lv(logvar_flat)
        #logvar_flat= torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std_flat   = (0.5 * logvar_flat).exp()       # → [B, T, K, latent_dim]        
        # 4) Sample component index per timestep
        #comp_idx   = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        comp_idx = torch.multinomial(pi.reshape(-1, self.K), 1).view(B,T,C) 
        #    expand for gather:
        idx = comp_idx.unsqueeze(-1)#.expand(B, T, 1, self.input_dim)
        # # 5) Gather chosen μ and σ, then reparameterize
        mu_c = torch.gather(mu_flat.permute(0,1,3,2), 3, idx).squeeze(-1)            # [B,T,C]
        sd_c = torch.gather(std_flat.permute(0,1,3,2), 3, idx).squeeze(-1)           # [B,T,C]
        z = mu_c + sd_c * torch.randn_like(sd_c)
        return z, pi, mu_flat, logvar_flat, comp_idx
    


    def forecast(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor]=None,
            bxm: Optional[torch.Tensor]=None,
            bym: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            ssm = self.backbone(x)        # → [B, T, output_dim]
            ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len] 
            #z, _, _, _, _ = self.encode(x, tk, features=bxm)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bym)
            return ssm_f#.reshape(B, self.pred_len, C)            # last P steps

    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]
        ) -> torch.Tensor:
            ssm = self.backbone(x, tk, features=bxm)  # [B, seq_len, input_dim]
            #bands = self.ssm2imf(ssm)  
            # pi_imf = self._compute_stick_breaking_weights(ssm, imf_bands=bands, mode="imf", tau=1.0)  # [B,T,C,K]
            # z, _, _, _, _ = self.ssm_to_latent(ssm)#, pi_imf)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bxm)  # [B, seq_len, input_dim]
            return ssm #seq#.view(-1, seq_len, 1)  # reconstruct full sequence

    def forward(self, batch_x, batch_y, bxm=None, bym=None):
        """Pretrain forward pass with proper feature extraction and masking"""
        # Handle different batch structures
        # self.mask_step += 1
        tk = torch.zeros(batch_x.size(0), dtype=torch.long, device=batch_x.device)
        forecast = self.forecast(batch_x, tk, bxm, bym)  # Forecast future
        forecast_loss = F.mse_loss(forecast, batch_y, reduction='mean')  # MSE loss for reconstruction
        # recon = self.reconstruct(batch_x, tk, bxm)  # Forecast future
        # recon_x_loss = F.mse_loss(recon, batch_x, reduction='mean')
        # recon_y = self.reconstruct(batch_y, tk, bym)  # Forecast future
        # recon_y_loss = F.mse_loss(recon_y, batch_y, reduction='mean')
        # (logits_real, logits_fake), (D_real, D_fake) = self.discriminator([batch_y, forecast.detach()], tk, bym)
        # adv_loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        # loss = forecast_loss+ recon_x_loss+recon_y_loss + adv_loss  #+ 0.002 * kl  0.3*(recon_x_loss+recon_y_loss) +
        # B, L, C = batch_x.shape
        # ===== existing adversarial head at t=0 (optional – keep if you like) =====
        # (logits_real0, logits_fake0), (D_real0, D_fake0) = self.discriminator([batch_y, forecast.detach()], tk, bym)
        # adv_loss0 = -(torch.log(D_real0 + 1e-8) + torch.log(1.0 - D_fake0 + 1e-8)).mean()
        # T = self.betas.size(0)
        # # ===== NEW: one-step adversarial head at random t_adv =====
        # t_adv = torch.randint(low=0, high=T, size=(B,), device=batch_x.device)  # per-sample
        # fake_t = self._one_step_forecast_at_t(batch_x, t_adv, features=bxm)  # [B, P, C]

        # # --- Discriminator step uses detached fake ---
        # (logits_real_t, logits_fake_t), (D_real_t, D_fake_t) = self.discriminator([batch_y, fake_t.detach()], t_adv, bym)
        # adv_D_loss_t = -(torch.log(D_real_t + 1e-8) + torch.log(1.0 - D_fake_t + 1e-8)).mean()

        # # --- Generator step uses non-detached fake (same pass) ---
        # (logits_real_tg, logits_fake_tg), (D_real_tg, D_fake_tg) = self.discriminator([batch_y, fake_t], t_adv, bym)
        # adv_G_loss_t = -torch.log(D_fake_tg + 1e-8).mean()

        # ===== total loss (keep it small so it “nudges” only) =====
        # λ_adv = 0.1   # start small; tune 0.03–0.2
        loss = forecast_loss# + recon_x_loss + recon_y_loss #+ adv_loss
            # + λ_adv * adv_G_loss_t \
            # + 0.2 * adv_D_loss_t

        loss_dict = {
            'total_loss': loss,
            # 'recon_x_loss': recon_x_loss,
              # 'recon_y_loss': recon_y_loss,
            # 'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
 


    
    