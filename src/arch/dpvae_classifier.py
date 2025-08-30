
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
# from src.arch.StateSpaceModel import BackboneModel#,ChannelSeparatedBackboneModel
# from src.arch.decoder import TimeSeriesTransformer
from src.arch.discriminator import DynamightDisciminator
from src.arch.transformer import Transformer
# from src.arch.fast_backbone import FastBackbone
from src.arch.layers.SEBlock import CBAMBlock
from src.arch.fast_backbone_DP import FastBackbone, TimeSplitBackbone
class TimeSeriesTransformer(nn.Module):
    def __init__(self,
        input_size,  # Number of input features per time step
        output_size,  # Number of output features per time step
        context_length,  # Length of the past context
        prediction_length,  # Length of the prediction horizon
        latent_dim,  # Embedding dimension
        depth,  # Transformer depth
        heads,  # Number of attention heads
        mlp_dim,  # MLP hidden dimension
        num_time_features=0,
        dropout=0.0,  # Dropout rate
    ):
        super(TimeSeriesTransformer, self).__init__()
        self.input_size = input_size
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=num_time_features
        self.time_embedding = nn.Linear(num_time_features, latent_dim)
        self.past_values_embedding = nn.Linear(self.input_size, latent_dim)
        self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)
        # Final projection
        self.projection = nn.Linear(latent_dim, output_size)
        cbam_kernel = 7
        cbam_ratio  = 1
        use_cbam_pre  = True
        self.cbam_pre  = CBAM1D(input_size, kernel_size=cbam_kernel, ratio=cbam_ratio) if use_cbam_pre  else nn.Identity()



    
    def forward(
        self,
        past_values,
        past_time_features = None,
    ):
        batch_size, sequence_length = past_values.shape[:2]
        x = self.cbam_pre(past_values)
        # Handle time features
        if past_time_features is not None:
            # Ensure correct shape for time features
            if past_time_features.ndim == 2:  # Flattened shape
                num_time_features = self.num_time_features
                past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
            past_values = self.past_values_embedding(past_values)  # Map to latent space
            #print('past_values 2', past_values.shape)
            time_features = self.time_embedding(past_time_features)  # Embed time features
           #print('time_features', time_features.shape)
            x = past_values+ time_features  # Combine past values with time features
        else:
            x = past_values  # Use only past values if no time features are provided
            x = self.past_values_embedding(past_values)  # Map to latent space
        # print('x', x.shape)
        # Process with Transformer
        x = self.transformer(x)
        predictions = self.projection(x)  # Only project prediction window
        return predictions

class CBAM1D(nn.Module):
    """
    Wrapper to apply your CBAMBlock (defined for [B,N,K,T]) on [B,L,D] tensors.
    Maps: N=L (time), K=D (features), T=1 dummy.
    """
    def __init__(self, dim, kernel_size=7, ratio=1):
        super().__init__()
        self.cbam = CBAMBlock(spatial_attention_kernel_size=kernel_size,
                              K_IMP=dim, ratio=ratio)

    def forward(self, x):  # x: [B, L, D]
        B, L, D = x.shape
        x4 = x.view(B, L, D, 1)          # [B, N=L, K=D, T=1]
        y4 = self.cbam(x4)
        return y4.view(B, L, D)
class CBAMoverK(nn.Module):
    """CBAM-style attention across the mixture dimension K for each (B,T,C)."""
    def __init__(self, K, ratio=2):
        super().__init__()
        # channel (K) attention via squeeze-excite on K
        hidden = max(1, K // ratio)
        self.mlp = nn.Sequential(
            nn.Linear(K, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, K, bias=False),
            nn.Sigmoid()
        )
        # simple spatial (over C) not strictly needed; keep component-only focus
    def forward(self, x_btkc):  # [B,T,K,C]
        B,T,K,C = x_btkc.shape
        # global avg over C to summarize each component
        s = x_btkc.mean(dim=-1)                 # [B,T,K]
        w = self.mlp(s)                         # [B,T,K] in [0,1]
        return x_btkc * w.unsqueeze(-1)         # gate each component per (B,T)



class DPVAEClassifier(nn.Module):
    """
    Wrap a dpvae 'backbone' for classification.
    Forward returns logits [B, num_classes].
    """
    def __init__(self, backbone, feat_dim: int, num_classes: int, pool: str = "mean", dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone            # must return features [B, T, feat_dim]
        self.pool = pool
        hid = max(64, min(4 * feat_dim, 512))
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hid, num_classes),
        )

    def _temporal_pool(self, x: torch.Tensor, padding_mask: torch.Tensor | None):
        # x: [B, T, C]
        if padding_mask is not None:
            m = padding_mask.unsqueeze(-1).to(dtype=x.dtype)      # [B, T, 1]
            s = (x * m).sum(dim=1)                                # [B, C]
            z = m.sum(dim=1).clamp_min(1.0)                       # [B, 1]
            out = s / z
        else:
            out = x.mean(dim=1)
        return out

    def forward(self, batch_x, padding_mask=None, *_unused):
        """
        batch_x: [B, T, C]
        padding_mask: [B, T] with 1=keep, 0=pad
        """
        # Get features from the dpvae backbone.
        # Your backbone forward signature was backbone(x, tk, features=...) → [B, T, C_out]
        feats = self.backbone(batch_x, None, features=None)       # no forecasting here!
        pooled = self._temporal_pool(feats, padding_mask)         # [B, C_out]
        return self.head(pooled)                                  # [B, num_classes]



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
        self.backbone = FastBackbone(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
            use_tree=True,
            tree_depth=3
        )
        
        # Kumaraswamy stick-breaking parameters
        hidden_dim = max(hidden_dim, 4 * self.K)
        hidden_dim = 512

        C = input_dim
        self.v_a = nn.Conv1d(in_channels=C, out_channels=C*self.K, kernel_size=1, groups=C, bias=True)
        self.v_b = nn.Conv1d(in_channels=C, out_channels=C*self.K, kernel_size=1, groups=C, bias=True)

        # # Projection from input_dim to latent_dim
        self.latent_projection = nn.Linear(input_dim, latent_dim)
        
        # Gaussian parameter heads
        self.mu_head = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_dim, self.K * input_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim, self.K * input_dim),
        )
        # 3) Transformer Decoder: autoregressive sequence decoder
        self.decoder = TimeSeriesTransformer(
            input_size=self.output_dim,
            output_size=self.output_dim,
            context_length=self.seq_len,
            prediction_length=self.pred_len,
            latent_dim=self.latent_dim,
            depth=1,
            heads=12,
            mlp_dim=128,
            dropout=0.2,
            num_time_features=self.num_features,
        )
        self.discriminator = DynamightDisciminator(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
            use_tree=True,
            tree_depth=2
        )
        # 4) Denoiser SSM: the critic/denoiser on SSM features
        self.denoiser = DynamightDenoiser(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
            use_tree=True,
            tree_depth=2
        )
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None
        self._init_diffusion(timesteps=min(8, pred_len//24), beta_start=1e-4, beta_end=2e-2)
        # self.pi_gain = nn.Parameter(torch.ones(1, 1, 1, self.K))
        # self.pi_bias = nn.Parameter(torch.zeros(1, 1, 1, self.K))
        self.cbam_K_mu = CBAMoverK(self.K, ratio=2)
        self.cbam_K_lv = CBAMoverK(self.K, ratio=2)

    def _init_diffusion(self, timesteps: int, beta_start: float, beta_end: float):
        T = max(1, timesteps)
        betas = torch.linspace(beta_start, beta_end, T)
        pieces = max(1, self.pred_len // max(1, T))
        while self.pred_len % pieces != 0 and pieces > 1:
            pieces -= 1
        self.num_pieces = pieces
        self.CHUNK = self.pred_len // self.num_pieces
        alphas = 1.0 - betas
        a_bar  = torch.cumprod(alphas, dim=0)

        # register as buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", a_bar)
        self.register_buffer("alphas_cumprod_prev", F.pad(a_bar[:-1], (1, 0), value=1.0))
        self.register_buffer("sqrt_alphas_cumprod", a_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - a_bar).sqrt())
        self.register_buffer("sqrt_recip_alphas", (1.0 / alphas).sqrt())
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - a_bar + 1e-8),
        )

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
        # if mode == "imf" and imf_bands is not None:
        #     # per-band "energy" (abs is robust; you can use squared too)
        #     energy = imf_bands.abs()                         # [B,T,C,K]

        #     # ---- Smooth over time T with avg_pool1d properly ----
        #     # reshape to (N, C=1, L=T) with N = B*C*K
        #     e_flat = energy.permute(0, 2, 3, 1).contiguous() # [B,C,K,T]
        #     e_flat = e_flat.view(B * C * K, 1, T)            # [B*C*K, 1, T]
        #     e_smooth = F.avg_pool1d(e_flat, kernel_size=5, stride=1, padding=2)  # [B*C*K,1,T]
        #     e_smooth = e_smooth.view(B, C, K, T).permute(0, 3, 1, 2).contiguous()  # [B,T,C,K]

        #     logits = e_smooth * self.pi_gain + self.pi_bias   # [B,T,C,K]
        #     pi = F.softmax(logits / max(1e-6, tau), dim=-1)   # [B,T,C,K]
        #     return pi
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
        # IMF-mixed feature to feed Gaussian heads (expect [B,T,C])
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
        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.input_dim)
        mu_flat     = self.cbam_K_mu(mu_flat)          # [B,T,K,C] gated over K
        logvar_flat = self.cbam_K_lv(logvar_flat)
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
    

    def encode_ar(self, x, t=None, features=None):
        B, L, C = x.shape        
        device = x.device
        T = self.betas.size(0)
        t_level =0 
        z_buf, pi_buf, mu_buf, lv_buf, idx_buf = [], [], [], [], []
        ssm   = self.backbone(x, t, features)
        for p in range(self.num_pieces):
            # backbone on small window
            t_level = t_level +1
            s = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)[:, p*self.CHUNK:(p+1)*self.CHUNK, :]
            # 1 light refinement
            t_const = torch.full((B,), min(T-1, int(t_level)), device=device, dtype=torch.long)
            sqrt_ab   = self._extract(self.sqrt_alphas_cumprod, t_const, s.shape)
            sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t_const, s.shape)
            eps_hat   = self.denoiser(s, t_const, None if features is None else features[:, L+p*self.CHUNK:L+(p+1)*self.CHUNK, :])
            s         = (s - sqrt_1mab * eps_hat) / (sqrt_ab)
            # latent & decode chunk
            z_k, pi_k, mu_k, lv_k, idx_k = self.ssm_to_latent(s)                   # [B,CHUNK,...]
            z_buf.append(z_k); pi_buf.append(pi_k); mu_buf.append(mu_k); lv_buf.append(lv_k); idx_buf.append(idx_k)
        return (torch.cat(z_buf, 1),
                torch.cat(pi_buf, 1),
                torch.cat(mu_buf, 1),
                torch.cat(lv_buf, 1),
                torch.cat(idx_buf, 1))


    def forecast(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]=None,
            bym: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            # z, _, _, _, _ = self.encode(x, tk, features=bxm)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bym)

            ssm = self.backbone(x, tk, features=bxm)        # → [B, T, output_dim]
            ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len] 
            return ssm_f#.reshape(B, self.pred_len, C)            # last P steps




    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]
        ) -> torch.Tensor:
            ssm = self.backbone(x, tk, features=bxm)  # [B, seq_len, input_dim]
            # z, _, _, _, _ = self.ssm_to_latent(ssm)#, pi_imf)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bxm)  # [B, seq_len, input_dim]
            return ssm#seq#.view(-1, seq_len, 1)  # reconstruct full sequence



    def forward(self, batch_x, batch_y, bxm=None, bym=None):
        """Pretrain forward pass with proper feature extraction and masking"""
        # Handle different batch structures
        # self.mask_step += 1
        tk = torch.zeros(batch_x.size(0), dtype=torch.long, device=batch_x.device)
        forecast = self.forecast(batch_x, tk, bxm, bym)  # Forecast future
        forecast_loss = F.mse_loss(forecast, batch_y, reduction='mean')  # MSE loss for reconstruction
        recon = self.reconstruct(batch_x, tk, bxm)  # Forecast future
        recon_x_loss = F.mse_loss(recon, batch_x, reduction='mean')
        recon_y = self.reconstruct(batch_y, tk, bym)  # Forecast future
        recon_y_loss = F.mse_loss(recon_y, batch_y, reduction='mean')
        (logits_real, logits_fake), (D_real, D_fake) = self.discriminator([batch_y, forecast.detach()], tk, bym)
        adv_loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        # with torch.no_grad():
        #     ssm = self.backbone(batch_x, tk, features=bxm)                # [B,L,C]
        #     ssm_f_prior = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # [B,P,C]
        # ssm_f_prior = ssm_f_prior.detach()
        loss = forecast_loss+ recon_x_loss+recon_y_loss+ adv_loss #+diff_loss #+ 0.002 * kl  0.3*(recon_x_loss+recon_y_loss) +
        loss_dict = {
            'total_loss': loss,
            # 'recon_x_loss': recon_x_loss,
              # 'recon_y_loss': recon_y_loss,
            # 'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
 


    # def forecast(
    #     self,
    #     x: torch.Tensor,          # [B,L,C] context only
    #     tk: Optional[torch.Tensor],
    #     bxm: Optional[torch.Tensor] = None,   # [B,L,F] time features for past (optional)
    #     bym: Optional[torch.Tensor] = None,   # [B,P,F] time features for future (optional)
    #     num_pieces: int = 4,
    #     num_steps: int = 4,
    # ) -> torch.Tensor:
    #     """
    #     Inference: sample future in 'num_pieces' autoregressive chunks via T=num_steps reverse steps.
    #     Returns y_hat: [B,P,C]
    #     """
    #     self._ensure_diffusion_buffers()  # creates schedule if missing

    #     B, L, C = x.shape
    #     P = self.pred_len

    #     # 1) context latent → prior future latent (deterministic prior)
    #     ssm = self.backbone(x, tk, features=bxm)                          # [B,L,C]
    #     ssm_f_prior = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # [B,P,C]

    #     # split horizon
    #     piece_len = math.ceil(P / num_pieces)
    #     y_chunks = []
    #     start = 0

    #     for piece_idx in range(num_pieces):
    #         end = min(P, start + piece_len)
    #         if start >= end: break

    #         # per-piece prior
    #         z0_prior = ssm_f_prior[:, start:end, :]            # [B,Sp,C]
    #         Sp = z0_prior.size(1)

    #         # reverse sampling (DDPM-ish) from noise
    #         z = torch.randn_like(z0_prior)                     # start from noise
    #         # choose a short ladder of timesteps (e.g., evenly spaced)
    #         T = self.betas.size(0)
    #         ts = torch.linspace(T-1, 0, steps=num_steps, device=x.device, dtype=torch.long)

    #         for i in range(num_steps):
    #             t = ts[i].repeat(B)                            # [B]
    #             # predict noise
    #             eps_hat = self.denoiser(z, t, features=(bym[:, start:end, :] if bym is not None else None))  # [B,Sp,C]

    #             a_bar_t = self._extract(self.alphas_cumprod, t, z.shape)
    #             sqrt_a  = a_bar_t.sqrt()
    #             sqrt_1a = (1.0 - a_bar_t).sqrt()
    #             # x0 estimate
    #             x0_hat = (z - sqrt_1a * eps_hat) / (sqrt_a + 1e-8)

    #             if i == num_steps - 1:
    #                 z = x0_hat
    #             else:
    #                 t_prev = ts[i+1].repeat(B)
    #                 a_bar_prev = self._extract(self.alphas_cumprod, t_prev, z.shape)
    #                 # DDPM update
    #                 z = a_bar_prev.sqrt() * x0_hat + (1.0 - a_bar_prev).sqrt() * eps_hat

    #         # decode this piece from denoised latent
    #         y_piece = self.decoder(z, past_time_features=(bym[:, start:end, :] if bym is not None else None))  # [B,Sp,C]
    #         y_chunks.append(y_piece)
    #         start = end

    #     y_hat = torch.cat(y_chunks, dim=1)[:, :P, :]  # [B,P,C]
    #     return y_hat



    # def reconstruct(
    #         self,
    #         x: torch.Tensor,
    #         t: Optional[torch.Tensor],
    #         features: Optional[torch.Tensor],
    #     ):
    #     """
    #     AR-style diffusion refinement over the *past* sequence, then decode.
    #     x          : [B, L, C]
    #     bxm        : [B, L(+...), F] or None (exogenous features)
    #     return_latents: if True, also return (z, pi, mu, lv, idx)
    #     """
    #     B, L, C = x.shape
    #     device  = x.device
    #     CHUNK   = self.CHUNK
    #     G       = int(L//CHUNK)  # num chunks
    #     Td      = int(self.betas.size(0))

    #     # backbone once
    #     s_all   = self.backbone(x, t, features)                                   # [B, L, C]

    #     # reshape to [B*G, CHUNK, C]
    #     s_flat = s_all.view(B, G, CHUNK, C).reshape(B * G, CHUNK, C)

    #     # per-chunk diffusion times → [B*G]
    #     t_per_chunk = torch.full((G,), int(0.10 * (Td - 1)), dtype=torch.long, device=device)
    #     t_flat      = t_per_chunk.unsqueeze(0).expand(B, G).reshape(-1)         # [B*G]

    #     # optional feature slices for the future horizon, reshaped to [B*G, CHUNK, F]
    #     f_flat = None
    #     if features is not None:
    #         f_future = features[:, L:L+P, :]                                    # [B, P, F]
    #         F = f_future.shape[-1]
    #         f_flat = f_future.view(B, G, CHUNK, F).reshape(B * G, CHUNK, F)     # [B*G, CHUNK, F]

    #     # one light refinement at t_flat
    #     sqrt_ab   = self._extract(self.sqrt_alphas_cumprod,           t_flat, s_flat.shape)
    #     sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t_flat, s_flat.shape)
    #     eps_hat   = self.denoiser(s_flat, t_flat, f_flat)                        # [B*G, CHUNK, C]
    #     s_clean   = (s_flat - sqrt_1mab * eps_hat) / (sqrt_ab + 1e-12)           # [B*G, CHUNK, C]

    #     # latent heads (kept as-is; swap in IMF if you want)
    #     z_k, pi_k, mu_k, lv_k, idx_k = self.ssm_to_latent(s_clean)               # [B*G, CHUNK, …]

    #     # fuse back to [B, P, …]
    #     z   = z_k.view(B, G, CHUNK, C).reshape(B, L, C)
    #     # decode
    #     seq = self.decoder(z, features)  # [B, P, C] for forecast (or [B, L, C] if used in reconstruct)
    #     return seq


class DynamightDenoiser(FastBackbone):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        step_emb,
        num_residual_blocks,
        num_features,
        residual_block="dwglu", 
        dropout=0.0,
        init_skip=True,
        kernel_size=5,
        causal=False,
            use_tree=True,
            tree_depth=2
    ):
        # Store additional parameters for this class
        self.kernel_size = kernel_size
        self.causal = causal
        
        # Call parent constructor with only the parameters it accepts
        super().__init__(
            input_dim,
            hidden_dim,
            output_dim,
            step_emb,
            num_residual_blocks,
            num_features,
            residual_block,
            dropout,
            init_skip,
            use_tree=use_tree,
            tree_depth=tree_depth
        )


    def forward(self, x, t, features=None):
        out = super().forward(x, t, features)
        return out
