
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
# from src.arch.StateSpaceModel import BackboneModel#,ChannelSeparatedBackboneModel
# from src.arch.decoder import TimeSeriesTransformer
from src.arch.discriminator import DynamightDisciminator
from src.arch.transformer import Transformer
from src.arch.fast_backbone import FastBackbone
from src.arch.StateSpaceModel import SinusoidalPositionEmbeddings

# from src.arch.fast_backbone_DP import FastBackbone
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

    
    def forward(
        self,
        past_values,
        past_time_features = None,
    ):
        batch_size, sequence_length = past_values.shape[:2]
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
        )
        
        # Kumaraswamy stick-breaking parameters
        hidden_dim = max(hidden_dim, 4 * self.K)
        # self.v_a = nn.Sequential(
        #         nn.Linear(input_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Dropout(self.dropout),
        #         nn.Linear(hidden_dim, self.K * input_dim),
        # )
        # self.v_b = nn.Sequential(
        #         nn.Linear(input_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Dropout(self.dropout),
        #         nn.Linear(hidden_dim, self.K * input_dim),
        # )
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
        )
        # 4) Denoiser SSM: the critic/denoiser on SSM features
        self.denoiser = TinyDenoiser(
            num_channels=self.input_dim,        # C
            step_emb_dim=64,                    # small
            feat_dim=self.num_features or 0,    # 0 if none
            hidden=128                          # small MLP
        )
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None
        self._init_diffusion(timesteps=min(4, pred_len//24), beta_start=1e-4, beta_end=2e-2)
        
            # input_dim=self.input_dim,
            # hidden_dim=self.hidden_dim,
            # output_dim=self.input_dim,
            # step_emb=self.step_emb,
            # num_residual_blocks=self.num_residual_blocks,
            # num_features=self.num_features,
            # residual_block=self.residual_block,
            # dropout=self.dropout,
            # init_skip=self.init_skip,

    def _init_diffusion(self, timesteps: int, beta_start: float, beta_end: float):
        T = max(1, timesteps)
        betas = torch.linspace(beta_start, beta_end, T)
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

    def effective_rf(kernel_size, dilations):
        # conv-only RF (no pooling): 1 + Σ (k-1)*d
        return 1 + sum((kernel_size - 1) * d for d in dilations)


    @staticmethod
    def _extract(buf: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """
        buf: [T], t: [B] long, returns [B,1,1] broadcast to x_shape
        """
        out = buf.gather(0, t.clamp_min(0).clamp_max(buf.size(0)-1))  # [B]
        return out.view(-1, 1, 1).expand(x_shape)

    def _compute_stick_breaking_weights(self, ssm):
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
        
    # def encode(self, x, t=None, features=None):
    #     ssm = self.backbone(x, t, features)        # → [B, T, output_dim]


    #     ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len]
    #     # sample timestep per sample
    #     T = self.betas.size(0)
    #     t = torch.randint(0, T, (x.size(0),), device=x.device, dtype=torch.long)
    #     eps       = torch.randn_like(ssm_f)
    #     sqrt_ab   = self._extract(self.sqrt_alphas_cumprod, t, ssm_f.shape)
    #     sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, ssm_f.shape)
    #     ssmf_t    = sqrt_ab * ssm_f + sqrt_1mab * eps                # [B,P,C]
    #     # predict noise with denoiser (condition with future features bym if you have them)
    #     eps_hat = self.denoiser(ssmf_t, t, features)                   # [B,P,C]
    #     ssm_f = (ssmf_t - sqrt_1mab * eps_hat) / (sqrt_ab)      # [B,P,C]

    #     z, pi, mu_flat, logvar_flat, comp_idx = self.ssm_to_latent(ssm_f)  # → [B, T, K * latent_dim]

    #     return z, pi, mu_flat, logvar_flat, comp_idx

    def encode_ar(self, x, t=None, features=None, num_pieces=24, inner_refine=4, t_level=1, infer_sigma=0.02):
        """
        Chunked autoregressive encode:
        - Split pred_len into `num_pieces` contiguous chunks
        - For each chunk:
            1) run backbone once to get SSM, take next CHUNK features via forecast_fc
            2) refine that whole chunk with `inner_refine` tiny denoise steps (DDIM-like, constant t)
            3) map clean chunk to latent → decode chunk
            4) roll context by CHUNK and continue
        Shapes:
        x        : [B, L, C]
        features : [B, L+P, F] or None
        Returns:
        z_all   : [B, P, C]
        pi_all  : [B, P, K, C] or [B,P,K] depending on your pi
        mu_all  : [B, P, K, C]
        lv_all  : [B, P, K, C]
        idx_all : [B, P, C]
        """
        B, L, C = x.shape
        P = self.pred_len
        assert P % num_pieces == 0, "pred_len must be divisible by num_pieces"
        CHUNK = P // num_pieces
        device = x.device
        T = self.betas.size(0)
        t_const = torch.full((B,), min(T-1, int(t_level)), device=device, dtype=torch.long)

        ctx = x.clone()  # rolling context [B,L,C]

        z_buf, pi_buf, mu_buf, lv_buf, idx_buf, y_buf = [], [], [], [], [], []

        for p in range(num_pieces):
            # (1) SSM → next CHUNK features
            ssm = self.backbone(ctx, t, features[:, :L, :] if features is not None else None)     # [B,L,C]
            ssm_f_full = self.forecast_fc(ssm.transpose(1,2)).transpose(1,2)                      # [B,P,C]
            s_chunk = ssm_f_full[:, 0:CHUNK, :]                                                   # [B,CHUNK,C]

            # (2) inner cheap refinements on the whole chunk
            # start with a tiny noisy variant for robustness
            s = s_chunk + infer_sigma * torch.randn_like(s_chunk)
            for _ in range(inner_refine):
                sqrt_ab   = self._extract(self.sqrt_alphas_cumprod,        t_const, s.shape)
                sqrt_1mab = self._extract(self.sqrt_one_minus_alphas_cumprod, t_const, s.shape)
                eps_hat   = self.denoiser(s, t_const,
                                        features[:, L + p*CHUNK : L + (p+1)*CHUNK, :]
                                        if features is not None else None)                      # [B,CHUNK,C]
                s = (s - sqrt_1mab * eps_hat) / (sqrt_ab + 1e-8)                                   # [B,CHUNK,C]

            # (3) ssm_to_latent on the cleaned chunk → decode chunk
            z_k, pi_k, mu_k, lv_k, idx_k = self.ssm_to_latent(s)                                  # [B,CHUNK,...]
            y_k = self.decoder(z_k,
                            features[:, L + p*CHUNK : L + (p+1)*CHUNK, :]
                            if features is not None else None)                                 # [B,CHUNK,C]

            # collect
            z_buf.append(z_k); pi_buf.append(pi_k); mu_buf.append(mu_k)
            lv_buf.append(lv_k); idx_buf.append(idx_k); y_buf.append(y_k)

            # (4) roll context by CHUNK
            ctx = torch.cat([ctx[:, CHUNK:, :], y_k], dim=1)                                      # [B,L,C]

        # concat along time
        z_all   = torch.cat(z_buf,  dim=1)            # [B,P,C]
        pi_all  = torch.cat(pi_buf, dim=1)            # [B,P,...]
        mu_all  = torch.cat(mu_buf, dim=1)            # [B,P,K,C]
        lv_all  = torch.cat(lv_buf, dim=1)            # [B,P,K,C]
        idx_all = torch.cat(idx_buf, dim=1)           # [B,P,C]
        # Optionally also return y concatenation if you want the forecast:
        # y_all = torch.cat(y_buf, dim=1)             # [B,P,C]

        return z_all, pi_all, mu_all, lv_all, idx_all


    
    def ssm_to_latent(self, ssm):
        """
        Convert SSM features to latent space.
        This is a simplified version for compatibility with the original DPVAE.
        """
        B, T, C = ssm.shape
        pi = self._compute_stick_breaking_weights(ssm)  # → [B, T, K]

        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std_flat   = (0.5 * logvar_flat).exp()       # → [B, T, K, latent_dim]
        comp_idx = torch.multinomial(pi.reshape(-1, self.K), 1).view(B,T,C) 
        #    expand for gather:
        idx = comp_idx.unsqueeze(-1)#.expand(B, T, 1, self.input_dim)
        # # 5) Gather chosen μ and σ, then reparameterize
        # chosen_mu   = torch.gather(mu_flat,    2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        # chosen_std  = torch.gather(std_flat,   2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        # eps         = torch.randn_like(chosen_std)
        # z           = chosen_mu + chosen_std * eps    

        mu_c = torch.gather(mu_flat.permute(0,1,3,2), 3, idx).squeeze(-1)            # [B,T,C]
        sd_c = torch.gather(std_flat.permute(0,1,3,2), 3, idx).squeeze(-1)           # [B,T,C]
        z = mu_c + sd_c * torch.randn_like(sd_c)
        return z, pi, mu_flat, logvar_flat, comp_idx
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick (for compatibility)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    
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
            z, _, _, _, _ = self.encode_ar(x, tk, features=bxm)  # [B, seq_len, latent_dim]
            seq = self.decoder(z, bym)
            return seq#.reshape(B, self.pred_len, C)            # last P steps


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




    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]
        ) -> torch.Tensor:
            ssm = self.backbone(x, tk, features=bxm)  # [B, seq_len, input_dim]
            z, _, _, _, _ = self.ssm_to_latent(ssm)  # [B, seq_len, latent_dim]
            # seq_len = self.seq_len if bxm.size(1)==self.seq_len else self.pred_len
            # bxm = bxm.view(self.C, -1, seq_len, self.num_features) if bxm is not None else None
            # seq = self.decoder(z.view(-1,seq_len,self.C), bxm[0,...])
            seq = self.decoder(z, bxm)  # [B, seq_len, input_dim]
            return seq#.view(-1, seq_len, 1)  # reconstruct full sequence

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
        loss = forecast_loss+ recon_x_loss+recon_y_loss + adv_loss #+diff_loss #+ 0.002 * kl  0.3*(recon_x_loss+recon_y_loss) +
        loss_dict = {
            'total_loss': loss,
            # 'recon_x_loss': recon_x_loss,
              # 'recon_y_loss': recon_y_loss,
            # 'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
    
    @torch.no_grad()
    def sample_latent(self, shape, feats=None):
        z = torch.randn(shape, device=self.device)
        for i in reversed(range(T)):
            t = torch.full((shape[0],), i, device=z.device, dtype=torch.long)
            # DDIM update (pick only one sampler implementation)
            noise_pred = self.denoiser(z, t, feats)
            a_bar_t    = self.extract(self.alphas_cumprod, t, z.shape)
            sqrt_a     = a_bar_t.sqrt()
            sqrt_1a    = (1 - a_bar_t).sqrt()
            x0_hat     = (z - sqrt_1a * noise_pred) / (sqrt_a + 1e-8)
            if i == 0: 
                z = x0_hat
            else:
                a_bar_prev = self.extract(self.alphas_cumprod_prev, t, z.shape)
                z = a_bar_prev.sqrt() * x0_hat + (1 - a_bar_prev).sqrt() * noise_pred
        return z
class TinyDenoiser(nn.Module):
    """
    Super-cheap denoiser for x_t in [B, P, C]:
      eps_hat = gamma(t, feats) * x_t + beta(t, feats)
    No convs; per-channel FiLM predicted from timestep (and optional pooled features).
    """
    def __init__(self, num_channels, step_emb_dim=64, feat_dim=0, hidden=128):
        super().__init__()
        self.num_channels = num_channels

        # sinusoidal t-embedding -> small MLP
        self.t_embed = SinusoidalPositionEmbeddings(step_emb_dim)
        self.t_mlp = nn.Sequential(
            nn.Linear(step_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )

        # optional features: mean-pool over time, then 2-layer MLP to hidden
        self.use_feats = feat_dim > 0
        if self.use_feats:
            self.f_mlp = nn.Sequential(
                nn.Linear(feat_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )

        # project hidden -> (gamma, beta) per channel
        self.head = nn.Linear(hidden, 2 * num_channels)

        # init gamma near 0 to start as pure shift (stable)
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            self.head.bias.zero_()

    def forward(self, x_t, t, feats=None):
        """
        x_t:   [B, P, C]   (noisy signal in diffusion space)
        t:     [B] or scalar long
        feats: [B, P, F] or None   (optional time features for conditioning)
        """
        B, P, C = x_t.shape
        if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
            t = torch.full((B,), int(t), dtype=torch.long, device=x_t.device)

        # time embedding -> [B, H]
        h = self.t_mlp(self.t_embed(t))  # [B, hidden]

        # optional feature conditioning: mean-pool over time first
        if self.use_feats and feats is not None:
            f = feats.mean(dim=1)        # [B, F]
            h = h + self.f_mlp(f)        # simple fusion

        gb = self.head(h)                # [B, 2C]
        gamma, beta = gb.chunk(2, dim=-1)  # [B,C], [B,C]

        # broadcast over time P
        eps_hat = gamma[:, None, :] * x_t + beta[:, None, :]
        return eps_hat

# class DynamightDenoiser(FastBackbone):
#     def __init__(
#         self,
#         input_dim,
#         hidden_dim,
#         output_dim,
#         step_emb,
#         num_residual_blocks,
#         num_features,
#         residual_block="s4", 
#         dropout=0.0,
#         init_skip=True,
#         kernel_size=5,
#         causal=False,
#     ):
#         # Store additional parameters for this class
#         self.kernel_size = kernel_size
#         self.causal = causal
        
#         # Call parent constructor with only the parameters it accepts
#         super().__init__(
#             input_dim,
#             hidden_dim,
#             output_dim,
#             step_emb,
#             num_residual_blocks,
#             num_features,
#             residual_block,
#             dropout,
#             init_skip
#         )


#     def forward(self, x, t, features=None):
#         out = super().forward(x, t, features)
#         return out


