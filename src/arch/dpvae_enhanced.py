
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from src.arch.transformer import Transformer
# from src.arch.fast_backbone import FastBackbone
from src.arch.layers.SEBlock import CBAMBlock
from src.arch.fast_backbone_DP import FastBackbone, TimeSplitBackbone
from typing import Union, List, Tuple


class DynamightDisciminatorTSB(nn.Module):
    """
    Discriminator that shares the time-split inductive bias:
    - Backbone: TimeSplitBackbone -> [B, L, C]
    - Head: temporal mean over L, small MLP over C -> scalar logit per sample
    - Output: (logits_real, logits_fake), (D_real, D_fake) for 2-input usage
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_features: int = 0,
        dropout: float = 0.0,
        init_skip: bool = True,
        tree_depth: int = 2,
        leaf_kernel: int = 7,
        overlap: int = 8,
        causal: bool = False,
        head_hidden_ratio: int = 2,   # C -> C//ratio -> 1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_features = num_features

        self.backbone = TimeSplitBackbone(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=input_dim,   # TSB returns [B,L,C]; this arg is kept for API symmetry
            num_features=num_features,
            dropout=dropout,
            init_skip=init_skip,
            tree_depth=tree_depth,
            leaf_kernel=leaf_kernel,
            overlap=overlap,
            causal=causal,
        )

        # Simple sequence-level head:
        # pool over time (mean over L), then MLP over channels C → scalar logit
        mid = max(1, input_dim // max(1, head_hidden_ratio))
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, mid),
            nn.GELU(),
            nn.Linear(mid, 1),
        )

        # Sigmoid for probability; keep logits for loss flexibility
        self.out_act = nn.Sigmoid()

    def _run_once(
        self,
        x_cat: torch.Tensor,
        t=None,
        features: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x_cat: [Btot, L, C], features: [Btot, L, F] or None
        returns: logits [Btot, 1], probs [Btot, 1]
        """
        # Backbone → [Btot, L, C]
        y = self.backbone(x_cat, t, features)  # [Btot, L, C]

        # Temporal average to get a per-sequence embedding [Btot, C]
        y_mean = y.mean(dim=1)

        # Sequence-level discriminator head
        logits = self.head(y_mean)              # [Btot, 1]
        probs  = self.out_act(logits)           # [Btot, 1]
        return logits, probs

    def forward(
        self,
        inputs: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        t=None,
        features: torch.Tensor = None,
    ):
        """
        inputs: a single tensor [B, L, C] or a list/tuple of tensors with same shape
                e.g., [real, fake] → concat along batch, single pass.
        features: optional time features [B, L, F] (will be repeated to match concat).
        returns:
            if 2 inputs:
                (logits_real, logits_fake), (D_real, D_fake)
            else:
                logits, probs
        """
        # Normalize to list
        if isinstance(inputs, (list, tuple)):
            tensors = list(inputs)
        else:
            tensors = [inputs]

        # Track batch sizes to split back
        sizes = [t.shape[0] for t in tensors]

        # Cat inputs (and features if provided)
        x_cat = torch.cat(tensors, dim=0)  # [sumB, L, C]

        if features is not None:
            if isinstance(inputs, (list, tuple)):
                # repeat same features for each branch if only one is given
                if features.shape[0] == sizes[0] and len(sizes) > 1:
                    features = torch.cat([features] * len(sizes), dim=0)
            # else: assume features already match x_cat

        # Run once
        logits, probs = self._run_once(x_cat, t, features)

        # Split back (if multiple inputs)
        if len(sizes) > 1:
            logits_s = list(torch.split(logits, sizes, dim=0))
            probs_s  = list(torch.split(probs,  sizes, dim=0))

            # Return exactly what your training step expects:
            # (logits_real, logits_fake), (D_real, D_fake)
            if len(logits_s) == 2:
                return (logits_s[0], logits_s[1]), (probs_s[0], probs_s[1])
            else:
                # General N-way: return lists
                return logits_s, probs_s
        else:
            return logits, probs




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


class CBAM_K_Mu(nn.Module):
    """
    Gating over mixture axis K for mu.
    x: [B, T, K, C]  -> gate: [B, T, 1, C]
    """
    def __init__(self, channels_c: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels_c // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels_c, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels_c, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, K, C]
        # statistics over K
        avg = x.mean(dim=2)            # [B, T, C]
        mx  = x.amax(dim=2)            # [B, T, C]
        attn = self.mlp(avg) + self.mlp(mx)     # [B, T, C]
        attn = torch.clamp(attn, 0.0, 1.0).unsqueeze(2)   # [B, T, 1, C]
        return x * attn


class CBAM_K_Lv(nn.Module):
    """Same as CBAM_K_Mu, kept separate for ablations/logging."""
    def __init__(self, channels_c: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels_c // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels_c, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels_c, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=2)    # [B, T, C]
        mx  = x.amax(dim=2)    # [B, T, C]
        attn = self.mlp(avg) + self.mlp(mx)
        attn = torch.clamp(attn, 0.0, 1.0).unsqueeze(2)  # [B, T, 1, C]
        return x * attn
# class CBAM_K_Mu(nn.Module):
#     """
#     CBAM-style gating over mixture component dim K for mu.
#     Input:  [B, T, K, C]
#     Output: same shape, but values gated along K.
#     """
#     def __init__(self, channels, reduction=4):
#         super().__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d((None, 1))   # pool over K
#         self.max_pool = nn.AdaptiveMaxPool2d((None, 1))
#         self.fc = nn.Sequential(
#             nn.Linear(channels, channels // reduction, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(channels // reduction, channels, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         # x: [B, T, K, C]
#         B, T, K, C = x.shape
#         # channel attention across K
#         avg_out = self.fc(self.avg_pool(x).squeeze(-2))  # [B,T,1,C]→[B,T,C]
#         max_out = self.fc(self.max_pool(x).squeeze(-2))
#         attn = self.sigmoid(avg_out + max_out).unsqueeze(-2)  # [B,T,1,C]
#         return x * attn.expand_as(x)


# class CBAM_K_Lv(nn.Module):
#     """
#     CBAM-style gating over mixture component dim K for logvar.
#     Identical to mu version but kept separate for clarity.
#     """
#     def __init__(self, channels, reduction=4):
#         super().__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d((None, 1))
#         self.max_pool = nn.AdaptiveMaxPool2d((None, 1))
#         self.fc = nn.Sequential(
#             nn.Linear(channels, channels // reduction, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(channels // reduction, channels, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         B, T, K, C = x.shape
#         avg_out = self.fc(self.avg_pool(x).squeeze(-2))
#         max_out = self.fc(self.max_pool(x).squeeze(-2))
#         attn = self.sigmoid(avg_out + max_out).unsqueeze(-2)
#         return x * attn.expand_as(x)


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
        hidden_dim = 64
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
            num_features=self.num_features,
            dropout=self.dropout,
            init_skip=self.init_skip,
            tree_depth=2,     # try 2–3 for ETTx
            leaf_kernel=7,
            overlap=8,
            causal=False,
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
                nn.Linear(hidden_dim,  self.K * input_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim,  self.K * input_dim),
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
        # self.discriminator = DynamightDisciminatorTSB(
        #     input_dim=self.input_dim,
        #     hidden_dim=self.hidden_dim,
        #     num_features=self.num_features,
        #     dropout=self.dropout,
        #     init_skip=self.init_skip,
        #     tree_depth=2,
        #     leaf_kernel=7,
        #     overlap=8,
        #     causal=False
        # )
        # 4) Denoiser SSM: the critic/denoiser on SSM features
        # self.denoiser = DynamightDenoiser(
        #     input_dim=self.input_dim,
        #     hidden_dim=self.hidden_dim,
        #     output_dim=self.input_dim,
        #     step_emb=self.step_emb,
        #     num_residual_blocks=self.num_residual_blocks,
        #     num_features=self.num_features,
        #     residual_block=self.residual_block,
        #     dropout=self.dropout,
        #     init_skip=self.init_skip,
        # )
        # self.denoiser = DynamightDenoiserTSB(
        #     input_dim=self.input_dim,
        #     hidden_dim=self.hidden_dim,
        #     num_features=self.num_features,
        #     dropout=self.dropout,
        #     init_skip=self.init_skip,
        #     tree_depth=2,
        #     leaf_kernel=7,
        #     overlap=8,
        #     causal=False
        # )

        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None
        # self._init_diffusion(
        #     timesteps=max(4, min(8, self.pred_len // 16)),
        #     beta_start=1e-4,
        #     beta_end=2e-2,
        #     schedule="linear",   # or "cosine"
        # )
        self.num_pieces =4
        self.cbam_K_mu = CBAM_K_Mu(C,reduction=4)
        self.cbam_K_lv = CBAM_K_Lv(C,reduction=4)

    def _init_diffusion(self, timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2, schedule: str = "linear"):
        # choose schedule
        T = int(max(1, timesteps))
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, T, device=self.backbone.class_linear.weight.device if hasattr(self.backbone, "class_linear") else None)
        elif schedule == "cosine":
            # Nichol & Dhariwal cosine schedule (often stabler)
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float32, device=betas.device if 'betas' in locals() else None)
            f = torch.cos(((steps / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
            a_bar = (f / f[0]).clamp(min=1e-8)
            betas = (1 - (a_bar[1:] / a_bar[:-1])).clamp(1e-8, 0.999)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # compute buffers in fp32 for stability
        betas  = betas.to(dtype=torch.float32)
        alphas = 1.0 - betas
        a_bar  = torch.cumprod(alphas, dim=0)
        a_bar_prev = F.pad(a_bar[:-1], (1, 0), value=1.0)

        # register buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", a_bar)
        self.register_buffer("alphas_cumprod_prev", a_bar_prev)
        self.register_buffer("sqrt_alphas_cumprod", a_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - a_bar).sqrt())
        self.register_buffer("sqrt_recip_alphas", (1.0 / alphas).sqrt())
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - a_bar_prev) / (1.0 - a_bar + 1e-8),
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
    
    def q_sample(self, z_start, t, noise=None):
        device = z_start.device
        if noise is None:
            noise = torch.randn_like(z_start, device=device)
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, z_start.shape )
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, z_start.shape )
        return (sqrt_alphas_cumprod_t * z_start + sqrt_one_minus_alphas_cumprod_t * noise )


    def _one_step_forecast_at_t(self, x, t_const, features=None):
        """
        Build ssm features, take ONE diffusion denoise step at the given t_const, then decode.
        Shapes:
        x: [B, L, C]
        t_const: [B] long in [0, T-1]
        Returns:
        y_fake_t: [B, self.pred_len, C]
        """
        B, L, C = x.shape
        # Backbone → full future features for the whole horizon (B, T_pred, C)
        ssm   = self.backbone(x, t_const, features)                               # [B, L, C’]
        s_all = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)             # [B, P, C]

        # Optional: add q-sample noise to match x_t distribution (kept no-op here)
        s_noisy = self.q_sample(s_all, t_const)
        # Latent + decode whole horizon (single shot)
        z, _, _, _, _ = self.ssm_to_latent(s_noisy)
        y_t = self.decoder(z, None)                                               # [B, P, C]
        return y_t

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
        ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)
        for p in range(self.num_pieces):
            # backbone on small window
            t_level = t_level +1
            s = ssm_f[:, p*CHUNK:(p+1)*CHUNK, :]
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
            tk: Optional[torch.Tensor]=None,
            bxm: Optional[torch.Tensor]=None,
            bym: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            # ssm = self.backbone(x, None, bxm)        # → [B, T, output_dim]
            # ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len] 
            z, _, _, _, _ = self.encode(x, tk, features=bxm)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bym)
            return z#.reshape(B, self.pred_len, C)            # last P steps

    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]
        ) -> torch.Tensor:
            ssm = self.backbone(x, tk, features=bxm)  # [B, seq_len, input_dim]
            #bands = self.ssm2imf(ssm)  
            # pi_imf = self._compute_stick_breaking_weights(ssm, imf_bands=bands, mode="imf", tau=1.0)  # [B,T,C,K]
            z, _, _, _, _ = self.ssm_to_latent(ssm)#, pi_imf)  # [B, seq_len, latent_dim]
            # seq = self.decoder(z, bxm)  # [B, seq_len, input_dim]
            return z#.view(-1, seq_len, 1)  # reconstruct full sequence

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
        loss = forecast_loss + recon_x_loss + recon_y_loss #+ adv_loss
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


    # @torch.no_grad()
    # def sample_latent(self, shape, feats=None):
    #     z = torch.randn(shape, device=self.device)
    #     for i in reversed(range(T)):
    #         t = torch.full((shape[0],), i, device=z.device, dtype=torch.long)
    #         # DDIM update (pick only one sampler implementation)
    #         noise_pred = self.denoiser(z, t, feats)
    #         a_bar_t    = extract(self.alphas_cumprod, t, z.shape)
    #         sqrt_a     = a_bar_t.sqrt()
    #         sqrt_1a    = (1 - a_bar_t).sqrt()
    #         x0_hat     = (z - sqrt_1a * noise_pred) / (sqrt_a + 1e-8)
    #         if i == 0: 
    #             z = x0_hat
    #         else:
    #             a_bar_prev = extract(self.alphas_cumprod_prev, t, z.shape)
    #             z = a_bar_prev.sqrt() * x0_hat + (1 - a_bar_prev).sqrt() * noise_pred
    #     return z
    
    
class DynamightDenoiserTSB(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_features=0, dropout=0.0,
                init_skip=True, tree_depth=2, leaf_kernel=7, overlap=8, causal=False):
        super().__init__()
        self.core = TimeSplitBackbone(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=input_dim,
            num_features=num_features,
            dropout=dropout,
            init_skip=init_skip,
            tree_depth=tree_depth,
            leaf_kernel=leaf_kernel,
            overlap=overlap,
            causal=causal
        )
    def forward(self, x, t, features=None):   # t is ignored inside
        return self.core(x, None, features)
