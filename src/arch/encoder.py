import math
import torch
import torch.nn as nn
from src.arch.s4 import S4

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
#from mamba_ssm import Mamba
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None
from src.arch.s4 import S4
from src.arch.StateSpaceModel import BackboneModel
from src.arch.channel_separated_backbone import ChannelSeparatedBackbone, DPADChannelTree
from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.fast_backbone import FastBackbone
from torch.distributions import Categorical
from src.arch.layers.MCD import MCD
from src.arch.layers.SEBlock import SEBlock
from src.arch.layers.Attention import MultiHeadSelfAttention
from src.arch.D_PAD_SEBlock import TreeBlock
MAX_V = 1.0 - 1e-3
MAX_AB = 10  # or some reasonable upper‐bound for a,b
EPS = 1e-3
LOGIT_CLAMP = 10.0     # avoid extreme logits
MU_CLAMP = 1e2         # reasonable bound on means
LOGVAR_CLAMP = 8.0     # keep log-variance in [–16, +8


class EnhancedDPVAEEncoder(nn.Module):
    def __init__(self, tree_kwargs, latent_dim, num_levels, stick_alpha=1.0):
        super().__init__()
        self.num_levels = num_levels
        self.tree = TreeBlock(**tree_kwargs)  # produces hierarchical decomposition features
        self.latent_dim = latent_dim
        self.K = 4  # mixture components per level, adjust
        self.alpha = stick_alpha

        # Per-level Gaussian heads
        self.mu_heads = nn.ModuleList([nn.Linear(tree_kwargs["input_len"], self.K * latent_dim) for _ in range(num_levels)])
        self.logvar_heads = nn.ModuleList([nn.Linear(tree_kwargs["input_len"], self.K * latent_dim) for _ in range(num_levels)])
        # Per-level stick-breaking (Kumaraswamy) heads
        self.v_a_heads = nn.ModuleList([nn.Linear(tree_kwargs["input_len"], self.K) for _ in range(num_levels)])
        self.v_b_heads = nn.ModuleList([nn.Linear(tree_kwargs["input_len"], self.K) for _ in range(num_levels)])

        # Aggregation gating to combine level-wise samples into final z
        self.level_gate = nn.Sequential(
            nn.Linear(num_levels * latent_dim, latent_dim),
            nn.Softmax(dim=-1)  # weights over levels
        )

    def forward(self, x, t, features=None):
        # Get hierarchical features: assume tree returns list of per-level representations
        # You might adapt TreeBlock to optionally return f^{(l)} for each level.
        level_feats = self.tree(x)  # placeholder: output should be list [f0, f1, ..., f_{L-1}] each [B, T, C]
        
        zs = []
        mus = []
        logvars = []
        pis = []
        for l, f in enumerate(level_feats):  # for each level
            B, T, C = f.shape
            # Kumaraswamy stick-breaking
            a = F.softplus(self.v_a_heads[l](f))
            b = F.softplus(self.v_b_heads[l](f))
            u = torch.rand_like(a)
            v = (1 - u.pow(1.0 / b)).pow(1.0 / a)  # Kumar(a,b)
            one_minus_v = 1 - v
            cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)
            pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
            denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
            pi = (v * denom)
            pi = pi / (pi.sum(dim=-1, keepdim=True) + 1e-8)  # normalize
            pis.append(pi)  # [B,T,K]

            # Gaussian params
            mu_flat = self.mu_heads[l](f).view(B, T, self.K, self.latent_dim)
            logvar_flat = self.logvar_heads[l](f).view(B, T, self.K, self.latent_dim)
            std_flat = (0.5 * logvar_flat).exp()

            # sample component
            comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
            idx = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, self.latent_dim)
            chosen_mu = torch.gather(mu_flat, 2, idx).squeeze(2)
            chosen_std = torch.gather(std_flat, 2, idx).squeeze(2)
            eps = torch.randn_like(chosen_std)
            z_l = chosen_mu + chosen_std * eps  # [B,T,latent_dim]

            zs.append(z_l)
            mus.append(mu_flat)
            logvars.append(logvar_flat)

        # Aggregate level-wise z's into final latent (e.g., weighted sum)
        z_cat = torch.cat([z for z in zs], dim=-1)  # [B,T, L*latent_dim]
        level_weights = self.level_gate(z_cat)       # [B,T,latent_dim] soft weights
        # reshape level_weights to [B,T,num_levels,latent_dim/num_levels] if needed; simplified here:
        z = torch.sum(torch.stack(zs, dim=2), dim=2)  # simple sum across levels

        return z, pis, mus, logvars, zs  # expose all for losses and conditioning

# class EnhancedDPVAEEncoder(nn.Module):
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
#         num_components=5,
#         stick_alpha=1.0,
#         use_attention=False,
#         attn_heads=4,
#         se_ratio=1,
#     ):
#         super().__init__()
#         self.K = num_components
#         self.alpha = stick_alpha

#         # 1) SSM backbone (as before)
#         self.main_backbone = BackboneModel(
#             input_dim, hidden_dim, output_dim,
#             step_emb, num_residual_blocks, num_features,
#             residual_block, dropout, init_skip=init_skip
#         )

#         # 2) D-PAD style preprocessor: IMFs via MCD + gating
#         self.mcd = MCD(K_IMP=self.K, kernel_size=(1,3), soft_max=True, beta=20)
#         # gating network over IMFs: input (B, N, K, T) -> logits for combining
#         self.branch_select = nn.Sequential(
#             nn.Conv1d(output_dim * self.K, hidden_dim, kernel_size=1),  # fuse flattened IMFs
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_dim, self.K),
#         )

#         # 3) optional self-attention over time/components
#         self.use_attention = use_attention
#         if use_attention:
#             # adapt attention to the backbone output size
#             self.attn = MultiHeadSelfAttention(
#                 dim_in=output_dim,
#                 dim_k=output_dim,
#                 dim_v=output_dim,
#                 num_heads=attn_heads,
#             )

#         # 4) SE recalibration on mixture components (operates on [B, T, K, D] style)
#         self.se_block = SEBlock(mode="avg", K_IMP=self.K, ratio=se_ratio)

#         # 5) Kumaraswamy stick-breaking parameters and Gaussian heads (like original, but deeper)
#         hidden = max(output_dim, 4 * self.K)
#         self.v_a = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden, self.K),
#         )
#         self.v_b = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden, self.K),
#         )
#         self.mu_linear = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden, self.K * output_dim),
#         )
#         self.logvar_linear = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden, self.K * output_dim),
#         )

#     def forward(self, x, t, features=None):
#         """
#         x: (B, T, C)
#         returns: z, pi, mu_flat, logvar_flat, comp_idx (same interface as original)
#         """
#         B, T, C = x.shape  # C==input_dim

#         # --- 1) backbone SSM representation ---
#         ssm = self.main_backbone(x, t, features)  # [B, T, D]

#         # --- 2) D-PAD style decomposition on ssm: generate IMFs and fuse via gating ---
#         # Here we treat ssm as the signal to decompose; MCD expects (B,N,K,T), so reshape if needed.
#         # For simplicity assume N=1 (if your ssm has shape B,T,D you can expand/truncate accordingly)
#         # Expand to (B, 1, K, T) by projecting ssm per component
#         # A lightweight way: tile ssm into K and treat as the IMFs, then gate
#         imf_raw = ssm.unsqueeze(2).expand(B, T, self.K, -1)  # (B, T, K, D)
#         # Apply SEBlock: expects (B, N, K, T); here treat D as T for calibration, transpose as needed.
#         # We'll transpose to (B, 1, K, T) by collapsing latent dim
#         # Simplify: average over latent dimension to get (B, 1, K, T)
#         imf_summary = imf_raw.mean(-1).unsqueeze(1)  # (B,1,K,T)
#         calibrated = self.se_block(imf_summary)  # (B,1,K,T)
#         # squeeze back and re-expand to match ssm shape
#         weights = calibrated.squeeze(1).unsqueeze(-1)  # (B, K, 1)
#         # Weighted combination of the K pseudo-IMFs (here just ssm repeated)
#         ssm_fused = (imf_raw.permute(0,1,2,3) * weights.unsqueeze(1)).sum(2)  # (B,T,D)

#         # optionally apply self-attention over time
#         if self.use_attention:
#             # attention expects shape (B, N, K, dim_in). We can treat time as K dimension and no extra N.
#             # reshape: (B, 1, T, D) -> apply attention, then squeeze back
#             att_in = ssm_fused.unsqueeze(1)  # (B,1,T,D)
#             att_out = self.attn(att_in)  # returns (B,1,T,D)
#             ssm_final = att_out.squeeze(1)  # (B,T,D)
#         else:
#             ssm_final = ssm_fused  # (B,T,D)

#         # --- 3) Kumaraswamy + mixture gaussian parameterization ---
#         a = F.softplus(self.v_a(ssm_final))  # [B,T,K]
#         b = F.softplus(self.v_b(ssm_final))  # [B,T,K]
#         u = torch.rand_like(a)
#         v = (1 - u.pow(1.0 / b)).pow(1.0 / a)  # Kumar(a,b) samples
#         one_minus_v = 1 - v
#         cumprod = torch.cumprod(one_minus_v, dim=-1)
#         pad = torch.ones(B, T, 1, device=ssm_final.device, dtype=ssm_final.dtype)
#         denom = torch.cat([pad, cumprod[..., :-1]], dim=-1)
#         pi = v * denom
#         pi = pi / pi.sum(dim=-1, keepdim=True)

#         # Gaussian parameters
#         latent_dim = ssm_final.size(-1)
#         mu_flat = self.mu_linear(ssm_final).view(B, T, self.K, latent_dim)
#         logvar_flat = self.logvar_linear(ssm_final).view(B, T, self.K, latent_dim)
#         logvar_flat = torch.clamp(logvar_flat, min=-32.0, max=32.0)
#         std_flat = (0.5 * logvar_flat).exp()

#         # sample component indices
#         comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
#         idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, latent_dim)
#         chosen_mu = torch.gather(mu_flat, 2, idx).squeeze(2)  # [B,T,D]
#         chosen_std = torch.gather(std_flat, 2, idx).squeeze(2)  # [B,T,D]
#         eps = torch.randn_like(chosen_std)
#         z = chosen_mu + chosen_std * eps  # reparameterized sample

#         return z, pi, mu_flat, logvar_flat, comp_idx
    
    


class DynamightGaussianEncoder(nn.Module):
    def __init__(
        self,
        input_dim,         # Raw time series feature dimension
        hidden_dim,        # Hidden dimension for SSM backbone
        output_dim,        # Latent dimension (for mu, log_var)
        step_emb,          # Time embedding dimension (for diffusion, not necessarily Fourier)
        num_residual_blocks,
        num_features,
        residual_block="s4",
        dropout=0.0,
        init_skip=False,
    ):
        super().__init__()
        # Fast backbone for better performance
        self.main_backbone = FastBackbone(
            input_dim, hidden_dim, output_dim,  # output_dim replaced by hidden_dim for encoder
            step_emb, num_residual_blocks, num_features,
            residual_block="tcn",  # Use TCN for best performance
            dropout=dropout, 
            init_skip=init_skip,
            kernel_size=5,
            causal=False)
  
        # Finally, linear layers to produce mu and log_var:
        self.mu_linear = nn.Linear(output_dim, output_dim)
        self.log_var_linear = nn.Linear(output_dim, output_dim)
    
    def forward(self, x, t, features=None):
        """
        x: [B, T, input_dim]
        t: [B] or similar.
        """
        # Get features from the SSM-based backbone.
        ssm_features = self.main_backbone(x ,t ,features)  # [B, T, hidden_dim]
        mu = self.mu_linear(ssm_features)              
        raw_log_var = self.log_var_linear(ssm_features)
        log_var = torch.clamp(raw_log_var, min=-8.0, max=8.0)
        
        # Use a softplus-based trick for stability:
        #std = torch.sqrt(log_var)
        std = torch.exp(0.5 * log_var) 
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, log_var
import torch.nn.init as init

class DynamightEncoder(nn.Module):
    def __init__(
        self,
        input_dim,         # Raw time series feature dimension
        hidden_dim,        # Hidden dimension for SSM backbone
        output_dim,        # Latent dimension for each Gaussian component
        step_emb,          # Time embedding dimension
        num_residual_blocks,
        num_features,
        num_components=5,  # 混合组件数量
        residual_block="s4",
        dropout=0.0,
        init_skip=False,
    ):
        super().__init__()
        self.num_components = num_components
        # Fast backbone for better performance
        self.main_backbone = FastBackbone(
            input_dim, hidden_dim, output_dim,  # 注意：这里 latent_dim 用作中间特征维度
            step_emb, num_residual_blocks, num_features,
            residual_block="tcn",  # Use TCN for best performance
            dropout=dropout, 
            init_skip=init_skip,
            kernel_size=5,
            causal=False
        )
        # # 可选的 Fourier 分支（如需要，可拼接使用）
        # self.fourier_branch = FourierBranch(output_dim, fourier_hidden_dim, fourier_output_dim)
        # # 融合层（可选）
        # self.fusion_fc = nn.Linear(output_dim + fourier_output_dim, hidden_dim)
        self.pi_linear = nn.Linear(output_dim, num_components)
        #init.constant_(self.pi_linear.bias, -math.log(self.num_components))
        # # 输出均值，输出维度为 num_components * latent_dim
        # self.mu_linear = nn.Linear(output_dim, num_components * output_dim)
        # # 输出对数方差，输出维度为 num_components * latent_dim
        # self.log_var_linear = nn.Linear(output_dim, num_components * output_dim)
        hidden = max(output_dim, 4*self.num_components)  # or some small multiple
        self.v_a = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.num_components),
        )
        self.v_b = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.num_components),
        )
        self.mu_linear = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.num_components * output_dim),
        )
        self.logvar_linear = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.num_components * output_dim),
        )

    def forward(self, x, t, features=None):
        """
        x: [B, T, input_dim]
        Outputs:
        z: [B, T, latent_dim] — sampled latent variables at each timestep.
        pi: [B, T, num_components] — mixture weights.
        mu: [B, T, num_components, latent_dim] — means for all components.
        log_var: [B, T, num_components, latent_dim] — log variances for all components.
        comp_idx_expanded: [B, T, 1, latent_dim] — expanded indices of chosen components.
        """
        # 1. Get SSM features, shape: [B, T, latent_dim]
        ssm_features = self.main_backbone(x, t, features)
        # 2. Predict mixture parameters
        pi_logits = self.pi_linear(ssm_features)  # [B, T, num_components]
        # print("pi_logits shape:", pi_logits.shape)
        pi = torch.softmax(pi_logits, dim=-1)     # [B, T, num_components]
        pi = torch.clamp(pi, min=1e-6)                  # no zeros or negatives
        pi = pi / pi.sum(dim=-1, keepdim=True)         # renormalize

        #print("pi shape:", pi.shape)
        # 3. Predict mu and log_var in flattened form then reshape
        B, T, _ = ssm_features.shape
        mu_flat = self.mu_linear(ssm_features)           # [B, T, num_components * latent_dim]
        #print("mu_flat shape:", mu_flat.shape)
        log_var_flat = self.logvar_linear(ssm_features)  # [B, T, num_components * latent_dim]
        #print("log_var_flat shape:", log_var_flat.shape)
        latent_dim = mu_flat.shape[-1] // self.num_components
        mu = mu_flat.view(B, T, self.num_components, latent_dim)           # [B, T, K, latent_dim]
        #print("mu shape:", mu.shape)
        log_var = log_var_flat.view(B, T, self.num_components, latent_dim)  # [B, T, K, latent_dim]
        log_var = torch.clamp(log_var, min=-8.0, max=8.0)
        #print("log_var shape:", log_var.shape)
        # 4. Compute standard deviation
        std = torch.exp(0.5 * log_var)  # [B, T, K, latent_dim]
        #print("std shape:", std.shape)
        # 5. Sample component indices per timestep
        comp_idx = torch.multinomial(pi.view(-1, self.num_components), num_samples=1).view(B, T)
        #print("comp_idx shape:", comp_idx.shape)
        # 6. Expand indices for gathering, then gather the corresponding mu and std
        comp_idx_expanded = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
        #print("comp_idx_expanded shape:", comp_idx_expanded.shape)
        chosen_mu = torch.gather(mu, 2, comp_idx_expanded).squeeze(2)   # [B, T, latent_dim]
        #print("chosen_mu shape:", chosen_mu.shape)
        chosen_std = torch.gather(std, 2, comp_idx_expanded).squeeze(2)  # [B, T, latent_dim]
        #print("chosen_std shape:", chosen_std.shape)
        # 7. Sample latent variable z using the reparameterization trick
        eps = torch.randn_like(chosen_std)
        z = chosen_mu + chosen_std * eps  # [B, T, latent_dim]
        #print("z shape:", z.shape)
        return z, pi, mu, log_var, comp_idx_expanded



def safe(t: torch.Tensor, name: str) -> torch.Tensor:
    if torch.isnan(t).any() or torch.isinf(t).any():
        # you can replace print with logging.warning(...)
        print(f"[DPVAE] {name} contains NaN/Inf → nan_to_num()", 
              " nan=", torch.isnan(t).any().item(),
              " inf=", torch.isinf(t).any().item())
        t = torch.nan_to_num(t, nan=0.0, posinf=1e6, neginf=-1e-6)
    return t

# class DPVAEEncoder(nn.Module):
#     def __init__(self,
#                  input_dim, hidden_dim, output_dim, step_emb,
#                  num_residual_blocks, num_features,  residual_block="s4",        dropout=0.0,  init_skip=False, num_components=5,
#                  stick_alpha=1.0):
#         super().__init__()
#         self.K = num_components #truncation_K
#         self.alpha = stick_alpha
#         self.to_latent = nn.Linear(input_dim, output_dim)
    
#         # 1) SSM backbone as before
#         self.main_backbone = BackboneModel(
#             input_dim, hidden_dim, input_dim,
#             step_emb, num_residual_blocks, num_features,
#             residual_block, dropout, init_skip=init_skip)

#         # 2) Instead of pi_linear, we predict Kumaraswamy parameters (a,b) for each stick:
#         #    shape: [B,T,K]
#         self.v_a = nn.Linear(output_dim, self.K)
#         self.v_b = nn.Linear(output_dim, self.K)
#         self.output_dim = output_dim
#         self.input_dim = input_dim
#         # 3) The Gaussian heads remain as before:
#         self.mu_linear     = nn.Linear(output_dim, self.K * output_dim)
#         self.logvar_linear = nn.Linear(output_dim, self.K * output_dim)

#     def forward(self, x, t, features=None):
#         B, T, _ = x.shape
#         ssm = self.main_backbone(x, t, features)  # [B,T,latent_dim]
#         z0 = self.to_latent(ssm)  # [B,T,latent_dim]
#         # --- 1) sample stick-breaking weights via Kumaraswamy ---
#         a = F.softplus(self.v_a(z0)) + EPS      # ensure > 0
#         b = F.softplus(self.v_b(z0)) + EPS
#         a = a.clamp(min=EPS, max=MAX_AB)
#         b = b.clamp(min=EPS, max=MAX_AB)
#         # reparam sampling: u ~ Uniform(0,1)
#         u = torch.rand_like(a).clamp(EPS, 1 - EPS)
#         v = (1 - u.pow(1.0 / b)).pow(1.0 / a)      # draws from Kumar(a,b)

#         v = v.clamp(min=EPS, max=MAX_V)
#         v = torch.nan_to_num(v, nan=0.0, posinf=1.0, neginf=0.0)
#         v = safe(v, "v")
#         # compute pi via stick-breaking:
#         # π₁ = v₁
#         # π₂ = v₂ (1−v₁)
#         # π₃ = v₃ (1−v₁)(1−v₂)
#         # …
#         # π_K = ∏_{k=1}^{K−1} (1−v_k)
#         one_minus_v = 1 - v
#         # cumulative product of (1−v) along K axis:
#         cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)  # [B,T,K]
#         # shift cumprod to right and insert ones for π₁ denominator:
#         pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
#         denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
#         pi = (v * denom).clamp(min=0.0, max=1.0)  # [B,T,K], sums approximately to 1
#         pi = safe(pi, "pi")

#         # --- 2) the Gaussian parameters as before ---
#         latent_dim = z0.size(-1)
#         mu_flat    = self.mu_linear(z0).view(B, T, self.K, latent_dim)
#         logvar_flat= self.logvar_linear(z0).view(B, T, self.K, latent_dim)
#         logvar     = torch.clamp(logvar_flat, -12, 8)
#         std        = (0.5 * logvar).exp()

#         # 3) draw a component index per time step
#         comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
#         idx = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
        
#         # 4) gather and reparameterize
#         chosen_mu  = torch.gather(mu_flat, 2, idx).squeeze(2)    # [B,T,latent_dim]
#         chosen_std = torch.gather(std,   2, idx).squeeze(2)     # [B,T,latent_dim]
#         eps        = torch.randn_like(chosen_std)
#         z          = chosen_mu + chosen_std * eps
#         z   = safe(z, "z")

#         return z, pi, mu_flat, logvar, idx

        # 1) Fast backbone for better performance
        # self.main_backbone = FastBackbone(
        #     input_dim, hidden_dim, output_dim,
        #     step_emb, num_residual_blocks, num_features,
        #     residual_block="dwglu",  # Use fast conv blocks
        #     dropout=dropout, 
        #     init_skip=init_skip,
        #     kernel_size=5,
        #     causal=False)

class DPVAEEncoder(nn.Module):
    def __init__(self,
                 input_dim, hidden_dim, output_dim, step_emb,
                 num_residual_blocks, num_features,  residual_block="s4",dropout=0.0,  init_skip=True, num_components=5,
                 stick_alpha=1.0,
                 channel_mode="mixed",  # "mixed", "separated", "dpad_tree", or "dpad_imf_tree"
                 tree_depth=2,  # For D-PAD tree mode
                 K_IMF=6,  # Number of IMFs for D-PAD IMF tree
                 pred_len=96,  # Prediction length for D-PAD IMF tree
                 leaf_kind="ar",  # "ar" or "diffusion" for D-PAD IMF tree leaves
                 diffusion_sampler=None):  # Diffusion sampler for D-PAD IMF tree
        super().__init__()
        self.K = num_components #truncation_K
        self.alpha = stick_alpha
        self.mode = channel_mode

        # 1) Backbone selection based on channel mode
        if channel_mode == "dpad_imf_tree":
            # D-PAD IMF tree structure with channel separation, IMF decomposition, and tree routing
            self.treear = DPADIMFTree(
                input_dim=input_dim,
                latent_dim=output_dim,
                pred_len=pred_len,
                K_IMF=K_IMF,
                depth=tree_depth,
                blocks=num_residual_blocks,
                dropout=dropout,
                leaf_kind=leaf_kind,
                diffusion_sampler=diffusion_sampler,
            )
            # no separate backbone; tree will return latent and pred later
            backbone_out_dim = output_dim
        elif channel_mode == "separated":
            # Channel-separated backbone: processes each variable independently
            self.main_backbone = ChannelSeparatedBackbone(
                input_dim=input_dim,
                output_dim=output_dim,
                step_emb=step_emb,
                num_blocks=num_residual_blocks,
                ksize=5,
                dropout=dropout,
                add_se=True,
                compress_channels=True  # Compress to output_dim at the end
            )
            backbone_out_dim = input_dim
        elif channel_mode == "dpad_tree":
            # D-PAD tree structure with channel routing
            self.main_backbone = DPADChannelTree(
                input_dim=input_dim,
                latent_dim=output_dim,
                step_emb=step_emb,
                depth=tree_depth,
                num_blocks=num_residual_blocks,
                ksize=5,
                dropout=dropout,
                compress_to_latent=True
            )
            backbone_out_dim = input_dim
        else:
            # Original mixed-channel backbone
            self.main_backbone = BackboneModel(
                input_dim, hidden_dim, input_dim,
                step_emb, num_residual_blocks, num_features,
                residual_block, dropout, init_skip=init_skip)
            backbone_out_dim = input_dim

        # 2) Instead of pi_linear, we predict Kumaraswamy parameters (a,b) for each stick:
        #    shape: [B,T,K]
        # self.v_a = nn.Linear(output_dim, self.K)
        # self.v_b = nn.Linear(output_dim, self.K)

        # 3) The Gaussian heads remain as before:
        # self.mu_linear     = nn.Linear(output_dim, self.K * output_dim)
        # self.logvar_linear = nn.Linear(output_dim, self.K * output_dim)
        hidden = max(output_dim, 32*self.K)  # or some small multiple
        self.v_a = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.K),
        )
        self.v_b = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.K),
        )
        self.mu_linear = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.K * output_dim),
        )
        self.logvar_linear = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.K * output_dim),
        )
        # discriminator head operating on ssm summary
        self.disc_head = nn.Sequential(
            nn.Linear(output_dim, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, 1),  # single logit
        )
        proj_input_dim = input_dim  # assuming sequence has shape [B, T, input_dim]

        self.disc_input_proj = nn.Sequential(
            nn.Linear(proj_input_dim, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, output_dim),  # project to same dim as ssm pooled
        )
    def forward(self, x, t, features=None):
        B, T, _ = x.shape
        # print(f"x dtype:        {x.dtype}")
        # print(f"t dtype:        {t.dtype}")
        # print(f"features dtype: {features.dtype if features is not None else 'None'}")
        
        if self.mode == "dpad_imf_tree":
            # latent: [B,T,D], pred: [B,P,C]
            ssm, pred, _, _ = self.treear(x)
        else:
            ssm = self.main_backbone(x, t, features)  # [B,T,latent_dim]
            pred = None
            # compress to output_dim if needed
            if ssm.size(-1) != self.mu_linear[0].in_features:
                # compact projection to match output_dim for the heads
                proj = getattr(self, "_proj_out", None)
                if proj is None:
                    self._proj_out = nn.Linear(ssm.size(-1), self.mu_linear[0].in_features).to(ssm.device)
                    proj = self._proj_out
                ssm = proj(ssm)
        #ssm = torch.clamp(ssm, -10.0, +10.0)
        # --- 1) sample stick-breaking weights via Kumaraswamy ---
        a = F.softplus(self.v_a(ssm))#.clamp(min=EPS, max=MAX_AB)
        b = F.softplus(self.v_b(ssm))#.clamp(min=EPS, max=MAX_AB)
        # reparam sampling: u ~ Uniform(0,1)
        u = torch.rand_like(a)
        u = u#.clamp(min=1e-3, max=1.0 - 1e-3)  
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)      # draws from Kumar(a,b)
        #v = v.clamp(min=EPS, max=MAX_V)
        one_minus_v = 1 - v
        # cumulative product of (1−v) along K axis:
        cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)  # [B,T,K]
        # shift cumprod to right and insert ones for π₁ denominator:
        pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
        denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
        pi = (v * denom)#.clamp(min=1e-5, max=1.0)  # [B,T,K], sums approximately to 1
        # pi = torch.nan_to_num(pi,
        #               nan=1.0/self.K,      # if nan, fall back to uniform
        #               posinf=1.0,          # if +inf
        #               neginf=1e-6)         # if -inf                  # no zeros or negatives
        sum_pi = pi.sum(dim=-1, keepdim=True)#.clamp(min=1e-5)
        pi = pi / sum_pi
        #pi = pi / pi.sum(dim=-1, keepdim=True)   
        # --- 2) the Gaussian parameters as before ---
        latent_dim = ssm.size(-1)
        mu_flat    = self.mu_linear(ssm).view(B, T, self.K, latent_dim)        
        #mu_flat = torch.clamp(mu_flat, min=-10.0, max=10.0)
        logvar_flat= self.logvar_linear(ssm).view(B, T, self.K, latent_dim)
        logvar_flat = torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std        = (0.5 * logvar_flat).exp()

        # 3) draw a component index per time step
        comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        idx = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
        
        # 4) gather and reparameterize
        chosen_mu  = torch.gather(mu_flat, 2, idx).squeeze(2)    # [B,T,latent_dim]
        chosen_std = torch.gather(std,   2, idx).squeeze(2)     # [B,T,latent_dim]
        eps        = torch.randn_like(chosen_std)
        z          = chosen_mu + chosen_std * eps

        # Return z (latent per time step), mixture params, and optional pred
        return z, pi, mu_flat, logvar_flat, idx, pred


    def discriminate(self, raw_seq, t, features=None, detach_trunk: bool = True):
        """
        raw_seq: either real input or reconstructed sequence [B, T, C]
        Returns logit for real/fake.
        detach_trunk=True should be used during discriminator update so the backbone is frozen.
        """
        # Encode SSM summary
        ssm = self.main_backbone(raw_seq, t, features)  # [B, T, D]
        # Concatenate and classify
        logit = self.disc_head(ssm)
        return logit



# This is the current version of dpvaeencoder, performance 0.5 to 0.6
# class DPVAEEncoder(nn.Module):
#     def __init__(self,
#                  input_dim, hidden_dim, output_dim, step_emb,
#                  num_residual_blocks, num_features,  residual_block="s4",dropout=0.0,  init_skip=True, num_components=5,
#                  stick_alpha=1.0):
#         super().__init__()
#         self.K = num_components #truncation_K
#         self.alpha = stick_alpha

#         # 1) SSM backbone as before
#         self.main_backbone = BackboneModel(
#             input_dim, hidden_dim, output_dim,
#             step_emb, num_residual_blocks, num_features,
#             residual_block, dropout, init_skip=init_skip)

#         # 2) Instead of pi_linear, we predict Kumaraswamy parameters (a,b) for each stick:
#         #    shape: [B,T,K]
#         # self.v_a = nn.Linear(output_dim, self.K)
#         # self.v_b = nn.Linear(output_dim, self.K)

#         # 3) The Gaussian heads remain as before:
#         # self.mu_linear     = nn.Linear(output_dim, self.K * output_dim)
#         # self.logvar_linear = nn.Linear(output_dim, self.K * output_dim)
#         hidden = max(output_dim, 4*self.K)  # or some small multiple
#         self.v_a = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.LayerNorm(hidden),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(hidden, self.K),
#         )
#         self.v_b = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.LayerNorm(hidden),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(hidden, self.K),
#         )

#         # for mu and logvar, we produce K*latent_dim scalars,
#         # so we normalize the hidden activations of size `hidden` the same way
#         self.mu_linear = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.LayerNorm(hidden),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(hidden, self.K * output_dim),
#         )
#         self.logvar_linear = nn.Sequential(
#             nn.Linear(output_dim, hidden),
#             nn.LayerNorm(hidden),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(hidden, self.K * output_dim),
#         )
        
#         self.fusion_head = nn.Sequential(
#             nn.Linear(output_dim, output_dim),
#             nn.ReLU(inplace=True),
#             nn.Linear(output_dim, output_dim),
#         )
#         # optional gating between soft and hard
#         self.gate_net = nn.Sequential(
#             nn.Linear(2 * output_dim, output_dim),
#             nn.LeakyReLU(0.2, inplace=True),
#             nn.Linear(output_dim, output_dim),
#             nn.Sigmoid(),
#         )

#     # def forward(self, x, t, features=None):
#     #     B, T, _ = x.shape
#     #     # print(f"x dtype:        {x.dtype}")
#     #     # print(f"t dtype:        {t.dtype}")
#     #     # print(f"features dtype: {features.dtype if features is not None else 'None'}")
#     #     ssm = self.main_backbone(x, t, features)  # [B,T,latent_dim]
#     #     #ssm = torch.clamp(ssm, -10.0, +10.0)
#     #     # --- 1) sample stick-breaking weights via Kumaraswamy ---
#     #     a = F.softplus(self.v_a(ssm))#.clamp(min=EPS, max=MAX_AB)
#     #     b = F.softplus(self.v_b(ssm))#.clamp(min=EPS, max=MAX_AB)
#     #     # reparam sampling: u ~ Uniform(0,1)
#     #     u = torch.rand_like(a)
#     #     u = u#.clamp(min=1e-3, max=1.0 - 1e-3)  
#     #     v = (1 - u.pow(1.0 / b)).pow(1.0 / a)      # draws from Kumar(a,b)
#     #     #v = v.clamp(min=EPS, max=MAX_V)
#     #     one_minus_v = 1 - v
#     #     # cumulative product of (1−v) along K axis:
#     #     cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)  # [B,T,K]
#     #     # shift cumprod to right and insert ones for π₁ denominator:
#     #     pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
#     #     denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
#     #     pi = (v * denom)#.clamp(min=1e-5, max=1.0)  # [B,T,K], sums approximately to 1
#     #     # pi = torch.nan_to_num(pi,
#     #     #               nan=1.0/self.K,      # if nan, fall back to uniform
#     #     #               posinf=1.0,          # if +inf
#     #     #               neginf=1e-6)         # if -inf                  # no zeros or negatives
#     #     sum_pi = pi.sum(dim=-1, keepdim=True)#.clamp(min=1e-5)
#     #     pi = pi / sum_pi
#     #     #pi = pi / pi.sum(dim=-1, keepdim=True)   
#     #     # --- 2) the Gaussian parameters as before ---
#     #     latent_dim = ssm.size(-1)
#     #     mu_flat    = self.mu_linear(ssm).view(B, T, self.K, latent_dim)        
#     #     #mu_flat = torch.clamp(mu_flat, min=-10.0, max=10.0)
#     #     logvar_flat= self.logvar_linear(ssm).view(B, T, self.K, latent_dim)
#     #     logvar_flat = torch.clamp(logvar_flat, min=-32.0, max=32.0)
#     #     std        = (0.5 * logvar_flat).exp()

#     #     # 3) draw a component index per time step
#     #     comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
#     #     idx = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
        
#     #     # 4) gather and reparameterize
#     #     chosen_mu  = torch.gather(mu_flat, 2, idx).squeeze(2)    # [B,T,latent_dim]
#     #     chosen_std = torch.gather(std,   2, idx).squeeze(2)     # [B,T,latent_dim]
#     #     eps        = torch.randn_like(chosen_std)
#     #     z          = chosen_mu + chosen_std * eps

#     #     return z, pi, mu_flat, logvar_flat, idx

#     def forward(self, x, t, features=None):
#         B, T, _ = x.shape
#         ssm = self.main_backbone(x, t, features)  # [B,T,D]
#         D = ssm.size(-1)

#         # Kumaraswamy stick-breaking → pi as before
#         a = F.softplus(self.v_a(ssm))
#         b = F.softplus(self.v_b(ssm))
#         u = torch.rand_like(a)
#         v = (1 - u.pow(1.0 / b)).pow(1.0 / a)
#         one_minus_v = 1 - v
#         cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)
#         pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
#         denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
#         pi = v * denom
#         pi = pi / (pi.sum(dim=-1, keepdim=True) + 1e-12)  # normalize

#         # Gaussian params
#         mu_flat = self.mu_linear(ssm).view(B, T, self.K, D)          # [B,T,K,D]
#         logvar_flat = self.logvar_linear(ssm).view(B, T, self.K, D)  # [B,T,K,D]
#         logvar_flat = torch.clamp(logvar_flat, min=-32.0, max=32.0)
#         std_flat = (0.5 * logvar_flat).exp()                        # [B,T,K,D]

#         # Sample noise for fusion: either shared or per-component
#         eps_shared = torch.randn(B, T, D, device=ssm.device)  # [B,T,D]
#         eps_shared = eps_shared.unsqueeze(2)  # → [B,T,1,D]
#         z_components = mu_flat + std_flat * eps_shared  # broadcast to [B,T,K,D]

#         # Soft fused latent using pi
#         pi_exp = pi.unsqueeze(-1)  # [B,T,K,1]
#         z_fused = (pi_exp * z_components).sum(dim=2)  # [B,T,D]

#         # refine via fusion head
#         z_fused = self.fusion_head(z_fused)  # [B,T,D]

#         # Hard sample path (optional, for gating or discrete usage)
#         comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)  # [B,T]
#         idx = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, D)      # [B,T,1,D]
#         chosen_mu = torch.gather(mu_flat, 2, idx).squeeze(2)             # [B,T,D]
#         chosen_std = torch.gather(std_flat, 2, idx).squeeze(2)           # [B,T,D]
#         eps_hard = torch.randn_like(chosen_std)
#         z_hard = chosen_mu + chosen_std * eps_hard  # [B,T,D]

#         # gating between soft and hard
#         gate_input = torch.cat([z_fused, z_hard], dim=-1)  # [B,T,2D]
#         gate = self.gate_net(gate_input)  # [B,T,D] in (0,1)
#         z_final = gate * z_fused + (1 - gate) * z_hard  # [B,T,D]
#         return z_final, pi, mu_flat, logvar_flat, comp_idx


# import math
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
#         super().__init__()
#         self.dropout = nn.Dropout(p=dropout)

#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
#                              (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(1)  # [max_len,1,d_model]
#         self.register_buffer('pe', pe)

#     def forward(self, x: torch.Tensor):
#         """
#         x: [seq_len, batch, d_model]
#         """
#         x = x + self.pe[:x.size(0)]
#         return self.dropout(x)



# class TransformerEncoder(nn.Module):
#     def __init__(
#         self,
#         input_dim:           int,
#         d_model:             int,
#         num_layers:          int,
#         nhead:               int,
#         dim_feedforward:     int,
#         latent_dim:          int,
#         num_components:      int = 5,     # ← how many Gaussians in the mixture
#         dropout:             float = 0.1,
#     ):
#         super().__init__()
#         self.latent_dim     = latent_dim
#         self.num_components = num_components
#         # 1) project raw features → model dimension
#         self.input_proj = nn.Linear(input_dim, d_model)
#         # 2) positional encoding + transformer stack
#         self.pos_encoder = PositionalEncoding(d_model, dropout)
#         layer = nn.TransformerEncoderLayer(
#             d_model=d_model, nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             dropout=dropout, activation="gelu"
#         )
#         self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

#         # 3) per‐timestep Gaussian params for *each* component
#         self.mu_linear     = nn.Linear(d_model, latent_dim * num_components)
#         self.logvar_linear = nn.Linear(d_model, latent_dim * num_components)
#         # 4) mixture‐weight head
#         self.pi_linear     = nn.Linear(d_model, num_components)

#     def forward(
#         self,
#         x: torch.Tensor,          # [B, T, input_dim]
#         t: torch.Tensor,          # [B]  (ignored here)
#         features: torch.Tensor = None
#     ):
#         B, T, _ = x.size()
#         self.latent_dim     = 1
#         latent_dim =1
#         # —— embed + transformer —— 
#         h = self.input_proj(x)                # [B, T, d_model]
#         h = h.permute(1, 0, 2)                # [T, B, d_model]
#         h = self.pos_encoder(h)
#         h = self.transformer(h)               # [T, B, d_model]
#         h = h.permute(1, 0, 2)                # [B, T, d_model]

#         # —— mixture weights —— 
#         logits_pi = self.pi_linear(h)         # [B, T, K]
#         pi = F.softmax(logits_pi, dim=-1)     # [B, T, K]
#         cat = Categorical(probs=pi)
#         comp_idx = cat.sample().unsqueeze(-1).unsqueeze(-1)
#         # comp_idx: [B, T, 1, 1] with values in [0..K-1]

#         # —— all‐components μ & logvar —— 
#         mu_all     = self.mu_linear(h)        # [B, T, K*latent]
#         logvar_all = self.logvar_linear(h)    # same
#         # reshape into [B, T, K, latent_dim]
#         mu_all     = mu_all.view(B, T, self.num_components, self.latent_dim)
#         logvar_all = logvar_all.view(B, T, self.num_components, self.latent_dim)

#         # —— pick the chosen component’s stats & reparam —— 
#         # expand comp_idx to pick out the correct slice
#         idx_expand = comp_idx.expand(-1, -1, 1, self.latent_dim)  
#         mu_sel     = mu_all.gather(2, idx_expand).squeeze(2)       # [B, T, latent]
#         logvar_sel = logvar_all.gather(2, idx_expand).squeeze(2)   # [B, T, latent]
#         std_sel    = torch.exp(0.5 * logvar_sel)
#         eps        = torch.randn_like(std_sel)
#         z          = mu_sel + std_sel * eps                        # [B, T, latent]

#         return z, pi, mu_all, logvar_all, comp_idx