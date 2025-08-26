import torch
import torch.nn as nn
import torch.nn.functional as F
from src.arch.StateSpaceModel import SinusoidalPositionEmbeddings

def _same_pad(L, k, d=1):
    # same-length padding for causal=False
    pad = (k - 1) * d // 2
    return pad


class FiLM(nn.Module):
    """Feature-wise Linear Modulation from time + optional side features."""
    def __init__(self, hidden_dim, time_dim, feat_dim=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.feat_dim = feat_dim
        in_dim = time_dim + (feat_dim if feat_dim > 0 else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim*2),
            nn.SiLU(),
            nn.Linear(hidden_dim*2, hidden_dim*2)  # gamma, beta
        )
        # Initialize projection layers as None, will be created when needed
        self.t_proj = None
        self.f_proj = None
    def forward(self, t_emb, f_emb=None):
        # Handle dimension mismatch by projecting to expected dimension
        expected_dim = self.net[0].in_features
        
        if t_emb.size(-1) != expected_dim:
            # Project t_emb to expected dimension
            if self.t_proj is None:
                self.t_proj = nn.Linear(t_emb.size(-1), expected_dim).to(t_emb.device)
            t_emb = self.t_proj(t_emb)
        
        if f_emb is None: 
            cond = t_emb
        else: 
            # Handle f_emb dimension mismatch as well
            if f_emb.size(-1) != 0:  # if f_emb is not empty
                feat_dim = expected_dim - t_emb.size(-1)
                if f_emb.size(-1) != feat_dim:
                    if self.f_proj is None:
                        self.f_proj = nn.Linear(f_emb.size(-1), feat_dim).to(f_emb.device)
                    f_emb = self.f_proj(f_emb)
            cond = torch.cat([t_emb, f_emb], dim=-1)
        
        gb = self.net(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma, beta

class DWConvGLUBlock(nn.Module):
    """
    Depthwise-separable Conv1d + GLU + FiLM. Dilation schedule supported.
    Returns (x_out, skip) in [B,C,L].
    """
    def __init__(self, hidden_dim, kernel_size=5, dilation=1, dropout=0.0,
                 time_dim=None, feat_dim=0, causal=False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation
        self.dw = nn.Conv1d(hidden_dim, hidden_dim, kernel_size,
                            padding=0 if causal else _same_pad(0, kernel_size, dilation),
                            dilation=dilation, groups=hidden_dim)
        self.pw_in = nn.Conv1d(hidden_dim, 2*hidden_dim, 1)
        self.pw_out = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.film = FiLM(hidden_dim, time_dim, feat_dim)
        
    def forward(self, x_bcl, t_emb, f_emb=None):
        # x: [B,C,L], t_emb/f_emb: [B, D]
        B, C, L = x_bcl.shape
        # depthwise conv (handle causal padding manually)
        if self.causal:
            pad = (self.dw.kernel_size[0]-1)*self.dilation
            x_pad = F.pad(x_bcl, (pad, 0))
            h = self.dw(x_pad)
        else:
            h = self.dw(x_bcl)
        h = self.pw_in(h)                     # [B,2C,L]
        h_g, h_x = h.chunk(2, dim=1)
        h = torch.sigmoid(h_g) * h_x          # GLU
        h = self.pw_out(h)                    # [B,C,L]
        # FiLM (broadcast to time)
        gamma, beta = self.film(t_emb, f_emb) # [B,C], [B,C]
        h = h.transpose(1,2)                  # [B,L,C]
        h = self.norm(h)
        h = (1.0 + gamma[:,None,:]) * h + beta[:,None,:]
        h = h.transpose(1,2)                  # [B,C,L]
        h = self.dropout(h)
        y = x_bcl + h
        skip = y
        return y, skip

class TCNBlock(nn.Module):
    """
    Two Conv1d layers (pointwise -> depthwise dilated -> pointwise) + GELU + FiLM.
    """
    def __init__(self, hidden_dim, kernel_size=5, dilation=1, dropout=0.0,
                 time_dim=None, feat_dim=0, causal=False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation
        self.pw1 = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.dw  = nn.Conv1d(hidden_dim, hidden_dim, kernel_size,
                             padding=0 if causal else _same_pad(0, kernel_size, dilation),
                             dilation=dilation, groups=hidden_dim)
        self.pw2 = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.film = FiLM(hidden_dim, time_dim, feat_dim)
        
    def forward(self, x_bcl, t_emb, f_emb=None):
        if self.causal:
            pad = (self.dw.kernel_size[0]-1)*self.dilation
            x_pad = F.pad(x_bcl, (pad, 0))
            h = self.dw(self.pw1(x_pad))
        else:
            h = self.dw(self.pw1(x_bcl))
        h = F.gelu(h)
        h = self.pw2(h)
        gamma, beta = self.film(t_emb, f_emb)
        h = h.transpose(1,2)
        h = self.norm(h)
        h = (1.0 + gamma[:,None,:]) * h + beta[:,None,:]
        h = h.transpose(1,2)
        h = self.dropout(h)
        y = x_bcl + h
        skip = y
        return y, skip

class FastBackbone(nn.Module):
    """
    Drop-in replacement for BackboneModel with GPU-friendly blocks.
    residual_block in {"dwglu", "tcn"} (keeps "s4" for backward-compat if you want).
    Input:  x [B,L,C], t_idx [B] (long) or scalar int, features [B,L,F] (optional)
    Output: [B,L,output_dim]
    """
    def __init__(self,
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
                 causal=False):
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.cs_init = nn.Conv1d(
            in_channels=input_dim,
            out_channels=input_dim * hidden_dim,
            kernel_size=1,
            groups=input_dim,
            bias=True
        )
        # in/out proj
        self.input_init = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )
        self.time_init = nn.Sequential(
            nn.Linear(step_emb, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        
        # Improved feature handling: lazy init for time features
        self.feat_proj = None  # lazy init for time features
        self.num_features = num_features
        feat_dim = hidden_dim if num_features and num_features > 0 else 0

        blocks = []
        # dilation schedule: [1,2,4,8,...] then wrap
        dilations = []
        d = 1
        for i in range(num_residual_blocks):
            dilations.append(d)
            d = d * 2
            if d > 8: d = 1
        for d in dilations:
            if residual_block == "dwglu":
                blk = DWConvGLUBlock(hidden_dim, kernel_size=kernel_size, dilation=d,
                                     dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
            elif residual_block == "tcn":
                blk = TCNBlock(hidden_dim, kernel_size=kernel_size, dilation=d,
                               dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
            else:
                raise ValueError(f"Unknown residual block {residual_block}")
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.out_linear_sep = nn.Linear(hidden_dim, 1)
        # self.out_head = nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim),
        #     nn.SiLU(),
        #     nn.Linear(hidden_dim, output_dim),
        #     nn.Linear(output_dim, 1)   # collapse further
        # )
    # def forward(self, input, t, features=None):
    #     """
    #     input:    [B,L,C]
    #     t:        [B] or scalar long/int
    #     features: [B,L,F] or None
    #     """
    #     B, L, C = input.shape
    #     x = self.input_init(input)          # [B,L,H]
    #     # precompute time emb once per batch
    #     if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
    #         t = torch.full((B,), int(t), dtype=torch.long, device=input.device)
    #     t_emb = self.time_init(self.step_embedding(t))  # [B,H]

    #     # Improved time-feature projection: add features directly to hidden states
    #     if features is not None and self.num_features and self.num_features > 0:
    #         if self.feat_proj is None:
    #             # Lazy init: create projection layer when first needed
    #             self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
    #         f_h = self.feat_proj(features)  # [B,L,H] - project each time step
    #         x = x + f_h  # Add features directly to hidden states
    #         # For FiLM layers, we need [B,H] features - use mean pooling
    #         f_film = f_h.mean(dim=1)  # [B,H] - average over time dimension
    #     else:
    #         f_film = None

    #     x = x.transpose(1,2)  # [B,H,L] for convs
    #     skips = 0
    #     for blk in self.blocks:
    #         x, skip = blk(x, t_emb, f_film)  # both [B,H,L]
    #         skips = skips + skip

    #     h = skips.transpose(1,2)         # [B,L,H]
    #     out = self.out_linear(h)         # [B,L,output_dim]
    #     if self.init_skip and out.size(-1) == C:
    #         out = out + input
    #     return out


    def forward(self, input, t, features=None):
        """
        input:    [B,L,C]
        t:        [B] or scalar long/int
        features: [B,L,F] or None
        """
        B, L, C = input.shape
        if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
            t = torch.full((B,), int(t), dtype=torch.long, device=input.device)
        t_emb = self.time_init(self.step_embedding(t))  # [B,H]

        # Improved time-feature projection: add features directly to hidden states
        if features is not None and self.num_features and self.num_features > 0:
            if self.feat_proj is None:
                # Lazy init: create projection layer when first needed
                self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
            f_h = self.feat_proj(features)  # [B,L,H] - project each time step
            x = x + f_h  # Add features directly to hidden states
            # For FiLM layers, we need [B,H] features - use mean pooling
            f_film = f_h.mean(dim=1)  # [B,H] - average over time dimension
        else:
            f_film = None


        # x = self.input_init(x)          # [B,L,H]
        x = input.transpose(1, 2).contiguous()
        x = self.cs_init(x)  # [B,H*inC,L]
        x = x.view(B, self.hidden_dim, C, L)
        x = x.reshape(B * C, self.hidden_dim, L)  # [(B*C), H, L]
        # precompute time emb once per batch
        t_emb = t_emb.repeat_interleave(C, dim=0)
        f_film = f_film.repeat_interleave(C, dim=0) if f_film is not None else None
        # x = x.transpose(1,2)  # [B,H,L] for convs
        skips = 0
        for blk in self.blocks:
            x, skip = blk(x, t_emb, f_film)  # both [B,H,L]
            skips = skips + skip

        h = skips.transpose(1,2)         # [B,L,H]
        
        h = h.reshape(B, C, L, self.hidden_dim).transpose(1, 2)     # [B, L, C, H]
        out = self.out_linear(h).squeeze(-1)                 # [B, L, C]  per-channel
        #out = self.out_linear(h)         # [B,L,output_dim]
        if self.init_skip and out.size(-1) == C:
            out = out + input
        return out