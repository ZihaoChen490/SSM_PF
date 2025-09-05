import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        #print(f"[Sinusoidal] time tensor dtype: {time.dtype}")
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(
            torch.arange(half_dim, device=device) * -embeddings   )
        #print(f"[Sinusoidal] freq tensor dtype: {embeddings.dtype}")

        embeddings = time[:, None] * embeddings[None, :]
        #print(f"[Sinusoidal] scaled embeddings dtype: {embeddings.dtype}")

        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        #print(f"[Sinusoidal] output dtype: {embeddings.dtype}")

        return embeddings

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
            if d > 2**7: d = 1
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


# from src.arch.s4 import S4

class S4Layer(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.0,
    ):
        super().__init__()
        self.layer = S4( d_model=d_model,
            d_state=128,
            bidirectional=True,
            dropout=dropout,
            transposed=True,
            postact=None,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = (
            nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()
        )

    def forward(self, x):
        """
        Input x is shape (B, d_input, L)
        """
        z = x
        # Prenorm
        z = self.norm(z.transpose(-1, -2)).transpose(-1, -2)
        # Apply layer: we ignore the state input and output for training
        z, _ = self.layer(z)
        # Dropout on the output of the layer
        z = self.dropout(z)
        # Residual connection
        x = z + x
        return x, None

    def default_state(self, *args, **kwargs):
        return self.layer.default_state(*args, **kwargs)

    def step(self, x, state, **kwargs):
        z = x
        # Prenorm
        z = self.norm(z.transpose(-1, -2)).transpose(-1, -2)
        # Apply layer
        z, state = self.layer.step(z, state, **kwargs)
        # Residual connection
        x = z + x
        return x, state

class S4Block(nn.Module):
    def __init__(self, d_model, dropout=0.0, expand=2, num_features=0):
        super().__init__()
        self.s4block = S4Layer(d_model, dropout=dropout)

        self.time_linear = nn.Linear(d_model, d_model)
        self.tanh = nn.Tanh()
        self.sigm = nn.Sigmoid()
        self.out_linear1 = nn.Conv1d(
            in_channels=d_model, out_channels=d_model, kernel_size=1
        )
        self.out_linear2 = nn.Conv1d(
            in_channels=d_model, out_channels=d_model, kernel_size=1
        )
        self.feature_encoder = nn.Conv1d(num_features, d_model, kernel_size=1)

    def forward(self, x, t=None, features=None):
        out, _ = self.s4block(x)
        if features is not None:
            out = out + self.feature_encoder(features)
        out = self.tanh(out) * self.sigm(out)
        out1 = self.out_linear1(out)
        out2 = self.out_linear2(out)
        return out1 + x, out2


class BackboneModel(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        step_emb,
        num_residual_blocks,
        num_features,
        residual_block="s4",
        dropout=0.0,
        init_skip=True,
    ):
        super().__init__()
        if residual_block == "s4":
            residual_block = S4Block
        else:
            raise ValueError(f"Unknown residual block {residual_block}")
        self.input_init = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        residual_blocks = []
        for i in range(num_residual_blocks):
            residual_blocks.append(
                residual_block(
                    hidden_dim, num_features=num_features, dropout=dropout
                )
            )
        self.residual_blocks = nn.ModuleList(residual_blocks)
        self.init_skip = init_skip

    def forward(self, input, t=None, features=None):
        x = self.input_init(input)  # B, L ,C
        x = x.transpose(-1, -2)
        if features is not None:
            features = features.transpose(-1, -2)
        skips = []
        for layer in self.residual_blocks:
            x, skip = layer(x, t, features)
            skips.append(skip)

        skip = torch.stack(skips).sum(0)
        skip = skip.transpose(-1, -2)
        out = self.out_linear(skip)
        if self.init_skip:
            out = out + input
        return out



import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelMLP(nn.Module):
    """Shared per-channel MLP: R^L -> R^H (applied to each channel independently)."""
    def __init__(self, context_length: int, pred_len: int, hidden: int = 256, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        L, H = context_length, pred_len
        layers = [nn.Linear(L, hidden), nn.SiLU()]
        for _ in range(max(0, depth - 2)):
            layers += [nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Dropout(dropout), nn.Linear(hidden, H)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: [B,C,L] -> [B,C,H]
        B, C, L = x.shape
        y = self.net(x.reshape(B * C, L))         # [B*C, H]
        return y.reshape(B, C, -1)                # [B,C,H]

class SeriesNorm(nn.Module):
    """Per (B,C) z-norm over time; invert after forecast."""
    def __init__(self, eps=1e-5): super().__init__(); self.eps = eps
    def forward(self, x):  # x: [B,C,L]
        mu = x.mean(-1, keepdim=True); sig = x.std(-1, keepdim=True).clamp_min(self.eps)
        return (x - mu) / sig, (mu, sig)
    def invert(self, y, stats):  # y: [B,C,H]
        mu, sig = stats
        return y * sig + mu

class MLPForecastBackbone(nn.Module):
    """
    Input:  x [B, L, C]
    Output: forecast [B, H, C]
    """
    def __init__(self, input_dim: int, context_length: int, pred_len: int,
                 hidden: int = 256, depth: int = 2, dropout: float = 0.0,
                 use_norm: bool = True):
        super().__init__()
        self.C = input_dim
        self.L = context_length
        self.H = pred_len
        self.norm = SeriesNorm() if use_norm else None
        self.mlp = ChannelMLP(context_length, pred_len, hidden=hidden, depth=depth, dropout=dropout)

    def forward(self, x, mode="forecast", **_):
        B, L, C = x.shape
        assert L == self.L and C == self.C, f"expected x:[B,{self.L},{self.C}]"
        if mode != "forecast":
            # "reconstruct" here is identity passthrough of the context window
            return x

        x_ch = x.transpose(1, 2).contiguous()         # [B,C,L]
        if self.norm:
            x_n, stats = self.norm(x_ch)              # normalize per (B,C)
            y_n = self.mlp(x_n)                       # [B,C,H]
            y   = self.norm.invert(y_n, stats)        # de-norm
        else:
            y = self.mlp(x_ch)                        # [B,C,H]
        return y.transpose(1, 2).contiguous()         # [B,H,C]

    # --- Convenience wrappers ---
    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Return the context window unchanged (identity). Shape: [B,L,C]."""
        return self.forward(x, mode="reconstruct")

    @torch.no_grad()
    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the next H steps. Shape: [B,H,C]."""
        return self.forward(x, mode="forecast")