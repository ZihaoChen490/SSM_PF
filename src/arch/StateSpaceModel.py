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



class S6Layer(nn.Module):
    def __init__(self, d_model, kernel_size=3, dropout=0.0):
        """
        d_model: dimension of the S4 layer output.
        kernel_size: for the causal conv.
        dropout: dropout rate.
        """
        super().__init__()
        # S4 layer to get a time-dependent representation.
        self.s4 = S4Layer(d_model, dropout=dropout)
        # 1D convolution parameters (using causal conv if available)
        self.kernel_size = kernel_size
        self.conv1d_weight = nn.Parameter(torch.randn(d_model, 1, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.zeros(d_model))
        # Projection to obtain a “doubled” representation.
        self.x_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        # For delta, we use a projection that produces a vector of the same size as d_model.
        self.delta_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        # Output projection after selective scan.
        self.out_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        self.out_proj_bias = nn.Parameter(torch.zeros(d_model))
        # For the selection mechanism, we assume a single learned A matrix.
        # In Mamba’s code, A is of shape (d_model, N); here we set N = d_model for simplicity.
        self.A = nn.Parameter(torch.randn(d_model, d_model))
        # For simplicity, we use None for B, C, D and delta_bias.
        self.delta_softplus = True
        self.checkpoint_lvl = 1
        # (Optional: you can add RMS normalization parameters as in Mamba.)
    
    def forward(self, x):
        """
        x: [B, L, d_model] – a time series input.
        We assume x is in the time domain.
        """
        B, L, d = x.shape
        # First, rearrange x to [B, d_model, L] as expected by the S4 layer.
        x = x.transpose(-1, -2)
        # Get the S4 output (with residual connection)
        s4_out, _ = self.s4(x)  # shape: [B, d_model, L]
        
        # Apply a causal convolution to s4_out.
        # Use causal_conv1d_fn if available; otherwise, use a standard conv1d.
        if causal_conv1d_fn is not None:
            conv_out = causal_conv1d_fn(s4_out, rearrange(self.conv1d_weight, "d 1 w -> d w"), self.conv1d_bias, activation="silu")
        else:
            # For same padding, pad manually
            pad = self.kernel_size // 2
            conv_out = F.conv1d(s4_out, self.conv1d_weight, self.conv1d_bias, padding=pad)
        
        # Now, flatten conv_out over batch and length to prepare for projection.
        # conv_out: [B, d_model, L] -> [B*L, d_model]
        x_dbl = rearrange(conv_out, "b d l -> (b l) d")
        # Project x_dbl with x_proj_weight
        x_dbl = F.linear(x_dbl, self.x_proj_weight)  # shape: [B*L, d_model]
        
        # Compute delta: project a portion of x_dbl with delta_proj_weight.
        # Here we use all d_model dimensions; you can choose a lower rank if desired.
        delta = self.delta_proj_weight @ x_dbl.t()  # shape: [d_model, B*L]
        # Rearrange delta to [B, d_model, L]
        delta = rearrange(delta, "d (b l) -> b d l", l=L)
        
        # Prepare a dummy z (for example, zeros) of the same shape as conv_out.
        z = torch.zeros_like(conv_out)
        
        # Now, call the selective scan function (Mamba's selection mechanism).
        # In Mamba, selective_scan_fn expects:
        # u: [B, d_model, L] (we use conv_out)
        # delta: computed above
        # A: learned parameter, B, C, D can be None for now.
        out = selective_scan_fn(
            u=conv_out,
            delta=delta,
            A=self.A,
            B=None,
            C=None,
            D=None,
            z=z,
            delta_bias=None,
            delta_softplus=self.delta_softplus,
            return_last_state=False,
        )
        # Now, out is expected to be [B, d_model, L] (or similar).
        # Apply an output projection: first rearrange to [B, L, d_model]
        out = rearrange(out, "b d l -> b l d")
        out = F.linear(out, self.out_proj_weight, self.out_proj_bias)  # [B, L, d_model]
        return out


def Conv1dKaiming(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer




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

    def forward(self, x, t, features=None):
        t = self.time_linear(t)[:, None, :].repeat(1, x.shape[2], 1)
        t = t.transpose(-1, -2)
        out, _ = self.s4block(x + t)
        if features is not None:
            out = out + self.feature_encoder(features)
        out = self.tanh(out) * self.sigm(out)
        out1 = self.out_linear1(out)
        out2 = self.out_linear2(out)
        return out1 + x, out2


class ChannelSeparatedS4Block(nn.Module):
    """Channel-separated wrapper for S4Block - runs S4 per channel"""
    def __init__(self, d_model, dropout=0.0, expand=2, num_features=0):
        super().__init__()
        self.d_model = d_model
        # Create S4 blocks for each channel (or use a single one if d_model is small)
        if d_model <= 64:  # For small dimensions, use one S4 block
            self.s4_blocks = nn.ModuleList([S4Block(d_model, dropout, expand, num_features)])
            self.channel_groups = 1
        else:  # For larger dimensions, split into groups
            self.channel_groups = min(8, d_model // 8)  # Max 8 groups
            channels_per_group = d_model // self.channel_groups
            self.s4_blocks = nn.ModuleList([
                S4Block(channels_per_group, dropout, expand, num_features) 
                for _ in range(self.channel_groups)
            ])
        
        # Time embedding for FiLM
        self.time_linear = nn.Linear(d_model, d_model)
        self.tanh = nn.Tanh()
        self.sigm = nn.Sigmoid()
        
        # Output projections
        self.out_linear1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.out_linear2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.feature_encoder = nn.Conv1d(num_features, d_model, kernel_size=1) if num_features > 0 else None

    def forward(self, x, t, features=None):
        B, T, C = x.shape
        # Apply FiLM conditioning
        t_cond = self.time_linear(t)[:, None, :].repeat(1, C, 1)  # [B, C, d_model]
        t_cond = t_cond.transpose(-1, -2)  # [B, d_model, C]     
        # Add time conditioning
        x = x + t_cond
        # Process each channel group separately
        if self.channel_groups == 1:
            # Single S4 block for all channels
            out, skip_out = self.s4_blocks[0](x, t, features)
        else:
            # Split into groups and process separately
            channels_per_group = C // self.channel_groups
            out_parts = []
            skip_parts = []
            
            for i, s4_block in enumerate(self.s4_blocks):
                start_idx = i * channels_per_group
                end_idx = start_idx + channels_per_group
                x_group = x[:, start_idx:end_idx, :]
                
                # Process this group
                out_group, skip_group = s4_block(x_group, t, features)
                out_parts.append(out_group)
                skip_parts.append(skip_group)
            
            out = torch.cat(out_parts, dim=1)  # Concatenate back along channel dimension
            skip_out = torch.cat(skip_parts, dim=1)  # Concatenate skip outputs
        
        # Apply non-linearities
        out = self.tanh(out) * self.sigm(out)
        
        # Add features if provided
        if features is not None and self.feature_encoder is not None:
            out = out + self.feature_encoder(features)
        
        # Output projections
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
        self.time_init = nn.Sequential(
            nn.Linear(step_emb, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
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
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.init_skip = init_skip

    def forward(self, input, t, features=None):
        x = self.input_init(input)  # B, L ,C
        t = self.time_init(self.step_embedding(t))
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
    
class ChannelSeparatedBackboneModel(nn.Module):
    """
    Channel-separated backbone:
      - per-channel temporal blocks (S4 or DWConv), no cross-channel mixing in the stack
      - optional SE over channels
      - optional final 1x1 compress C -> D at the end
    """
    def __init__(
        self,
        input_dim: int,           # C
        output_dim: int,          # D
        step_emb: int,
        num_residual_blocks: int,
        residual_block="s4",
        width_per_channel: int = 32,     # W
        num_features: int = 0,
        hidden_dim: int = 128,        # internal channel dim (if using S4Block)
        group_size: int = 32,            # how many channels per group
        mix_every: int = 2,              # cross-channel mixer frequency (0=never)
        dropout: float = 0.0,
        compress_channels: bool = True,  # final C->D
        init_skip: bool = True,
    ):
        super().__init__()
        self.C = input_dim
        self.D = output_dim
        self.W = width_per_channel
        group_size = min(group_size, hidden_dim//4)
        self.G = max(1, (self.C + group_size - 1) // group_size)
        self.group_slices = []
        start = 0
        for g in range(self.G):
            end = min(self.C, start + group_size)
            self.group_slices.append(slice(start, end))
            start = end

        # t -> per-channel conditioning
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.time_proj_c    = nn.Linear(step_emb, self.C)

        # blocks per layer per group
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                ChannelWiseS4Width(C=end-start, W=self.W, dropout=dropout, num_features=num_features)
                for (start, end) in [(s.start, s.stop) for s in self.group_slices]
            ])
            for _ in range(num_residual_blocks)
        ])

        # optional cross-channel mixer (residual)
        self.mix_every = int(mix_every)
        self.mixer = nn.Conv1d(self.C, self.C, kernel_size=1) if self.mix_every > 0 else nn.Identity()

        # final compression and head
        self.compress = nn.Conv1d(self.C, self.D, kernel_size=1) if compress_channels else nn.Identity()
        self.head = nn.Sequential(nn.Conv1d(self.D if compress_channels else self.C, self.D, 1), nn.GELU())

        self.init_skip = init_skip
        self.resid_proj = nn.Linear(self.C, self.D) if (self.init_skip and self.D != self.C) else nn.Identity()

        print(f"[ChannelGroupedBackbone] C={self.C}, W={self.W}, G={self.G}, mix_every={self.mix_every}, compress={compress_channels}")

    def forward(self, x, t, features=None):   # x: [B,T,C], t: [B] (long) or [B] scalar steps
        B, T, C = x.shape
        assert C == self.C
        x_in = x

        # to [B,C,T]
        x = rearrange(x, "B T C -> B C T")

        # timestep -> per-channel
        t_emb = self.step_embedding(t).to(x.dtype)       # [B, step_emb]
        t_c   = self.time_proj_c(t_emb).to(x.dtype)      # [B, C]

        for li, layer_groups in enumerate(self.blocks):
            outs = []
            for (blk, slc) in zip(layer_groups, self.group_slices):
                xg   = x[:, slc, :]                      # [B,Cg,T]
                t_cg = t_c[:, slc]                       # [B,Cg]
                yg, _ = blk(xg, t_cg, features)          # [B,Cg,T]
                outs.append(yg)
            x = torch.cat(outs, dim=1)                   # [B,C,T]

            if self.mix_every and ((li + 1) % self.mix_every == 0):
                x = x + self.mixer(x)                    # light cross-channel mix

        x = self.compress(x)                             # [B,D,T]
        x = self.head(x)                                 # [B,D,T]
        out = rearrange(x, "B D T -> B T D")

        if self.init_skip:
            if self.D == self.C:
                out = out + x_in
            else:
                out = out + self.resid_proj(x_in)

        return out


class ChannelWiseS4Width(nn.Module):
    """
    Channels stay separated, each channel has width W temporal state.
    x: [B,C,T], t_c: [B,C], features: [B,T,F] or [B,F,T]
    """
    def __init__(self, C, W=32, dropout=0.0, num_features=0):
        super().__init__()
        self.C, self.W = C, W
        # per-channel expand/compress
        self.expand   = nn.Conv1d(C, C*W, kernel_size=1, groups=C)
        self.core     = S4Layer(d_model=W, dropout=dropout)   # temporal kernel on width
        self.compress = nn.Conv1d(C*W, C, kernel_size=1, groups=C)

        # time conditioning on channels
        self.time_linear_c = nn.Linear(C, C)
        # optional features -> per-channel add
        self.feature_encoder = nn.Conv1d(num_features, C, kernel_size=1) if num_features > 0 else None

        # heads like your S4Block
        self.tanh, self.sigm = nn.Tanh(), nn.Sigmoid()
        self.out_linear1 = nn.Conv1d(C, C, kernel_size=1)
        self.out_linear2 = nn.Conv1d(C, C, kernel_size=1)
        self.se = SE1D(C, r=8)

    def forward(self, x, t_c, features=None):    # x:[B,C,T]
        B, C, T = x.shape
        assert C == self.C and t_c.shape == (B, C)

        # time cond per channel
        t_cond = self.time_linear_c(t_c.to(x.dtype))[:, :, None]  # [B,C,1]
        x = x + t_cond.expand(B, C, T)

        # optional features
        if features is not None and self.feature_encoder is not None:
            f = features
            # accept [B,T,F] or [B,F,T]
            if f.dim() == 3 and f.shape[-1] <= 64:  # heuristic: last dim looks like F
                f = f.transpose(1, 2)               # -> [B,F,T]
            if f.shape[-1] != T:                    # time align
                f = f[..., :T] if f.shape[-1] > T else F.pad(f, (0, T - f.shape[-1]))
            x = x + self.feature_encoder(f.to(x.dtype))

        # per-channel temporal width
        z = self.expand(x)                 # [B, C*W, T]
        z = z.view(B*C, self.W, T)         # merge channels into batch
        z, _ = self.core(z)                # S4 over T with width=W
        z = z.view(B, C*self.W, T)
        z = self.compress(z)               # [B, C, T]

        y = self.tanh(z) * self.sigm(z)
        out1 = self.out_linear1(y) + x     # residual
        out2 = self.out_linear2(y)
        out1 = self.se(out1)               # optional channel attention
        return out1, out2

# self.main_backbone = Mamba(
        #     # This module uses roughly 3 * expand * d_model^2 parameters
        #     d_model= input_dim, # Model dimension d_model
        #     d_state=32,  # SSM state expansion factor
        #     d_conv=20,    # Local convolution width
        #     expand=4,    # Block expansion factor
        # ).to("cuda")

# Channel-separated utilities
class SE1D(nn.Module):
    """Squeeze-and-Excitation over channels [B,C,T]"""
    def __init__(self, C, r=8):
        super().__init__()
        m = max(1, C // r)
        self.fc = nn.Sequential(
            nn.Linear(C, m, bias=False), 
            nn.ReLU(inplace=True),
            nn.Linear(m, C, bias=False), 
            nn.Sigmoid()
        )
    
    def forward(self, x):           # x: [B, C, T]
        w = x.mean(dim=-1)          # [B, C]
        w = self.fc(w).unsqueeze(-1)
        return x * w

class DWTemporal(nn.Module):
    """Depthwise temporal block (per-channel), optional pointwise mix"""
    def __init__(self, C, k=5, dropout=0.0, pointwise=False):
        super().__init__()
        pad = (k - 1) // 2
        self.dw = nn.Sequential(
            nn.Conv1d(C, C, k, padding=pad, groups=C),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(C, C, k, padding=pad, groups=C),
        )
        self.pw = nn.Conv1d(C, C, 1) if pointwise else nn.Identity()
        self.norm = nn.BatchNorm1d(C)
    
    def forward(self, x, t=None, features=None):           # [B, C, T]
        y = self.dw(x)
        y = self.pw(y)
        out = self.norm(x + y)
        return out, out  # Return both main and skip output like S4Block

class FiLM(nn.Module):
    """Feature-wise Linear Modulation that adapts to actual cond dim"""
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), 
            nn.SiLU(), 
            nn.Linear(hidden, 2*out_dim)
        )
        self.out_dim = out_dim
    
    def forward(self, t_emb, f_emb=None):
        cond = t_emb if f_emb is None else torch.cat([t_emb, f_emb], dim=-1)  # [B, in_dim]
        gamma, beta = self.net(cond).chunk(2, dim=-1)                         # [B, C], [B, C]
        return gamma, beta

