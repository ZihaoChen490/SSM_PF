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
        B, C, T = x.shape
        
        # Apply FiLM conditioning
        t_cond = self.time_linear(t)[:, None, :].repeat(1, T, 1)  # [B, T, d_model]
        t_cond = t_cond.transpose(-1, -2)  # [B, d_model, T]
        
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

class ChannelSeparatedBackboneModel(nn.Module):
    """
    Channel-separated backbone:
      - per-channel temporal blocks (depthwise convs or S4)
      - optional channel attention (SE)
      - optional late channel compression C -> D via 1x1 conv
    """
    def __init__(
        self,
        input_dim: int,          # C_in
        hidden_dim: int,         # width per variable (use C_out == C_in if you want same)
        output_dim: int,         # D (latent/features for head)
        step_emb: int,
        num_residual_blocks: int,
        num_features: int = 0,
        residual_block="s4",
        dropout: float = 0.0,
        init_skip: bool = True,
        add_se: bool = True,
        compress_channels: bool = True,   # if True: mix channels at the end
        ksize: int = 5
    ):
        super().__init__()
        C = input_dim
        
        # (1) input: keep channels, light proj (per-channel 1x1)
        self.inp = nn.Conv1d(C, C, kernel_size=1, groups=C)
        
        # (2) time embedding -> FiLM per channel
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.tok = nn.Sequential(nn.Linear(step_emb, step_emb), nn.SiLU())
        film_in = step_emb + (0 if num_features == 0 else step_emb)  # adjust if you embed features
        self.film = FiLM(in_dim=film_in, out_dim=C, hidden=max(128, C))
        
        # (3) per-channel residual stack (no mixing across channels)
        if residual_block == "s4":
            residual_block = ChannelSeparatedS4Block
        elif residual_block == "dwconv":
            residual_block = lambda d_model, dropout, expand, num_features: DWTemporal(
                d_model, k=ksize, dropout=dropout, pointwise=False
            )
        else:
            raise ValueError(f"Unknown residual block {residual_block}")
        
        self.blocks = nn.ModuleList([
            residual_block(C, dropout=dropout, expand=2, num_features=num_features)
            for _ in range(num_residual_blocks)
        ])
        
        # (4) optional channel attention (over C)
        self.se = SE1D(C, r=8) if add_se else nn.Identity()
        
        # (5) late compression: mix channels once at the end to get latent D
        self.compress = nn.Conv1d(C, output_dim, kernel_size=1) if compress_channels else nn.Identity()
        
        # (6) small output head in time (stays in channel-separated space if no compress)
        self.out = nn.Sequential(
            nn.Conv1d(output_dim if compress_channels else C, output_dim, 1),
            nn.GELU(),
        )
        
        self.init_skip = init_skip
        
        print(f"[ChannelSeparatedBackbone] sep-channels=True, compress={compress_channels}, SE={add_se}")

    def forward(self, x, t, features=None):    # x: [B, T, C]
        original_input = x  # Store original input for residual connection
        x = rearrange(x, "B T C -> B C T")
        x = self.inp(x)
        
        t_emb = self.step_embedding(t)
        t_emb = self.tok(t_emb)                # [B, step_emb]
        f_emb = None                           # plug your feature embed here if needed
        gamma, beta = self.film(t_emb, f_emb)  # [B, C]
        x = x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        
        skips = []
        for blk in self.blocks:
            x, skip = blk(x, t, features)      # [B, C, T] (per-channel)
            skips.append(skip)
        
        # Sum skips like original backbone
        if skips:
            skip = torch.stack(skips).sum(0)
            x = x + skip
        
        x = self.se(x)                         # SE over channels (optional)
        x = self.compress(x)                   # C -> D (mix once at the end if enabled)
        x = self.out(x)                        # [B, D, T]
        
        out = rearrange(x, "B D T -> B T D")
        
        if self.init_skip:
            # Add residual connection (need to project input to output_dim if different)
            if out.shape[-1] != original_input.shape[-1]:  # if we compressed channels
                # Project original input to output_dim for residual
                input_proj = nn.Linear(original_input.shape[-1], out.shape[-1]).to(out.device)(original_input)
                out = out + input_proj
            else:
                out = out + original_input
        
        return out
