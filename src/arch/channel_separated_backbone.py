import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from src.arch.StateSpaceModel import SinusoidalPositionEmbeddings

class SE1D(nn.Module):
    """Squeeze-and-Excitation for 1D inputs [B,C,T]"""
    def __init__(self, C, r=8):
        super().__init__()
        m = max(1, C // r)
        self.fc = nn.Sequential(
            nn.Linear(C, m, bias=False), 
            nn.ReLU(inplace=True),
            nn.Linear(m, C, bias=False), 
            nn.Sigmoid()
        )
    
    def forward(self, x):  # x: [B,C,T]
        w = self.fc(x.mean(-1))[:, :, None]  # [B,C,1]
        return x * w

class DWTemporal(nn.Module):
    """Per-channel temporal residual block (no channel mixing)."""
    def __init__(self, C, k=5, dilation=1, dropout=0.0):
        super().__init__()
        pad = (k-1)//2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(C, C, k, padding=pad, dilation=dilation, groups=C),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(C, C, k, padding=pad, dilation=dilation, groups=C),
        )
        self.norm = nn.BatchNorm1d(C)
    
    def forward(self, x):  # [B,C,T]
        return self.norm(x + self.net(x))

class FiLM(nn.Module):
    """Feature-wise Linear Modulation for time and feature conditioning."""
    def __init__(self, in_dim, out_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(128, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim*2),
            nn.SiLU(),
            nn.Linear(hidden_dim*2, out_dim*2)
        )
    
    def forward(self, t_emb, f_emb=None):
        if f_emb is None:
            cond = t_emb
        else:
            cond = torch.cat([t_emb, f_emb], dim=-1)
        gb = self.net(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        return gamma, beta

class ChannelSeparatedBackbone(nn.Module):
    """
    Channel-separated encoder:
      - depthwise per-channel temporal blocks
      - optional SE (channel attention)
      - optional late compression (1x1 conv) to latent D
    """
    def __init__(self, input_dim, output_dim, step_emb,
                 num_blocks=4, ksize=5, dropout=0.0,
                 add_se=True, compress_channels=True):
        super().__init__()
        C = input_dim
        self.compress_channels = compress_channels
        
        # Keep channels separate; cheap per-channel 1x1
        self.inp = nn.Conv1d(C, C, 1, groups=C)
        
        # Time embedding → per-channel FiLM
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.tok = nn.Sequential(
            nn.Linear(step_emb, step_emb), 
            nn.SiLU()
        )
        film_in = step_emb
        self.film = FiLM(in_dim=film_in, out_dim=C, hidden_dim=max(128, C))
        
        # Depthwise blocks
        self.blocks = nn.ModuleList([
            DWTemporal(C, k=ksize, dilation=2**i, dropout=dropout)
            for i in range(num_blocks)
        ])
        
        self.se = SE1D(C) if add_se else nn.Identity()
        
        # Mix channels once at the end (or not)
        self.compress = nn.Conv1d(C, output_dim, 1) if compress_channels else nn.Identity()
        self.out = nn.Conv1d(output_dim if compress_channels else C, output_dim, 1)

    def forward(self, x, t, features=None):
        """
        x: [B,L,C], t: [B] (long) or scalar
        """
        original_input = x  # Store original input for residual connection
        B, L, C = x.shape
        x = rearrange(x, "B L C -> B C L")
        x = self.inp(x)
        
        # Timestep embed
        if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
            t = torch.full((B,), int(t), dtype=torch.long, device=x.device)
        t_emb = self.step_embedding(t)
        t_emb = self.tok(t_emb)
        
        # FiLM conditioning
        gamma, beta = self.film(t_emb)
        x = x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        
        # Process through blocks
        skips = []
        for blk in self.blocks:
            x = blk(x)
            skips.append(x)
        
        if skips:
            skip = torch.stack(skips).sum(0)
            x = x + skip
        
        x = self.se(x)
        x = self.compress(x)
        x = self.out(x)
        
        out = rearrange(x, "B D L -> B L D")
        
        # Residual connection
        if out.shape[-1] != original_input.shape[-1]:
            input_proj = nn.Linear(original_input.shape[-1], out.shape[-1]).to(out.device)
            out = out + input_proj(original_input)
        else:
            out = out + original_input
            
        return out

# ==================== D-PAD Tree Structure ====================

class ChannelRouter(nn.Module):
    """Softly split channels into left/right using a learned mask m in [0,1] per channel."""
    def __init__(self, C):
        super().__init__()
        self.gate = nn.Conv1d(C, C, kernel_size=1)  # [B,C,T] -> logits per channel
    
    def forward(self, x):   # x: [B,C,T]
        m = torch.sigmoid(self.gate(x).mean(-1, keepdim=True))  # [B,C,1] stable mask
        return x*m, x*(1-m), m

class Synthesizer(nn.Module):
    """Combine children; you can also concat and 1x1 conv."""
    def __init__(self, C):
        super().__init__()
        self.mix = nn.Conv1d(C, C, 1)
    
    def forward(self, yL, yR):
        return self.mix(yL + yR)

class LeafDenoiser(nn.Module):
    """Replace with your diffusion/AR-diffusion leaf. For now, a small residual stack."""
    def __init__(self, C, k=5, depth=2, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            DWTemporal(C, k=k, dropout=dropout) for _ in range(depth)
        ])
    
    def forward(self, x, t=None, feats=None, mode="train"):
        for b in self.blocks: 
            x = b(x)
        return x

class TreeNode(nn.Module):
    def __init__(self, C, depth, max_depth, leaf_factory):
        super().__init__()
        self.is_leaf = depth == max_depth
        if self.is_leaf:
            self.leaf = leaf_factory(C)
        else:
            self.router = ChannelRouter(C)
            self.left   = TreeNode(C, depth+1, max_depth, leaf_factory)
            self.right  = TreeNode(C, depth+1, max_depth, leaf_factory)
            self.synth  = Synthesizer(C)
    
    def forward(self, x, t=None, feats=None, mode="train"):
        if self.is_leaf:
            return self.leaf(x, t, feats, mode)     # [B,C,T]
        xl, xr, _ = self.router(x)                   # [B,C,T] each
        yl = self.left(xl, t, feats, mode)
        yr = self.right(xr, t, feats, mode)
        return self.synth(yl, yr)                   # [B,C,T]

class DPADChannelTree(nn.Module):
    """
    Encoder at root (channel-sep backbone) → tree of channel routers →
    leaves denoise (can be diffusion). Final compress to latent D if needed.
    """
    def __init__(self, input_dim, latent_dim, step_emb, depth=2, leaf_factory=None,
                 num_blocks=4, ksize=5, dropout=0.0, compress_to_latent=True):
        super().__init__()
        self.encoder = ChannelSeparatedBackbone(
            input_dim, input_dim, step_emb,
            num_blocks=num_blocks, ksize=ksize,
            dropout=dropout, add_se=True, compress_channels=False
        )
        
        if leaf_factory is None:
            leaf_factory = lambda C: LeafDenoiser(C, k=ksize, depth=2, dropout=dropout)
        
        self.tree = TreeNode(input_dim, depth=0, max_depth=depth, leaf_factory=leaf_factory)
        self.to_latent = nn.Conv1d(input_dim, latent_dim, 1) if compress_to_latent else nn.Identity()

    def forward(self, x, t, features=None):   # x: [B,L,C]
        z = self.encoder(x, t, features)      # [B,L,C] (still channel-sep)
        z = rearrange(z, "B L C -> B C L")
        z = self.tree(z, t, features, mode="train" if self.training else "infer")
        z = self.to_latent(z)                 # [B,D,T]
        return rearrange(z, "B D L -> B L D")
