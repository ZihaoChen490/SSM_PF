# fast_backbone_selective.py
# Lightweight FastBackbone with DP-style selective routing.
# Keeps your original forward signature and block behavior.
# Recommended defaults: selective=True, K_branches=2, router_topk=1.

from typing import Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------
# Utilities / embeddings
# --------------------------

def _same_pad(L: int, k: int, d: int = 1) -> int:
    # same-length padding for causal=False convs
    return (k - 1) * d // 2

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Simple sinusoidal embedding for integer steps t in [B] or scalar int.
    Output: [B, dim]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        assert dim % 2 == 0, "step_emb dim should be even for sin/cos pairs"

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] long or scalar tensor
        if not torch.is_tensor(t):
            t = torch.tensor([int(t)], dtype=torch.long)
        if t.ndim == 0:
            t = t[None]
        t = t.float()  # [B]

        half = self.dim // 2
        # frequency range
        freq = torch.exp(
            torch.linspace(0, -4, half, device=t.device, dtype=t.dtype)
        )  # geometric progression
        angles = t[:, None] * freq[None, :]  # [B, half]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [B, dim]
        return emb


# --------------------------
# FiLM and residual blocks
# --------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class FiLM(nn.Module):
    """Feature-wise Linear Modulation from time + optional side features."""
    def __init__(self, hidden_dim: int, time_dim: int, feat_dim: int = 0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.feat_dim = feat_dim

        in_dim = time_dim + max(0, feat_dim)   # what the first Linear expects
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),  # -> gamma, beta
        )

        # lazy projections to fixed dims
        self.t_proj: Optional[nn.Linear] = None  # to time_dim
        self.f_proj: Optional[nn.Linear] = None  # to feat_dim

    def forward(self, t_emb: torch.Tensor, f_emb: Optional[torch.Tensor] = None):
        B = t_emb.size(0)

        # Project time to exactly time_dim
        if t_emb.size(-1) != self.time_dim:
            if self.t_proj is None:
                self.t_proj = nn.Linear(t_emb.size(-1), self.time_dim).to(t_emb.device)
            t_fixed = self.t_proj(t_emb)
        else:
            t_fixed = t_emb

        # Build/Project features to exactly feat_dim (or zero-fill if missing)
        if self.feat_dim > 0:
            if f_emb is None:
                f_fixed = torch.zeros(B, self.feat_dim, device=t_emb.device, dtype=t_emb.dtype)
            else:
                if f_emb.size(-1) != self.feat_dim:
                    if self.f_proj is None:
                        self.f_proj = nn.Linear(f_emb.size(-1), self.feat_dim).to(f_emb.device)
                    f_fixed = self.f_proj(f_emb)
                else:
                    f_fixed = f_emb
            cond = torch.cat([t_fixed, f_fixed], dim=-1)  # [B, time_dim+feat_dim]
        else:
            cond = t_fixed                                    # [B, time_dim]

        # safety assert (helps catch future config drift)
        assert cond.size(-1) == self.net[0].in_features, \
            f"FiLM cond dim {cond.size(-1)} != expected {self.net[0].in_features}"

        gb = self.net(cond)
        gamma, beta = gb.chunk(2, dim=-1)  # [B,H], [B,H]
        return gamma, beta



class DWConvGLUBlock(nn.Module):
    """
    Depthwise-separable Conv1d + GLU + FiLM.
    Input/Output: x in [B, C(=H), L], returns (y, skip) in [B, C, L]
    """
    def __init__(self, hidden_dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.0,
                 time_dim: Optional[int] = None, feat_dim: int = 0, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation

        self.dw = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size,
            padding=0 if causal else _same_pad(0, kernel_size, dilation),
            dilation=dilation, groups=hidden_dim
        )
        self.pw_in = nn.Conv1d(hidden_dim, 2 * hidden_dim, 1)
        self.pw_out = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.film = FiLM(hidden_dim, time_dim or hidden_dim, feat_dim)

    def forward(self, x_bcl: torch.Tensor, t_emb: torch.Tensor, f_emb: Optional[torch.Tensor] = None):
        B, C, L = x_bcl.shape
        if self.causal:
            pad = (self.dw.kernel_size[0] - 1) * self.dilation
            x_pad = F.pad(x_bcl, (pad, 0))
            h = self.dw(x_pad)
        else:
            h = self.dw(x_bcl)

        h = self.pw_in(h)                # [B, 2C, L]
        h_g, h_x = h.chunk(2, dim=1)
        h = torch.sigmoid(h_g) * h_x     # GLU
        h = self.pw_out(h)               # [B, C, L]

        gamma, beta = self.film(t_emb, f_emb)  # [B, C], [B, C]
        h = h.transpose(1, 2)            # [B, L, C]
        h = self.norm(h)
        h = (1.0 + gamma[:, None, :]) * h + beta[:, None, :]
        h = h.transpose(1, 2)            # [B, C, L]
        h = self.dropout(h)

        y = x_bcl + h
        skip = y
        return y, skip


class TCNBlock(nn.Module):
    """
    Pointwise -> depthwise-dilated -> pointwise + GELU + FiLM.
    Input/Output: x in [B, C(=H), L], returns (y, skip) in [B, C, L]
    """
    def __init__(self, hidden_dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.0,
                 time_dim: Optional[int] = None, feat_dim: int = 0, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation

        self.pw1 = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.dw  = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size,
            padding=0 if causal else _same_pad(0, kernel_size, dilation),
            dilation=dilation, groups=hidden_dim
        )
        self.pw2 = nn.Conv1d(hidden_dim, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.film = FiLM(hidden_dim, time_dim or hidden_dim, feat_dim)

    def forward(self, x_bcl: torch.Tensor, t_emb: torch.Tensor, f_emb: Optional[torch.Tensor] = None):
        if self.causal:
            pad = (self.dw.kernel_size[0] - 1) * self.dilation
            x_pad = F.pad(x_bcl, (pad, 0))
            h = self.dw(self.pw1(x_pad))
        else:
            h = self.dw(self.pw1(x_bcl))
        h = F.gelu(h)
        h = self.pw2(h)

        gamma, beta = self.film(t_emb, f_emb)
        h = h.transpose(1, 2)
        h = self.norm(h)
        h = (1.0 + gamma[:, None, :]) * h + beta[:, None, :]
        h = h.transpose(1, 2)
        h = self.dropout(h)

        y = x_bcl + h
        skip = y
        return y, skip


# --------------------------
# DP-style router + branched wrapper
# --------------------------

class DPRouter(nn.Module):
    """
    Lightweight DP-style router producing K mixture weights via relaxed stick-breaking.
    Operates on pooled features [B,H]. Optionally top-k sparsifies the mix (topk=1 ~ switch).
    """
    def __init__(self, in_dim: int, K: int, hidden: int = 256, temperature: float = 1.0, topk: int = 1, dropout: float = 0.0):
        super().__init__()
        self.K = K
        self.temperature = temperature
        self.topk = topk
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 * K),  # -> (a,b) per component
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, H]
        returns pi: [B, K]
        """
        a_b = self.net(h)           # [B, 2K]
        a, b = a_b.chunk(2, dim=-1)
        a = F.softplus(a) + 1e-4
        b = F.softplus(b) + 1e-4

        # cheap relaxed v ~ (0,1)
        logits = torch.log(a) - torch.log(b + 1e-4)
        v = torch.sigmoid(logits / self.temperature)   # [B, K]

        # stick-breaking: pi_k = v_k * Π_{j<k} (1 - v_j)
        one_minus_v = 1.0 - v
        cumprod = torch.cumprod(one_minus_v + 1e-6, dim=-1)
        prefix = torch.cat([torch.ones_like(cumprod[..., :1]), cumprod[..., :-1]], dim=-1)
        pi = v * prefix                                 # [B, K]
        pi = pi / (pi.sum(dim=-1, keepdim=True) + 1e-6)

        if self.topk is not None and self.topk < self.K:
            vals, idx = torch.topk(pi, k=self.topk, dim=-1)
            mask = torch.zeros_like(pi).scatter(1, idx, 1.0)
            pi = pi * mask
            pi = pi / (pi.sum(dim=-1, keepdim=True) + 1e-6)

        return pi


class BranchedResidualBlock(nn.Module):
    """
    Wrap K branches (DWConvGLUBlock/TCNBlock variants) + DP router.
    Each branch returns (y, skip) in [B,H,L]. We mix them with pi via einsum.
    """
    def __init__(self,
                 make_branch_fn: Callable[[int], nn.Module],
                 K: int,
                 hid_dim: int,
                 router_hidden: int = 256,
                 temperature: float = 1.0,
                 topk: int = 1,
                 router_dropout: float = 0.0):
        super().__init__()
        self.K = K
        self.branches = nn.ModuleList([make_branch_fn(i) for i in range(K)])
        self.router = DPRouter(in_dim=hid_dim, K=K, hidden=router_hidden,
                               temperature=temperature, topk=topk, dropout=router_dropout)

    def forward(self, x_bhl: torch.Tensor, t_emb: torch.Tensor, f_film: Optional[torch.Tensor]):
        # x_bhl: [B,H,L], t_emb/f_film: [B,H]
        B, H, L = x_bhl.shape

        # pooled routing context (cheap)
        h_pool = x_bhl.mean(dim=-1)      # [B,H]
        if f_film is not None:
            h_pool = h_pool + 0.1 * f_film

        pi = self.router(h_pool)         # [B,K]

        outs, skips = [], []
        for blk in self.branches:
            y, s = blk(x_bhl, t_emb, f_film)  # each [B,H,L]
            outs.append(y); skips.append(s)

        Y = torch.stack(outs, dim=1)  # [B,K,H,L]
        S = torch.stack(skips, dim=1) # [B,K,H,L]

        # single fuse (fast)
        y = torch.einsum('bk,bkhl->bhl', pi, Y)
        s = torch.einsum('bk,bkhl->bhl', pi, S)
        return y, s


# --------------------------
# FastBackbone with selective routing
# --------------------------

class FastBackbone(nn.Module):
    """
    Drop-in backbone with GPU-friendly blocks and optional DP-style selective routing.

    Input:
      input:    [B,L,C]
      t:        scalar int or [B] long
      features: [B,L,F] or None

    Output:
      [B,L,output_dim]
    """
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 step_emb: int,
                 num_residual_blocks: int,
                 num_features: int,
                 residual_block: str = "dwglu",   # {"dwglu","tcn"}
                 dropout: float = 0.0,
                 init_skip: bool = True,
                 kernel_size: int = 5,
                 causal: bool = False,
                 # ---- selective routing knobs (recommended) ----
                 selective: bool = True,
                 K_branches: int = 2,       # 2–3 keeps it very fast
                 router_topk: int = 1,      # pick one branch (switch-like)
                 router_hidden: int = 256,
                 router_temperature: float = 1.0):
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)

        # in/out projections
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

        # lazy init for time features
        self.feat_proj: Optional[nn.Linear] = None
        self.num_features = num_features
        feat_dim = hidden_dim if num_features and num_features > 0 else 0

        # Build blocks with base dilation cycle [1,2,4,8,... wrap]
        self.blocks = nn.ModuleList()
        base_dils = []
        d = 1
        for _ in range(num_residual_blocks):
            base_dils.append(d)
            d = d * 2
            if d > 8:
                d = 1

        for d_base in base_dils:
            if not selective:
                if residual_block == "dwglu":
                    blk = DWConvGLUBlock(hidden_dim, kernel_size=kernel_size, dilation=d_base,
                                         dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
                elif residual_block == "tcn":
                    blk = TCNBlock(hidden_dim, kernel_size=kernel_size, dilation=d_base,
                                   dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
                else:
                    raise ValueError(f"Unknown residual block {residual_block}")
                # wrap to match branched API
                self.blocks.append(_WrapSingle(blk))
            else:
                # make K small variants with different dilations near d_base
                def make_branch_fn(i_branch: int, *, d0=d_base) -> nn.Module:
                    cand = [d0, min(8, 2 * d0), 1, 4, 8]
                    d_use = cand[i_branch % len(cand)]
                    if residual_block == "dwglu":
                        return DWConvGLUBlock(hidden_dim, kernel_size=kernel_size, dilation=d_use,
                                              dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
                    elif residual_block == "tcn":
                        return TCNBlock(hidden_dim, kernel_size=kernel_size, dilation=d_use,
                                        dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
                    else:
                        raise ValueError(f"Unknown residual block {residual_block}")

                branched = BranchedResidualBlock(
                    make_branch_fn=lambda i: make_branch_fn(i),
                    K=K_branches,
                    hid_dim=hidden_dim,
                    router_hidden=router_hidden,
                    temperature=router_temperature,
                    topk=router_topk,
                    router_dropout=dropout * 0.5,
                )
                self.blocks.append(branched)

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, input: torch.Tensor, t: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input:    [B,L,C]
        t:        [B] long or scalar int
        features: [B,L,F] or None
        """
        B, L, C = input.shape
        x = self.input_init(input)  # [B,L,H]

        # one time embedding per batch
        if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
            t = torch.full((B,), int(t), dtype=torch.long, device=input.device)
        t_emb = self.time_init(self.step_embedding(t))  # [B,H]

        # time features -> hidden and pooled for FiLM
        if features is not None and self.num_features and self.num_features > 0:
            if self.feat_proj is None:
                self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
            f_h = self.feat_proj(features)  # [B,L,H]
            x = x + f_h
            f_film = f_h.mean(dim=1)       # [B,H]
        else:
            f_film = None

        x = x.transpose(1, 2)  # [B,H,L] for convs
        skips = 0
        for blk in self.blocks:
            x, skip = blk(x, t_emb, f_film)  # both [B,H,L]
            skips = skips + skip

        h = skips.transpose(1, 2)      # [B,L,H]
        out = self.out_linear(h)       # [B,L,output_dim]
        if self.init_skip and out.size(-1) == C:
            out = out + input
        return out


class _WrapSingle(nn.Module):
    """
    Adaptor so single-branch blocks match (y, skip) interface used by BranchedResidualBlock.
    Expects the wrapped block to operate on [B,C,L] with FiLM: (x_bcl, t_emb, f_emb) -> (y, skip).
    """
    def __init__(self, inner_block: nn.Module):
        super().__init__()
        self.inner = inner_block

    def forward(self, x_bhl: torch.Tensor, t_emb: torch.Tensor, f_film: Optional[torch.Tensor]):
        # our inner blocks work on [B,C,L], here C=H
        return self.inner(x_bhl, t_emb, f_film)
