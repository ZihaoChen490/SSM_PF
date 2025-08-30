# fast_backbone_selective.py
# Lightweight FastBackbone with DP-style selective routing.
# Keeps your original forward signature and block behavior.
# Recommended defaults: selective=True, K_branches=2, router_topk=1.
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

# class FastBackbone(nn.Module):
#     """
#     Drop-in replacement for BackboneModel with GPU-friendly blocks.
#     residual_block in {"dwglu", "tcn"} (keeps "s4" for backward-compat if you want).
#     Input:  x [B,L,C], t_idx [B] (long) or scalar int, features [B,L,F] (optional)
#     Output: [B,L,output_dim]
#     """
#     def __init__(self,
#                  input_dim,
#                  hidden_dim,
#                  output_dim,
#                  step_emb,
#                  num_residual_blocks,
#                  num_features,
#                  residual_block="dwglu",
#                  dropout=0.0,
#                  init_skip=True,
#                  kernel_size=5,
#                  causal=False):
#         super().__init__()
#         self.init_skip = init_skip
#         self.hidden_dim = hidden_dim
#         self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
#         self.cs_init = nn.Conv1d(
#             in_channels=input_dim,
#             out_channels=input_dim * hidden_dim,
#             kernel_size=1,
#             groups=input_dim,
#             bias=True
#         )
#         # in/out proj
#         self.input_init = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.SiLU(),
#         )
#         self.time_init = nn.Sequential(
#             nn.Linear(step_emb, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#         )
        
#         # Improved feature handling: lazy init for time features
#         self.feat_proj = None  # lazy init for time features
#         self.num_features = num_features
#         feat_dim = hidden_dim if num_features and num_features > 0 else 0

#         blocks = []
#         # dilation schedule: [1,2,4,8,...] then wrap
#         dilations = []
#         d = 1
#         for i in range(num_residual_blocks):
#             dilations.append(d)
#             d = d * 2
#             if d > 8: d = 1
#         for d in dilations:
#             if residual_block == "dwglu":
#                 blk = DWConvGLUBlock(hidden_dim, kernel_size=kernel_size, dilation=d,
#                                      dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
#             elif residual_block == "tcn":
#                 blk = TCNBlock(hidden_dim, kernel_size=kernel_size, dilation=d,
#                                dropout=dropout, time_dim=hidden_dim, feat_dim=feat_dim, causal=causal)
#             else:
#                 raise ValueError(f"Unknown residual block {residual_block}")
#             blocks.append(blk)
#         self.blocks = nn.ModuleList(blocks)

#         self.out_linear = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, 1),
#         )
#         self.out_linear_sep = nn.Linear(hidden_dim, 1)
#         # self.out_head = nn.Sequential(
#         #     nn.Linear(hidden_dim, hidden_dim),
#         #     nn.SiLU(),
#         #     nn.Linear(hidden_dim, output_dim),
#         #     nn.Linear(output_dim, 1)   # collapse further
#         # )
#     # def forward(self, input, t, features=None):
#     #     """
#     #     input:    [B,L,C]
#     #     t:        [B] or scalar long/int
#     #     features: [B,L,F] or None
#     #     """
#     #     B, L, C = input.shape
#     #     x = self.input_init(input)          # [B,L,H]
#     #     # precompute time emb once per batch
#     #     if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
#     #         t = torch.full((B,), int(t), dtype=torch.long, device=input.device)
#     #     t_emb = self.time_init(self.step_embedding(t))  # [B,H]

#     #     # Improved time-feature projection: add features directly to hidden states
#     #     if features is not None and self.num_features and self.num_features > 0:
#     #         if self.feat_proj is None:
#     #             # Lazy init: create projection layer when first needed
#     #             self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
#     #         f_h = self.feat_proj(features)  # [B,L,H] - project each time step
#     #         x = x + f_h  # Add features directly to hidden states
#     #         # For FiLM layers, we need [B,H] features - use mean pooling
#     #         f_film = f_h.mean(dim=1)  # [B,H] - average over time dimension
#     #     else:
#     #         f_film = None

#     #     x = x.transpose(1,2)  # [B,H,L] for convs
#     #     skips = 0
#     #     for blk in self.blocks:
#     #         x, skip = blk(x, t_emb, f_film)  # both [B,H,L]
#     #         skips = skips + skip

#     #     h = skips.transpose(1,2)         # [B,L,H]
#     #     out = self.out_linear(h)         # [B,L,output_dim]
#     #     if self.init_skip and out.size(-1) == C:
#     #         out = out + input
#     #     return out


#     def forward(self, input, t, features=None):
#         """
#         input:    [B,L,C]
#         t:        [B] or scalar long/int
#         features: [B,L,F] or None
#         """
#         B, L, C = input.shape
#         if isinstance(t, int) or (isinstance(t, torch.Tensor) and t.ndim == 0):
#             t = torch.full((B,), int(t), dtype=torch.long, device=input.device)
#         t_emb = self.time_init(self.step_embedding(t))  # [B,H]

#         # Improved time-feature projection: add features directly to hidden states
#         if features is not None and self.num_features and self.num_features > 0:
#             if self.feat_proj is None:
#                 # Lazy init: create projection layer when first needed
#                 self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
#             f_h = self.feat_proj(features)  # [B,L,H] - project each time step
#             x = x + f_h  # Add features directly to hidden states
#             # For FiLM layers, we need [B,H] features - use mean pooling
#             f_film = f_h.mean(dim=1)  # [B,H] - average over time dimension
#         else:
#             f_film = None


#         # x = self.input_init(x)          # [B,L,H]
#         x = input.transpose(1, 2).contiguous()
#         x = self.cs_init(x)  # [B,H*inC,L]
#         x = x.view(B, self.hidden_dim, C, L)
#         x = x.reshape(B * C, self.hidden_dim, L)  # [(B*C), H, L]
#         # precompute time emb once per batch
#         t_emb = t_emb.repeat_interleave(C, dim=0)
#         f_film = f_film.repeat_interleave(C, dim=0) if f_film is not None else None
#         # x = x.transpose(1,2)  # [B,H,L] for convs
#         skips = 0
#         for blk in self.blocks:
#             x, skip = blk(x, t_emb, f_film)  # both [B,H,L]
#             skips = skips + skip

#         h = skips.transpose(1,2)         # [B,L,H]
        
#         h = h.reshape(B, C, L, self.hidden_dim).transpose(1, 2)     # [B, L, C, H]
#         out = self.out_linear(h).squeeze(-1)                 # [B, L, C]  per-channel
#         #out = self.out_linear(h)         # [B,L,output_dim]
#         if self.init_skip and out.size(-1) == C:
#             out = out + input
#         return out
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _same_pad(in_len, k, d):  # same as your helper
    return (k - 1) * d // 2

class TreeConvLeaf(nn.Module):
    """
    Lightweight leaf (per-channel depthwise conv + GLU + norm + residual).
    No FiLM / time embedding — by design (we're paring it back).
    Input/Output: x [B*, Ch, L]
    """
    def __init__(self, ch, kernel_size=5, dilation=1, dropout=0.0, causal=False):
        super().__init__()
        self.causal = causal
        self.dilation = dilation
        self.dw = nn.Conv1d(ch, ch, kernel_size,
                            padding=0 if causal else _same_pad(0, kernel_size, dilation),
                            dilation=dilation, groups=ch)
        self.pw_in  = nn.Conv1d(ch, 2*ch, 1)
        self.pw_out = nn.Conv1d(ch, ch, 1)
        self.norm   = nn.LayerNorm(ch)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x):               # x: [B*, Ch, L]
        if self.causal:
            pad = (self.dw.kernel_size[0]-1) * self.dilation
            h = self.dw(F.pad(x, (pad, 0)))
        else:
            h = self.dw(x)
        h = self.pw_in(h)
        h_g, h_x = h.chunk(2, dim=1)
        h = torch.sigmoid(h_g) * h_x     # GLU
        h = self.pw_out(h)
        h = h.transpose(1, 2)            # [B*, L, Ch]
        h = self.norm(h).transpose(1, 2)
        h = self.drop(h)
        return x + h                      # residual


class ChannelTree(nn.Module):
    """
    Binary tree along the **channel** axis. Each leaf runs a cheap conv leaf.
    Internal nodes split channels into (left,right), recurse, then concat.
    """
    def __init__(self, ch, depth, leaf_factory, kernel_size=5, dropout=0.0, causal=False):
        super().__init__()
        self.depth = depth
        self.ch = ch
        self.causal = causal

        if depth == 0:
            # one leaf operates on full `ch`
            self.leaf = leaf_factory(ch)
            self.left = self.right = None
        else:
            chL = ch // 2
            chR = ch - chL
            self.left  = ChannelTree(chL, depth-1, leaf_factory, kernel_size, dropout, causal)
            self.right = ChannelTree(chR, depth-1, leaf_factory, kernel_size, dropout, causal)
            # optional light mixing after concat; keep Identity to stay minimal
            self.mix = nn.Identity()

    def forward(self, x):                # x: [B*, Ch, L]
        if self.depth == 0:
            return self.leaf(x)
        # split channels -> recurse -> concat
        chL = self.left.ch
        xL, xR = torch.split(x, [chL, self.ch - chL], dim=1)
        yL = self.left(xL)
        yR = self.right(xR)
        y  = torch.cat([yL, yR], dim=1)
        return self.mix(y)               # keep as Identity for now



def _same_pad_1d(k, d=1):
    return (k - 1) * d // 2

def _linear_crossfade(n_left, n_right, device):
    """
    Triangular crossfade weights for overlapped stitch.
    Returns wL [OL], wR [OL] with wL + wR = 1.
    """
    t = torch.linspace(0, 1, steps=min(n_left, n_right), device=device)
    wL = 1.0 - t
    wR = t
    return wL, wR

# ---------- leaf: cheap per-channel block ----------

class TimeLeaf(nn.Module):
    """
    Per-channel depthwise conv + GLU + norm + residual.
    Input:  x[B, C, Lseg]   Output: same shape
    """
    def __init__(self, C, k=7, d=1, dropout=0.0, causal=False):
        super().__init__()
        self.causal = causal
        self.d = d
        self.dw = nn.Conv1d(C, C, k, groups=C, dilation=d,
                            padding=0 if causal else _same_pad_1d(k, d))
        self.pw_in  = nn.Conv1d(C, 2*C, 1)
        self.pw_out = nn.Conv1d(C, C, 1)
        self.norm = nn.LayerNorm(C)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                 # x: [B,C,L]
        if self.causal:
            pad = (self.dw.kernel_size[0]-1) * self.d
            xpad = F.pad(x, (pad, 0))
            h = self.dw(xpad)
        else:
            h = self.dw(x)
        h = self.pw_in(h)
        g, v = h.chunk(2, dim=1)
        h = torch.sigmoid(g) * v
        h = self.pw_out(h)
        h = h.transpose(1, 2)           # [B,L,C]
        h = self.norm(h).transpose(1, 2)
        h = self.drop(h)
        return x + h

# ---------- time-split tree ----------

class TimeTree(nn.Module):
    """
    Binary tree that **splits along time L**, not channels.
    - Internal node: split x[B,C,L] into left/right time windows (with overlap),
      recurse, then stitch with linear crossfade.
    - Leaf: small per-channel conv block (TimeLeaf).
    Keeps shapes as [B, C, Lseg] inside; you’ll wrap with permutes in the backbone.
    """
    def __init__(self, C, depth, leaf_factory, k=7, overlap=8, dropout=0.0, causal=False):
        super().__init__()
        self.depth = int(depth)
        self.C = C
        self.overlap = int(overlap)
        self.causal = causal

        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        else:
            # children
            self.left  = TimeTree(C, depth-1, leaf_factory, k=k, overlap=overlap,
                                  dropout=dropout, causal=causal)
            self.right = TimeTree(C, depth-1, leaf_factory, k=k, overlap=overlap,
                                   dropout=dropout, causal=causal)
            # optional light mix after stitching (keep Identity to stay minimal)
            self.mix = nn.Identity()

    def _split_with_overlap(self, x):
        """
        x: [B,C,L]
        returns xL[B,C,LL], xR[B,C,LR], meta for stitching
        """
        B, C, L = x.shape
        mid = L // 2
        ov  = min(self.overlap, mid, L-mid)  # clamp safely
        l0, l1 = 0, mid + ov
        r0, r1 = mid - ov, L
        xL = x[..., l0:l1]   # [B,C, mid+ov]
        xR = x[..., r0:r1]   # [B,C, L-mid+ov]
        return xL, xR, (l0, l1, r0, r1, ov, L)

    def _stitch(self, yL, yR, meta):
        """
        Crossfade across the full overlap span. Shapes:
        yL: [B,C,LL] where LL = mid + ov
        yR: [B,C,LR] where LR = L - mid + ov
        meta: (l0, l1, r0, r1, ov, L)
        - left chunk covers [0 : l1]       (global)
        - right chunk covers [r0 : r1]     (global)
        - overlap span is [r0 : l1] (length = len_ov = l1 - r0 = 2*ov)
        """
        l0, l1, r0, r1, ov, L = meta
        B, C = yL.size(0), yL.size(1)
        y = yL.new_zeros(B, C, L)

        # Left non-overlap region: [0 : r0]
        if r0 > 0:
            y[..., :r0] = yL[..., :r0]

        # Right non-overlap tail: [l1 : r1]
        if r1 > l1:
            # right chunk local index that maps to global [l1 : r1]
            y[..., l1:r1] = yR[..., (l1 - r0):(r1 - r0)]

        # Overlap region: [r0 : l1] with length len_ov = 2*ov
        len_ov = l1 - r0
        if len_ov > 0:
            # segments of identical length
            left_seg  = yL[..., r0:l1]             # [B,C,len_ov]
            right_seg = yR[..., :len_ov]           # [B,C,len_ov]

            # linear crossfade weights across the full span
            t = torch.linspace(0, 1, steps=len_ov, device=y.device)
            wL = (1.0 - t).view(1, 1, len_ov)      # [1,1,len_ov]
            wR = t.view(1, 1, len_ov)              # [1,1,len_ov]

            y[..., r0:l1] = left_seg * wL + right_seg * wR

        return y

    def forward(self, x):               # x: [B,C,L]
        if self.depth == 0:
            return self.leaf(x)

        xL, xR, meta = self._split_with_overlap(x)
        yL = self.left(xL)
        yR = self.right(xR)
        y  = self._stitch(yL, yR, meta)
        return self.mix(y)

class FastBackbone(nn.Module):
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
                 causal=False,
                 use_tree=True,               # NEW
                 tree_depth=None):            # NEW
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.num_features = num_features

        # keep your channel-separable "fanout" init
        self.cs_init = nn.Conv1d(
            in_channels=input_dim,
            out_channels=input_dim * hidden_dim,
            kernel_size=1,
            groups=input_dim,
            bias=True
        )

        # (We’re deliberately **not** using time/FiLM here)
        self.feat_proj = None

        # ====== TREE instead of ModuleList ======
        self.use_tree = use_tree
        if use_tree:
            # choose a depth that divides channels nicely
            if tree_depth is None:
                # max depth so that each leaf has >= 8 channels (tweak threshold if you like)
                max_depth = int(math.floor(math.log2(hidden_dim)))
                depth = max(0, min(max_depth, 3))  # cap depth to avoid tiny leaves; tweak freely
            else:
                depth = int(tree_depth)

            def leaf_factory(ch):
                return TreeConvLeaf(ch, kernel_size=kernel_size, dilation=1, dropout=dropout, causal=causal)

            self.tree = ChannelTree(hidden_dim, depth, leaf_factory,
                                    kernel_size=kernel_size, dropout=dropout, causal=causal)
        else:
            # keep your old sequential path if you want to compare
            blocks = []
            d = 1
            dilations = []
            for _ in range(num_residual_blocks):
                dilations.append(d)
                d = 1 if d >= 8 else d * 2
            for d in dilations:
                blocks.append(
                    DWConvGLUBlock(hidden_dim, kernel_size=kernel_size, dilation=d,
                                   dropout=dropout, time_dim=None, feat_dim=0, causal=causal)
                )
            self.blocks = nn.ModuleList(blocks)

        # head (unchanged)
        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.out_linear_sep = nn.Linear(hidden_dim, 1)

    def forward(self, input, t=None, features=None):
        """
        input: [B,L,C]
        output: [B,L,C]  (same as your current backbone)
        """
        B, L, C = input.shape

        # (optional) side features — keep simple sum-in; no FiLM
        if features is not None and self.num_features and self.num_features > 0:
            if self.feat_proj is None:
                self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
            f_h = self.feat_proj(features)     # [B,L,H]
            x0 = input + f_h
        else:
            x0 = input

        # channel-separable expand to [B*C, H, L]
        x = x0.transpose(1, 2).contiguous()    # [B, C, L]
        x = self.cs_init(x)                    # [B, C*H, L]
        x = x.view(B, self.hidden_dim, C, L).reshape(B * C, self.hidden_dim, L)

        # ===== tree vs sequential =====
        if self.use_tree:
            y = self.tree(x)                   # [B*C, H, L]
        else:
            y = x
            for blk in self.blocks:
                y, _ = blk(y, t_emb=None, f_emb=None)

        h = y.transpose(1, 2)                  # [B*C, L, H]
        h = h.view(B, C, L, self.hidden_dim).transpose(1, 2)  # [B, L, C, H]
        out = self.out_linear(h).squeeze(-1)   # [B, L, C]

        if self.init_skip and out.size(-1) == C:
            out = out + input
        return out


class TimeSplitBackbone(nn.Module):
    """
    Input:  x[B,L,C]   Output: [B,L,C]
    Channel-separable fanout -> TimeTree over **time** -> head.
    """
    def __init__(self,
                 input_dim,
                 hidden_dim,
                 output_dim,          # kept for API symmetry
                 num_features=0,      # optional side features; simple add
                 dropout=0.0,
                 init_skip=True,
                 tree_depth=2,        # tune 1..4
                 leaf_kernel=7,
                 overlap=8,
                 causal=False):
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.num_features = num_features

        # channel-separable expand: [B,C,L] -> [B*C, H, L]
        self.cs_init = nn.Conv1d(input_dim, input_dim*hidden_dim, 1, groups=input_dim, bias=True)
        self.feat_proj = None

        def leaf_factory(C):
            return TimeLeaf(C, k=leaf_kernel, d=1, dropout=dropout, causal=causal)

        self.tree = TimeTree(hidden_dim, depth=tree_depth, leaf_factory=leaf_factory,
                             k=leaf_kernel, overlap=overlap, dropout=dropout, causal=causal)

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, t=None, features=None):   # t ignored by design
        B, L, C = x.shape

        # (optional) simple feature add
        if features is not None and self.num_features and self.num_features > 0:
            if self.feat_proj is None:
                self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
            f_h = self.feat_proj(features)        # [B,L,H]
            x_inj = x + f_h
        else:
            x_inj = x

        # [B,L,C] -> [B,C,L] -> [B*C,H,L]
        xc = x_inj.transpose(1, 2).contiguous()
        h = self.cs_init(xc)                      # [B, C*H, L]
        h = h.view(B, self.hidden_dim, C, L).reshape(B*C, self.hidden_dim, L)

        # time-split tree
        h = self.tree(h)                          # [B*C, H, L]

        # head back to [B,L,C]
        h = h.transpose(1, 2)                     # [B*C, L, H]
        h = h.view(B, C, L, self.hidden_dim).transpose(1, 2)  # [B,L,C,H]
        out = self.out_linear(h).squeeze(-1)      # [B,L,C]

        if self.init_skip and out.size(-1) == C:
            out = out + x
        return out