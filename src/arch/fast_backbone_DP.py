import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
                            padding=0 if causal else _same_pad_1d( kernel_size, dilation),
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
                             padding=0 if causal else _same_pad_1d(kernel_size, dilation),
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




class DiffusionHead(nn.Module):
    def __init__(self, C, t_dim=128):
        super().__init__()
        self.t_proj = nn.Sequential(
            nn.Linear(t_dim, C), nn.SiLU(),
            nn.Linear(C, C)
        )
        self.out = nn.Linear(C, C)  # predict ε for each channel

    def forward(self, h, t_emb):
        # h: [B,L,C] features from backbone, t_emb: [B,t_dim]
        cond = self.t_proj(t_emb).unsqueeze(1)     # [B,1,C]
        return self.out(h + cond)                  # [B,L,C]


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
                 causal=True,
                 use_tree=True, 
                 leaf_kernel=7,    # NEW
                 overlap=8,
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

            # self.tree = HybridTree(hidden_dim, depth, leaf_factory,  kernel_size=kernel_size, dropout=dropout, causal=causal)
            self.tree = HybridTree(C=hidden_dim, depth=depth, leaf_factory=leaf_factory, overlap=8)
            # self.tree = TimeTree(hidden_dim, depth=tree_depth, leaf_factory=leaf_factory, k=leaf_kernel, overlap=overlap, dropout=dropout, causal=causal)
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
        # if self.init_skip and out.size(-1) == C:
        out = out + input
        return out




# ---------- time-split tree ----------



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






class TimeSplitBackbone(nn.Module):
    """
    Input:  x[B,L,C]   Output: [B,L,C]
    Channel-separable fanout -> TimeTree over **time** -> head.
    """
    def __init__(self,
                 input_dim,
                 hidden_dim,
                 output_dim,          # kept for API symmetry
                 step_emb,
                 num_features=0,      # optional side features; simple add
                 num_residual_blocks=2,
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
            return TreeConvLeaf(C, kernel_size=leaf_kernel,dilation=1, dropout=dropout, causal=causal)

        self.tree = TimeTree(hidden_dim,tree_depth,depth=tree_depth, leaf_factory=leaf_factory,
                             kernel_size=leaf_kernel, overlap=overlap, dropout=dropout, causal=causal)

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




class OverlapGate(nn.Module):
    def __init__(self, C, hidden=32, kernel_size=3, t_cond=False, t_dim=128):
        super().__init__()
        pad = (kernel_size-1)//2
        self.t_cond = t_cond
        self.conv = nn.Sequential(
            nn.Conv1d(2*C, hidden, kernel_size, padding=pad, bias=True),
            nn.SiLU(),
            nn.Conv1d(hidden, 1, 1, bias=True)
        )
        if t_cond:
            self.t_proj = nn.Sequential(
                nn.Linear(t_dim, hidden), nn.SiLU(),
                nn.Linear(hidden, 1)  # FiLM-like bias for the gate
            )

    def forward(self, left_seg, right_seg, t_emb=None):
        # left_seg/right_seg: [B,C,Lov]
        x = torch.cat([left_seg, right_seg], dim=1)    # [B,2C,Lov]
        g = self.conv(x)                               # [B,1,Lov]
        if self.t_cond and t_emb is not None:
            g = g + self.t_proj(t_emb).unsqueeze(-1)   # broadcast over time
        w = torch.sigmoid(g)                           # [B,1,Lov] in (0,1)
        return w


class TimeTree(nn.Module):
    """
    Binary tree that **splits along time L**, not channels.
    - Internal node: split x[B,C,L] into left/right time windows (with overlap),
      recurse, then stitch with linear crossfade.
    - Leaf: small per-channel conv block (TimeLeaf).
    Keeps shapes as [B, C, Lseg] inside; you’ll wrap with permutes in the backbone.
    """
    def __init__(self, C, total_depth, depth, leaf_factory, kernel_size=7, overlap=8, dropout=0.0, causal=False):
        super().__init__()
        self.depth = int(depth)
        self.total_depth = int(total_depth)
        self.C = C
        self.overlap = int(overlap)
        self.causal = causal
        

        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        else:
            # children
            # self.overlap_gate = OverlapGate(C=C, hidden=32, kernel_size=3, t_cond=True, t_dim=32)
            self.left  = TimeTree(C, depth-1, leaf_factory, kernel_size=kernel_size, overlap=overlap,
                                   dropout=dropout, causal=causal)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory, kernel_size=kernel_size, overlap=overlap,
                                   dropout=dropout, causal=causal)
            # optional light mix after stitching (keep Identity to stay minimal)
            self.mix = nn.Identity()

    def forward(self, x, node_id=1):               # x: [B,C,L]
        if self.depth == 0:
            return self.leaf(x)

        xL, xR, meta = self._split_with_overlap(x)
        yL = self.left(xL, node_id * 2)
        yR = self.right(xR, node_id * 2 + 1)
        y  = self._stitch(yL, yR, meta)
        return self.mix(y)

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

    def _stitch(self, yL, yR, meta, t_emb=None):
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
            # w = self.overlap_gate(left_seg, right_seg, t_emb)  # [B,1,len_ov]
            # y[..., r0:l1] = left_seg * (1 - w) + right_seg * w

            t = torch.linspace(0, 1, steps=len_ov, device=y.device)
            wL = (1.0 - t).view(1, 1, len_ov)      # [1,1,len_ov]
            wR = t.view(1, 1, len_ov)              # [1,1,len_ov]

            y[..., r0:l1] = left_seg * wL + right_seg * wR

        return y


import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def _same_pad_1d(k, d=1):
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
                            padding=0 if causal else _same_pad_1d( kernel_size, dilation),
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







# ------ hybrid node that can split by time or split by channels ------
class HybridTree(nn.Module):
    """
    A unified tree that mixes both:
      - Channel split: split x along channel dim -> recurse -> concat on channel.
      - Time   split: split x along time (with overlap) -> recurse -> stitch on time.

    Input/Output shape at every node: [B, C_here, L_here]
    Leaf op is any module that consumes [B, Ch, L] and returns same shape.
    """
    def __init__(
        self,
        C: int,              # channels at this node
        depth: int,          # recursion depth
        leaf_factory,        # callable: leaf_factory(C_leaf) -> nn.Module
        split_schedule=None, # e.g. ["time","channel","time", ...] (len >= depth)
        overlap: int = 8,    # only used when split=="time"
        causal: bool = False,
    ):
        super().__init__()
        self.C = int(C)
        self.depth = int(depth)
        self.causal = causal
        self.overlap = int(overlap)

        # choose split type at this node
        if split_schedule is None or len(split_schedule) == 0:
            # default: alternate starting with time at the root
            # depth>0 nodes: time, channel, time, channel, ...
            self.split_type = "time" if depth % 2 == 1 else "channel"
            child_schedule = None
        else:
            self.split_type = split_schedule[0]
            child_schedule = split_schedule[1:]

        if self.depth == 0:
            # leaf
            self.leaf = leaf_factory(self.C)
            self.left = self.right = None
        else:
            if self.split_type == "channel":
                # channel split -> each child gets subset of channels
                C_left = self.C // 2
                C_right = self.C - C_left
                self.left  = HybridTree(C_left,  depth-1, leaf_factory,
                                        split_schedule=child_schedule,
                                        overlap=overlap, causal=causal)
                self.right = HybridTree(C_right, depth-1, leaf_factory,
                                        split_schedule=child_schedule,
                                        overlap=overlap, causal=causal)
                self.split_type = "time"
                self.mix = nn.Identity()  # put 1x1 Conv1d(C, C) here if you want mixing
            elif self.split_type == "time":
                # time split -> each child sees same channels, half time (with overlap)
                self.left  = HybridTree(self.C, depth-1, leaf_factory,
                                        split_schedule=child_schedule,
                                        overlap=overlap, causal=causal)
                self.right = HybridTree(self.C, depth-1, leaf_factory,
                                         split_schedule=child_schedule,
                                         overlap=overlap, causal=causal)
                self.split_type = "channel"
                self.mix = nn.Identity()
            else:
                raise ValueError(f"Unknown split_type: {self.split_type}")

    # ---------- helpers for time split ----------
    def _split_with_overlap(self, x):
        """
        x: [B,C,L] -> xL[B,C,LL], xR[B,C,LR], meta
        """
        B, C, L = x.shape
        mid = L // 2
        ov  = min(self.overlap, mid, L - mid)
        l0, l1 = 0, mid + ov
        r0, r1 = mid - ov, L
        xL = x[..., l0:l1]  # [B,C, mid+ov]
        xR = x[..., r0:r1]  # [B,C, L-mid+ov]
        return xL, xR, (l0, l1, r0, r1, ov, L)

    def _stitch(self, yL, yR, meta):
        """
        yL: [B,C,LL], yR: [B,C,LR] -> [B,C,L]
        meta from _split_with_overlap
        """
        l0, l1, r0, r1, ov, L = meta
        B, C = yL.size(0), yL.size(1)
        y = yL.new_zeros(B, C, L)

        # Left non-overlap [0:r0]
        if r0 > 0:
            y[..., :r0] = yL[..., :r0]

        # Right non-overlap [l1:r1]
        if r1 > l1:
            y[..., l1:r1] = yR[..., (l1 - r0):(r1 - r0)]

        # Overlap [r0:l1]
        len_ov = l1 - r0
        if len_ov > 0:
            left_seg  = yL[..., r0:l1]
            right_seg = yR[..., :len_ov]
            t = torch.linspace(0, 1, steps=len_ov, device=y.device, dtype=y.dtype)
            wL = (1.0 - t).view(1, 1, len_ov)
            wR = t.view(1, 1, len_ov)
            y[..., r0:l1] = left_seg * wL + right_seg * wR

        return y

    # ---------- unified forward ----------
    def forward(self, x):  # x: [B, C_here, L_here]
        if self.depth == 0:
            return self.leaf(x)

        if self.split_type == "channel":
            # ---- your first forward (channel split) ----
            chL = self.left.C
            xL, xR = torch.split(x, [chL, self.C - chL], dim=1)  # split channels
            yL = self.left(xL)
            yR = self.right(xR)
            y  = torch.cat([yL, yR], dim=1)  # concat channels back
            return self.mix(y)

        else:  # self.split_type == "time"
            # ---- your second forward (time split) ----
            xL, xR, meta = self._split_with_overlap(x)
            yL = self.left(xL)
            yR = self.right(xR)
            y  = self._stitch(yL, yR, meta)
            return self.mix(y)

