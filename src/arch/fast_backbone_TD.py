import torch
import torch.nn as nn
import torch.nn.functional as F



def _fixed_kernel(device, dtype, k=3):
    # normalized [1,2,1] kernel
    w = torch.tensor([1., 2., 1.], device=device, dtype=dtype)
    w = (w / w.sum()).view(1, 1, 3)
    return w

@torch.no_grad()
def diffuse_multiscale(x, K=6, steps0=1, grow=2, causal=False):
    """
    x: [B,C,L]  ->  imfs: [B,C,K,L], s.t. sum_k imf_k ≈ x
    Create low-pass sequence by repeated fixed-kernel smoothing, then take band diffs.
    """
    B, C, L = x.shape
    device, dtype = x.device, x.dtype
    w = _fixed_kernel(device, dtype)        # [1,1,3]
    w = w.repeat(C, 1, 1)                   # [C,1,3] (depthwise via groups=C)

    def smooth(inp, nsteps):
        y = inp
        for _ in range(nsteps):
            if causal:
                # causal "autoregressive" smoothing (only past/current)
                y = F.conv1d(F.pad(y, (w.size(-1)-1, 0)), w, groups=C)
            else:
                y = F.conv1d(y, w, padding=(w.size(-1)//2), groups=C)
        return y

    lows = []
    steps = steps0
    low_prev = x
    for _ in range(max(1, K-1)):
        low = smooth(low_prev, steps)
        lows.append(low)
        low_prev = low
        steps = max(1, int(steps * grow))

    imfs = []
    # high → mid bands
    imfs.append(x - lows[0])
    for i in range(1, len(lows)):
        imfs.append(lows[i-1] - lows[i])
    # last residual
    imfs.append(lows[-1])
    return torch.stack(imfs, dim=2)  # [B,C,K,L]


class TimeTree(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 kernel_size=7, overlap=8, dropout=0.0, causal=False,
                 K_imf=6, steps0=1, grow=2, temperature=1.0):
        super().__init__()
        self.depth = int(depth)
        self.total_depth = int(total_depth)
        self.C = C
        self.overlap = int(overlap)
        self.causal = causal

        # IMF/decomp params
        self.K = int(K_imf)
        self.steps0 = int(steps0)
        self.grow = float(grow)
        self.temperature = float(temperature)

        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        else:
            # tiny 2-way router (per-band logits scale/bias)
            self.router_W = nn.Parameter(torch.zeros(self.K, 2))
            self.router_b = nn.Parameter(torch.zeros(self.K, 2))

            # children (pass total_depth correctly)
            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature)
            self.mix = nn.Identity()

    def forward(self, x, node_id=1):  # x: [B,C,L]
        if self.depth == 0:
            return self.leaf(x)

        # split indices
        xL_raw, xR_raw, meta = self._split_with_overlap(x)
        l0, l1, r0, r1, ov, L = meta

        # ---- no-grad diffusion → K bands ----
        with torch.no_grad():
            imfs = diffuse_multiscale(x, K=self.K, steps0=self.steps0,
                                      grow=self.grow, causal=self.causal)   # [B,C,K,L]
            imfsL = imfs[..., l0:l1]  # [B,C,K,LL]
            imfsR = imfs[..., r0:r1]  # [B,C,K,LR]

            # local band energy → 2-way soft routing
            eL = imfsL.pow(2).mean(dim=-1)      # [B,C,K]
            eR = imfsR.pow(2).mean(dim=-1)      # [B,C,K]

            logitsL = eL.unsqueeze(-1) * self.router_W + self.router_b   # [B,C,K,2]
            logitsR = eR.unsqueeze(-1) * self.router_W + self.router_b
            pL = F.gumbel_softmax(logitsL, tau=self.temperature, hard=False, dim=-1)  # [B,C,K,2]
            pR = F.gumbel_softmax(logitsR, tau=self.temperature, hard=False, dim=-1)

            # reconstruct child inputs by summing selected bands
            xL = (imfsL * pL[..., 0].unsqueeze(-1)).sum(dim=2)   # [B,C,LL]
            xR = (imfsR * pR[..., 1].unsqueeze(-1)).sum(dim=2)   # [B,C,LR]

        # recurse
        yL = self.left(xL,  node_id * 2)
        yR = self.right(xR, node_id * 2 + 1)

        # stitch back on the original global timeline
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
        # self.cs_init = nn.Conv1d(input_dim, input_dim*hidden_dim, 1, groups=input_dim, bias=True)
        self.feat_proj = None

        def leaf_factory(C):
            return TreeConvLeaf(C, kernel_size=leaf_kernel, dilation=1, dropout=dropout, causal=causal)

        self.tree = TimeTree(
            C=input_dim,
            total_depth=tree_depth,
            depth=tree_depth,
            leaf_factory=leaf_factory,
            kernel_size=leaf_kernel,
            overlap=overlap,
            dropout=dropout,
            causal=causal,
            # new decomposition/router knobs:
            K_imf=7,        # number of bands
            steps0=1,       # smoothing steps for first low-pass
            grow=2,         # multiplicative growth of steps per deeper band
            temperature=1.0 # Gumbel-softmax routing temp
        )

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, t=None, features=None):   # t ignored by design
        B, L, C = x.shape

        # # (optional) simple feature add
        # if features is not None and self.num_features and self.num_features > 0:
        #     if self.feat_proj is None:
        #         self.feat_proj = nn.Linear(features.size(-1), self.hidden_dim).to(features.device)
        #     f_h = self.feat_proj(features)        # [B,L,H]
        #     x_inj = x + f_h
        # else:
        #     x_inj = x

        # [B,L,C] -> [B,C,L] -> [B*C,H,L]
        x = x.transpose(1, 2).contiguous()
        # h = self.cs_init(xc)                      # [B, C*H, L]
        # h = h.view(B, self.hidden_dim, C, L).reshape(B*C, self.hidden_dim, L)

        # time-split tree
        out = self.tree(x)                          # [B*C, H, L]

        # head back to [B,L,C]
        # h = h.transpose(1, 2)                     # [B*C, L, H]
        # h = h.view(B, C, L, self.hidden_dim).transpose(1, 2)  # [B,L,C,H]
        # out = self.out_linear(h).squeeze(-1)      # [B,L,C]

        out = out + x
        return out.transpose(1, 2).contiguous()  # [B,L,C]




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
