import torch
import torch.nn as nn
# import torch.nn.functional as F

# @torch.no_grad()
# def decomp_dog(x, K=6, sig0=1.0, ratio=1.6):
#     return imf_scale_space_DoG(x, K=K, sig0=sig0, ratio=ratio)  # [B,C,K,L]

@torch.no_grad()
def decomp_haar(x, levels=3):
    return dwt_haar_bands_full(x, levels)                       # [B,C,levels+1,L]



def _haar_filters(C, dev, dt):
    s = 2**-0.5
    # analysis (down, stride=2)
    h0 = torch.tensor([s,  s], device=dev, dtype=dt).view(1,1,2).repeat(C,1,1)  # low
    h1 = torch.tensor([-s, s], device=dev, dtype=dt).view(1,1,2).repeat(C,1,1)  # high
    # synthesis (up, stride=2)
    g0 = torch.tensor([s,  s], device=dev, dtype=dt).view(1,1,2).repeat(C,1,1)  # low
    g1 = torch.tensor([s, -s], device=dev, dtype=dt).view(1,1,2).repeat(C,1,1)  # high
    return h0, h1, g0, g1

@torch.no_grad()
def dwt_haar_multilevel(x, levels):
    """
    x: [B,C,L]  →  approx: [B,C,L/2^levels], details: list of length `levels` with shapes [B,C,L/2^(ℓ+1)]
    Saves per-level lengths for exact inverse.
    """
    B, C, L0 = x.shape
    dev, dt = x.device, x.dtype
    h0, h1, g0, g1 = _haar_filters(C, dev, dt)

    details, lengths = [], [L0]
    a = x
    for _ in range(levels):
        if a.size(-1) & 1:                        # pad 1 on the right if odd
            a = F.pad(a, (0,1), mode='reflect')
        lo = F.conv1d(a, h0, stride=2, groups=C)
        hi = F.conv1d(a, h1, stride=2, groups=C)
        details.append(hi)                        # d1, d2, ..., d_levels
        a = lo
        lengths.append(a.size(-1))                # L after this level
    return a, details, lengths, (g0, g1)          # keep g0/g1 for synthesis

@torch.no_grad()
def idwt_haar_multilevel(approx, details, lengths, g0g1):
    """
    exact inverse; returns [B,C,L0]
    """
    g0, g1 = g0g1
    a = approx
    # go back from deepest to root
    for lvl in range(len(details)-1, -1, -1):
        d = details[lvl]
        y_lo = F.conv_transpose1d(a, g0, stride=2, groups=a.size(1))
        y_hi = F.conv_transpose1d(d, g1, stride=2, groups=a.size(1))
        a = (y_lo + y_hi)[..., :lengths[lvl]]     # crop to pre-downsample length
    return a

@torch.no_grad()
def dwt_haar_bands_full(x, levels):
    """
    Get crisp, same-length bands that sum to x:
    returns bands: [B,C,levels+1,L]  where bands[...,0] is detail@level1, ..., bands[...,-2] detail@level=levels, bands[...,-1] final approx.
    """
    a, ds, lens, (g0, g1) = dwt_haar_multilevel(x, levels)
    B, C, L0 = x.shape
    bands = []

    # contribution of detail at level `j` up to original length
    for j in range(levels):
        y = ds[j]
        # first upsample with high-pass synth once (its own level),
        # then low-pass synth all the way to the top
        for lvl in range(j, -1, -1):
            filt = g1 if lvl == j else g0
            y = F.conv_transpose1d(y, filt, stride=2, groups=C)
            y = y[..., :lens[lvl]]
        bands.append(y)                           # [B,C,L0]

    # contribution of final approximation
    y = a
    for lvl in range(levels-1, -1, -1):
        y = F.conv_transpose1d(y, g0, stride=2, groups=C)
        y = y[..., :lens[lvl]]
    bands.append(y)                               # [B,C,L0]

    return torch.stack(bands, dim=2)              # [B,C,levels+1,L0]
@torch.no_grad()
def diffuse_multiscale_plus(x, K=8, steps0=1, grow=2,
                            ks0=3, kgrow=2,          # kernel size growth
                            dil0=1, dilgrow=1,       # dilation growth (set 2 for wavelet-y)
                            schedule=None,           # e.g., [1,1,2,3,5,8,...]
                            causal=False, renorm=False):
    B, C, L = x.shape
    dev, dt = x.device, x.dtype

    def make_kernel(k):
        k = int(k) | 1                 # force odd
        w = torch.ones(1, 1, k, device=dev, dtype=dt)
        w = w / w.sum()
        return w.repeat(C, 1, 1)       # depthwise

    def smooth(inp, w, dil, n):
        y = inp
        for _ in range(n):
            if causal:
                pad = dil * (w.size(-1) - 1)
                y = F.conv1d(F.pad(y, (pad, 0), mode='replicate'),
                              w, dilation=dil, groups=C)
            else:
                pad = dil * (w.size(-1) - 1) // 2
                y = F.conv1d(F.pad(y, (pad, pad), mode='reflect'),
                              w, dilation=dil, groups=C)
        return y

    lows, low_prev = [], x
    for lvl in range(max(1, K - 1)):
        steps = schedule[lvl] if schedule is not None else max(1, int(steps0 * (grow ** lvl)))
        ks    = max(3, int(round(ks0 * (kgrow ** lvl))) | 1)
        dil   = max(1, int(round(dil0 * (dilgrow ** lvl))))
        w     = make_kernel(ks)
        low   = smooth(low_prev, w, dil, steps)
        lows.append(low); low_prev = low

    # bands
    bands = [x - lows[0]]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands.append(lows[-1])
    imfs = torch.stack(bands, dim=2)  # [B,C,K,L]

    if renorm:
        s = imfs.flatten(-1).std(dim=-1, keepdim=True).clamp_min(1e-5)
        imfs = imfs / s

    return imfs

class DiffuseIMF(nn.Module):
    def __init__(self, K, steps0=1, grow=2.0, causal=False):
        super().__init__()
        self.K = int(K)
        self.steps0 = int(steps0)
        self.grow = float(grow)
        self.causal = bool(causal)

    def forward(self, x):  # x: [B,C,L]
        with torch.no_grad():
            imfs = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0,
                                      grow=self.grow, causal=self.causal)  # [B,C,K,L]
        return imfs

class BandPool(nn.Module):
    """
    Compute lightweight band features from x_imf: [B,C,K,L] -> feats: [B,C,K,F]
    Default F=2 using energy and absolute-mean; you can add more if helpful.
    """
    def __init__(self, use_abs_mean=True):
        super().__init__()
        self.use_abs_mean = use_abs_mean

    def forward(self, x_imf):
        # energy
        e = (x_imf ** 2).mean(dim=-1, keepdim=False)    # [B,C,K]
        if self.use_abs_mean:
            a = x_imf.abs().mean(dim=-1)               # [B,C,K]
            feats = torch.stack([e, a], dim=-1)        # [B,C,K,2]
        else:
            feats = e.unsqueeze(-1)                    # [B,C,K,1]
        return feats


class BandSelectorMLP(nn.Module):
    def __init__(self, F, hidden=32, temperature=0.7):
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(nn.Linear(F, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    def forward(self, feats):                    # [B,C,K,F] -> [B,C,K] (softmax over K)
        B,C,K,F = feats.shape
        logits = self.net(feats.view(B*C*K, F)).view(B, C, K)
        return torch.softmax(logits / self.temperature, dim=2)




import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Small per-IMF forecast head
# -------------------------
class IMFForecastHead(nn.Module):
    """
    Input:  imfs [B,C,K,L]
    Output: y_pred [B,C,H]
    Shared tiny temporal conv for each band, then linear -> H, then soft gating over K by band energy.
    """
    def __init__(self, pred_len, hidden=64):
        super().__init__()
        self.pred_len = int(pred_len)
        self.temporal = nn.Sequential(
            nn.Conv1d(1, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
        )
        self.readout = nn.Linear(hidden, self.pred_len)

    def forward(self, imfs):  # [B,C,K,L]
        B, C, K, L = imfs.shape
        z = imfs.reshape(B*C*K, 1, L)              # shared conv over time per band
        h = self.temporal(z)                       # [B*C*K, hidden, L]
        h_last = h[..., -1]                        # [B*C*K, hidden]
        y_band = self.readout(h_last)              # [B*C*K, H]
        y_band = y_band.view(B, C, K, self.pred_len)  # [B,C,K,H]

        # energy-based soft gating over K
        w = (imfs**2).mean(dim=-1)                 # [B,C,K]
        w = F.softmax(w, dim=2)                    # [B,C,K]
        y = (y_band * w.unsqueeze(-1)).sum(dim=2)  # [B,C,H]
        return y


# class BandStats(nn.Module):
#     def __init__(self, use_abs_mean=True):
#         super().__init__()
#         self.use_abs_mean = use_abs_mean
#     def forward(self, imfs):                  # imfs: [B,C,K,L] -> [B,C,K,F]
#         e = (imfs**2).mean(dim=-1)
#         if self.use_abs_mean:
#             a = imfs.abs().mean(dim=-1)
#             return torch.stack([e, a], dim=-1)   # F=2
#         return e.unsqueeze(-1)                   # F=1

class MLPScore(nn.Module):
    def __init__(self, in_features=2, hidden=32, tau=1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.SiLU(),
            nn.Linear(hidden, 1)
        )
        self.tau = tau
    def forward(self, feats):                 # feats: [B,C,K,F] -> scores: [B,C,K]
        B,C,K,F = feats.shape
        scores = self.net(feats.reshape(B*C*K, F)).view(B, C, K)
        weights = F.softmax(scores / self.tau, dim=2)         # global over K
        return weights                                        # [B,C,K]

class IMFForecastHead(nn.Module):
    # Predict future H steps from IMFs (mean over time → MLP)
    def __init__(self, C, K, pred_len, hidden=64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp  = nn.Sequential(
            nn.Linear(C*K, C*hidden), nn.SiLU(),
            nn.Linear(C*hidden, C*pred_len)
        )
        self.C = C
        self.pred_len = pred_len

    def forward(self, imfs):              # imfs: [B,C,K,L]
        B, C, K, L = imfs.shape
        x = imfs.reshape(B, C*K, L)       # fold bands
        x = self.pool(x).squeeze(-1)      # [B, C*K]
        y = self.mlp(x).view(B, C, self.pred_len)
        return y   
class IMFTimeFeat(nn.Module):
    def __init__(self, feat_ch=16, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, feat_ch, k, padding=k//2, bias=False), nn.SiLU(),
            nn.Conv1d(feat_ch, feat_ch, 1, bias=False),         nn.SiLU(),
            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self, imfs):                     # [B,C,K,L] -> [B,C,K,feat_ch]
        B,C,K,L = imfs.shape
        z = imfs.reshape(B*C*K, 1, L)
        f = self.net(z).squeeze(-1).view(B, C, K, -1)
        return f
# -------------------------
# Your TimeTree with modes
# -------------------------
class TimeTree(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 kernel_size=7, overlap=8, dropout=0.0, causal=False,
                 K_imf=6, steps0=1, grow=2, temperature=0.7,
                 router_type="linear", selector_hidden=32,         # NEW
                 pred_len=None, forecast_hidden=64                 # NEW
                 ):
        super().__init__()
        self.depth = int(depth)
        self.total_depth = int(total_depth)
        self.C = C
        self.overlap = int(overlap)
        self.causal = bool(causal)

        # IMF/decomp params
        self.K = int(K_imf)
        self.steps0 = int(steps0)
        self.grow = float(grow)
        self.temperature = float(temperature)

        # forecast head (root only uses it)
        self.pred_len = None if pred_len is None else int(pred_len)
        self.forecast_head = (IMFForecastHead(C=self.C, K=self.K,
                                      pred_len=self.pred_len,
                                      hidden=forecast_hidden)
                      if self.pred_len else None)

        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        else:
            # router: either your linear W,b or an MLP on band stats
            # self.band_stats = BandStats()
            self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)

            self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)


            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.mix = nn.Identity()

    # ---------- helpers ----------
    def _split_with_overlap(self, x):
        B, C, L = x.shape
        mid = L // 2
        ov  = min(self.overlap, mid, L-mid)
        l0, l1 = 0, mid + ov
        r0, r1 = mid - ov, L
        xL = x[..., l0:l1]
        xR = x[..., r0:r1]
        return xL, xR, (l0, l1, r0, r1, ov, L)

    def _stitch(self, yL, yR, meta, t_emb=None):
        l0, l1, r0, r1, ov, L = meta
        B, C = yL.size(0), yL.size(1)
        y = yL.new_zeros(B, C, L)
        if r0 > 0: y[..., :r0] = yL[..., :r0]
        if r1 > l1: y[..., l1:r1] = yR[..., (l1 - r0):(r1 - r0)]
        len_ov = l1 - r0
        if len_ov > 0:
            left_seg  = yL[..., r0:l1]
            right_seg = yR[..., :len_ov]
            t  = torch.linspace(0, 1, steps=len_ov, device=y.device)
            wL = (1.0 - t).view(1, 1, len_ov)
            wR = t.view(1, 1, len_ov)
            y[..., r0:l1] = left_seg * wL + right_seg * wR
        return y

    @torch.no_grad()
    def _decompose(self, x):  # [B,C,L] -> [B,C,K,L]
        # Use your diffusion decomposer here:
        # imfs = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0,
        #                           grow=self.grow, causal=self.causal)
        imfs = decomp_haar(x, levels=3)
        return imfs

    def _route_logits(self, imfsL, imfsR):  # -> logitsL/logitsR: [B,C,K,2]
        # if self.router_type == "linear":
        #     eL = imfsL.pow(2).mean(dim=-1)  # [B,C,K]
        #     eR = imfsR.pow(2).mean(dim=-1)  # [B,C,K]
        #     logitsL = eL.unsqueeze(-1) * self.router_W + self.router_b
        #     logitsR = eR.unsqueeze(-1) * self.router_W + self.router_b
        # else:

        logitsL = self.mlp_selector(imfsL)  # [B,C,K,2]
        logitsR = self.mlp_selector(imfsR)
        return logitsL, logitsR

    def _sum_bands(self, imfs, w):        # [B,C,K,L] x [B,C,K] -> [B,C,L]
        return (imfs * w.unsqueeze(-1)).sum(dim=2)

    def forward(self, x, node_id=1, mode="route"):  # mode ∈ {'route','reconstruct','forecast'}
        # ---- forecast at root ----
        if mode == "forecast":
            if self.depth != self.total_depth:
                return x  # no-op if accidentally called below root
            with torch.no_grad():
                imfs = self._decompose(x)                 # [B,C,K,L]
            if self.forecast_head is None:
                raise ValueError("pred_len is None; set pred_len in TimeTree(...)")
            return self.forecast_head(imfs)               # [B,C,H]

        # ---- leaf behavior ----
        if self.depth == 0:
            return x if mode == "reconstruct" else self.leaf(x)

        # ---- internal node: decompose once, route each child by band-softmax ----
        xL_raw, xR_raw, meta = self._split_with_overlap(x)
        l0, l1, r0, r1, ov, L = meta

        with torch.no_grad():
            imfs = self._decompose(x)                     # [B,C,K,L]
            imfsL = imfs[..., l0:l1]                      # [B,C,K,LL]
            imfsR = imfs[..., r0:r1]                      # [B,C,K,LR]

            # scores -> global softmax over K (one weight per band)
            # forward (before routing)
            featsL = self.band_feat(imfsL)   # [B,C,K,feat_ch]
            featsR = self.band_feat(imfsR)
            wL = self.mlp_score(featsL)      # [B,C,K]
            wR = self.mlp_score(featsR)

            # band-weighted inputs per child
            xL = self._sum_bands(imfsL, wL)               # [B,C,LL]
            xR = self._sum_bands(imfsR, wR)               # [B,C,LR]

        # recurse with same mode (route vs reconstruct differs only at leaves)
        yL = self.left(xL,  node_id * 2,     mode=mode)
        yR = self.right(xR, node_id * 2 + 1, mode=mode)

        # stitch siblings
        y = self._stitch(yL, yR, meta)
        return self.mix(y)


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
                 pred_len=None,       # forecast horizon; None to disable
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
            pred_len=pred_len,
            K_imf=leaf_kernel,        # number of bands
            steps0=1,       # smoothing steps for first low-pass
            grow=4,         # multiplicative growth of steps per deeper band
            temperature=0.2 # Gumbel-softmax routing temp
        )

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, t=None, features=None,mode="route"):   # t ignored by design
        B, L, C = x.shape
        x = x.transpose(1, 2).contiguous()
        out = self.tree(x, mode=mode)                          # [B*C, H, L]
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
