

import math
import torch
import torch.nn as nn
import torch.nn.functional as F




@torch.no_grad()
def decomp_haar(x, levels=None):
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

    return torch.stack(bands, dim=2)  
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

# ---- (A) Gaussian DoG in time domain ----
def _gauss1d_kernel(sigma: float, device, dtype):
    rad = int(3 * sigma) + 1
    x = torch.arange(-rad, rad + 1, device=device, dtype=dtype)
    k = torch.exp(-(x**2) / (2 * sigma * sigma))
    k = (k / k.sum()).view(1, 1, -1)
    return k

@torch.no_grad()
def dog_gauss_bands(x, K=6, sig0=1.0, ratio=1.6, causal=False):
    B, C, L = x.shape
    sigmas = [sig0 * (ratio ** i) for i in range(K-1)]  # K-1 smooth levels
    smooth = []
    prev = x
    for s in sigmas:
        k = _gauss1d_kernel(s, x.device, x.dtype).expand(C, 1, -1)
        pad = k.size(-1)//2
        if causal:
            y = F.conv1d(F.pad(prev, (k.size(-1)-1, 0), mode='replicate'), k, groups=C)
        else:
            y = F.conv1d(F.pad(prev, (pad, pad), mode='reflect'), k, groups=C)
        smooth.append(y); prev = y
    bands = [x - smooth[0]]
    for i in range(1, len(smooth)): bands.append(smooth[i-1] - smooth[i])
    bands.append(smooth[-1])
    return torch.stack(bands, dim=2)  # [B,C,K,L]

# ---- (B) EMA ladder (causal IIR) ----
@torch.no_grad()
def ema_ladder_bands(x, K=4, tau0=8.0, grow=3.0):
    B,C,L = x.shape
    levels = K-1
    taus = [tau0 * (grow**i) for i in range(levels)]
    alphas = [1.0 - math.exp(-1.0/t) for t in taus]
    lows, prev = [], x
    for a in alphas:
        y = torch.empty_like(prev)
        y[..., 0] = prev[..., 0]
        for t in range(1, L):
            y[..., t] = a * prev[..., t] + (1 - a) * y[..., t-1]
        lows.append(y); prev = y
    bands = [x - lows[0]]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands.append(lows[-1])
    return torch.stack(bands, dim=2)

# ---- (C) Binomial (Gaussian-like) FIR pyramid ----
def _binomial_kernel(k, device, dtype):
    # Pascal row of length k (odd k recommended)
    from math import comb
    n = k-1
    taps = torch.tensor([comb(n, i) for i in range(k)], device=device, dtype=dtype)
    taps = (taps / taps.sum()).view(1,1,-1)
    return taps

@torch.no_grad()
def binomial_pyramid_bands(x, K=4, k0=3, kgrow=2):
    B,C,L = x.shape
    levels = K-1
    lows, prev = [], x
    for i in range(levels):
        k = int(round(k0 * (kgrow ** i))) | 1
        w = _binomial_kernel(k, x.device, x.dtype).expand(C,1,-1)
        pad = (k-1)//2
        low = F.conv1d(F.pad(prev, (pad, pad), mode='reflect'), w, groups=C)
        lows.append(low); prev = low
    bands = [x - lows[0]]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands.append(lows[-1])
    return torch.stack(bands, dim=2)

# ---- (D) FFT filterbanks: dyadic cosine / rectangular / Butterworth-like ----
def _rfft_omega(L, device, dtype):
    f = torch.fft.rfftfreq(L, d=1.0, device=device)
    return (2*torch.pi*f).to(dtype)  # [Lh]

def _fft_apply(x, W):  # x[B,C,L], W[K,Lh] -> [B,C,K,L]
    X = torch.fft.rfft(x, dim=-1)              # [B,C,Lh]
    Y = X.unsqueeze(2) * W.view(1,1,*W.shape)  # [B,C,K,Lh]
    y = torch.fft.irfft(Y, n=x.size(-1), dim=-1)
    return y

def _ensure_pu(W, eps=1e-8):  # partition of unity over freq
    S = W.sum(0, keepdim=True)
    return torch.where(S>eps, W/S.clamp_min(eps), W)

@torch.no_grad()
def fft_dyadic_cosine_bands(x, K=4, transition=0.1):
    B,C,L = x.shape
    w = _rfft_omega(L, x.device, x.dtype)
    levels = K-1
    W = []
    hi = torch.pi
    def rcos01(z): return 0.5 - 0.5*torch.cos(torch.clamp(z,0,1)*torch.pi)
    for j in range(levels):
        lo = torch.pi / (2**(j+1))
        span = hi - lo
        t = transition * span
        band = torch.zeros_like(w)
        band[(w >= lo+t) & (w <= hi-t)] = 1.0
        if t>0:
            idx = (w>=lo) & (w<lo+t); band[idx] = rcos01((w[idx]-lo)/t)
            idx = (w>hi-t) & (w<=hi); band[idx] = rcos01((hi-w[idx])/t)
        W.append(band); hi = lo
    lp = torch.zeros_like(w)
    t = transition * hi
    lp[w <= (hi - t)] = 1.0
    if t>0:
        idx = (w>hi-t) & (w<=hi); lp[idx] = rcos01((hi-w[idx])/t)
    W.append(lp)
    W = _ensure_pu(torch.stack(W,0))            # [K,Lh]
    return _fft_apply(x, W)                     # [B,C,K,L]

@torch.no_grad()
def fft_dyadic_rect_bands(x, K=4):
    B,C,L = x.shape
    w = _rfft_omega(L, x.device, x.dtype)
    levels = K-1
    W = []
    hi = torch.pi
    for j in range(levels):
        lo = torch.pi / (2**(j+1))
        W.append(((w>=lo)&(w<=hi)).to(x.dtype))
        hi = lo
    W.append((w<=hi).to(x.dtype))
    W = _ensure_pu(torch.stack(W,0))
    return _fft_apply(x, W)

@torch.no_grad()
def fft_butterworth_diff_bands(x, K=4, order=4, w0=None):
    """
    Butterworth low-pass L(w; wc)=1/sqrt(1+(w/wc)^(2n)), then bands via differences:
      W0 = 1 - L(wc0), W1 = L(wc0)-L(wc1), ..., WK-1 = L(wcK-2)
    wc increases geometrically from w0 to ~pi.
    """
    B,C,L = x.shape
    w = _rfft_omega(L, x.device, x.dtype)
    levels = K-1
    if w0 is None:
        w0 = torch.pi / (2**levels)  # base cutoff
    wcs = torch.tensor([float(w0)*(2**i) for i in range(levels)], device=x.device, dtype=x.dtype).clamp_max(torch.pi*0.999)
    Lps = 1.0 / torch.sqrt(1.0 + (w.view(1,-1)/wcs.view(-1,1)).pow(2*order))  # [levels,Lh]
    Ws = []
    Ws.append(1.0 - Lps[0])
    for i in range(levels-1):
        Ws.append(Lps[i] - Lps[i+1])
    Ws.append(Lps[-1])
    W = _ensure_pu(torch.stack(Ws,0))  # [K,Lh]
    return _fft_apply(x, W)

# -------------------------
# Minimal dispatcher for your TimeTree._decompose
# -------------------------
class SeriesNorm(nn.Module):
    """
    Per-(B,C) z-norm over the *time* axis.
    layout='BCL'  -> expects x:[B,C,L]  (time is last dim)
    layout='BLC'  -> expects x:[B,L,C]  (time is middle dim)
    """
    def __init__(self, eps: float = 1e-5, layout: str = "BCL"):
        super().__init__()
        assert layout in ("BCL", "BLC")
        self.eps = eps
        self.layout = layout

    def forward(self, x):
        if self.layout == "BCL":
            # x: [B,C,L], time = -1
            mu  = x.mean(dim=-1, keepdim=True)
            sig = x.std (dim=-1, keepdim=True).clamp_min(self.eps)
        else:
            # x: [B,L,C], time = 1
            mu  = x.mean(dim=1, keepdim=True)
            sig = x.std (dim=1, keepdim=True).clamp_min(self.eps)
        return (x - mu) / sig, (mu, sig)

    def invert(self, y, stats):
        mu, sig = stats
        return y * sig + mu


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
                 leaf_kernel=6,
                 overlap=8,
                 pred_len=None,       # forecast horizon; None to disable
                 causal=False):
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.norm = SeriesNorm()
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
            pred_len=pred_len,
            K_imf=leaf_kernel,        # number of bands
            steps0=1,       # smoothing steps for first low-pass
            grow=4,         # multiplicative growth of steps per deeper band
            temperature=0.2 # Gumbel-softmax routing temp
        )

    # def forward(self, x, t=None, features=None,mode="route"):   # t ignored by design
    #     B, L, C = x.shape
    #     x = x.transpose(1, 2).contiguous()

    #     out = self.tree(x, mode=mode)                          # [B*C, H, L]
    #     if mode == "forecast":
    #         return out.transpose(1, 2).contiguous()  # [B,L,C]
        
    #     out = out + x
    #     return out.transpose(1, 2).contiguous()  # [B,L,C]
    def forward(self, x, t=None, features=None, mode="route"):   # x: [B,L,C]
        B, L, C = x.shape
        x_c = x.transpose(1, 2)   # [B,C,L]

        if self.norm:
            # normalize per (B,C) over time
            x_in, stats = self.norm(x_c)
        else:
            x_in, stats = x_c, None

        out, _ = self.tree(x_in, mode=mode)       # forecast: [B,C,H], else: [B,C,L]

        if mode == "forecast":
            if self.norm:                      # invert to original scale
                out = self.norm.invert(out, stats)   # [B,C,H]
            return out.transpose(1, 2)  # [B,H,C]

        # route/reconstruct: residual in normalized space, then invert
        # out = out + x_in                       # [B,C,L]
        if self.norm:
            out = self.norm.invert(out, stats) # back to original scale
        return out.transpose(1, 2)      # [B,L,C]


def get_seq_len(seq_len: int, overlap: int, depth: int, policy: str = "max") -> int:
    """
    Return a single local length at `depth` given root `seq_len` and `overlap`,
    without specifying a left/right path.

    policy:
      - "max"  : always take ceil-half (right child) → largest length at that depth
      - "min"  : always take floor-half (left child) → smallest length at that depth
      - "ceil" : alias of "max"
      - "floor": alias of "min"
      - "round": round-half + overlap (middle-of-the-road)

    Example:
      Ld = get_seq_len(336, overlap=8, depth=3, policy="max")
    """
    L = int(seq_len)
    depth = int(depth)
    for _ in range(depth):
        if policy in ("max", "ceil"):
            L = math.ceil(L / 2) + overlap
        elif policy in ("min", "floor"):
            L = L // 2 + overlap
        elif policy == "round":
            L = int(round(L / 2.0)) + overlap
        else:
            # default to max for safety
            L = math.ceil(L / 2) + overlap
    return L


# -------------------------
# Your TimeTree with modes
# -------------------------
class TimeTree(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 kernel_size=7, overlap=8, dropout=0.0, causal=False,
                 K_imf=6, steps0=1, grow=2, temperature=0.7,
                 router_type="linear", selector_hidden=32, seq_len=336,        # NEW
                 pred_len=None, forecast_hidden=128,               # NEW
                 use_xpatch_forecast=False, xpatch_patch_size=8,   # NEW xPatch forecast params
                 xpatch_num_heads=4, xpatch_hidden_dim=128, xpatch_num_layers=2 # NEW xPatch forecast params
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

        # decomposition kind (set in _decompose)
        self.decomp_kind = "haar"  # or: "haar","dog","fft_dycos","fft_rect","fft_butter","ema","binom"
        # optional knobs:
        self.dog_sig0, self.dog_ratio = 1.0, 1.6
        self.fft_transition = 0.1
        self.butter_order, self.butter_w0 = 4, None
        self.ema_tau0, self.ema_grow = 8.0, 3.0
        self.binom_k0, self.binom_kgrow = 3, 2


        # forecast head (root only uses it)
        self.pred_len = None if pred_len is None else int(pred_len)
        self.seq_len = int(seq_len)
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        
        # Initialize xPatch forecast head if requested
        if use_xpatch_forecast and self.pred_len is not None:
            self.xpatch_forecast_head = xPatchForecastHead(
                C=C, K=self.K, seq_len=self.seq_len, pred_len=self.pred_len,
                patch_size=xpatch_patch_size, num_heads=xpatch_num_heads,
                hidden_dim=xpatch_hidden_dim, num_layers=xpatch_num_layers,
                dropout=dropout
            )
        
        # self.band_feat = IMFTimeFeat(feat_ch=C)
        # self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        elif self.depth!=0 and self.total_depth > self.depth:
            # router: either your linear W,b or an MLP on band stats
            self.band_feat = IMFTimeFeat(feat_ch=C)

            self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
            #self.mlp_score = BandSelectorMLP(F=C, input_dim=get_seq_len(seq_len, overlap, depth), hidden=selector_hidden, temperature=self.temperature)


            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden, seq_len=seq_len,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden, seq_len=seq_len,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.mix = nn.Identity()
        else:
            self.forecast_proj1 = nn.ModuleList(
                [nn.Linear(96, forecast_hidden)
                 for i in range(4*self.K)]
            )
            self.activate = nn.LeakyReLU()
            self.forecast_proj2 = nn.ModuleList(
                [nn.Linear(forecast_hidden, self.seq_len)
                 for i in range(4*self.K)]
            )
            self.band_feat = IMFTimeFeat(feat_ch=C)

            self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
            #self.mlp_score = BandSelectorMLP(F=C, input_dim=get_seq_len(seq_len, overlap, depth), hidden=selector_hidden, temperature=self.temperature)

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
    def _decompose(self, x, levels=None):  # [B,C,L] -> [B,C,K,L]
        K = self.K if levels is None else int(levels) + 1
        kind = getattr(self, "decomp_kind", "diffuse")  # set this attr in __init__
        if kind == "diffuse":
            return diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0, grow=self.grow, causal=self.causal)
        if kind == "haar":
            lv = (self.K - 1) if levels is None else int(levels)
            return dwt_haar_bands_full(x, lv)
        if kind == "dog":
            return dog_gauss_bands(x, K=self.K, sig0=getattr(self, "dog_sig0", 1.0),
                                ratio=getattr(self, "dog_ratio", 1.6), causal=self.causal)
        if kind == "ema":
            return ema_ladder_bands(x, K=self.K,
                                    tau0=getattr(self, "ema_tau0", 8.0),
                                    grow=getattr(self, "ema_grow", 3.0))
        if kind == "binom":
            return binomial_pyramid_bands(x, K=self.K,
                                        k0=getattr(self, "binom_k0", 3),
                                        kgrow=getattr(self, "binom_kgrow", 2))
        if kind == "fft_dycos":
            return fft_dyadic_cosine_bands(x, K=self.K, transition=getattr(self, "fft_transition", 0.1))
        if kind == "fft_rect":
            return fft_dyadic_rect_bands(x, K=self.K)
        if kind == "fft_butter":
            return fft_butterworth_diff_bands(x, K=self.K, order=getattr(self, "butter_order", 4),
                                            w0=getattr(self, "butter_w0", None))
        raise ValueError(f"unknown decomp_kind={kind}")


    def forward(self, x, node_id=1,level=0, mode="route", bands_all=None):  # mode ∈ {'route','reconstruct','forecast'}
        if bands_all is None:
            bands_all = []
        # ---- leaf behavior ----
        if self.depth == 0:
            with torch.no_grad():
                imfs_leaf = self._decompose(x)          # [B,C,K,L]
            y_leaf = imfs_leaf.sum(dim=2)               # [B,C,L] exact recon by summing bands
            # print('y_leaf shape:',y_leaf.shape)
            bands_all.append(imfs_leaf)
            return y_leaf,bands_all
            #return #y_leaf

        # ---- internal node: decompose once, route each child by band-softmax ----
        xL_raw, xR_raw, meta = self._split_with_overlap(x)

        with torch.no_grad():
            imfsL = self._decompose(xL_raw)                     # [B,C,K,L]
            imfsR = self._decompose(xR_raw)                     # [B,C,K,L]
                # scores -> global softmax over K (one weight per band)
                # forward (before routing)

        # collect ALL bands for the eventual root forecast
        bands_all.append(imfsL)
        bands_all.append(imfsR)
        featsL = self.band_feat(imfsL)   # [B,C,K,feat_ch]
        featsR = self.band_feat(imfsR)
        wL = self.mlp_score(featsL)      # [B,C,K]
        wR = self.mlp_score(featsR)
        # print(wL.shape)
        # pt(wR.shape)

        # # band-weighted inputs per child
        xL = (imfsL*wL.unsqueeze(-1)).sum(dim=2)               # [B,C,LL]
        xR = (imfsR*wR.unsqueeze(-1)).sum(dim=2)               # [B,C,LR]
        #stitch siblings
        # recurse with same mode (route vs reconstruct differs only at leaves)
        yL, bands_all = self.left (xL, mode=mode, level=level+1, bands_all=bands_all)
        yR, bands_all = self.right(xR, mode=mode, level=level+1, bands_all=bands_all)
        # ---- forecast at root ----
        if mode == "forecast" and self.depth == self.total_depth:
            print('total_imf:',len(bands_all))
            return self.forecast(bands_all)               # [B,C,H]
        print('yL shape:',yL.shape)
        print('yR shape:',yR.shape)
        print('depth:',self.depth,'total_depth:',self.total_depth)
        y = self._stitch(yL, yR, meta)
        return self.mix(y), bands_all

    def _sum_bands(self, imfs, w):        # [B,C,K,L] x [B,C,K] -> [B,C,L]
        return (imfs * w.unsqueeze(-1)).sum(dim=2)

    def forecast(self, total_imf):
        # # Use xPatch-based forecast head instead of simple linear projections
        # if hasattr(self, 'xpatch_forecast_head'):
        #     return self.xpatch_forecast_head(total_imf, x_cf)
        # Fallback to original linear projections
        # print('total_imf shape:',total_imf.shape)
        print('total_imf:',len(total_imf))
        for i in range(4*self.K):
            y_current_imf = self.forecast_proj2[i](
                self.activate(
                    self.forecast_proj1[i](total_imf[:, :, i, :])
                )
            )
            y_current_imf = y_current_imf.unsqueeze(2)
            if i == 0:
                y_imf = y_current_imf
            else:
                y_imf = torch.cat((y_imf, y_current_imf), axis=2)
        y = torch.sum(y_imf, 2)  # (B, N, T)
        # y = y +  x_cf
        y = self.forecast_fc(y)
        # y = y.unsqueeze(2) # (B, N, T) -->  (B, N, 1, T)

        return y, None  # (B, N, 1, T)


class xPatchForecastHead(nn.Module):
    """
    xPatch-based forecast head for time series prediction.
    Processes IMF bands with patch-based attention for better temporal modeling.
    """
    def __init__(self, C, K, seq_len, pred_len, patch_size=8, num_heads=4, 
                 hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.C = C
        self.K = K
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        
        # Input projection for IMF bands
        self.imf_proj = nn.Linear(seq_len, hidden_dim)
        
        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, hidden_dim)
        
        # Positional encoding
        self.pos_embed = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Multi-layer transformer for temporal modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projections
        self.output_proj = nn.Linear(hidden_dim, pred_len)
        self.final_proj = nn.Linear(C, C)  # Channel-wise projection
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, total_imf, x_cf):
        """
        Args:
            total_imf: [B, C, K, L] - IMF bands from decomposition
            x_cf: [B, C, L] - original context (optional)
        Returns:
            y: [B, C, pred_len] - forecasted values
        """
        B, C, K, L = total_imf.shape
        
        # Process each IMF band
        imf_features = []
        for k in range(K):
            # Get current IMF band: [B, C, L]
            imf_band = total_imf[:, :, k, :]
            
            # Project to hidden dimension
            imf_proj = self.imf_proj(imf_band.transpose(1, 2))  # [B, L, hidden_dim]
            
            # Create patches
            if L % self.patch_size != 0:
                # Pad to make divisible
                pad_length = self.patch_size - (L % self.patch_size)
                imf_proj = F.pad(imf_proj, (0, 0, 0, pad_length), mode='replicate')
                L_padded = imf_proj.shape[1]
            else:
                L_padded = L
            
            # Reshape to patches: [B, L, hidden_dim] -> [B, num_patches, patch_size, hidden_dim]
            num_patches = L_padded // self.patch_size
            patches = imf_proj.view(B, num_patches, self.patch_size, self.hidden_dim)
            
            # Process patches with attention
            patches_flat = patches.view(B * num_patches, self.patch_size, self.hidden_dim)
            patches_embedded = self.patch_embed(patches_flat)  # [B*num_patches, patch_size, hidden_dim]
            
            # Add positional encoding
            patches_embedded = patches_embedded + self.pos_embed
            
            # Reshape back for transformer
            patches_embedded = patches_embedded.view(B, num_patches, self.hidden_dim)
            
            # Apply transformer
            patches_out = self.transformer(patches_embedded)  # [B, num_patches, hidden_dim]
            
            # Global average pooling over patches
            imf_feature = patches_out.mean(dim=1)  # [B, hidden_dim]
            imf_features.append(imf_feature)
        
        # Combine all IMF features
        combined_features = torch.stack(imf_features, dim=1)  # [B, K, hidden_dim]
        combined_features = combined_features.mean(dim=1)  # [B, hidden_dim]
        
        # Project to prediction length
        pred_features = self.output_proj(combined_features)  # [B, pred_len]
        
        # Expand to all channels
        pred_expanded = pred_features.unsqueeze(1).expand(B, C, self.pred_len)  # [B, C, pred_len]
        
        # Final channel-wise projection
        y = self.final_proj(pred_expanded.transpose(1, 2)).transpose(1, 2)  # [B, C, pred_len]
        
        return y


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
class BranchSelect(nn.Module):
    def __init__(self, proj_len=64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(proj_len)
        self.net = nn.Sequential(
            nn.Linear(proj_len, 64),
            nn.BatchNorm1d(64, affine=False),
            nn.LeakyReLU(inplace=True),
            nn.Linear(64, 1),  # 1 logit per band
        )
    def forward(self, x):  # x: [B,C,K,L] or [B,C,K,F]
        B,C,K,F = x.shape
        z = self.pool(x.reshape(B*C*K,1,F)).squeeze(1)  # [B*C*K, proj_len]
        return self.net(z).view(B,C,K)


class BandSelectorMLP(nn.Module):
    def __init__(self, F, hidden=32, temperature=0.7):
        super().__init__()
        self.temperature = temperature
        #self.net = nn.Sequential(nn.Linear(F, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.net = nn.Sequential(
            nn.Linear(F, hidden),
            # nn.BatchNorm2d(F, affine=False),
            nn.LeakyReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats):                    # [B,C,K,F] -> [B,C,K] (softmax over K)
        B,C,K,F = feats.shape
        # print('feats shape:', feats.shape)
        logits = self.net(feats.view(B*C*K, F)).view(B, C, K)
        return torch.softmax(logits / self.temperature, dim=2)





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

  
# class IMFTimeFeat(nn.Module):
#     def __init__(self, feat_ch=16, k=5):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv1d(1, feat_ch, k, padding=k//2, bias=False), nn.SiLU(),
#             nn.Conv1d(feat_ch, feat_ch, 1, bias=False),         nn.SiLU(),
#             nn.AdaptiveAvgPool1d(1)
#         )
#     def forward(self, imfs):                     # [B,C,K,L] -> [B,C,K,feat_ch]
#         B,C,K,L = imfs.shape
#         z = imfs.reshape(B*C*K, 1, L)
#         f = self.net(z).squeeze(-1).view(B, C, K, -1)
#         return f

class IMFTimeFeat(nn.Module):
    """
    Simple band feature extractor:
      1) Upsample each IMF to target_len (e.g., 336) with linear interpolation
      2) Pool into patches (avg or max) -> length M
      3) Tiny conv+avg over time to produce feat vector
      4) Append a relative high-frequency score (|∇x| energy / (|x| energy + eps))

    Input : imfs  [B, C, K, L]
    Output: feats [B, C, K, out_dim]   where out_dim = feat_ch + 1 (HF score)
    """
    def __init__(self,
                 target_len: int = 336,
                 feat_ch: int = 16,
                 pool_kind: str = "avg",   # "avg" or "max"
                 patch_len: int = 16,
                 stride: int = 8):
        super().__init__()
        assert pool_kind in ("avg", "max")
        self.target_len = int(target_len)
        self.feat_ch    = int(feat_ch)
        self.pool_kind  = pool_kind
        self.patch_len  = int(patch_len)
        self.stride     = int(stride)

        # conv at patch resolution (very small)
        self.conv = nn.Sequential(
            nn.Conv1d(1, feat_ch, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv1d(feat_ch, feat_ch, 1, bias=False),
            nn.SiLU(),
        )

        # expose the output feature dimension for your gate MLP
        self.out_dim = self.feat_ch  # +1 for hf_score

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        # x: [BCK, 1, L]  ->  [BCK, 1, M]
        if self.pool_kind == "avg":
            pool = nn.AvgPool1d(self.patch_len, stride=self.stride, ceil_mode=True)
        else:
            pool = nn.MaxPool1d(self.patch_len, stride=self.stride, ceil_mode=True)
        return pool(x)

    def _hf_score(self, x_up: torch.Tensor) -> torch.Tensor:
        """
        x_up: [BCK, 1, L*] (upsampled)
        Returns: [BCK, 1]  = mean(|∇x|) / (mean(|x|) + eps)
        """
        # finite difference gradient
        grad = F.pad(x_up[..., 1:] - x_up[..., :-1], (0,1))
        num  = grad.abs().mean(dim=-1, keepdim=True)
        den  = x_up.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        return (num / den)  # [BCK, 1]

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        # imfs: [B, C, K, L]
        B, C, K, L = imfs.shape
        z = imfs.reshape(B*C*K, 1, L)  # [BCK, 1, L]

        # 1) upsample to a global length
        x_up = F.interpolate(z, size=self.target_len, mode="linear", align_corners=False)  # [BCK,1,L*]

        # 2) pool into patches
        x_patch = self._pool(x_up)  # [BCK, 1, M]

        # 3) tiny conv then global avg at patch resolution -> [BCK, feat_ch]
        h = self.conv(x_patch).mean(dim=-1)  # global avg over M

        return h.view(B, C, K, self.out_dim)
