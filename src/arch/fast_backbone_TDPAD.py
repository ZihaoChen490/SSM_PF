import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from src.arch.layers.MCD import MCD
from src.arch.layers.SEBlock import SEBlock
from src.utils.gumbel_softmax import gumbel_softmax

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
    bands = [torch.nan_to_num(x - lows[0])]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands = [torch.nan_to_num(b) for b in bands]
    bands.append(torch.nan_to_num(lows[-1]))
    y = torch.stack(bands, dim=2)
    return y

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
    bands = [torch.nan_to_num(x - lows[0])]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands = [torch.nan_to_num(b) for b in bands]
    bands.append(torch.nan_to_num(lows[-1]))
    y = torch.stack(bands, dim=2)
    return y

# ---- (D) FFT filterbanks: dyadic cosine / rectangular / Butterworth-like ----
def _rfft_omega(L, device, dtype):
    f = torch.fft.rfftfreq(L, d=1.0, device=device)
    return (2*torch.pi*f).to(dtype)  # [Lh]

def _fft_apply(x, W):  # x[B,C,L], W[K,Lh] -> [B,C,K,L]
    X = torch.fft.rfft(x, dim=-1)              # [B,C,Lh]
    Y = X.unsqueeze(2) * W.view(1,1,*W.shape)  # [B,C,K,Lh]
    y = torch.fft.irfft(Y, n=x.size(-1), dim=-1)
    y = torch.nan_to_num(y)
    return y

def _ensure_pu(W, eps=1e-8):  # partition of unity over freq
    S = W.sum(0, keepdim=True)
    return torch.where(S>eps, W/S.clamp_min(eps), W)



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
    bands = [torch.nan_to_num(x - lows[0])]
    for i in range(1, len(lows)): bands.append(lows[i-1] - lows[i])
    bands = [torch.nan_to_num(b) for b in bands]
    bands.append(torch.nan_to_num(lows[-1]))
    imfs = torch.stack(bands, dim=2)  # [B,C,K,L]

    if renorm:
        s = imfs.flatten(-1).std(dim=-1, keepdim=True).clamp_min(1e-5)
        imfs = imfs / s

    imfs = torch.nan_to_num(imfs)
    return imfs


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
class SimpleRIN(nn.Module):
    """
    """
    def __init__(self, C: int, eps: float = 1e-5, layout: str = "BCL", affine: bool = True):
        super().__init__()
        assert layout in ("BCL", "BLC")
        self.eps, self.layout = eps, layout
        if affine:
            if layout == "BCL":
                self.gamma = nn.Parameter(torch.ones(1, C, 1))
                self.beta  = nn.Parameter(torch.zeros(1, C, 1))
            else:  # "BLC"
                self.gamma = nn.Parameter(torch.ones(1, 1, C))
                self.beta  = nn.Parameter(torch.zeros(1, 1, C))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta",  None)

    def forward(self, x):
        if self.layout == "BCL":   # x:[B,C,L]，按时间维 -1 做
            mu  = x.mean(dim=-1, keepdim=True).detach()
            std = torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + self.eps)
        else:                      # x:[B,L,C]，按时间维 1 做
            mu  = x.mean(dim=1, keepdim=True).detach()
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)

        x_hat = (x - mu) / std
        if self.gamma is not None:
            x_hat = x_hat * self.gamma + self.beta
        return x_hat, (mu, std)

    @torch.no_grad()
    def invert(self, y, stats):
        mu, std = stats
        if self.gamma is not None:
            y = (y - self.beta) / (self.gamma + 1e-10)
        return y * std + mu


class TimeSplitBackbone(nn.Module):
    """
    Input:  x[B,L,C]   Output: [B,L,C]
    Channel-separable fanout -> TimeTree over **time** -> head.
    """
    def __init__(self,
                 input_dim,
                 hidden_dim,
                 num_features=0,      # optional side features; simple add
                 dropout=0.0,
                 init_skip=True,
                 tree_depth=2,        # tune 1..4
                 leaf_kernel=6,
                 overlap=8,
                 seq_len=336,         # input length; None to infer at forward()
                 pred_len=None,       # forecast horizon; None to disable
                 causal=True, use_rin=True, rin_affine=True, rin_eps=1e-5):
        super().__init__()
        self.init_skip = init_skip
        self.hidden_dim = hidden_dim
        self.num_features = num_features
        # channel-separable expand: [B,C,L] -> [B*C, H, L]
        # self.cs_init = nn.Conv1d(input_dim, input_dim*hidden_dim, 1, groups=input_dim, bias=True)
        self.feat_proj = None
        self.use_rin   = bool(use_rin)
        self.rin_affine = bool(rin_affine)
        self.rin_eps   = float(rin_eps)
        if self.use_rin and self.rin_affine:
            self.rin_gamma = nn.Parameter(torch.ones(1, 1, input_dim))
            self.rin_beta = nn.Parameter(torch.zeros(1, 1, input_dim))
        def leaf_factory(C):
            return TreeConvLeaf(C, kernel_size=leaf_kernel, dilation=1, dropout=dropout, causal=causal)

        self.tree = TimeTree(
            C=input_dim,
            total_depth=tree_depth,
            depth=tree_depth,
            leaf_factory=leaf_factory,
            overlap=overlap,
            causal=causal,
            seq_len=seq_len,   # infer from input at forward()
            pred_len=pred_len,
            K_imf=leaf_kernel,        # number of bands
            steps0=1,       # smoothing steps for first low-pass
            grow=2,         # multiplicative growth of steps per deeper band
            temperature=0.2, # Gumbel-softmax routing temp
            hidden_size=seq_len
        )

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, mode="route"):   # x: [B,L,C]
        if self.use_rin:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(
                torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x /= stdev
            x = x * self.rin_gamma + self.rin_beta

        x = x.permute(0, 2, 1)  # [B,L,C] -> [B,C,L]
        x = self.tree(x, mode=mode)       # forecast: [B,C,H], else: [B,C,L]
        x = x.permute(0, 2, 1)  # [B,L,C] -> [B,C,L]
        if self.use_rin:
            x = x - self.rin_beta
            x = x / (self.rin_gamma + 1e-10)
            x = x * stdev
            x = x + means

        return x  # [B,C,L] -> [B,L,C]


def get_seq_len(seq_len: int, overlap: int, depth: int, policy: str = "max") -> int:
    """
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

class IMFSharpFeatTiny(nn.Module):
    """
    imfs: [B,C,K,L] -> [B,C,K,F] with very small F (default 6).
    Sharp but cheap band descriptors (no convs, no params).
    """
    def __init__(self, eps: float = 1e-6, use_no_grad: bool = True):
        super().__init__()
        self.eps = eps
        self.use_no_grad = use_no_grad

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        # imfs: [B,C,K,L]
        ctx = torch.no_grad() if self.use_no_grad else torch.enable_grad()
        with ctx:
            # 1) amplitude & spread
            mean  = imfs.mean(dim=-1)                        # [B,C,K]
            std   = imfs.std(dim=-1, unbiased=False)         # [B,C,K]
            amax  = imfs.abs().amax(dim=-1)                  # [B,C,K]

            # 2) “sharpness” via finite differences
            d1    = torch.diff(imfs, dim=-1)                 # [B,C,K,L-1]
            d2    = torch.diff(d1,  dim=-1)                  # [B,C,K,L-2]
            rough = d1.abs().mean(dim=-1)                    # [B,C,K]
            bend  = d2.abs().mean(dim=-1)                    # [B,C,K]

            # 3) burstiness / contrast (dimensionless)
            burst = amax / (std + self.eps)                  # [B,C,K]

            feats = torch.stack([mean, std, amax, rough, bend, burst], dim=-1)  # [B,C,K,6]
            # (Optional) light normalization for numerical stability:
        return feats


# -------------------------
# Your TimeTree with modes
# -------------------------
class TimeTree(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 kernel_size=7, overlap=8, dropout=0.0, causal=False,
                 K_imf=6, steps0=1, grow=2, temperature=0.7,
                 router_type="linear", hidden_size=32, seq_len=336,
                 pred_len=None, forecast_hidden=128, save_dir=None):
        super().__init__()
        self.depth = int(depth)
        self.total_depth = int(total_depth)
        self.C = C
        self.overlap = int(overlap)
        self.causal = bool(causal)
        self.hidden_size = int(hidden_size)
        self.dropout = float(dropout)

        # IMF/decomp params
        self.K = int(K_imf)
        self.steps0 = int(steps0)
        self.grow = float(grow)
        self.temperature = float(temperature)

        # decomposition kind (set in _decompose)
        self.decomp_kind = "haar"  # or: "haar","dog","fft_dycos","fft_rect","fft_butter","ema","binom"
        # optional knobs:
        # self.dog_sig0, self.dog_ratio = 1.0, 1.6
        # self.fft_transition = 0.1
        # self.butter_order, self.butter_w0 = 4, None
        # self.ema_tau0, self.ema_grow = 8.0, 3.0
        # self.binom_k0, self.binom_kgrow = 3, 2
        # forecast head (root only uses it)
        self.pred_len = None if pred_len is None else int(pred_len)
        self.seq_len = int(seq_len)
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.SEBlock = SEBlock(mode="avg", K_IMP=2**total_depth*self.K)
        self.MCD = MCD(K_imf, kernel_size=(1, 3), soft_max=False)
        # self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
        # self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        elif self.depth!=0 and self.total_depth > self.depth:
            # router: either your linear W,b or an MLP on band stats
            # self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
            # self.band_feat = IMFMorphoFeatScalar(kernel_size=(1,3), soft_max=True, beta=20)
            # self.band_feat = IMFSharpFeatTiny()
            # self.mlp_score = BandSelectorMLP(F=6, hidden=selector_hidden, temperature=self.temperature)
            #self.mlp_score = BandSelectorMLP(F=C, input_dim=get_seq_len(seq_len, overlap, depth), hidden=selector_hidden, temperature=self.temperature)
            self.branch_select = nn.Sequential(
                nn.Linear(seq_len, 64),
                nn.BatchNorm2d(C, affine=False),
                nn.LeakyReLU(),
                nn.Linear(64, 2),
            )

            self.reconstruct_proj_left = nn.Sequential(
                nn.Linear(seq_len, self.hidden_size),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, seq_len),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU()
            )

            self.reconstruct_proj_right = nn.Sequential(
                nn.Linear(seq_len, self.hidden_size),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, seq_len),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU()
            )


            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, hidden_size=hidden_size, seq_len=seq_len,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, hidden_size=hidden_size, seq_len=seq_len,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden)
            self.mix = nn.Identity()
        else:
            self.forecast_proj1 = nn.ModuleList(
                [nn.Linear(self.seq_len, hidden_size)
                 for i in range(2**self.total_depth*self.K)]
            )
            self.activate = nn.LeakyReLU()
            self.forecast_proj2 = nn.ModuleList(
                [nn.Linear(hidden_size, self.seq_len)
                 for i in range(2**self.total_depth*self.K)]
            )
            # self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
            # self.band_feat = IMFMorphoFeatScalar(kernel_size=(1,3), soft_max=True, beta=20)
            # self.band_feat = IMFSharpFeatTiny()
            # self.mlp_score = BandSelectorMLP(F=6, hidden=selector_hidden, temperature=self.temperature)
            #self.mlp_score = BandSelectorMLP(F=C, input_dim=get_seq_len(seq_len, overlap, depth), hidden=selector_hidden, temperature=self.temperature)
            self.branch_select = nn.Sequential(
                nn.Linear(seq_len, 64),
                nn.BatchNorm2d(C, affine=False),
                nn.LeakyReLU(),
                nn.Linear(64, 2),
            )

            self.reconstruct_proj_left = nn.Sequential(
                nn.Linear(seq_len, self.hidden_size),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, seq_len),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU()
            )

            self.reconstruct_proj_right = nn.Sequential(
                nn.Linear(seq_len, self.hidden_size),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, seq_len),
                nn.BatchNorm1d(C, affine=False),
                nn.LeakyReLU()
            )
            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, hidden_size=hidden_size,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden,seq_len=seq_len)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, hidden_size=hidden_size,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden,seq_len=seq_len)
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



    # @torch.no_grad()
    def _decompose(self, x, levels=None):  # [B,C,L] -> [B,C,K,L]
        result = self.MCD(x)
        
        # K = self.K if levels is None else int(levels) + 1
        # kind = getattr(self, "decomp_kind", "diffuse")  # set this attr in __init__
        
        # if kind == "diffuse":
        #     result = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0, grow=self.grow, causal=self.causal)
        # elif kind == "haar":
        #     lv = (self.K - 1) if levels is None else int(levels)
        #     result = dwt_haar_bands_full(x, lv)
        # elif kind == "dog":
        #     result = dog_gauss_bands(x, K=self.K, sig0=getattr(self, "dog_sig0", 1.0),
        #                         ratio=getattr(self, "dog_ratio", 1.6), causal=self.causal)
        # elif kind == "ema":
        #     result = ema_ladder_bands(x, K=self.K,
        #                             tau0=getattr(self, "ema_tau0", 8.0),
        #                             grow=getattr(self, "ema_grow", 3.0))
        # elif kind == "binom":
        #     result = binomial_pyramid_bands(x, K=self.K,
        #                                 k0=getattr(self, "binom_k0", 3),
        #                                 kgrow=getattr(self, "binom_kgrow", 2))
        # elif kind == "fft_dycos":
        #     result = fft_dyadic_cosine_bands(x, K=self.K, transition=getattr(self, "fft_transition", 0.1))
        # elif kind == "fft_rect":
        #     result = fft_dyadic_rect_bands(x, K=self.K)
        # elif kind == "fft_butter":
        #     result = fft_butterworth_diff_bands(x, K=self.K, order=getattr(self, "butter_order", 4),
        #                                     w0=getattr(self, "butter_w0", None))
        # else:
        #     raise ValueError(f"unknown decomp_kind={kind}")
        
        return result

    # -------- short helpers --------
    def _sum_bands(self, imfs, w):            # [B,C,K,L] x [B,C,K] -> [B,C,L]
        return (imfs * w.unsqueeze(-1)).sum(dim=2)


    def set_current_epoch(self, epoch):
        """Set the current epoch for plotting purposes."""
        self._current_epoch = epoch

    def forward(self, x, node_id=1, mode="route"):  # mode ∈ {'route','reconstruct','forecast'}
        
        # ---- leaf behavior ----
        if self.depth == 0:
            # with torch.no_grad():
            imfs_leaf = self._decompose(x)          # [B,C,K,L]
            # y_leaf = imfs_leaf.sum(dim=2)               # [B,C,L] exact recon            #return self.leaf(x)
            # print('x shape:', x.shape, 'imfs_leaf shape:', imfs_leaf.shape, 'y_leaf shape:', y_leaf.shape)
            return imfs_leaf #self.leaf(x)
            #return #y_leaf

        # ---- internal node: decompose once, route each child by band-softmax ----
        # with torch.no_grad():
        imfs = self._decompose(x)                     # [B,C,K,L]
        #     # scores -> global softmax over K (one weight per band)
        #     # forward (before routing)
        # featsL = self.band_feat(imfs)   # [B,C,K,feat_ch]
        # # print('featsL shape:', featsL.shape, self.depth, 'node_id',node_id)
        # w = self.mlp_score(featsL)      # [B,C,K]
        # # print('w shape:', w.shape, 'imfs shape:', imfs.shape, self.depth, 'node_id',node_id)
        # wL =w[:,:,:,0]
        # wR =w[:,:,:,1]
        # print('wL:', wL[0,0,:], 'wR:', wR[0,0,:], self.depth, 'node_id',node_id)
        # band-weighted inputs per child
        select_feature = self.branch_select(imfs)  # (B, N, K, 2)
        # (B, N, K, 2) one_hot if hard = True
        hard_class = gumbel_softmax(select_feature, hard=False)
        imfs = imfs.permute(0, 1, 3, 2)  # (B, N, T, K)
        x_summed = torch.matmul(imfs, hard_class)  # (B, N, T, 2)
        xL = self.reconstruct_proj_left(
            x_summed[:, :, :, 0])  # (B, N, T) --> # (B, N, T)
        xR = self.reconstruct_proj_right(x_summed[:, :, :, 1])
        # xL = (imfs*wL.unsqueeze(-1)).sum(dim=2)               # [B,C,LL]
        # xR = (imfs*wR.unsqueeze(-1)).sum(dim=2)               # [B,C,LR]
        # recurse with same mode (route vs reconstruct differs only at leaves)
        imfsL = self.left(xL,   mode=mode)
        imfsR = self.right(xR, mode=mode)
        total_imf = torch.cat([imfsL, imfsR], dim=2)
        # stitch siblings
        # y = self._stitch(yL, yR, meta)
        # ---- forecast at root ----
        if mode == "forecast" and self.depth == self.total_depth:
            y=self.forecast(total_imf)
            return y  # [B,C,H]
        # elif self.depth == self.total_depth:
        #     return total_imf.sum(dim=2)
        else:
            return total_imf



    def forecast(self, total_imf):
        for i in range(2**self.total_depth*self.K):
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
        y_imf = self.SEBlock(y_imf)  # (B, N, K, T) --> (B, N, K, T)
        y = torch.sum(y_imf, 2)  # (B, N, T)
        # y = y +  x_cf
        y = self.forecast_fc(y)
        # y = y.unsqueeze(2) # (B, N, T) -->  (B, N, 1, T)

        return y  # (B, N, 1, T)


    # def forward(self, x, node_id=1, mode="route"):  # mode ∈ {'route','reconstruct','forecast'}
        
    #     # ---- leaf behavior ----
    #     if self.depth == 0:
    #         with torch.no_grad():
    #              imfs_leaf = self._decompose(x)          # [B,C,K,L]
    #         y_leaf = imfs_leaf.sum(dim=2)               # [B,C,L] exact recon            #return self.leaf(x)
    #         # print('x shape:', x.shape, 'imfs_leaf shape:', imfs_leaf.shape, 'y_leaf shape:', y_leaf.shape)
    #         return y_leaf #self.leaf(x)
    #         #return #y_leaf

    #     # ---- internal node: decompose once, route each child by band-softmax ----
    #     xL_raw, xR_raw, meta = self._split_with_overlap(x)

    #     with torch.no_grad():
    #         imfsL = self._decompose(xL_raw)                     # [B,C,K,L]
    #         imfsR = self._decompose(xR_raw)                     # [B,C,K,L]
    #         # scores -> global softmax over K (one weight per band)
    #         # forward (before routing)
    #         featsL = self.band_feat(imfsL)   # [B,C,K,feat_ch]
    #         featsR = self.band_feat(imfsR)
    #         wL = self.mlp_score(featsL)      # [B,C,K]
    #         wR = self.mlp_score(featsR)
    #     # print('wL:', wL[0,0,:], 'wR:', wR[0,0,:], self.depth, 'node_id',node_id)
    #     # band-weighted inputs per child
    #     xL = (imfsL*wL.unsqueeze(-1)).sum(dim=2)               # [B,C,LL]
    #     xR = (imfsR*wR.unsqueeze(-1)).sum(dim=2)               # [B,C,LR]
    #     # recurse with same mode (route vs reconstruct differs only at leaves)
    #     yL = self.left(xL,   mode=mode)
    #     yR = self.right(xR, mode=mode)
    #     # stitch siblings
    #     y = self._stitch(yL, yR, meta)
    #     # ---- forecast at root ----
    #     if mode == "forecast" and self.depth == self.total_depth:
    #         return self.forecast(torch.cat([imfsL * wL.unsqueeze(-1), imfsR * wR.unsqueeze(-1)],dim=2))               # [B,C,H]
    #     return self.mix(y)



    # def forward(self, x, node_id=1, mode="route", meta=None, side=None, global_step=0, y=None, stats=None):
    #     """
    #     Returns:
    #     if mode == 'forecast' and at root: [B,C,H]
    #     else: (y, bands_up)
    #         y:        [B,C,L_local]          (time-domain at this node)
    #         bands_up: [B,C,K_or_2K,L_parent] (bands already aligned to parent length)
    #     """

    #     # ---- leaf ----
    #     if self.depth == 0:
    #         # 1) decompose into K bands at the leaf
    #         with torch.no_grad():
    #             imfs_leaf = self._decompose(x)                         # [B,C,K,L_leaf]

    #         # Optional: Apply soft weights for adaptive importance
    #             feats = self.band_feat(imfs_leaf)                      # [B,C,K,F]
    #             w_leaf = self.mlp_score(feats)                         # [B,C,K], softmax across K
    #         selected_bands = imfs_leaf * w_leaf.unsqueeze(-1)      # [B,C,K,L_leaf]
    #         # Debug: Check channel dimensions before calling leaf
    #         x_leaf_input = self.sb(imfs_leaf, w_leaf)  # [B,C,L_leaf]
    #         y_leaf = self.leaf(x_leaf_input)  # [B,C,L_leaf]
    #         return y_leaf, selected_bands

    #     # ---- root (NO split here) ----
    #     # if self.depth == self.total_depth:
    #         # yL, bandsL = self.left(x, mode=mode, meta=None, side=None, global_step=global_step)  # [B,C,K,L]
    #         # yR, bandsR = self.right(x, mode=mode, meta=None, side=None,global_step=global_step)  # [B,C,K,L]
    #         # concatenate bands fed to forecaster: keep 2K
    #         # bands_root = torch.cat([bandsL, bandsR], dim=2)  # [B,C,2K,L]
    #         # ----------- PLOT EVERY 2 EPOCHS (first batch only, master rank only) -----------
    #         # Plot every 2 epochs to track training progress without too many files
    #         # current_epoch = getattr(self, '_current_epoch', 0)
    #         # if current_epoch % 2 == 0 and (not hasattr(self, '_last_plotted_epoch') or self._last_plotted_epoch != current_epoch):
    #         #     # Generate forecast to show band contributions
    #         #     with torch.no_grad():
    #         #         forecast_out = self.forecast(bands_root)  # [B,C,pred_len]
    #         #         per_band_forecast = self._get_per_band_forecast(bands_root)  # [B,C,2K,pred_len]
                
    #         #     # Extract original future sequence for comparison
    #         #     original_future = None
    #         #     if y is not None:
    #         #         pred_len = forecast_out.shape[-1]  # Get prediction length
    #         #         original_future = y[:, :, -pred_len:]  # [B,C,pred_len] - last pred_len values of target
                
    #         #     # Plot root with reconstruction AND forecasting
    #         #     save_bands_plot_with_forecast(
    #         #             bands=bands_root, x_ref=x, forecast_out=forecast_out, 
    #         #             per_band_forecast=per_band_forecast, w=None, meta=None,
    #         #                 side_tag="root", tag=f"epoch{current_epoch}_root_d{self.depth}",
    #         #                 b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats, save_dir=self.save_dir
    #         #         )
                
    #         #     # Plot left child bands with their forecast contributions
    #         #     save_bands_plot_with_forecast(
    #         #             bands=bandsL, x_ref=xL, forecast_out=forecast_out, 
    #         #             per_band_forecast=per_band_forecast[:, :, :self.K, :], w=w, meta=None,
    #         #             side_tag="left_child", tag=f"epoch{current_epoch}_left_d{self.depth-1}",
    #         #             b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats, save_dir=self.save_dir
    #         #         )
                
    #         #     # Plot right child bands with their forecast contributions
    #         #     save_bands_plot_with_forecast(
    #         #             bands=bandsR, x_ref=xR, forecast_out=forecast_out, 
    #         #             per_band_forecast=per_band_forecast[:, :, self.K:, :], w=1.0-w, meta=None,
    #         #             side_tag="right_child", tag=f"epoch{current_epoch}_right_d{self.depth-1}",
    #         #             b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats, save_dir=self.save_dir
    #         #         )
                
    #         #     self._last_plotted_epoch = current_epoch
    #         # ----------------------------------------------------------------------

    #         # if mode == "forecast":
    #         #     return self.forecast(bands_root), None

    #         # # For root node, we don't need to stitch since we're not splitting
    #         # y = (yL + yR) * 0.5
    #         # return y, bands_root

    #     # ---- internal (non-root, non-leaf) ----
    #     xL_raw, xR_raw, meta_here = self._split_with_overlap(x)
    #     with torch.no_grad():
    #         imfsL = self._decompose(xL_raw).detach()  # [B,C,K,LL]
    #         imfsR = self._decompose(xR_raw).detach()  # [B,C,K,LR]
    #         # featsL = self.band_feat(imfsL)
    #         print('imfsL.shape',imfsL.shape,  self.depth,  self.total_depth)
    #         print('imfsR.shape',imfsR.shape,  self.depth,  self.total_depth)
    #         wL = self.mlp_score(imfsL)  # [B,C,K]
    #         # featsR = self.band_feat(imfsR)
    #         wR = self.mlp_score(imfsR)  # [B,C,K]

    #         xL = self.sb(imfsL, wL)  # [B,C,LL]
    #         xR = self.sb(imfsR, wR)  # [B,C,LR]

    #     yL, bandsL = self.left (xL, mode=mode, meta=meta_here, side="L", global_step=global_step)  # [B,C,K,L_here]
    #     yR, bandsR = self.right(xR, mode=mode, meta=meta_here, side="R", global_step=global_step)  # [B,C,K,L_here]

    #     y = self._stitch(yL, yR, meta_here)
    #     bands_here = torch.cat([bandsL, bandsR], dim=2)  # [B,C,2K,L_here]
    #     if mode == "forecast" and self.depth == self.total_depth:
    #         return self.forecast(bands_here)               # [B,C,H]
    #     return self.mix(y), bands_here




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



class BandSelectorMLP(nn.Module):
    def __init__(self, F, hidden=336, temperature=0.7):
        super().__init__()
        self.temperature = temperature
        #self.net = nn.Sequential(nn.Linear(F, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.net = nn.Sequential(
            nn.Linear(F, hidden),
            # nn.BatchNorm2d(F, affine=False),
            nn.LeakyReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, feats):                    # [B,C,K,F] -> [B,C,K] (softmax over K)
        B,C,K,F = feats.shape
        # print('feats shape:', feats.shape)
        logits = self.net(feats.view(B*C*K, F)).view(B, C, K,2)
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
    def __init__(self, feat_ch=32, k=5):
        super().__init__()
        self.feat_ch = int(feat_ch)
        self.net = nn.Sequential(
            nn.Conv1d(1, self.feat_ch, k, padding=k//2, bias=False), nn.SiLU(),
            nn.Conv1d(self.feat_ch, self.feat_ch, 1, bias=False),     nn.SiLU(),
            nn.AdaptiveAvgPool1d(1)
        )
    def forward(self, imfs):                     # [B,C,K,L] -> [B,C,K,feat_ch]
        B,C,K,L = imfs.shape
        imfs = torch.nan_to_num(imfs)
        z = imfs.reshape(B*C*K, 1, L)
        # print('z.shape',z.shape)
        # print('B,C,K,L',B,C,K,L)
        f = self.net(z)
        f = torch.nan_to_num(f)
        f = f.squeeze(-1).view(B, C, K, self.feat_ch)
        return f

class IMFSharpFeatTiny(nn.Module):
    """
    imfs: [B,C,K,L] -> [B,C,K,F] with very small F (default 6).
    Sharp but cheap band descriptors (no convs, no params).
    """
    def __init__(self, eps: float = 1e-6, use_no_grad: bool = True):
        super().__init__()
        self.eps = eps
        self.use_no_grad = use_no_grad

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        # imfs: [B,C,K,L]
        ctx = torch.no_grad() if self.use_no_grad else torch.enable_grad()
        with ctx:
            # 1) amplitude & spread
            mean  = imfs.mean(dim=-1)                        # [B,C,K]
            std   = imfs.std(dim=-1, unbiased=False)         # [B,C,K]
            amax  = imfs.abs().amax(dim=-1)                  # [B,C,K]

            # 2) “sharpness” via finite differences
            d1    = torch.diff(imfs, dim=-1)                 # [B,C,K,L-1]
            d2    = torch.diff(d1,  dim=-1)                  # [B,C,K,L-2]
            rough = d1.abs().mean(dim=-1)                    # [B,C,K]
            bend  = d2.abs().mean(dim=-1)                    # [B,C,K]

            # 3) burstiness / contrast (dimensionless)
            burst = amax / (std + self.eps)                  # [B,C,K]

            feats = torch.stack([mean, std, amax, rough, bend, burst], dim=-1)  # [B,C,K,6]
            # (Optional) light normalization for numerical stability:
            feats = torch.nan_to_num(feats, nan=0.0, posinf=1e4, neginf=-1e4)
        return feats

