import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def decomp_haar(x, levels=None):
    return dwt_haar_bands_full(x, levels)                       # [B,C,levels+1,L]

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



class BandSelectorMLP(nn.Module):
    def __init__(self, F, input_dim, hidden=32, temperature=0.7):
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
        logits = self.net(feats.view(B*C*K, F)).view(B, C, K)
        return torch.softmax(logits / self.temperature, dim=2)





# --------- tiny, fast diffusion head (per leaf) ----------
class LeafDiffusionHead(nn.Module):
    """
    Predicts epsilon on noisy future y_t given local context x_ctx and discrete step t.
    - x_ctx: [B,C,L_leaf]
    - y_true: [B,C,H]
    """
    def __init__(self, C, pred_len, hidden=64, T=4, sigma_min=0.05, sigma_max=0.5, schedule="linear"):
        super().__init__()
        self.C, self.H, self.T = C, int(pred_len), int(T)
        self.sigma_min, self.sigma_max = float(sigma_min), float(sigma_max)
        self.schedule = schedule

        self.ctx_enc = nn.Sequential(                    # [B,C,L] -> [B,C,1]
            nn.Conv1d(C, C, 3, padding=1, groups=C, bias=False), nn.SiLU(),
            nn.Conv1d(C, C, 1, bias=False), nn.SiLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.t_mlp  = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.merge  = nn.Sequential(                     # [B,2C+1,H] -> [B,C,H]
            nn.Conv1d(2*C+1, 2*C+1, 3, padding=1, groups=2*C+1, bias=False),
            nn.SiLU(), nn.Conv1d(2*C+1, C, 1, bias=True)
        )

    def _sigma_t(self, t_idx, mult=1.0):
        # t_idx: [B,1,1] int in [0..T-1]
        if self.T <= 1: frac = torch.ones_like(t_idx, dtype=torch.float32)
        else:           frac = t_idx.to(torch.float32)/(self.T-1)
        if self.schedule == "cosine":
            frac = 0.5 - 0.5*torch.cos(frac*math.pi)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * frac
        return sigma * mult

    def _eps_hat(self, x_ctx, y_noisy, t_idx):
        B, C, H = y_noisy.shape
        ctx = self.ctx_enc(x_ctx).expand(B, C, H)                  # [B,C,H]
        t  = self.t_mlp(t_idx.to(x_ctx.dtype)).unsqueeze(-1).expand(B, 1, H)  # [B,1,H]
        u  = torch.cat([y_noisy, ctx, t], dim=1)                   # [B,2C+1,H]
        return self.merge(u)                                       # [B,C,H]

    def losses(self, x_ctx, y_true, node_sigma_mult=1.0):
        """Returns (eps_mse, x0_mse, aux)."""
        B = x_ctx.size(0)
        t = torch.randint(0, max(self.T,1), (B,1,1), device=x_ctx.device)
        sigma = self._sigma_t(t, node_sigma_mult)
        z     = torch.randn_like(y_true)
        y_t   = y_true + sigma * z

        eps = self._eps_hat(x_ctx, y_t, t)
        eps_mse = F.mse_loss(eps, z)

        x0_hat  = y_t - sigma * eps
        x0_mse  = F.mse_loss(x0_hat, y_true)
        return eps_mse, x0_mse, {"t": t.float().mean().item(), "sigma": sigma.mean().item()}

    @torch.no_grad()
    def sample(self, x_ctx, node_sigma_mult=1.0):
        """Fast DDIM-like deterministic sampler."""
        B, C, H = x_ctx.size(0), x_ctx.size(1), self.H
        if self.T <= 1:
            t = torch.zeros((B,1,1), device=x_ctx.device, dtype=torch.long)
            sigma = self._sigma_t(t, node_sigma_mult)
            y = torch.randn(B, C, H, device=x_ctx.device) * sigma
            eps = self._eps_hat(x_ctx, y, t)
            return y - sigma * eps

        y = torch.randn(B, C, H, device=x_ctx.device) * self._sigma_t(torch.full((B,1,1), self.T-1, device=x_ctx.device), node_sigma_mult)
        for s in range(self.T-1, -1, -1):
            t = torch.full((B,1,1), s, device=x_ctx.device, dtype=torch.long)
            sigma = self._sigma_t(t, node_sigma_mult)
            eps   = self._eps_hat(x_ctx, y, t)
            x0    = y - sigma * eps
            if s > 0:
                sigma_prev = self._sigma_t(torch.full_like(t, s-1), node_sigma_mult)
                y = x0 + sigma_prev * eps
            else:
                y = x0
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


# ------------------ TimeTree (concise, with diffusion) ------------------
class TimeTree(nn.Module):
    """
    Same routing/reconstruction; adds:
      - per-leaf diffusion head
      - diffusion_losses(x, y_future): sum of leaf eps/x0 losses under current routing
      - forecast mode: aggregates leaf diffusion samples
    Expects your existing IMFTimeFeat, BandSelectorMLP, TreeConvLeaf and decompose backends to be present.
    """
    def __init__(self, C, total_depth, depth, leaf_factory,
                 overlap=8, causal=False, K_imf=6,
                 seq_len=336, pred_len=None, selector_hidden=32,
                 temperature=0.7, decomp_kind="fft_dycos"):
        super().__init__()
        self.C, self.depth, self.total_depth = C, int(depth), int(total_depth)
        self.overlap, self.causal, self.K = int(overlap), bool(causal), int(K_imf)
        self.seq_len = int(seq_len)
        self.pred_len = None if pred_len is None else int(pred_len)
        self.temperature = float(temperature)
        self.decomp_kind = decomp_kind

        # leaf noise schedule over left..right
        self.noise_min_mult, self.noise_max_mult = 0.75, 1.25

        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.leaf_diff = None if self.pred_len is None else LeafDiffusionHead(
                C=C, pred_len=self.pred_len, hidden=64, T=4,
                sigma_min=0.05, sigma_max=0.5, schedule="linear"
            )
            self.left = self.right = None
        else:
            self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
            self.mlp_score = BandSelectorMLP(F=C, input_dim=(self.seq_len//2 + overlap), hidden=selector_hidden, temperature=self.temperature)
            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory, overlap, causal, K_imf,
                                  seq_len, pred_len, selector_hidden, temperature, decomp_kind)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory, overlap, causal, K_imf,
                                  seq_len, pred_len, selector_hidden, temperature, decomp_kind)

    # ---------- core utilities ----------
    def _split_with_overlap(self, x):
        B, C, L = x.shape
        mid = L // 2
        ov  = min(self.overlap, mid, L-mid)
        return x[..., :mid+ov], x[..., mid-ov:], (0, mid+ov, mid-ov, L)

    def _stitch(self, yL, yR, meta):
        _, l1, r0, L = meta
        y = yL.new_zeros(yL.size(0), yL.size(1), L)
        if r0 > 0:               y[..., :r0] = yL[..., :r0]
        if L - l1 > 0:           y[..., l1:] = yR[..., (l1 - r0):]
        len_ov = l1 - r0
        if len_ov > 0:
            t  = torch.linspace(0, 1, steps=len_ov, device=y.device).view(1,1,len_ov)
            y[..., r0:l1] = yL[..., r0:l1]*(1-t) + yR[..., :len_ov]*t
        return y

    def _leaf_index_and_count(self, node_id: int):
        D = int(self.total_depth)
        first = 1 << D; last = (1 << (D+1)) - 1
        idx = node_id - first; n = (last - first + 1)
        return idx, n

    def _leaf_noise_mult(self, node_id: int):
        idx, n = self._leaf_index_and_count(node_id)
        frac = 0.0 if n==1 else (idx/(n-1))
        return self.noise_max_mult*(1-frac) + self.noise_min_mult*frac

    @torch.no_grad()
    def _decompose(self, x, levels=None):          # [B,C,L] -> [B,C,K,L]
        # NaN检测和修复
        if not torch.isfinite(x).all():
            print(f"[_decompose] Input contains NaN/Inf, cleaning...")
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        lv = self.K if levels is None else int(levels)
        kind = self.decomp_kind
        if kind == "diffuse":
            result = diffuse_multiscale_plus(x, K=self.K, steps0=1, grow=2, causal=self.causal)
        elif kind == "haar":
            result = dwt_haar_bands_full(x, self.K-1)
        elif kind == "dog":
            result = dog_gauss_bands(x, K=self.K, sig0=1.0, ratio=1.6, causal=self.causal)
        elif kind == "ema":
            result = ema_ladder_bands(x, K=self.K, tau0=8.0, grow=3.0)
        elif kind == "binom":
            result = binomial_pyramid_bands(x, K=self.K, k0=3, kgrow=2)
        elif kind == "fft_dycos":
            result = fft_dyadic_cosine_bands(x, K=self.K, transition=0.1)
        elif kind == "fft_rect":
            result = fft_dyadic_rect_bands(x, K=self.K)
        elif kind == "fft_butter":
            result = fft_butterworth_diff_bands(x, K=self.K, order=4, w0=None)
        else:
            raise ValueError(f"unknown decomp_kind={kind}")
        
        # 检查分解结果并修复NaN
        if not torch.isfinite(result).all():
            print(f"[_decompose] Output contains NaN/Inf, cleaning...")
            result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        return result

    # ---------- forward ----------
    def forward(self, x, node_id=1, mode="reconstruct"):  # mode ∈ {'reconstruct','forecast'}
        if self.depth == 0:
            with torch.no_grad():
                bands = self._decompose(x)               # [B,C,K,L]
            y = self.leaf(bands.sum(dim=2))              # residual leaf conv
            if mode == "forecast":
                assert self.leaf_diff is not None, "pred_len not set for diffusion forecast."
                mult = self._leaf_noise_mult(node_id)
                return self.leaf_diff.sample(x, node_sigma_mult=mult)  # [B,C,H]
            return y

        # internal: decompose + gate -> route
        xL_raw, xR_raw, meta = self._split_with_overlap(x)
        with torch.no_grad():
            imfsL = self._decompose(xL_raw)                  # [B,C,K,L]
            imfsR = self._decompose(xR_raw)
            wL = self.mlp_score(self.band_feat(imfsL))       # [B,C,K]
            wR = self.mlp_score(self.band_feat(imfsR))
            xL = (imfsL * wL.unsqueeze(-1)).sum(dim=2)       # [B,C,LL]
            xR = (imfsR * wR.unsqueeze(-1)).sum(dim=2)       # [B,C,LR]

        if mode == "forecast":
            yL = self.left (xL, node_id*2,     mode="forecast")  # [B,C,H]
            yR = self.right(xR, node_id*2 + 1, mode="forecast")
            return 0.5*(yL + yR)

        yL = self.left (xL, mode="reconstruct")
        yR = self.right(xR, mode="reconstruct")
        return self._stitch(yL, yR, meta)

    # ---------- training losses ----------
    def diffusion_losses(self, x_ctx, y_future, node_id=1):
        """
        Sum leaf diffusion losses under current routing.
        Returns dict with 'diff_eps' and 'diff_x0' scalars.
        """
        if self.depth == 0:
            assert self.leaf_diff is not None, "pred_len not set."
            mult = self._leaf_noise_mult(node_id)
            eps_mse, x0_mse, _ = self.leaf_diff.losses(x_ctx, y_future, node_sigma_mult=mult)
            return {"diff_eps": eps_mse, "diff_x0": x0_mse}

        # route once, then recurse
        xL_raw, xR_raw, _ = self._split_with_overlap(x_ctx)
        with torch.no_grad():
            imfsL = self._decompose(xL_raw)
            imfsR = self._decompose(xR_raw)
            wL = self.mlp_score(self.band_feat(imfsL))
            wR = self.mlp_score(self.band_feat(imfsR))
            xL = (imfsL * wL.unsqueeze(-1)).sum(dim=2)
            xR = (imfsR * wR.unsqueeze(-1)).sum(dim=2)

        a = self.left.diffusion_losses (xL, y_future, node_id=node_id*2)
        b = self.right.diffusion_losses(xR, y_future, node_id=node_id*2+1)
        return {"diff_eps": a["diff_eps"]+b["diff_eps"], "diff_x0": a["diff_x0"]+b["diff_x0"]}

    def loss_bundle(self, x_full, y_future, lam_rec=1.0, lam_diff=1.0, lam_x0=0.0):
        """
        x_full:   [B,C,L]   (context)
        y_future: [B,C,H]   (target)
        Returns {'rec','diff_eps','diff_x0','total'}.
        """
        # reconstruction (deterministic)
        x_rec = self(x_full, mode="reconstruct")
        L_rec = F.mse_loss(x_rec, x_full)

        # diffusion (stochastic training objective)
        d = self.diffusion_losses(x_full, y_future)
        total = lam_rec*L_rec + lam_diff*d["diff_eps"] + lam_x0*d["diff_x0"]
        return {"rec": L_rec, "diff_eps": d["diff_eps"], "diff_x0": d["diff_x0"], "total": total}



class SeriesNorm(nn.Module):
    """Per (B,C) z-norm over time; invert after forecast."""
    def __init__(self, eps=1e-5): super().__init__(); self.eps = eps
    def forward(self, x):  # x: [B,C,L]
        mu = x.mean(-1, keepdim=True); sig = x.std(-1, keepdim=True).clamp_min(self.eps)
        return (x - mu) / sig, (mu, sig)
    def invert(self, y, stats):  # y: [B,C,H]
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
                 leaf_kernel=7,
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

        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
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
        x_c = x.transpose(1, 2).contiguous()   # [B,C,L]

        if self.norm:
            # normalize per (B,C) over time
            x_in, stats = self.norm(x_c)
        else:
            x_in, stats = x_c, None

        out = self.tree(x_in, mode=mode)       # forecast: [B,C,H], else: [B,C,L]

        if mode == "forecast":
            if self.norm:                      # invert to original scale
                out = self.norm.invert(out, stats)   # [B,C,H]
            return out.transpose(1, 2).contiguous()  # [B,H,C]

        # route/reconstruct: residual in normalized space, then invert
        out = out + x_in                       # [B,C,L]
        if self.norm:
            out = self.norm.invert(out, stats) # back to original scale
        return out.transpose(1, 2).contiguous()      # [B,L,C]