import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import csv

# --- minimal plotting util ---
import os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.distributed as dist



def _is_master():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

def _mkdir_once(path):
    if _is_master():
        os.makedirs(path, exist_ok=True)



def _to_np(x):
    # x: torch tensor on any device -> np
    return x.detach().float().cpu().numpy()

# --------- NaN diagnostics (lightweight, capped prints) ---------
# _NAN_DIAG_COUNT = {}
# def _nan_diag(t: torch.Tensor, name: str, max_prints: int = 5):
#     key = name
#     cnt = _NAN_DIAG_COUNT.get(key, 0)
#     tf = t.detach()
#     has_nan = torch.isnan(tf).any().item()
#     has_inf = torch.isinf(tf).any().item()
#     fin = torch.isfinite(tf)
#     if fin.any():
#         ts = tf[fin]
#         tmin = float(ts.min().item()); tmax = float(ts.max().item()); tmean = float(ts.mean().item())
#     else:
#         tmin = tmax = tmean = float('nan')
#     if (has_nan or has_inf) and cnt < max_prints:
#         print(f"[NaNDiag][backbone] {name}: nan={has_nan} inf={has_inf} min={tmin:.4g} max={tmax:.4g} mean={tmean:.4g} shape={tuple(t.shape)}")
#         _NAN_DIAG_COUNT[key] = cnt + 1

 

def save_bands_plot_with_forecast(bands, x_ref=None,y=None, forecast_out=None, per_band_forecast=None, w=None, meta=None, 
                                 side_tag="root", tag="", b_idx=0, c_idx=0, max_points=1200, cmap="viridis", 
                                 original_future=None, stats=None,save_dir=None):
    """
    Enhanced plotting function that shows both reconstruction AND forecasting with band contributions.
    
    bands:   [B,C,K,Lp]  (aligned at this node's parent length if internal; at root Lp=L)
    x_ref:   [B,C,Lp] or [B,C,L_local] (optional, to overlay recon vs original)
    forecast_out: [B,C,pred_len] (optional, final forecast output)
    per_band_forecast: [B,C,K,pred_len] (optional, per-band forecast contributions)
    w:       [B,C,K] (optional weights used to mix)
    meta:    tuple or None (we only use it to annotate overlap region)
    side_tag:"root","L","R" — for filename clarity
    tag:     extra label (e.g., f"d{depth}_node{node_id}")
    """
    if not _is_master():
        return
    _mkdir_once(save_dir)

    B, C, K, Lp = bands.shape
    b = min(b_idx, B-1); c = min(c_idx, C-1)

    BcK = _to_np(bands[b, c])         # [K,Lp]
    recon = BcK.sum(0)                # [Lp]
    
    # Convert weights to numpy
    w_np = None
    if w is not None:
        w_np = _to_np(w[b, c])        # [K]
    
    # Convert forecast data to numpy (optionally invert to original scale if stats provided)
    forecast_np = _to_np(forecast_out[b, c])  # [pred_len]
    if stats is not None:
        mu, sig = stats
        mu_np = _to_np(mu[b, c])  # [1]
        sig_np = _to_np(sig[b, c])  # [1]
        # Invert forecast to original scale: y = y*sig + mu
        forecast_np = forecast_np * float(sig_np.squeeze()) + float(mu_np.squeeze())
    per_band_forecast_np = _to_np(per_band_forecast[b, c])  # [K,pred_len]

    # Create figure with focused subplots for band analysis
    fig = plt.figure(figsize=(28, 20))
    
    # Calculate grid layout: individual bands + weights + forecast
    n_cols = min(6, K)  # Max 6 columns for individual bands
    n_rows = (K + n_cols - 1) // n_cols  # Ceiling division
    
    # Create grid with proper 3-row layout
    gs = fig.add_gridspec(n_rows + 1, n_cols, 
                         height_ratios=[1] * n_rows + [1.5], 
                         hspace=0.6, wspace=0.4)

    # Individual Band Plots - Each band gets its own subplot
    colors = plt.cm.tab10(np.linspace(0, 1, K))
    band_strengths = np.abs(BcK).mean(axis=1)  # [K] - mean absolute strength per band
    
    for k in range(K):
        row = k // n_cols
        col = k % n_cols
        ax_band = fig.add_subplot(gs[row, col])
        
        # Plot individual band
        ax_band.plot(BcK[k], color=colors[k], linewidth=2, alpha=0.8)
        ax_band.set_title(f'Band {k}\nStrength: {band_strengths[k]:.3f}', fontsize=11, fontweight='bold', pad=10)
        ax_band.set_xlabel('Time Steps', fontsize=9)
        ax_band.set_ylabel('Value', fontsize=9)
        ax_band.grid(alpha=0.3)
        ax_band.tick_params(labelsize=8)
        
        # Add band characteristics with better positioning
        band_std = np.std(BcK[k])
        band_range = np.max(BcK[k]) - np.min(BcK[k])
        ax_band.text(0.02, 0.95, f'Std: {band_std:.3f}\nRange: {band_range:.3f}', 
                    transform=ax_band.transAxes, verticalalignment='top', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, pad=0.3))

    # Band Selection Weights (as last subplot in bands grid)
    if w_np is not None:
        # Find the last available position in the bands grid
        last_band_pos = K
        last_row = last_band_pos // n_cols
        last_col = last_band_pos % n_cols
        
        # If we need to wrap to next row, use the last row
        if last_row >= n_rows:
            last_row = n_rows - 1
            last_col = n_cols - 1
        
        axw = fig.add_subplot(gs[last_row, last_col])
        num_weight_bands = min(K, len(w_np))
        weight_colors = ['red' if w > 0.5 else 'blue' for w in w_np[:num_weight_bands]]
        bars = axw.bar(np.arange(num_weight_bands), w_np[:num_weight_bands], width=0.7, color=weight_colors, alpha=0.8)
        axw.set_title(f'Band Weights\n({side_tag})', fontsize=10, fontweight='bold', pad=8)
        axw.set_xticks(np.arange(num_weight_bands))
        axw.set_xlabel('Band Index', fontsize=8)
        axw.set_ylabel('Weight', fontsize=8)
        axw.grid(alpha=0.2)
        axw.tick_params(labelsize=7)
        
        # Add weight values with better positioning
        for i, (bar, w) in enumerate(zip(bars, w_np[:num_weight_bands])):
            axw.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{w:.2f}', ha='center', va='bottom', fontsize=7, fontweight='bold')


    # Third row: Reconstruction and Forecasting Results (if available)
    if forecast_np is not None and per_band_forecast_np is not None:
        # Create three subplots spanning the full width of the bands grid
        # Calculate proper column spans to ensure we use the full width
        col_span = max(1, n_cols // 3)  # Ensure at least 1 column per subplot
        
        # First subplot: Combined Reconstruction (spans first portion)
        ax_recon = fig.add_subplot(gs[n_rows, :col_span])
        ax_recon.plot(recon, 'k-', linewidth=2, label='Combined Reconstruction', alpha=0.9)
        if x_ref is not None:
            x_ref_np = _to_np(x_ref[b, c])
            ax_recon.plot(x_ref_np, 'r--', linewidth=1.5, label='Original Signal', alpha=0.8)
        ax_recon.set_title(f'Reconstruction\n({side_tag} node)', fontsize=12, fontweight='bold', pad=10)
        ax_recon.set_xlabel('Time Steps', fontsize=10)
        ax_recon.set_ylabel('Signal Value', fontsize=10)
        ax_recon.legend(fontsize=9, loc='upper right')
        ax_recon.grid(alpha=0.2)
        ax_recon.tick_params(labelsize=9)
        
        # Second subplot: Individual band contributions (spans middle portion)
        ax_bands = fig.add_subplot(gs[n_rows, col_span:2*col_span])
        
        # per_band_forecast_np shape: [K, pred_len] - each band's forecast over future time
        # forecast_np shape: [pred_len] - total forecast over future time
        num_forecast_bands = per_band_forecast_np.shape[0]  # Number of bands
        pred_len = per_band_forecast_np.shape[1]  # Prediction length
        forecast_colors = plt.cm.tab10(np.linspace(0, 1, num_forecast_bands))
        
        # Create future time axis
        future_time = np.arange(pred_len)
        
        # Plot individual band forecast contributions
        for k in range(num_forecast_bands):
            ax_bands.plot(future_time, per_band_forecast_np[k], color=forecast_colors[k], 
                         linewidth=1.5, alpha=0.7, label=f'Band {k}')
        
        ax_bands.set_title(f'Individual Band Forecasts - Next {pred_len} Steps', 
                          fontsize=12, fontweight='bold', pad=10)
        ax_bands.set_xlabel('Future Time Steps', fontsize=10)
        ax_bands.set_ylabel('Forecast Value', fontsize=10)
        ax_bands.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        ax_bands.grid(alpha=0.2)
        ax_bands.tick_params(labelsize=9)
        
        # Third subplot: Total forecast vs Original (spans remaining width)
        ax_total = fig.add_subplot(gs[n_rows, 2*col_span:])
        
        # Plot total forecast
        ax_total.plot(future_time, forecast_np, 'k-', linewidth=3, label='Model Forecast', alpha=0.9)
        
        # Plot baseline forecast for comparison (last value repeat)
        if x_ref is not None:
            x_ref_np = _to_np(x_ref[b, c])  # [Lp]
            baseline_forecast = y  # keep as requested
            # Convert baseline to NumPy [pred_len]
            if isinstance(baseline_forecast, torch.Tensor):
                bf = baseline_forecast[b, c] if baseline_forecast.dim() >= 3 else baseline_forecast
                bf_np = _to_np(bf)
            elif isinstance(baseline_forecast, np.ndarray):
                bf_np = baseline_forecast
            else:
                bf_np = np.asarray(baseline_forecast)

            # Ensure 1D and match prediction length
            pred_len = forecast_np.shape[0]
            bf_np = bf_np.reshape(-1)
            if bf_np.shape[0] != pred_len:
                if bf_np.shape[0] > pred_len:
                    bf_np = bf_np[-pred_len:]
                else:
                    bf_np = np.pad(bf_np, (0, pred_len - bf_np.shape[0]), mode='edge')

            ax_total.plot(future_time, bf_np, 'r--', linewidth=2, label='Baseline', alpha=0.8)
            
            # Calculate forecast vs baseline comparison (use NumPy baseline)
            forecast_vs_baseline_mse = np.mean((forecast_np - bf_np) ** 2)
            forecast_vs_baseline_mae = np.mean(np.abs(forecast_np - bf_np))
            ax_total.text(0.02, 0.98, f'vs Baseline:\nMSE: {forecast_vs_baseline_mse:.4f}\nMAE: {forecast_vs_baseline_mae:.4f}', 
                         transform=ax_total.transAxes, verticalalignment='top', fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Plot original future sequence for comparison (if available)
        if original_future is not None:
            original_future_np = _to_np(original_future[b, c])  # [pred_len]
            ax_total.plot(future_time, original_future_np, 'g-', linewidth=2, 
                         label='Ground Truth Future', alpha=0.8)
            
            # Calculate forecast vs ground truth comparison
            forecast_vs_gt_mse = np.mean((forecast_np - original_future_np) ** 2)
            forecast_vs_gt_mae = np.mean(np.abs(forecast_np - original_future_np))
            ax_total.text(0.02, 0.85, f'vs Ground Truth:\nMSE: {forecast_vs_gt_mse:.4f}\nMAE: {forecast_vs_gt_mae:.4f}', 
                         transform=ax_total.transAxes, verticalalignment='top', fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax_total.set_title(f'Model Forecast vs Baseline - Next {pred_len} Steps', 
                          fontsize=12, fontweight='bold', pad=10)
        ax_total.set_xlabel('Future Time Steps', fontsize=10)
        ax_total.set_ylabel('Forecast Value', fontsize=10)
        ax_total.legend(fontsize=9)
        ax_total.grid(alpha=0.2)
        ax_total.tick_params(labelsize=9)
        
        # Add forecast quality metrics
        forecast_variance = np.var(forecast_np)
        forecast_range = np.max(forecast_np) - np.min(forecast_np)
        forecast_trend = np.polyfit(np.arange(len(forecast_np)), forecast_np, 1)[0]
        
        quality_text = f'Quality: Var={forecast_variance:.3f}, Range={forecast_range:.3f}, Trend={forecast_trend:.3f}'
        ax_total.text(0.5, 0.95, quality_text, transform=ax_total.transAxes, 
                     ha='center', fontsize=8, fontweight='bold', color='blue',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    # Add overall title
    fig.suptitle(f'Band Analysis - {side_tag.upper()} Node - {tag}', fontsize=16, fontweight='bold')

    # Save the plot
    out_path = f"{save_dir}/{side_tag}_{tag}_{side_tag}_B{b}_C{c}_K{K}_L{Lp}.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[bands] Enhanced forecast plot saved: {out_path}")




def plot_bands_time(x_node, imfs, w=None, y_equal=None, y_weighted=None, y_path=None, title="Bands (time)"):
    """
    x_node:     [L]
    imfs:       [K,L]
    w:          [K] or None
    y_equal:    [L] or None
    y_weighted: [L] or None
    y_path:     [L] or None
    """
    x = x_node.detach().cpu().numpy()
    bands = imfs.detach().cpu().numpy()        # [K,L]
    K, L = bands.shape

    fig, axes = plt.subplots(K+1, 1, figsize=(12, 1.5*(K+1)), sharex=True)
    fig.suptitle(title)

    for k in range(K):
        axes[k].plot(bands[k], linewidth=0.9)
        axes[k].set_ylabel(f"band {k}")
        if w is not None:
            axes[k].text(0.99, 0.7, f"w={float(w[k]):.3f}", transform=axes[k].transAxes, ha="right")

    axes[K].plot(x, label="x", linewidth=1.2)
    if y_equal is not None:    axes[K].plot(y_equal.detach().cpu().numpy(),    '--', label="sum(bands)")
    if y_weighted is not None: axes[K].plot(y_weighted.detach().cpu().numpy(), '--', label="sum(w*bands)")
    if y_path is not None:     axes[K].plot(y_path.detach().cpu().numpy(),     ':', label="path output")
    axes[K].legend(loc="upper right")
    axes[K].set_xlabel("time")
    plt.tight_layout()
    plt.show()


def plot_energy_and_weights(imfs, w=None, title="Energy & Weights"):
    bands = imfs.detach()                               # [K,L]
    energy = (bands**2).mean(dim=-1).cpu().numpy()      # [K]
    K = energy.shape[0]

    fig, ax = plt.subplots(1, 1, figsize=(8, 3))
    ax.bar(np.arange(K), energy, alpha=0.6, label="band energy")
    if w is not None:
        ax.plot(np.arange(K), w.detach().cpu().numpy(), marker='o', label="router weight")
    ax.set_title(title)
    ax.set_xlabel("band id")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_fft_bands(imfs, fs=1.0, max_k=8, title="Band spectra"):
    """
    imfs: [K,L]
    fs:   sampling rate (1.0 if unknown)
    max_k: number of bands to show
    """
    K, L = imfs.shape
    kk = min(K, max_k)
    freqs = torch.fft.rfftfreq(L, d=1.0/fs).cpu().numpy()

    fig, axes = plt.subplots(kk, 1, figsize=(10, 1.7*kk), sharex=True)
    if kk == 1: axes = [axes]
    for i in range(kk):
        band = imfs[i]
        spec = torch.fft.rfft(band).abs().cpu().numpy()
        axes[i].plot(freqs, spec, linewidth=0.9)
        axes[i].set_ylabel(f"K={i}")
    axes[-1].set_xlabel("frequency (Hz)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

def recon_checks(x_node, imfs, w=None, y_path=None):
    x   = x_node
    y0  = imfs.sum(dim=0)                             # equal-sum recon
    msg = {}
    msg["rmse_equal"] = float((y0 - x).pow(2).mean().sqrt())

    if w is not None:
        y_w = (imfs * w.unsqueeze(-1)).sum(dim=0)
        msg["rmse_weighted"] = float((y_w - x).pow(2).mean().sqrt())
    if y_path is not None:
        msg["rmse_path"] = float((y_path - x).pow(2).mean().sqrt())
    return msg

def plot_left_right_bands(full_bands_L, full_bands_R, title="Left/Right bands (padded to parent)"):
    """
    full_bands_L, full_bands_R: [K,L] already crossfaded into the parent span.
    """
    K, L = full_bands_L.shape
    fig, axes = plt.subplots(2, 1, figsize=(12, 3.5), sharex=True)
    axes[0].imshow(full_bands_L.cpu().numpy(), aspect='auto', origin='lower')
    axes[0].set_title("Left bands heatmap (time x band)")
    axes[1].imshow(full_bands_R.cpu().numpy(), aspect='auto', origin='lower')
    axes[1].set_title("Right bands heatmap (time x band)")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def plot_forecast_contrib(y_band_pred, title="Forecast contribution per band"):
    """
    y_band_pred: [K, H] per-band contribution before summing, for a single (B,C).
    """
    K, H = y_band_pred.shape
    fig, ax = plt.subplots(1,1, figsize=(10,3))
    im = ax.imshow(y_band_pred.detach().cpu().numpy(), aspect='auto', origin='lower')
    ax.set_xlabel("horizon t")
    ax.set_ylabel("band k")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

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
    bands = [torch.nan_to_num(x - smooth[0])]
    for i in range(1, len(smooth)): bands.append(smooth[i-1] - smooth[i])
    bands = [torch.nan_to_num(b) for b in bands]
    bands.append(torch.nan_to_num(smooth[-1]))
    y = torch.stack(bands, dim=2)
    return y  # [B,C,K,L]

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
                 seq_len=336,         # input length; None to infer at forward()
                 pred_len=None,       # forecast horizon; None to disable
                 causal=False,
                 save_dir=None):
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
            overlap=overlap,
            causal=causal,
            seq_len=seq_len,   # infer from input at forward()
            pred_len=pred_len,
            K_imf=leaf_kernel,        # number of bands
            steps0=2,       # smoothing steps for first low-pass
            grow=2,         # multiplicative growth of steps per deeper band
            temperature=1.0, # Gumbel-softmax routing temp
            save_dir=save_dir
        )

    # def forward(self, x, t=None, features=None,mode="route"):   # t ignored by design
    #     B, L, C = x.shape
    #     x = x.transpose(1, 2).contiguous()

    #     out = self.tree(x, mode=mode)                          # [B*C, H, L]
    #     if mode == "forecast":
    #         return out.transpose(1, 2).contiguous()  # [B,L,C]
        
    #     out = out + x
    #     return out.transpose(1, 2).contiguous()  # [B,L,C]
    def forward(self, x, t=None, features=None, mode="route", y=None):   # x: [B,L,C]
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

# -------------------------
# Your TimeTree with modes
# -------------------------
class TimeTree(nn.Module):
    def __init__(self, C, total_depth, depth, leaf_factory,
                 kernel_size=7, overlap=8, dropout=0.0, causal=False,
                 K_imf=6, steps0=1, grow=2, temperature=0.7,
                 router_type="linear", selector_hidden=32, seq_len=336,
                 pred_len=None, forecast_hidden=128, save_dir=None):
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

        # self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
        # self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        elif self.depth!=0 and self.total_depth > self.depth:
            # router: either your linear W,b or an MLP on band stats
            self.band_feat = IMFSharpFeatTiny()

            self.mlp_score = BandSelectorMLP(F=6, hidden=selector_hidden, temperature=self.temperature)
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
            self.band_feat = IMFSharpFeatTiny()

            self.mlp_score = BandSelectorMLP(F=6, hidden=selector_hidden, temperature=self.temperature)
            #self.mlp_score = BandSelectorMLP(F=C, input_dim=get_seq_len(seq_len, overlap, depth), hidden=selector_hidden, temperature=self.temperature)

            self.left  = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden,
                                  pred_len=pred_len, forecast_hidden=forecast_hidden,seq_len=seq_len)
            self.right = TimeTree(C, total_depth, depth-1, leaf_factory,
                                  kernel_size=kernel_size, overlap=overlap,
                                  dropout=dropout, causal=causal,
                                  K_imf=self.K, steps0=self.steps0, grow=self.grow,
                                  temperature=self.temperature,
                                  router_type=router_type, selector_hidden=selector_hidden,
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



    @torch.no_grad()
    def _decompose(self, x, levels=None):  # [B,C,L] -> [B,C,K,L]
        
        K = self.K if levels is None else int(levels) + 1
        kind = getattr(self, "decomp_kind", "diffuse")  # set this attr in __init__
        
        if kind == "diffuse":
            result = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0, grow=self.grow, causal=self.causal)
        elif kind == "haar":
            lv = (self.K - 1) if levels is None else int(levels)
            result = dwt_haar_bands_full(x, lv)
        elif kind == "dog":
            result = dog_gauss_bands(x, K=self.K, sig0=getattr(self, "dog_sig0", 1.0),
                                ratio=getattr(self, "dog_ratio", 1.6), causal=self.causal)
        elif kind == "ema":
            result = ema_ladder_bands(x, K=self.K,
                                    tau0=getattr(self, "ema_tau0", 8.0),
                                    grow=getattr(self, "ema_grow", 3.0))
        elif kind == "binom":
            result = binomial_pyramid_bands(x, K=self.K,
                                        k0=getattr(self, "binom_k0", 3),
                                        kgrow=getattr(self, "binom_kgrow", 2))
        elif kind == "fft_dycos":
            result = fft_dyadic_cosine_bands(x, K=self.K, transition=getattr(self, "fft_transition", 0.1))
        elif kind == "fft_rect":
            result = fft_dyadic_rect_bands(x, K=self.K)
        elif kind == "fft_butter":
            result = fft_butterworth_diff_bands(x, K=self.K, order=getattr(self, "butter_order", 4),
                                            w0=getattr(self, "butter_w0", None))
        else:
            raise ValueError(f"unknown decomp_kind={kind}")
        
        return result

    # -------- short helpers --------
    def _sum_bands(self, imfs, w):            # [B,C,K,L] x [B,C,K] -> [B,C,L]
        return (imfs * w.unsqueeze(-1)).sum(dim=2)

    def _place_bands(self, bands, meta, side: str):  # side in {"L","R"}
        l0, l1, r0, r1, ov, Lp = meta
        B,C,K,Lc = bands.shape
        out = bands.new_zeros(B, C, K, Lp)
        if side == "L":
            out[..., l0:l1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= (1.0 - t).view(1,1,1,len_ov)
        else:
            out[..., r0:r1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= t.view(1,1,1,len_ov)
        return out

    def pad_b(self, imfsL, imfsR, meta, a: float = 1.0):
        """
        Pad left/right band stacks into parent's time coords with overlap fade.
        imfsL: [B,C,K,LL] for [0:l1], imfsR: [B,C,K,LR] for [r0:r1]
        meta = (l0,l1,r0,r1,ov,L)
        returns (bandsL_full, bandsR_full): [B,C,K,L] each
        """
        l0, l1, r0, r1, ov, L = meta
        B, C, K, LL = imfsL.shape
        _, _, _, LR = imfsR.shape
        dev, dt = imfsL.device, imfsL.dtype

        bandsL = imfsL.new_zeros(B, C, K, L)
        bandsR = imfsR.new_zeros(B, C, K, L)
        if l1 > 0:      bandsL[..., :l1]   = imfsL
        if r1 > r0:     bandsR[..., r0:r1] = imfsR

        len_ov = l1 - r0
        if len_ov > 0:
            t  = torch.linspace(0, 1, steps=len_ov, device=dev, dtype=dt)
            wL = ((1.0 - t) * a).view(1,1,1,len_ov)  # fade out left
            wR = (t * a).view(1,1,1,len_ov)          # fade in right
            bandsL[..., r0:l1] *= wL
            bandsR[..., r0:l1] *= wR
        return bandsL, bandsR



    def set_current_epoch(self, epoch):
        """Set the current epoch for plotting purposes."""
        self._current_epoch = epoch

    def _place_bands(self, bands, meta, side: str):  # side in {"L","R"}
        l0, l1, r0, r1, ov, Lp = meta
        B,C,K,Lc = bands.shape
        out = bands.new_zeros(B, C, K, Lp)
        if side == "L":
            out[..., l0:l1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= (1.0 - t).view(1,1,1,len_ov)
        else:
            out[..., r0:r1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= t.view(1,1,1,len_ov)
        return out


    def forward(self, x, node_id=1, y=None, mode="route"):  # mode ∈ {'route','reconstruct','forecast'}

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
            featsL = self.band_feat(imfsL)   # [B,C,K,feat_ch]
            featsR = self.band_feat(imfsR)
            wL = self.mlp_score(featsL)      # [B,C,K]
            wR = self.mlp_score(featsR)
            # print(wL.shape)
            # print(wR.shape)
        # band-weighted inputs per child
        xL = (imfsL*wL.unsqueeze(-1)).sum(dim=2)               # [B,C,LL]
        xR = (imfsR*wR.unsqueeze(-1)).sum(dim=2)               # [B,C,LR]
        xL = torch.nan_to_num(xL)
        xR = torch.nan_to_num(xR)
        # recurse with same mode (route vs reconstruct differs only at leaves)
        yL = self.left(xL,   mode=mode)
        yR = self.right(xR, mode=mode)

        # stitch siblings
        y = self._stitch(yL, yR, meta)
        # ---- forecast at root ----
        if mode == "forecast" and self.depth == self.total_depth:
            total_imf = torch.cat([imfsL * wL.unsqueeze(-1), imfsR * wR.unsqueeze(-1)],dim=2)
            out = self.forecast(total_imf)               # [B,C,H]
            return out
        return self.mix(y)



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



    def forecast(self, total_imf):
        for i in range(2*self.K):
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

    def forward(self, feats):  # feats: [B,C,K,F]
        B, C, K, F = feats.shape
        # === 追踪输入特征 ===
        # Reshape to [B*C*K, F] for the linear layer
        feats = torch.nan_to_num(feats)
        feats_flat = feats.view(B*C*K, F)
        logits = self.net(feats_flat).view(B, C, K)
        
        logits = torch.nan_to_num(logits)
        weights = torch.softmax(logits / self.temperature, dim=2)
        weights = torch.nan_to_num(weights, nan=0.0)
        # ensure sums to 1 over K
        denom = weights.sum(dim=2, keepdim=True).clamp_min(1e-6)
        weights = weights / denom
        return weights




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
