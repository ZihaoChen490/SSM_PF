

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import torch
import numpy as np
import os
import csv
from datetime import datetime

# ---------- Band plotting utils ----------
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")              # headless
import matplotlib.pyplot as plt
import torch.distributed as dist

# --- minimal plotting util ---
import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist

# BANDS_IMG_DIR will be set dynamically based on the actual output directory
# Prefer dataset-specific directory if DATASET_NAME/DATASET env var is provided
_dataset_env = os.environ.get('DATASET_NAME') or os.environ.get('DATASET')
_default_bands_dir = f"./temp/logs/exp_dpvae/{_dataset_env}_cont336_M/bands_img/"

BANDS_IMG_DIR = os.environ.get('BANDS_IMG_DIR', _default_bands_dir)

def _is_master():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

def _mkdir_once(path):
    if _is_master():
        os.makedirs(path, exist_ok=True)

@torch.no_grad()
def save_bands_simple(bands, x_ref=None, tag="epoch0_val", b_idx=0, c_idx=0,
                      out_dir=BANDS_IMG_DIR, max_show_bands=6):
    """
    bands: [B,C,K,L]  (already aligned at the root length)
    x_ref: [B,C,L] or None (overlay)
    Saves ONE png per call.
    """
    if not _is_master():
        return
    _mkdir_once(out_dir)

    B, C, K, L = bands.shape
    b = min(b_idx, B-1)
    c = min(c_idx, C-1)

    BcK = bands[b, c].detach().float().cpu().numpy()  # [K,L]
    recon = BcK.sum(0)                                 # [L]
    xr = None if x_ref is None else x_ref[b, c].detach().float().cpu().numpy()

    rows = 1 + min(K, max_show_bands)
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.2*rows), sharex=True)
    if rows == 1:
        axes = [axes]

    # row 0: recon vs ref
    axes[0].plot(recon, lw=1.2, label="sum(bands)")
    if xr is not None:
        axes[0].plot(xr, lw=1.0, alpha=0.8, label="x_ref")
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"{tag} | B={b} C={c} | K={K} L={L}")
    axes[0].grid(alpha=0.25)

    # next rows: first few bands
    show_k = min(K, max_show_bands)
    for i in range(show_k):
        axes[i+1].plot(BcK[i], lw=0.9)
        axes[i+1].set_ylabel(f"band {i}")
        axes[i+1].grid(alpha=0.2)
    axes[-1].set_xlabel("time")

    out_path = os.path.join(out_dir, f"{tag}_B{b}_C{c}_K{K}_L{L}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

def _to_np(x):
    # x: torch tensor on any device -> np
    return x.detach().float().cpu().numpy()

def _downsample_1d(y, max_points=1200):
    # y: [T] -> maybe downsample to speed plotting
    T = y.shape[-1]
    if T <= max_points:
        return y
    idx = np.linspace(0, T-1, max_points).astype(int)
    return y[..., idx]

def save_bands_plot(bands, x_ref=None, w=None, meta=None, side_tag="root", tag="",
                    b_idx=0, c_idx=0, max_points=1200, cmap="viridis"):
    """
    Enhanced bands plotting with clear labels and better visualization.
    bands:   [B,C,K,Lp]  (aligned at this node's parent length if internal; at root Lp=L)
    x_ref:   [B,C,Lp] or [B,C,L_local] (optional, to overlay recon vs original)
    w:       [B,C,K] (optional weights used to mix)
    meta:    tuple or None (we only use it to annotate overlap region)
    side_tag:"root","L","R" — for filename clarity
    tag:     extra label (e.g., f"d{depth}_node{node_id}")
    """
    if not _is_master():
        return
    _mkdir = BANDS_IMG_DIR
    _mkdir_once(_mkdir)

    B, C, K, Lp = bands.shape
    b = min(b_idx, B-1); c = min(c_idx, C-1)

    BcK = _to_np(bands[b, c])         # [K,Lp]
    recon = BcK.sum(0)                # [Lp]
    if w is not None:
        w_np = _to_np(w[b, c])        # [K]
    else:
        w_np = None

    if x_ref is not None:
        xr = _to_np(x_ref[b, c])
        # If x_ref is local length, pad/trim to Lp for overlay
        if xr.shape[-1] != Lp:
            # naive center-crop or pad-right; this is just for quick overlay
            if xr.shape[-1] > Lp:
                xr = xr[..., :Lp]
            else:
                pad = Lp - xr.shape[-1]
                xr = np.pad(xr, (0, pad), mode='edge')
    else:
        xr = None

    # Enhanced layout with better organization
    rows = 3 + math.ceil(K / 3)   # 1 for recon, 1 for weights, 1 for energy, rest for individual bands
    cols = 3

    fig = plt.figure(figsize=(5*cols, 2.5*rows), constrained_layout=True)
    gs  = fig.add_gridspec(rows, cols)

    # Row 0: original vs reconstruction with clear labels
    ax0 = fig.add_subplot(gs[0, :])
    r0 = _downsample_1d(recon, max_points)
    ax0.plot(r0, lw=2.0, label=f'Reconstruction (sum of {K} bands)', color='red')
    if xr is not None:
        ax0.plot(_downsample_1d(xr, max_points), lw=1.5, alpha=0.8, label=f'Original Input ({side_tag})', color='blue')
    ax0.set_title(f"{tag} | Node: {side_tag} | Reconstruction vs Original (B={b}, C={c})", fontsize=14, fontweight='bold')
    ax0.legend(loc='upper right', fontsize=12)
    ax0.grid(alpha=0.3)
    ax0.set_xlabel('Time Steps')
    ax0.set_ylabel('Signal Value')

    # Row 1: band weights with clear indication of selection
    if w_np is not None:
        axw = fig.add_subplot(gs[1, :])
        
        # Handle case where we have 2K bands but only K weights (root case)
        if len(w_np) != K:
            # For root with 2K bands, create dummy weights or repeat
            if len(w_np) == K // 2:  # w_np has K weights, bands has 2K
                w_np = np.concatenate([w_np, 1.0 - w_np])  # Duplicate for left/right
            else:
                w_np = np.ones(K) / K  # Equal weights if shape mismatch
        
        colors = ['red' if w > 0.5 else 'blue' for w in w_np]  # Red for selected, blue for not
        bars = axw.bar(np.arange(K), w_np, width=0.8, color=colors, alpha=0.7)
        axw.set_title(f"Band Selection Weights ({side_tag} child routing)", fontsize=12, fontweight='bold')
        axw.set_xticks(np.arange(K))
        axw.set_xlabel('Band Index')
        axw.set_ylabel('Selection Weight')
        axw.grid(alpha=0.2)
        
        # Add text annotations for selected bands
        for i, (bar, w) in enumerate(zip(bars, w_np)):
            if w > 0.5:
                axw.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                        f'{w:.2f}', ha='center', va='bottom', fontweight='bold', color='red')
        band_row_start = 3
    else:
        band_row_start = 2

    # Row 2: Band energy heatmap (improved)
    ax_energy = fig.add_subplot(gs[2, :])
    energy_data = (BcK ** 2).mean(axis=1)  # [K] - energy per band
    im = ax_energy.imshow(energy_data.reshape(1, -1), aspect='auto', cmap='hot', interpolation='nearest')
    ax_energy.set_title(f"Band Energy Distribution ({side_tag})", fontsize=12, fontweight='bold')
    ax_energy.set_xlabel('Band Index')
    ax_energy.set_xticks(np.arange(K))
    ax_energy.set_yticks([])
    ax_energy.set_ylabel('Energy')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax_energy, shrink=0.8)
    cbar.set_label('Energy Level', rotation=270, labelpad=15)
    
    # Add energy values as text
    for i, energy in enumerate(energy_data):
        ax_energy.text(i, 0, f'{energy:.3f}', ha='center', va='center', 
                      color='white' if energy > energy_data.mean() else 'black', fontweight='bold')

    # Remaining rows: Individual bands with clear separation
    for k in range(K):
        r = band_row_start + (k // cols)
        c2 = k % cols
        axk = fig.add_subplot(gs[r, c2])
        bk = _downsample_1d(BcK[k], max_points)
        
        # Color code based on selection weight
        if w_np is not None:
            color = 'red' if w_np[k] > 0.5 else 'blue'
            alpha = 0.8 if w_np[k] > 0.5 else 0.5
        else:
            color = 'green'
            alpha = 0.8
            
        axk.plot(bk, lw=1.5, color=color, alpha=alpha)
        axk.set_title(f"Band {k} (Energy: {energy_data[k]:.3f})", fontweight='bold')
        axk.grid(alpha=0.2)
        axk.set_xlabel('Time')
        axk.set_ylabel('Amplitude')
        
        # Add selection indicator
        if w_np is not None:
            selection_text = "SELECTED" if w_np[k] > 0.5 else "not selected"
            axk.text(0.02, 0.98, selection_text, transform=axk.transAxes, 
                    ha='left', va='top', fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.3))

    # Optional: shade overlap, if meta given and side is internal parent with ov>0
    if meta is not None:
        l0, l1, r0, r1, ov, Lp_meta = meta
        if ov > 0 and Lp_meta == Lp:
            # shade overlap on recon plot
            ax0.axvspan(r0, l1-1, color='yellow', alpha=0.2, label=f'Overlap region ({ov} steps)')
            ax0.legend(loc='upper right', fontsize=12)

    out_name = f"{tag}_{side_tag}_B{b}_C{c}_K{K}_L{Lp}.png"
    out_path = os.path.join(_mkdir, out_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[bands] Enhanced plot saved: {out_path}")

def save_bands_plot_with_forecast(bands, x_ref=None,y=None, forecast_out=None, per_band_forecast=None, w=None, meta=None, 
                                 side_tag="root", tag="", b_idx=0, c_idx=0, max_points=1200, cmap="viridis", 
                                 original_future=None, stats=None):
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
    _mkdir = BANDS_IMG_DIR
    _mkdir_once(_mkdir)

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
        
        # Note: RVIN handling - reconstruction data may be in normalized space
        # while forecast data is already denormalized. For proper RVIN reversal,
        # we would need access to normalization stats from the model.
        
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
    out_path = f"{_mkdir}/{side_tag}_{tag}_{side_tag}_B{b}_C{c}_K{K}_L{Lp}.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[bands] Enhanced forecast plot saved: {out_path}")

def save_tree_summary_plot(trace_store, tag="", b_idx=0, c_idx=0):
    """
    Create a summary plot showing the tree structure and routing decisions.
    """
    if not _is_master() or not trace_store:
        return
    
    _mkdir = BANDS_IMG_DIR
    _mkdir_once(_mkdir)
    
    # Extract routing information from trace data
    routing_info = []
    for node in trace_store:
        if 'wL' in node and 'wR' in node:
            routing_info.append({
                'depth': node.get('depth', -1),
                'side': node.get('side', 'unknown'),
                'wL': node['wL'][b_idx, c_idx].numpy(),
                'wR': node['wR'][b_idx, c_idx].numpy(),
                'node_id': node.get('node_id', -1)
            })
    
    if not routing_info:
        return
    
    # Create tree summary plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Tree Structure Summary - {tag}", fontsize=16, fontweight='bold')
    
    # Plot 1: Routing weights heatmap across depths
    ax1 = axes[0, 0]
    depths = [r['depth'] for r in routing_info]
    max_depth = max(depths) if depths else 0
    K = len(routing_info[0]['wL']) if routing_info else 0
    
    # Create routing matrix
    routing_matrix = np.zeros((max_depth + 1, K))
    for r in routing_info:
        if r['side'] == 'L':
            routing_matrix[r['depth']] = r['wL']
        elif r['side'] == 'R':
            routing_matrix[r['depth']] = r['wR']
    
    im1 = ax1.imshow(routing_matrix, aspect='auto', cmap='RdYlBu_r', vmin=0, vmax=1)
    ax1.set_title("Routing Weights by Depth", fontweight='bold')
    ax1.set_xlabel("Band Index")
    ax1.set_ylabel("Tree Depth")
    ax1.set_yticks(range(max_depth + 1))
    plt.colorbar(im1, ax=ax1, label='Selection Weight')
    
    # Plot 2: Band selection frequency
    ax2 = axes[0, 1]
    selection_counts = np.zeros(K)
    for r in routing_info:
        selection_counts += (r['wL'] > 0.5).astype(int)
        selection_counts += (r['wR'] > 0.5).astype(int)
    
    bars = ax2.bar(range(K), selection_counts, color='skyblue', alpha=0.7)
    ax2.set_title("Band Selection Frequency", fontweight='bold')
    ax2.set_xlabel("Band Index")
    ax2.set_ylabel("Times Selected")
    ax2.grid(alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars, selection_counts):
        if count > 0:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{int(count)}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Tree structure visualization
    ax3 = axes[1, 0]
    ax3.set_title("Tree Structure", fontweight='bold')
    ax3.set_xlim(-1, 1)
    ax3.set_ylim(-max_depth-1, 1)
    ax3.axis('off')
    
    # Draw tree nodes
    for i, r in enumerate(routing_info):
        depth = r['depth']
        side = r['side']
        x_pos = -0.5 if side == 'L' else 0.5 if side == 'R' else 0
        y_pos = -depth
        
        # Node color based on selection pattern
        avg_weight = np.mean([r['wL'], r['wR']])
        color = 'red' if avg_weight > 0.5 else 'blue'
        
        circle = plt.Circle((x_pos, y_pos), 0.1, color=color, alpha=0.7)
        ax3.add_patch(circle)
        ax3.text(x_pos, y_pos-0.2, f"D{depth}\n{side}", ha='center', va='top', fontsize=8)
        
        # Draw connections
        if depth > 0:
            parent_x = 0
            parent_y = -(depth-1)
            ax3.plot([parent_x, x_pos], [parent_y, y_pos], 'k-', alpha=0.5, linewidth=1)
    
    # Plot 4: Energy distribution across bands
    ax4 = axes[1, 1]
    if 'band_energy' in trace_store[-1]:  # Use root node energy
        energy = trace_store[-1]['band_energy'][b_idx, c_idx].numpy()
        bars = ax4.bar(range(len(energy)), energy, color='orange', alpha=0.7)
        ax4.set_title("Band Energy Distribution (Root)", fontweight='bold')
        ax4.set_xlabel("Band Index")
        ax4.set_ylabel("Energy Level")
        ax4.grid(alpha=0.3)
        
        # Add energy values
        for bar, e in zip(bars, energy):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(energy)*0.01,
                    f'{e:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    # Save the summary plot
    out_name = f"{tag}_tree_summary_B{b_idx}_C{c_idx}.png"
    out_path = os.path.join(_mkdir, out_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[bands] Tree summary plot saved: {out_path}")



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
    def forward(self, x, t=None, features=None, mode="route", 
                trace=False, trace_store=None, trace_every=50, trace_channels=(0,), 
                trace_downsample=4, keep_imfs=True, keep_waveforms=True, global_step=0, y=None):   # x: [B,L,C]
        B, L, C = x.shape
        x_c = x.transpose(1, 2).contiguous()   # [B,C,L]

        if self.norm:
            # normalize per (B,C) over time
            x_in, stats = self.norm(x_c)
        else:
            x_in, stats = x_c, None

        # Prepare y for tree (transpose to [B,C,L] format if provided)
        y_c = None
        if y is not None:
            y_c = y.transpose(1, 2).contiguous()  # [B,C,L]
        
        out, _ = self.tree(x_in, mode=mode, trace=trace, trace_store=trace_store,
                          trace_every=trace_every, trace_channels=trace_channels,
                          trace_downsample=trace_downsample, keep_imfs=keep_imfs,
                          keep_waveforms=keep_waveforms, global_step=global_step, y=y_c, stats=stats)       # forecast: [B,C,H], else: [B,C,L]

        if mode == "forecast":
            if self.norm:                      # invert to original scale
                out= self.norm.invert(out, stats)   # [B,C,H]
            return out.transpose(1, 2).contiguous()  # [B,H,C]

        # route/reconstruct: residual in normalized space, then invert
        # out = out + x_in                       # [B,C,L]
        if self.norm:
            out = self.norm.invert(out, stats) # back to original scale
        return out.transpose(1, 2).contiguous()      # [B,L,C]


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
                 pred_len=None, forecast_hidden=128                 # NEW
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
        # self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)
        # self.mlp_score = BandSelectorMLP(F=C, hidden=selector_hidden, temperature=self.temperature)
        if self.depth == 0:
            self.leaf = leaf_factory(C)
            self.left = self.right = None
        elif self.depth!=0 and self.total_depth > self.depth:
            # router: either your linear W,b or an MLP on band stats
            self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)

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
                [nn.Linear(seq_len, forecast_hidden) #self.seq_len//2+overlap
                 for i in range(2*self.K)]
            )
            self.activate = nn.LeakyReLU()
            self.forecast_proj2 = nn.ModuleList(
                [nn.Linear(forecast_hidden, self.seq_len)
                 for i in range(2*self.K)]
            )
            self.band_feat = IMFTimeFeat(feat_ch=C, k=self.K)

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

    # @torch.no_grad()
    # def _decompose(self, x, levels=None):  # [B,C,L] -> [B,C,K,L]
    #     levels = self.K - 1 if levels is None else int(levels)
    #     # Use your diffusion decomposer here:
    #     imfs = diffuse_multiscale_plus(x, K=self.K, steps0=self.steps0,
    #                               grow=self.grow, causal=self.causal)
    #     #imfs = decomp_haar(x, levels)
    #     return imfs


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

    # -------- short helpers --------
    # --- concise helpers (put inside TimeTree) ---
    def sb(self, imfs, w):
        # sum bands with weights
        # imfs: [B,C,K,L], w: [B,C,K]  →  [B,C,L]
        return (imfs * w.unsqueeze(-1)).sum(dim=2)

    def pb(self, bands, meta, side):
        """
        Place a child's bands back into the parent's time axis with crossfade on overlap.
        bands: [B,C,K,L_child], meta=(l0,l1,r0,r1,ov,L_parent), side: "L" or "R"
        returns: [B,C,K,L_parent]
        """
        l0, l1, r0, r1, ov, Lp = meta
        B, C, K, Lc = bands.shape
        out = bands.new_zeros(B, C, K, Lp)

        if side == "L":
            out[..., l0:l1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= (1.0 - t).view(1,1,1,len_ov)  # fade out to the right
        else:  # "R"
            out[..., r0:r1] = bands
            if ov > 0:
                len_ov = l1 - r0
                t = torch.linspace(0, 1, steps=len_ov, device=bands.device, dtype=bands.dtype)
                out[..., r0:l1] *= t.view(1,1,1,len_ov)          # fade in from the left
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

    def _should_trace(self, trace, global_step, trace_every):
        """Check if we should collect trace data for this step."""
        return trace and (global_step % trace_every == 0)

    def _downsample_for_trace(self, tensor, downsample_factor, keep_waveforms):
        """Downsample tensor for trace storage."""
        if not keep_waveforms or downsample_factor <= 1:
            return tensor
        
        if tensor.dim() == 3:  # [B,C,L]
            return F.avg_pool1d(tensor, kernel_size=downsample_factor, stride=downsample_factor)
        elif tensor.dim() == 4:  # [B,C,K,L]
            # For 4D tensors, downsample along the last dimension
            B, C, K, L = tensor.shape
            # Reshape to [B*C*K, 1, L] for avg_pool1d
            tensor_reshaped = tensor.view(B*C*K, 1, L)
            downsampled = F.avg_pool1d(tensor_reshaped, kernel_size=downsample_factor, stride=downsample_factor)
            # Reshape back to [B,C,K,L_downsampled]
            new_L = downsampled.size(-1)
            return downsampled.view(B, C, K, new_L)
        else:
            return tensor

    def _extract_trace_channels(self, tensor, trace_channels):
        """Extract specific channels for trace storage."""
        if tensor.dim() >= 2 and len(trace_channels) > 0:
            return tensor[:, trace_channels]
        return tensor

    def _compute_band_energy(self, imfs):
        """Compute band energy for trace storage."""
        return (imfs ** 2).mean(dim=-1)  # [B,C,K]

    def _compute_band_abs_mean(self, imfs):
        """Compute band absolute mean for trace storage."""
        return imfs.abs().mean(dim=-1)  # [B,C,K]

    def _compute_entropy(self, weights, eps=1e-8):
        """Compute entropy of weight distribution."""
        return -(weights * torch.log(weights + eps)).sum(dim=-1)  # [B,C]

    def _get_per_band_forecast(self, total_imf):
        """Extract per-band forecast contributions before summing."""
        B, C, K_total, L = total_imf.shape
        per_band_forecast = []
        
        for i in range(2*self.K):
            y_current_imf = self.forecast_proj2[i](
                self.activate(
                    self.forecast_proj1[i](total_imf[:, :, i, :])
                )
            )
            # Apply the final forecast_fc to each band individually
            y_current_imf = self.forecast_fc(y_current_imf)
            per_band_forecast.append(y_current_imf.unsqueeze(2))
        
        return torch.cat(per_band_forecast, dim=2)  # [B,C,2K,H]

    def _get_baseline_forecast(self, x):
        """Generate baseline forecast (last value repeat)."""
        B, C, L = x.shape
        H = self.pred_len
        last_values = x[:, :, -1:]  # [B,C,1]
        return last_values.repeat(1, 1, H)  # [B,C,H]

    def set_current_epoch(self, epoch):
        """Set the current epoch for plotting purposes."""
        self._current_epoch = epoch



    def forward(self, x, node_id=1, mode="route", meta=None, side=None, 
                trace=False, trace_store=None, trace_every=50, trace_channels=(0,), 
                trace_downsample=4, keep_imfs=True, keep_waveforms=True, global_step=0, y=None, stats=None):
        """
        Returns:
        if mode == 'forecast' and at root: [B,C,H]
        else: (y, bands_up)
            y:        [B,C,L_local]          (time-domain at this node)
            bands_up: [B,C,K_or_2K,L_parent] (bands already aligned to parent length)
        """

        # ---- leaf ----
        if self.depth == 0:
            with torch.no_grad():
                imfs_leaf = self._decompose(x)  # [B,C,K,L_leaf]

            # optional leaf gating
            w_leaf = None
            if hasattr(self, "band_feat") and hasattr(self, "mlp_score"):
                feats = self.band_feat(imfs_leaf)      # [B,C,K,F]
                w_leaf = self.mlp_score(feats)         # [B,C,K]
                imfs_leaf = imfs_leaf * w_leaf.unsqueeze(-1)

            # if leaf has a parent, pad its bands back to parent length
            if meta is not None and side in ("L", "R"):
                bands_up = self.pb(imfs_leaf, meta, side)  # [B,C,K,L_parent]
            else:
                bands_up = imfs_leaf                       # [B,C,K,L_leaf] at root

            y_leaf = x
            leaf_out = y_leaf
            leaf_residual = leaf_out - x

            # Trace collection for leaf
            if self._should_trace(trace, global_step, trace_every) and trace_store is not None:
                trace_data = {
                    'node_id': node_id,
                    'depth': self.depth,
                    'total_depth': self.total_depth,
                    'segment': meta if meta is not None else (0, x.size(-1), 0, x.size(-1), 0, x.size(-1)),
                    'decomp_kind': getattr(self, 'decomp_kind', 'unknown'),
                    'K': self.K,
                    'overlap': self.overlap,
                    'causal': self.causal,
                    'side': side,
                    'x_in': self._extract_trace_channels(
                        self._downsample_for_trace(x, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'imfs_leaf': self._extract_trace_channels(
                        self._downsample_for_trace(imfs_leaf, trace_downsample, keep_imfs), 
                        trace_channels
                    ).detach().cpu().float() if keep_imfs else None,
                    'w_leaf': w_leaf.detach().cpu().float() if w_leaf is not None else None,
                    'leaf_out': self._extract_trace_channels(
                        self._downsample_for_trace(leaf_out, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'leaf_residual': self._extract_trace_channels(
                        self._downsample_for_trace(leaf_residual, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'band_energy': self._compute_band_energy(imfs_leaf).detach().cpu().float(),
                    'band_abs_mean': self._compute_band_abs_mean(imfs_leaf).detach().cpu().float(),
                }
                trace_store.append(trace_data)

            return y_leaf, bands_up

        # ---- root (NO split here) ----
        if self.depth == self.total_depth:
            with torch.no_grad():
                imfs = self._decompose(x)  # [B,C,K,L]

            feats = self.band_feat(imfs); w = self.mlp_score(feats)  # [B,C,K]
            xL = self.sb(imfs, w)         # [B,C,L]
            xR = self.sb(imfs, 1.0 - w)   # [B,C,L]

            # children handle their own splits/pads
            yL, bandsL = self.left (xL, mode=mode, meta=None, side=None, 
                                   trace=trace, trace_store=trace_store, trace_every=trace_every,
                                   trace_channels=trace_channels, trace_downsample=trace_downsample,
                                   keep_imfs=keep_imfs, keep_waveforms=keep_waveforms, global_step=global_step)  # [B,C,K,L]
            yR, bandsR = self.right(xR, mode=mode, meta=None, side=None,
                                   trace=trace, trace_store=trace_store, trace_every=trace_every,
                                   trace_channels=trace_channels, trace_downsample=trace_downsample,
                                   keep_imfs=keep_imfs, keep_waveforms=keep_waveforms, global_step=global_step)  # [B,C,K,L]

            # concatenate bands fed to forecaster: keep 2K
            bands_root = torch.cat([bandsL, bandsR], dim=2)  # [B,C,2K,L]

            # ----------- PLOT EVERY 2 EPOCHS (first batch only, master rank only) -----------
            # Plot every 2 epochs to track training progress without too many files
            current_epoch = getattr(self, '_current_epoch', 0)
            if current_epoch % 2 == 0 and (not hasattr(self, '_last_plotted_epoch') or self._last_plotted_epoch != current_epoch):
                # Generate forecast to show band contributions
                with torch.no_grad():
                    forecast_out = self.forecast(bands_root, x)  # [B,C,pred_len]
                    per_band_forecast = self._get_per_band_forecast(bands_root)  # [B,C,2K,pred_len]
                
                # Extract original future sequence for comparison
                original_future = None
                if y is not None:
                    pred_len = forecast_out.shape[-1]  # Get prediction length
                    original_future = y[:, :, -pred_len:]  # [B,C,pred_len] - last pred_len values of target
                
                # Plot root with reconstruction AND forecasting
                save_bands_plot_with_forecast(
                        bands=bands_root, x_ref=x, forecast_out=forecast_out, 
                        per_band_forecast=per_band_forecast, w=None, meta=None,
                        side_tag="root", tag=f"epoch{current_epoch}_root_d{self.depth}",
                        b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats
                    )
                
                # Plot left child bands with their forecast contributions
                save_bands_plot_with_forecast(
                        bands=bandsL, x_ref=xL, forecast_out=forecast_out, 
                        per_band_forecast=per_band_forecast[:, :, :self.K, :], w=w, meta=None,
                        side_tag="left_child", tag=f"epoch{current_epoch}_left_d{self.depth-1}",
                        b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats
                    )
                
                # Plot right child bands with their forecast contributions
                save_bands_plot_with_forecast(
                        bands=bandsR, x_ref=xR, forecast_out=forecast_out, 
                        per_band_forecast=per_band_forecast[:, :, self.K:, :], w=1.0-w, meta=None,
                        side_tag="right_child", tag=f"epoch{current_epoch}_right_d{self.depth-1}",
                        b_idx=0, c_idx=0, original_future=original_future,y=y, stats=stats
                    )
                
                self._last_plotted_epoch = current_epoch
            # ----------------------------------------------------------------------

            # Trace collection for root
            if self._should_trace(trace, global_step, trace_every) and trace_store is not None:
                trace_data = {
                    'node_id': node_id,
                    'depth': self.depth,
                    'total_depth': self.total_depth,
                    'segment': (0, x.size(-1), 0, x.size(-1), 0, x.size(-1)),
                    'decomp_kind': getattr(self, 'decomp_kind', 'unknown'),
                    'K': self.K,
                    'overlap': self.overlap,
                    'causal': self.causal,
                    'side': 'root',
                    'x_in': self._extract_trace_channels(
                        self._downsample_for_trace(x, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'imfs': self._extract_trace_channels(
                        self._downsample_for_trace(imfs, trace_downsample, keep_imfs), 
                        trace_channels
                    ).detach().cpu().float() if keep_imfs else None,
                    'w': w.detach().cpu().float(),
                    'xL': self._extract_trace_channels(
                        self._downsample_for_trace(xL, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'xR': self._extract_trace_channels(
                        self._downsample_for_trace(xR, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'yL': self._extract_trace_channels(
                        self._downsample_for_trace(yL, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'yR': self._extract_trace_channels(
                        self._downsample_for_trace(yR, trace_downsample, keep_waveforms), 
                        trace_channels
                    ).detach().cpu().float(),
                    'bands_root': self._extract_trace_channels(
                        self._downsample_for_trace(bands_root, trace_downsample, keep_imfs), 
                        trace_channels
                    ).detach().cpu().float() if keep_imfs else None,
                    'band_energy': self._compute_band_energy(imfs).detach().cpu().float(),
                    'band_abs_mean': self._compute_band_abs_mean(imfs).detach().cpu().float(),
                    'w_entropy': self._compute_entropy(w).detach().cpu().float(),
                }

                # Forecast-specific trace data
                if mode == "forecast":
                    forecast_out = self.forecast(bands_root, x)
                    per_band_forecast = self._get_per_band_forecast(bands_root)
                    trace_data.update({
                        'per_band_forecast': per_band_forecast.detach().cpu().float(),
                        'band_gates': torch.cat([w, 1.0 - w], dim=2).detach().cpu().float(),  # [B,C,2K]
                        'forecast_sum': forecast_out.detach().cpu().float(),
                        'baseline_copy': self._get_baseline_forecast(x).detach().cpu().float(),
                    })

                trace_store.append(trace_data)

            if mode == "forecast":
                return self.forecast(bands_root, x), None

            y = (yL + yR) * 0.5
            return y, bands_root

        # ---- internal (non-root, non-leaf) ----
        xL_raw, xR_raw, meta_here = self._split_with_overlap(x)
        with torch.no_grad():
            imfsL = self._decompose(xL_raw)  # [B,C,K,LL]
            imfsR = self._decompose(xR_raw)  # [B,C,K,LR]
            featsL = self.band_feat(imfsL); wL = self.mlp_score(featsL)  # [B,C,K]
            featsR = self.band_feat(imfsR); wR = self.mlp_score(featsR)  # [B,C,K]

        xL = self.sb(imfsL, wL)  # [B,C,LL]
        xR = self.sb(imfsR, wR)  # [B,C,LR]

        yL, bandsL = self.left (xL, mode=mode, meta=meta_here, side="L",
                               trace=trace, trace_store=trace_store, trace_every=trace_every,
                               trace_channels=trace_channels, trace_downsample=trace_downsample,
                               keep_imfs=keep_imfs, keep_waveforms=keep_waveforms, global_step=global_step)  # [B,C,K,L_here]
        yR, bandsR = self.right(xR, mode=mode, meta=meta_here, side="R",
                               trace=trace, trace_store=trace_store, trace_every=trace_every,
                               trace_channels=trace_channels, trace_downsample=trace_downsample,
                               keep_imfs=keep_imfs, keep_waveforms=keep_waveforms, global_step=global_step)  # [B,C,K,L_here]

        y = self._stitch(yL, yR, meta_here)
        bands_here = torch.cat([bandsL, bandsR], dim=2)  # [B,C,2K,L_here]

        # Trace collection for internal node
        if self._should_trace(trace, global_step, trace_every) and trace_store is not None:
            trace_data = {
                'node_id': node_id,
                'depth': self.depth,
                'total_depth': self.total_depth,
                'segment': meta_here,
                'decomp_kind': getattr(self, 'decomp_kind', 'unknown'),
                'K': self.K,
                'overlap': self.overlap,
                'causal': self.causal,
                'side': side,
                'x_in': self._extract_trace_channels(
                    self._downsample_for_trace(x, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'xL_raw': self._extract_trace_channels(
                    self._downsample_for_trace(xL_raw, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'xR_raw': self._extract_trace_channels(
                    self._downsample_for_trace(xR_raw, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'imfsL': self._extract_trace_channels(
                    self._downsample_for_trace(imfsL, trace_downsample, keep_imfs), 
                    trace_channels
                ).detach().cpu().float() if keep_imfs else None,
                'imfsR': self._extract_trace_channels(
                    self._downsample_for_trace(imfsR, trace_downsample, keep_imfs), 
                    trace_channels
                ).detach().cpu().float() if keep_imfs else None,
                'wL': wL.detach().cpu().float(),
                'wR': wR.detach().cpu().float(),
                'xL': self._extract_trace_channels(
                    self._downsample_for_trace(xL, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'xR': self._extract_trace_channels(
                    self._downsample_for_trace(xR, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'yL': self._extract_trace_channels(
                    self._downsample_for_trace(yL, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'yR': self._extract_trace_channels(
                    self._downsample_for_trace(yR, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'y_stitched': self._extract_trace_channels(
                    self._downsample_for_trace(y, trace_downsample, keep_waveforms), 
                    trace_channels
                ).detach().cpu().float(),
                'bands_here': self._extract_trace_channels(
                    self._downsample_for_trace(bands_here, trace_downsample, keep_imfs), 
                    trace_channels
                ).detach().cpu().float() if keep_imfs else None,
                'band_energy_L': self._compute_band_energy(imfsL).detach().cpu().float(),
                'band_energy_R': self._compute_band_energy(imfsR).detach().cpu().float(),
                'band_abs_mean_L': self._compute_band_abs_mean(imfsL).detach().cpu().float(),
                'band_abs_mean_R': self._compute_band_abs_mean(imfsR).detach().cpu().float(),
                'wL_entropy': self._compute_entropy(wL).detach().cpu().float(),
                'wR_entropy': self._compute_entropy(wR).detach().cpu().float(),
            }
            trace_store.append(trace_data)

        return self.mix(y), bands_here



    def forecast(self, total_imf, x_cf):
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

        return y  # (B, N, 1, T)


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




# -------------------------
# Small per-IMF forecast head
# -------------------------
class IMFResidualHead(nn.Module):
    """
    Deterministic: forecast = baseline + sum_k gate_k * contrib_k
    - Uses only IMFs from the context window.
    - Shared tiny conv encodes each IMF's tail (few params).
    - Soft gates across IMFs to prevent overfitting.
    """
    def __init__(self, pred_len: int, tail: int = 64, hidden: int = 64,
                 dropout: float = 0.1, gate_tau: float = 1.0, band_dropout_p: float = 0.1):
        super().__init__()
        self.H = pred_len
        self.tail = tail
        self.band_dropout_p = band_dropout_p
        self.gate_tau = gate_tau

        # shared per-IMF encoder (very small)
        self.enc = nn.Sequential(
            nn.Conv1d(1, hidden, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1, bias=False),
            nn.SiLU(),
        )
        self.readout = nn.Linear(hidden, self.H)  # per-IMF contribution to horizon
        self.drop = nn.Dropout(dropout)

        # soft gate across IMFs from simple tail stats (energy + abs-mean)
        self.gate = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        # imfs: [B,C,K,L], x_cf: [B,C,L]
        B, C, K, L = imfs.shape
        T = min(self.tail, L)
        tail_imf = imfs[..., -T:]                     # [B,C,K,T]

        # (optional) band dropout to regularize
        if self.training and self.band_dropout_p > 0:
            mask = (torch.rand(B, C, K, 1, device=imfs.device) > self.band_dropout_p).float()
            tail_imf = tail_imf * mask

        # encode each IMF tail with shared conv
        z = tail_imf.reshape(B*C*K, 1, T)             # [B*C*K,1,T]
        h = self.enc(z).mean(-1)                      # global avg -> [B*C*K, hidden]
        h = self.drop(h).view(B, C, K, -1)            # [B,C,K,hidden]

        # per-IMF contribution
        y_band = self.readout(h.view(B*C*K, -1)).view(B, C, K, self.H)  # [B,C,K,H]

        # soft gates from stats
        e = tail_imf.pow(2).mean(-1)                  # [B,C,K]
        a = tail_imf.abs().mean(-1)                   # [B,C,K]
        g = self.gate(torch.stack([e, a], dim=-1)).squeeze(-1)          # [B,C,K]
        w = torch.softmax(g / self.gate_tau, dim=2)                      # [B,C,K]

        contrib = (y_band * w.unsqueeze(-1)).sum(dim=2)                  # [B,C,H]
        return contrib    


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
# Trace persistence utilities
# -------------------------
def save_trace_data(trace_store, run_id, epoch, step, base_dir="temp/logs"):
    """Save trace data to disk with organized structure."""
    if not trace_store:
        return
    
    # Create directory structure
    trace_dir = os.path.join(base_dir, f"exp_{run_id}", "traces")
    os.makedirs(trace_dir, exist_ok=True)
    
    # Save full trace data
    trace_file = os.path.join(trace_dir, f"trace_epoch{epoch}_step{step}.pt")
    torch.save(trace_store, trace_file)
    
    # Generate summary CSVs
    save_routing_summary(trace_store, trace_dir, epoch, step)
    save_forecast_summary(trace_store, trace_dir, epoch, step)
    
    # Generate tree summary plot
    save_tree_summary_plot(trace_store, tag=f"epoch{epoch}_step{step}", b_idx=0, c_idx=0)
    
    print(f"[Trace] Saved trace data to {trace_file}")
    return trace_file

def save_routing_summary(trace_store, trace_dir, epoch, step):
    """Save routing energy and weight summary CSV."""
    csv_file = os.path.join(trace_dir, f"routing_energy_epoch{epoch}_step{step}.csv")
    
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['depth', 'node_id', 'side', 'x_in_norm', 'y_stitched_norm', 
                        'sum_wL', 'sum_wR', 'entropy_wL', 'entropy_wR', 'decomp_kind'])
        
        for trace_data in trace_store:
            if 'x_in' in trace_data and trace_data['x_in'] is not None:
                x_in_norm = float(trace_data['x_in'].norm().item())
            else:
                x_in_norm = 0.0
                
            if 'y_stitched' in trace_data and trace_data['y_stitched'] is not None:
                y_stitched_norm = float(trace_data['y_stitched'].norm().item())
            else:
                y_stitched_norm = 0.0
                
            sum_wL = float(trace_data.get('wL', torch.tensor(0.0)).sum().item()) if 'wL' in trace_data else 0.0
            sum_wR = float(trace_data.get('wR', torch.tensor(0.0)).sum().item()) if 'wR' in trace_data else 0.0
            entropy_wL = float(trace_data.get('wL_entropy', torch.tensor(0.0)).mean().item()) if 'wL_entropy' in trace_data else 0.0
            entropy_wR = float(trace_data.get('wR_entropy', torch.tensor(0.0)).mean().item()) if 'wR_entropy' in trace_data else 0.0
            
            writer.writerow([
                trace_data.get('depth', -1),
                trace_data.get('node_id', -1),
                trace_data.get('side', 'unknown'),
                x_in_norm,
                y_stitched_norm,
                sum_wL,
                sum_wR,
                entropy_wL,
                entropy_wR,
                trace_data.get('decomp_kind', 'unknown')
            ])

def save_forecast_summary(trace_store, trace_dir, epoch, step):
    """Save forecast contribution summary CSV."""
    csv_file = os.path.join(trace_dir, f"forecast_contrib_epoch{epoch}_step{step}.csv")
    
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['band_id', 'contribution_norm', 'contribution_pct', 'gate_weight', 'energy'])
        
        for trace_data in trace_store:
            if 'per_band_forecast' in trace_data and trace_data['per_band_forecast'] is not None:
                per_band = trace_data['per_band_forecast']  # [B,C,2K,H]
                band_gates = trace_data.get('band_gates', None)  # [B,C,2K]
                band_energy = trace_data.get('band_energy', None)  # [B,C,K]
                
                # Take first batch and channel for summary
                per_band = per_band[0, 0]  # [2K,H]
                total_contrib = per_band.norm(dim=1)  # [2K]
                total_norm = total_contrib.sum()
                
                for k in range(per_band.size(0)):
                    contrib_norm = float(total_contrib[k].item())
                    contrib_pct = float((contrib_norm / (total_norm + 1e-8)).item() * 100)
                    gate_weight = float(band_gates[0, 0, k].item()) if band_gates is not None else 0.0
                    
                    # Map band index to energy (if available)
                    if band_energy is not None:
                        energy_idx = min(k, band_energy.size(-1) - 1)
                        energy = float(band_energy[0, 0, energy_idx].item())
                    else:
                        energy = 0.0
                    
                    writer.writerow([k, contrib_norm, contrib_pct, gate_weight, energy])

def load_trace_data(trace_file):
    """Load trace data from disk."""
    return torch.load(trace_file, map_location='cpu')

def get_trace_summary_stats(trace_store):
    """Get summary statistics from trace data."""
    if not trace_store:
        return {}
    
    stats = {
        'num_nodes': len(trace_store),
        'depths': [d.get('depth', -1) for d in trace_store],
        'sides': [d.get('side', 'unknown') for d in trace_store],
        'decomp_kinds': [d.get('decomp_kind', 'unknown') for d in trace_store],
    }
    
    # Energy statistics
    energies = []
    for d in trace_store:
        if 'band_energy' in d and d['band_energy'] is not None:
            energies.extend(d['band_energy'].flatten().tolist())
        if 'band_energy_L' in d and d['band_energy_L'] is not None:
            energies.extend(d['band_energy_L'].flatten().tolist())
        if 'band_energy_R' in d and d['band_energy_R'] is not None:
            energies.extend(d['band_energy_R'].flatten().tolist())
    
    if energies:
        stats['energy_mean'] = np.mean(energies)
        stats['energy_std'] = np.std(energies)
        stats['energy_min'] = np.min(energies)
        stats['energy_max'] = np.max(energies)
    
    return stats

# -------------------------
# Example usage functions
# -------------------------
def run_with_trace(model, x, mode="route", run_id="default", epoch=0, step=0, 
                   trace_every=50, trace_channels=(0,), trace_downsample=4):
    """Example function showing how to use trace mode."""
    trace_store = []
    
    # Run model with trace
    output = model(x, mode=mode, trace=True, trace_store=trace_store,
                   trace_every=trace_every, trace_channels=trace_channels,
                   trace_downsample=trace_downsample, global_step=step)
    
    # Save trace data
    if trace_store:
        trace_file = save_trace_data(trace_store, run_id, epoch, step)
        stats = get_trace_summary_stats(trace_store)
        print(f"[Trace] Collected {len(trace_store)} node traces")
        print(f"[Trace] Summary: {stats}")
        return output, trace_file
    else:
        return output, None

def analyze_trace_file(trace_file):
    """Analyze a saved trace file and print insights."""
    trace_store = load_trace_data(trace_file)
    stats = get_trace_summary_stats(trace_store)
    
    print(f"=== Trace Analysis: {trace_file} ===")
    print(f"Number of nodes: {stats.get('num_nodes', 0)}")
    print(f"Depths: {set(stats.get('depths', []))}")
    print(f"Sides: {set(stats.get('sides', []))}")
    print(f"Decomposition kinds: {set(stats.get('decomp_kinds', []))}")
    
    if 'energy_mean' in stats:
        print(f"Band energy - Mean: {stats['energy_mean']:.4f}, Std: {stats['energy_std']:.4f}")
        print(f"Band energy - Min: {stats['energy_min']:.4f}, Max: {stats['energy_max']:.4f}")
    
    return trace_store, stats


