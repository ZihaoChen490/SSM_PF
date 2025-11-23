#!/usr/bin/env python3
"""
Comprehensive Particle Filter Analysis: SV + Range-Bearing
Figure 5: Particle filtering on the SV and RB models
2x4 grid layout following the caption structure
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
from typing import Tuple, Dict

# Import models from 2a
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

def systematic_resample(weights: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Systematic resampling algorithm"""
    N = len(weights)
    cumsum = np.cumsum(weights)
    u = (rng.random() + np.arange(N)) / N
    
    indices = np.zeros(N, dtype=int)
    j = 0
    for i in range(N):
        while j < N and u[i] > cumsum[j]:
            j += 1
        indices[i] = j % N
    
    return indices

def effective_sample_size(weights: np.ndarray) -> float:
    """Calculate effective sample size (ESS)"""
    return 1.0 / np.sum(weights**2)

def sv_particle_filter(y_obs: np.ndarray, phi: float, sigma: float, beta: float,
                      N: int = 1000, resample_threshold: float = 0.5, 
                      seed: int = 42) -> Dict:
    """Particle filter for SV model"""
    rng = np.random.RandomState(seed)
    T = len(y_obs)
    
    particles = rng.normal(0, sigma / np.sqrt(1 - phi**2), N)
    weights = np.ones(N) / N
    
    h_filt = np.zeros(T)
    ess_history = np.zeros(T)
    resample_events = []
    weight_history = []
    error_history = []
    
    h_filt[0] = np.average(particles, weights=weights)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    error_history.append(0.0)  # No error at t=0
    
    for t in range(1, T):
        eta_t = rng.normal(0, 1, N)
        particles = phi * particles + sigma * eta_t
        
        log_weights = -0.5 * (y_obs[t]**2 / (beta**2 * np.exp(particles)) + 
                             np.log(2 * np.pi * beta**2 * np.exp(particles)))
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= (np.sum(weights) + 1e-12)
        
        ess = effective_sample_size(weights)
        ess_history[t] = ess
        weight_history.append(weights.copy())
        
        if ess < resample_threshold * N:
            indices = systematic_resample(weights, rng)
            particles = particles[indices]
            weights = np.ones(N) / N
            resample_events.append(t)
        
        h_filt[t] = np.average(particles, weights=weights)
        error_history.append(0.0)  # Will be filled with true error later
    
    return {
        'states': h_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history,
        'error_history': error_history
    }

def rb_particle_filter(observations: np.ndarray, dt: float, process_noise: float, 
                      obs_noise: float, sensor_pos: Tuple[float, float],
                      N: int = 1000, resample_threshold: float = 0.5, 
                      seed: int = 42) -> Dict:
    """Particle filter for Range-Bearing model"""
    rng = np.random.RandomState(seed)
    T = len(observations)
    
    particles = np.zeros((N, 4))
    particles[:, 0] = rng.normal(15.0, 1.0, N)
    particles[:, 1] = rng.normal(10.0, 1.0, N)
    particles[:, 2] = rng.normal(0.5, 0.2, N)
    particles[:, 3] = rng.normal(0.3, 0.2, N)
    
    weights = np.ones(N) / N
    
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                    [0, dt**4/4, 0, dt**3/2],
                                    [dt**3/2, 0, dt**2, 0],
                                    [0, dt**3/2, 0, dt**2]])
    
    x_filt = np.zeros((T, 4))
    ess_history = np.zeros(T)
    resample_events = []
    weight_history = []
    error_history = []
    
    x_filt[0] = np.average(particles, weights=weights, axis=0)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    error_history.append(0.0)
    
    for t in range(1, T):
        if t < T//3:
            noise = rng.multivariate_normal(np.zeros(4), Q, N)
            particles = (F @ particles.T).T + noise
        elif t < 2*T//3:
            turn_force = np.array([0, 0, -0.1 * np.sin(0.1 * t), 0.1 * np.cos(0.1 * t)])
            noise = rng.multivariate_normal(np.zeros(4), Q, N)
            particles = (F @ particles.T).T + turn_force + noise
        else:
            noise = rng.multivariate_normal(np.zeros(4), Q, N)
            particles = (F @ particles.T).T + noise
        
        z_obs = observations[t]
        x_s, y_s = sensor_pos
        
        log_weights = np.zeros(N)
        for i in range(N):
            x, y, vx, vy = particles[i]
            
            range_pred = np.sqrt((x - x_s)**2 + (y - y_s)**2)
            bearing_pred = np.arctan2(y - y_s, x - x_s)
            
            range_innov = z_obs[0] - range_pred
            bearing_innov = z_obs[1] - bearing_pred
            bearing_innov = np.arctan2(np.sin(bearing_innov), np.cos(bearing_innov))
            
            log_weights[i] = -0.5 * (range_innov**2 + bearing_innov**2) / obs_noise**2
        
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= (np.sum(weights) + 1e-12)
        
        ess = effective_sample_size(weights)
        ess_history[t] = ess
        weight_history.append(weights.copy())
        
        if ess < resample_threshold * N:
            indices = systematic_resample(weights, rng)
            particles = particles[indices]
            weights = np.ones(N) / N
            resample_events.append(t)
        
        x_filt[t] = np.average(particles, weights=weights, axis=0)
        error_history.append(0.0)  # Will be filled with true error later
    
    return {
        'states': x_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history,
        'error_history': error_history
    }


def create_comprehensive_2c_analysis():
    """Create comprehensive 2c particle filter analysis with 2x4 grid"""
    
    # Generate data
    h_sv, y_sv, sv_params = doucet09_sv_model(T=500, seed=42)
    rb_results = range_bearing_model(T=200, seed=42)
    
    # Run SV particle filter
    sv_pf_results = sv_particle_filter(y_sv, sv_params['phi'], sv_params['sigma'], 
                                      sv_params['beta'], N=1000, resample_threshold=0.5, seed=42)
    
    # Run RB particle filter
    rb_pf_results = rb_particle_filter(rb_results['observations'], rb_results['params']['dt'],
                                      rb_results['params']['process_noise'], rb_results['params']['obs_noise'],
                                      rb_results['params']['sensor_pos'], N=1000, 
                                      resample_threshold=0.5, seed=42)
    
    # Compute errors
    sv_error = np.abs(sv_pf_results['states'] - h_sv)
    rb_pos_error = np.sqrt((rb_pf_results['states'][:, 0] - rb_results['states'][:, 0])**2 + 
                           (rb_pf_results['states'][:, 1] - rb_results['states'][:, 1])**2)
    
    # Create 2x4 figure
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    t_sv = np.arange(len(h_sv))
    t_rb = np.arange(len(rb_results['states']))
    
    # (a) SV: State and trajectory estimates
    axes[0, 0].plot(t_sv, h_sv, 'b-', linewidth=2, label='True h_t', alpha=0.8)
    axes[0, 0].plot(t_sv, sv_pf_results['states'], color='#FF69B4', linestyle='--', linewidth=2, label='PF Estimate', alpha=0.8)
    axes[0, 0].set_title('(a) SV: State Estimation\nN = 1000 particles', fontweight='bold', fontsize=13)
    axes[0, 0].set_xlabel('Time', fontsize=11)
    axes[0, 0].set_ylabel('h_t (log-volatility)', fontsize=11)
    axes[0, 0].legend(fontsize=10, frameon=False)
    axes[0, 0].tick_params(labelsize=10)
    axes[0, 0].grid(True, alpha=0.2)
    
    # (b) SV: ESS over time with resampling events
    axes[0, 1].plot(t_sv, sv_pf_results['ess_history'], color='#87CEEB', linewidth=2, label='ESS', alpha=0.8)
    axes[0, 1].axhline(y=0.5 * 1000, color='#FF69B4', linestyle='--', alpha=0.7, linewidth=1.5,
                      label='Resample threshold (50% N)')
    axes[0, 1].axhline(y=0.1 * 1000, color='orange', linestyle=':', alpha=0.7, linewidth=1.5,
                      label='Severe degeneracy (10% N)')
    axes[0, 1].fill_between(t_sv, 0, 0.1 * 1000, alpha=0.2, color='#FF69B4', label='Degeneracy region')
    if sv_pf_results['resample_events']:
        axes[0, 1].scatter(sv_pf_results['resample_events'], 
                          sv_pf_results['ess_history'][sv_pf_results['resample_events']],
                          color='#FF69B4', s=30, marker='x', zorder=5, label='Resample events')
    axes[0, 1].set_title('(b) SV: Effective Sample Size\nLow ESS → Particle Degeneracy', fontweight='bold', fontsize=13)
    axes[0, 1].set_xlabel('Time', fontsize=11)
    axes[0, 1].set_ylabel('ESS', fontsize=11)
    axes[0, 1].legend(fontsize=9, frameon=False, loc='upper right')
    axes[0, 1].tick_params(labelsize=10)
    axes[0, 1].grid(True, alpha=0.2)
    
    # (c) SV: Relationship between ESS and estimation error
    ess_vals = sv_pf_results['ess_history'][1:]  # Skip t=0
    error_vals = sv_error[1:]
    
    # Create bins for ESS and compute mean error in each bin
    ess_bins = np.linspace(0, 1000, 20)
    bin_centers = (ess_bins[:-1] + ess_bins[1:]) / 2
    bin_errors = []
    for i in range(len(ess_bins)-1):
        mask = (ess_vals >= ess_bins[i]) & (ess_vals < ess_bins[i+1])
        if np.sum(mask) > 0:
            bin_errors.append(np.mean(error_vals[mask]))
        else:
            bin_errors.append(np.nan)
    
    axes[0, 2].scatter(ess_vals, error_vals, alpha=0.3, s=10, color='#87CEEB', label='Data points')
    axes[0, 2].plot(bin_centers, bin_errors, color='#FF69B4', linewidth=2.5, marker='o', markersize=6,
                   label='Mean error', alpha=0.8)
    axes[0, 2].axvline(x=0.1 * 1000, color='orange', linestyle=':', alpha=0.7, linewidth=1.5,
                      label='Degeneracy threshold')
    axes[0, 2].set_title('(c) SV: ESS vs Estimation Error\nLow ESS → High Error', fontweight='bold', fontsize=13)
    axes[0, 2].set_xlabel('ESS', fontsize=11)
    axes[0, 2].set_ylabel('|Error|', fontsize=11)
    axes[0, 2].legend(fontsize=9, frameon=False)
    axes[0, 2].tick_params(labelsize=10)
    axes[0, 2].grid(True, alpha=0.2)
    
    # (d) SV: Particle weight histograms illustrating degeneracy
    # Find degenerate and normal time points
    degenerate_times = []
    normal_times = []
    for t in range(len(sv_pf_results['weight_history'])):
        if sv_pf_results['ess_history'][t] < 300:  # Low ESS indicates degeneracy
            degenerate_times.append(t)
        elif sv_pf_results['ess_history'][t] > 800:  # High ESS indicates good diversity
            normal_times.append(t)
    
    # Show comparison: degenerate vs normal
    if degenerate_times and normal_times:
        t_degen = degenerate_times[len(degenerate_times)//2]
        t_normal = normal_times[len(normal_times)//2]
        weights_degen = sv_pf_results['weight_history'][t_degen]
        weights_normal = sv_pf_results['weight_history'][t_normal]
        
        # Plot degenerate weights (most weights near 0, few large)
        axes[0, 3].hist(weights_degen, bins=50, alpha=0.6, color='#FF69B4', edgecolor='black', 
                       linewidth=0.5, label=f'Degenerate (t={t_degen}, ESS={sv_pf_results["ess_history"][t_degen]:.0f})')
        # Plot normal weights for comparison
        axes[0, 3].hist(weights_normal, bins=50, alpha=0.6, color='#87CEEB', edgecolor='black', 
                       linewidth=0.5, label=f'Normal (t={t_normal}, ESS={sv_pf_results["ess_history"][t_normal]:.0f})')
        axes[0, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5, 
                          label='Uniform (1/N)')
        axes[0, 3].set_title('(d) SV: Weight Histograms\nDegeneracy: Most weights ≈ 0', 
                           fontweight='bold', fontsize=13)
    elif degenerate_times:
        t_degen = degenerate_times[len(degenerate_times)//2]
        weights_degen = sv_pf_results['weight_history'][t_degen]
        axes[0, 3].hist(weights_degen, bins=50, alpha=0.7, color='#FF69B4', edgecolor='black', linewidth=0.5)
        axes[0, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5, 
                          label=f'Uniform (1/N), ESS={sv_pf_results["ess_history"][t_degen]:.1f}')
        axes[0, 3].set_title(f'(d) SV: Weight Histogram\nt={t_degen}, illustrating degeneracy', 
                           fontweight='bold', fontsize=13)
    else:
        weights_normal = sv_pf_results['weight_history'][len(sv_pf_results['weight_history'])//2]
        axes[0, 3].hist(weights_normal, bins=50, alpha=0.7, color='#87CEEB', edgecolor='black', linewidth=0.5)
        axes[0, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5,
                          label=f'Uniform (1/N), ESS={sv_pf_results["ess_history"][len(sv_pf_results["ess_history"])//2]:.1f}')
        axes[0, 3].set_title('(d) SV: Weight Histogram\nillustrating degeneracy', 
                           fontweight='bold', fontsize=13)
    axes[0, 3].set_xlabel('Particle Weight', fontsize=11)
    axes[0, 3].set_ylabel('Frequency', fontsize=11)
    axes[0, 3].legend(fontsize=9, frameon=False)
    axes[0, 3].tick_params(labelsize=10)
    axes[0, 3].grid(True, alpha=0.2)
    
    # (e) RB: State and trajectory estimates
    axes[1, 0].plot(rb_results['states'][:, 0], rb_results['states'][:, 1], 'b-', linewidth=2, 
                   label='True trajectory', alpha=0.8)
    axes[1, 0].plot(rb_pf_results['states'][:, 0], rb_pf_results['states'][:, 1], color='#FF69B4', linestyle='--', 
                   linewidth=2, label='PF Estimate', alpha=0.8)
    axes[1, 0].scatter(rb_results['params']['sensor_pos'][0], rb_results['params']['sensor_pos'][1], 
                      color='#FF69B4', s=100, marker='s', label='Sensor', zorder=5, edgecolors='black', linewidth=1)
    axes[1, 0].set_title('(e) RB: Trajectory Estimation\nN = 1000 particles', fontweight='bold', fontsize=13)
    axes[1, 0].set_xlabel('X position', fontsize=11)
    axes[1, 0].set_ylabel('Y position', fontsize=11)
    axes[1, 0].legend(fontsize=10, frameon=False)
    axes[1, 0].tick_params(labelsize=10)
    axes[1, 0].axis('equal')
    axes[1, 0].grid(True, alpha=0.2)
    
    # (f) RB: ESS over time with resampling events
    axes[1, 1].plot(t_rb, rb_pf_results['ess_history'], color='#87CEEB', linewidth=2, label='ESS', alpha=0.8)
    axes[1, 1].axhline(y=0.5 * 1000, color='#FF69B4', linestyle='--', alpha=0.7, linewidth=1.5,
                      label='Resample threshold (50% N)')
    axes[1, 1].axhline(y=0.1 * 1000, color='orange', linestyle=':', alpha=0.7, linewidth=1.5,
                      label='Severe degeneracy (10% N)')
    axes[1, 1].fill_between(t_rb, 0, 0.1 * 1000, alpha=0.2, color='#FF69B4', label='Degeneracy region')
    if rb_pf_results['resample_events']:
        axes[1, 1].scatter(rb_pf_results['resample_events'], 
                          rb_pf_results['ess_history'][rb_pf_results['resample_events']],
                          color='#FF69B4', s=30, marker='x', zorder=5, label='Resample events')
    axes[1, 1].set_title('(f) RB: Effective Sample Size\nLow ESS → Particle Degeneracy', fontweight='bold', fontsize=13)
    axes[1, 1].set_xlabel('Time', fontsize=11)
    axes[1, 1].set_ylabel('ESS', fontsize=11)
    axes[1, 1].legend(fontsize=9, frameon=False, loc='upper right')
    axes[1, 1].tick_params(labelsize=10)
    axes[1, 1].grid(True, alpha=0.2)
    
    # (g) RB: Relationship between ESS and estimation error
    ess_vals_rb = rb_pf_results['ess_history'][1:]
    error_vals_rb = rb_pos_error[1:]
    
    ess_bins_rb = np.linspace(0, 1000, 20)
    bin_centers_rb = (ess_bins_rb[:-1] + ess_bins_rb[1:]) / 2
    bin_errors_rb = []
    for i in range(len(ess_bins_rb)-1):
        mask = (ess_vals_rb >= ess_bins_rb[i]) & (ess_vals_rb < ess_bins_rb[i+1])
        if np.sum(mask) > 0:
            bin_errors_rb.append(np.mean(error_vals_rb[mask]))
        else:
            bin_errors_rb.append(np.nan)
    
    axes[1, 2].scatter(ess_vals_rb, error_vals_rb, alpha=0.3, s=10, color='#87CEEB', label='Data points')
    axes[1, 2].plot(bin_centers_rb, bin_errors_rb, color='#FF69B4', linewidth=2.5, marker='o', markersize=6,
                   label='Mean error', alpha=0.8)
    axes[1, 2].axvline(x=0.1 * 1000, color='orange', linestyle=':', alpha=0.7, linewidth=1.5,
                      label='Degeneracy threshold')
    axes[1, 2].set_title('(g) RB: ESS vs Estimation Error\nLow ESS → High Error', fontweight='bold', fontsize=13)
    axes[1, 2].set_xlabel('ESS', fontsize=11)
    axes[1, 2].set_ylabel('Position Error', fontsize=11)
    axes[1, 2].legend(fontsize=9, frameon=False)
    axes[1, 2].tick_params(labelsize=10)
    axes[1, 2].grid(True, alpha=0.2)
    
    # (h) RB: Particle weight histograms illustrating degeneracy
    # Find degenerate and normal time points
    degenerate_times_rb = []
    normal_times_rb = []
    for t in range(len(rb_pf_results['weight_history'])):
        if rb_pf_results['ess_history'][t] < 300:  # Low ESS indicates degeneracy
            degenerate_times_rb.append(t)
        elif rb_pf_results['ess_history'][t] > 800:  # High ESS indicates good diversity
            normal_times_rb.append(t)
    
    # Show comparison: degenerate vs normal
    if degenerate_times_rb and normal_times_rb:
        t_degen_rb = degenerate_times_rb[len(degenerate_times_rb)//2]
        t_normal_rb = normal_times_rb[len(normal_times_rb)//2]
        weights_degen_rb = rb_pf_results['weight_history'][t_degen_rb]
        weights_normal_rb = rb_pf_results['weight_history'][t_normal_rb]
        
        # Plot degenerate weights (most weights near 0, few large)
        axes[1, 3].hist(weights_degen_rb, bins=50, alpha=0.6, color='#FF69B4', edgecolor='black', 
                       linewidth=0.5, label=f'Degenerate (t={t_degen_rb}, ESS={rb_pf_results["ess_history"][t_degen_rb]:.0f})')
        # Plot normal weights for comparison
        axes[1, 3].hist(weights_normal_rb, bins=50, alpha=0.6, color='#87CEEB', edgecolor='black', 
                       linewidth=0.5, label=f'Normal (t={t_normal_rb}, ESS={rb_pf_results["ess_history"][t_normal_rb]:.0f})')
        axes[1, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5, 
                          label='Uniform (1/N)')
        axes[1, 3].set_title('(h) RB: Weight Histograms\nDegeneracy: Most weights ≈ 0', 
                           fontweight='bold', fontsize=13)
    elif degenerate_times_rb:
        t_degen_rb = degenerate_times_rb[len(degenerate_times_rb)//2]
        weights_degen_rb = rb_pf_results['weight_history'][t_degen_rb]
        axes[1, 3].hist(weights_degen_rb, bins=50, alpha=0.7, color='#FF69B4', edgecolor='black', linewidth=0.5)
        axes[1, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5, 
                          label=f'Uniform (1/N), ESS={rb_pf_results["ess_history"][t_degen_rb]:.1f}')
        axes[1, 3].set_title(f'(h) RB: Weight Histogram\nt={t_degen_rb}, illustrating degeneracy', 
                           fontweight='bold', fontsize=13)
    else:
        weights_normal_rb = rb_pf_results['weight_history'][len(rb_pf_results['weight_history'])//2]
        axes[1, 3].hist(weights_normal_rb, bins=50, alpha=0.7, color='#87CEEB', edgecolor='black', linewidth=0.5)
        axes[1, 3].axvline(x=1.0/1000, color='b', linestyle='--', linewidth=1.5,
                          label=f'Uniform (1/N), ESS={rb_pf_results["ess_history"][len(rb_pf_results["ess_history"])//2]:.1f}')
        axes[1, 3].set_title('(h) RB: Weight Histogram\nillustrating degeneracy', 
                           fontweight='bold', fontsize=13)
    axes[1, 3].set_xlabel('Particle Weight', fontsize=11)
    axes[1, 3].set_ylabel('Frequency', fontsize=11)
    axes[1, 3].legend(fontsize=9, frameon=False)
    axes[1, 3].tick_params(labelsize=10)
    axes[1, 3].grid(True, alpha=0.2)
    
    plt.suptitle('Figure 5: Particle Filtering on SV and RB Models', 
                fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comprehensive_2c_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Comprehensive 2c analysis saved to: {output_path}")
    
    plt.close()
    
    # Print performance metrics
    rmse_sv_pf = np.sqrt(np.mean(sv_error**2))
    rmse_rb_pf = np.sqrt(np.mean(rb_pos_error**2))
    
    print(f"\n=== Particle Filter Performance ===")
    print(f"SV Model - PF RMSE: {rmse_sv_pf:.4f}")
    print(f"SV Model - Mean ESS: {np.mean(sv_pf_results['ess_history']):.1f}")
    print(f"SV Model - Min ESS: {np.min(sv_pf_results['ess_history']):.1f}")
    print(f"SV Model - Resample events: {len(sv_pf_results['resample_events'])}")
    print(f"RB Model - PF RMSE: {rmse_rb_pf:.4f}")
    print(f"RB Model - Mean ESS: {np.mean(rb_pf_results['ess_history']):.1f}")
    print(f"RB Model - Min ESS: {np.min(rb_pf_results['ess_history']):.1f}")
    print(f"RB Model - Resample events: {len(rb_pf_results['resample_events'])}")
    
    return h_sv, y_sv, sv_params, rb_results, sv_pf_results, rb_pf_results

if __name__ == "__main__":
    results = create_comprehensive_2c_analysis()
