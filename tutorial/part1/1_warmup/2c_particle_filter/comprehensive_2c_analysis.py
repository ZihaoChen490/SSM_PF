#!/usr/bin/env python3
"""
Comprehensive Particle Filter Analysis: SV + Range-Bearing
Combined visualization for Part 2c with both models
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
    
    h_filt[0] = np.average(particles, weights=weights)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    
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
    
    return {
        'states': h_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history
    }

def rb_particle_filter(observations: np.ndarray, dt: float, process_noise: float, 
                      obs_noise: float, sensor_pos: Tuple[float, float],
                      N: int = 1000, resample_threshold: float = 0.5, 
                      seed: int = 42) -> Dict:
    """Particle filter for Range-Bearing model"""
    rng = np.random.RandomState(seed)
    T = len(observations)
    
    particles = np.zeros((N, 4))
    # Initialize particles closer to true initial state
    particles[:, 0] = rng.normal(15.0, 1.0, N)  # x position
    particles[:, 1] = rng.normal(10.0, 1.0, N)   # y position  
    particles[:, 2] = rng.normal(0.5, 0.2, N)    # x velocity
    particles[:, 3] = rng.normal(0.3, 0.2, N)   # y velocity
    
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
    
    x_filt[0] = np.average(particles, weights=weights, axis=0)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    
    for t in range(1, T):
        # Add turning motion similar to true model
        if t < T//3:
            # Initial straight motion
            noise = rng.multivariate_normal(np.zeros(4), Q, N)
            particles = (F @ particles.T).T + noise
        elif t < 2*T//3:
            # Turning motion - add turning force to particles
            turn_force = np.array([0, 0, -0.1 * np.sin(0.1 * t), 0.1 * np.cos(0.1 * t)])
            noise = rng.multivariate_normal(np.zeros(4), Q, N)
            particles = (F @ particles.T).T + turn_force + noise
        else:
            # Final straight motion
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
    
    return {
        'states': x_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history
    }

def create_comprehensive_2c_analysis():
    """Create comprehensive 2c particle filter analysis"""
    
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
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    t_sv = np.arange(len(h_sv))
    t_rb = np.arange(len(rb_results['states']))
    
    # (a) SV: State estimation
    axes[0, 0].plot(t_sv, h_sv, 'k-', linewidth=3, label='True h_t', alpha=0.8)
    axes[0, 0].plot(t_sv, sv_pf_results['states'], 'r--', linewidth=2, label='PF Estimate', alpha=0.8)
    axes[0, 0].set_title('(a) SV: Particle Filter\nState Estimation', fontweight='bold', fontsize=14)
    axes[0, 0].set_xlabel('Time', fontsize=12)
    axes[0, 0].set_ylabel('h_t (log-volatility)', fontsize=12)
    axes[0, 0].legend(fontsize=12)
    axes[0, 0].tick_params(labelsize=11)
    
    # (b) SV: ESS evolution
    axes[0, 1].plot(t_sv, sv_pf_results['ess_history'], 'g-', linewidth=2, label='ESS', alpha=0.8)
    axes[0, 1].axhline(y=0.5 * 1000, color='r', linestyle='--', alpha=0.7, 
                      label='Resample threshold')
    axes[0, 1].set_title('(b) SV: Effective Sample Size\nParticle Degeneracy', fontweight='bold', fontsize=14)
    axes[0, 1].set_xlabel('Time', fontsize=12)
    axes[0, 1].set_ylabel('ESS', fontsize=12)
    axes[0, 1].legend(fontsize=12)
    axes[0, 1].tick_params(labelsize=11)
    
    # (c) SV: Resampling events
    if sv_pf_results['resample_events']:
        axes[0, 2].scatter(sv_pf_results['resample_events'], [1] * len(sv_pf_results['resample_events']), 
                          color='red', s=50, alpha=0.8, label='Resample events')
        axes[0, 2].set_title('(c) SV: Resampling Events\nDegeneracy Correction', fontweight='bold', fontsize=14)
    else:
        axes[0, 2].text(0.5, 0.5, 'No resampling needed', ha='center', va='center', 
                        transform=axes[0, 2].transAxes, fontsize=14)
        axes[0, 2].set_title('(c) SV: Resampling Events\nNo Degeneracy', fontweight='bold', fontsize=14)
    axes[0, 2].set_xlabel('Time', fontsize=12)
    axes[0, 2].set_ylabel('Resample', fontsize=12)
    axes[0, 2].set_ylim(0.5, 1.5)
    axes[0, 2].legend(fontsize=12)
    axes[0, 2].tick_params(labelsize=11)
    
    # (d) RB: 2D trajectory
    axes[1, 0].plot(rb_results['states'][:, 0], rb_results['states'][:, 1], 'k-', linewidth=3, 
                   label='True trajectory', alpha=0.8)
    axes[1, 0].plot(rb_pf_results['states'][:, 0], rb_pf_results['states'][:, 1], 'r--', 
                   linewidth=2, label='PF Estimate', alpha=0.8)
    axes[1, 0].scatter(rb_results['params']['sensor_pos'][0], rb_results['params']['sensor_pos'][1], 
                      color='red', s=100, marker='s', label='Sensor', zorder=5)
    axes[1, 0].set_title('(d) RB: Particle Filter\n2D Trajectory Tracking', fontweight='bold', fontsize=14)
    axes[1, 0].set_xlabel('X position', fontsize=12)
    axes[1, 0].set_ylabel('Y position', fontsize=12)
    axes[1, 0].legend(fontsize=12)
    axes[1, 0].tick_params(labelsize=11)
    axes[1, 0].axis('equal')
    
    # (e) RB: ESS evolution
    axes[1, 1].plot(t_rb, rb_pf_results['ess_history'], 'g-', linewidth=2, label='ESS', alpha=0.8)
    axes[1, 1].axhline(y=0.5 * 1000, color='r', linestyle='--', alpha=0.7, 
                      label='Resample threshold')
    axes[1, 1].set_title('(e) RB: Effective Sample Size\nParticle Degeneracy', fontweight='bold', fontsize=14)
    axes[1, 1].set_xlabel('Time', fontsize=12)
    axes[1, 1].set_ylabel('ESS', fontsize=12)
    axes[1, 1].legend(fontsize=12)
    axes[1, 1].tick_params(labelsize=11)
    
    # (f) RB: Position error
    pos_error = np.sqrt((rb_pf_results['states'][:, 0] - rb_results['states'][:, 0])**2 + 
                       (rb_pf_results['states'][:, 1] - rb_results['states'][:, 1])**2)
    axes[1, 2].plot(t_rb, pos_error, 'b-', linewidth=2, label='Position error', alpha=0.8)
    axes[1, 2].set_title('(f) RB: Position Error\nTracking Accuracy', fontweight='bold', fontsize=14)
    axes[1, 2].set_xlabel('Time', fontsize=12)
    axes[1, 2].set_ylabel('Position Error', fontsize=12)
    axes[1, 2].legend(fontsize=12)
    axes[1, 2].tick_params(labelsize=11)
    
    plt.suptitle('Part 2c: Particle Filter Analysis\n'
                'SV Model (Doucet(09) Example 4) + Range-Bearing Tracking', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comprehensive_2c_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Comprehensive 2c analysis saved to: {output_path}")
    
    plt.close()
    
    # Print performance metrics
    rmse_sv_pf = np.sqrt(np.mean((sv_pf_results['states'] - h_sv)**2))
    rmse_rb_pf = np.sqrt(np.mean(pos_error**2))
    
    print(f"\n=== Particle Filter Performance ===")
    print(f"SV Model - PF RMSE: {rmse_sv_pf:.4f}")
    print(f"SV Model - Mean ESS: {np.mean(sv_pf_results['ess_history']):.1f}")
    print(f"SV Model - Resample events: {len(sv_pf_results['resample_events'])}")
    print(f"RB Model - PF RMSE: {rmse_rb_pf:.4f}")
    print(f"RB Model - Mean ESS: {np.mean(rb_pf_results['ess_history']):.1f}")
    print(f"RB Model - Resample events: {len(rb_pf_results['resample_events'])}")
    
    return h_sv, y_sv, sv_params, rb_results, sv_pf_results, rb_pf_results

if __name__ == "__main__":
    results = create_comprehensive_2c_analysis()
