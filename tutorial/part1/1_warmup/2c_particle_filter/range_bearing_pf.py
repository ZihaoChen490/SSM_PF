#!/usr/bin/env python3
"""
Range-Bearing Model: Particle Filter Analysis
Standard particle filter for Range-Bearing tracking
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
from typing import Tuple, Dict

# Import Range-Bearing model
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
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

def range_bearing_particle_filter(observations: np.ndarray, dt: float, process_noise: float, 
                                 obs_noise: float, sensor_pos: Tuple[float, float],
                                 N: int = 1000, resample_threshold: float = 0.5, 
                                 seed: int = 42) -> Dict:
    """
    Particle filter for Range-Bearing model
    
    Args:
        observations: Range-bearing observations [T, 2]
        dt: Time step
        process_noise: Process noise std
        obs_noise: Observation noise std
        sensor_pos: Sensor position (x_s, y_s)
        N: Number of particles
        resample_threshold: ESS threshold for resampling
        seed: Random seed
        
    Returns:
        results: Dictionary with filter results and diagnostics
    """
    rng = np.random.RandomState(seed)
    T = len(observations)
    
    # Initialize particles [x, y, vx, vy]
    particles = np.zeros((N, 4))
    particles[:, 0] = rng.normal(10.0, 2.0, N)  # x
    particles[:, 1] = rng.normal(5.0, 2.0, N)   # y
    particles[:, 2] = rng.normal(1.0, 0.5, N)   # vx
    particles[:, 3] = rng.normal(0.5, 0.5, N)   # vy
    
    weights = np.ones(N) / N
    
    # State transition matrix
    F = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]])
    
    # Process noise covariance
    Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                    [0, dt**4/4, 0, dt**3/2],
                                    [dt**3/2, 0, dt**2, 0],
                                    [0, dt**3/2, 0, dt**2]])
    
    # Storage
    x_filt = np.zeros((T, 4))
    ess_history = np.zeros(T)
    resample_events = []
    weight_history = []
    
    # Initial state
    x_filt[0] = np.average(particles, weights=weights, axis=0)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    
    # Run particle filter
    for t in range(1, T):
        # Propagate particles: x_t = F*x_{t-1} + noise
        noise = rng.multivariate_normal(np.zeros(4), Q, N)
        particles = (F @ particles.T).T + noise
        
        # Calculate weights: p(z_t | x_t)
        # Observation: [range, bearing]
        z_obs = observations[t]
        x_s, y_s = sensor_pos
        
        log_weights = np.zeros(N)
        for i in range(N):
            x, y, vx, vy = particles[i]
            
            # Predicted observation
            range_pred = np.sqrt((x - x_s)**2 + (y - y_s)**2)
            bearing_pred = np.arctan2(y - y_s, x - x_s)
            
            # Innovation
            range_innov = z_obs[0] - range_pred
            bearing_innov = z_obs[1] - bearing_pred
            bearing_innov = np.arctan2(np.sin(bearing_innov), np.cos(bearing_innov))
            
            # Log-likelihood
            log_weights[i] = -0.5 * (range_innov**2 + bearing_innov**2) / obs_noise**2
        
        # Numerical stability: subtract max
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= (np.sum(weights) + 1e-12)
        
        # Calculate ESS
        ess = effective_sample_size(weights)
        ess_history[t] = ess
        weight_history.append(weights.copy())
        
        # Resampling
        if ess < resample_threshold * N:
            indices = systematic_resample(weights, rng)
            particles = particles[indices]
            weights = np.ones(N) / N
            resample_events.append(t)
        
        # State estimate
        x_filt[t] = np.average(particles, weights=weights, axis=0)
    
    return {
        'states': x_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history
    }

def visualize_range_bearing_pf():
    """Visualize particle filter results on Range-Bearing model"""
    
    # Generate Range-Bearing data
    results = range_bearing_model(T=200, dt=0.1, sensor_pos=(0.0, 0.0), 
                                target_init=(10.0, 5.0, 1.0, 0.5),
                                process_noise=0.1, obs_noise=0.1, seed=42)
    
    states_true = results['states']
    observations = results['observations']
    params = results['params']
    
    # Run particle filter
    pf_results = range_bearing_particle_filter(observations, params['dt'], 
                                             params['process_noise'], params['obs_noise'],
                                             params['sensor_pos'], N=1000, 
                                             resample_threshold=0.5, seed=42)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    t = np.arange(len(states_true))
    sensor_pos = params['sensor_pos']
    
    # (a) 2D trajectory comparison
    axes[0, 0].plot(states_true[:, 0], states_true[:, 1], 'k-', linewidth=3, 
                   label='True trajectory', alpha=0.8)
    axes[0, 0].plot(pf_results['states'][:, 0], pf_results['states'][:, 1], 'r--', 
                   linewidth=2, label='PF Estimate', alpha=0.8)
    axes[0, 0].scatter(sensor_pos[0], sensor_pos[1], color='red', s=100, marker='s', 
                       label='Sensor', zorder=5)
    axes[0, 0].set_title('(a) 2D Trajectory Comparison\nParticle Filter Performance', fontweight='bold')
    axes[0, 0].set_xlabel('X position')
    axes[0, 0].set_ylabel('Y position')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axis('equal')
    
    # (b) ESS evolution
    axes[0, 1].plot(t, pf_results['ess_history'], 'g-', linewidth=2, label='ESS', alpha=0.8)
    axes[0, 1].axhline(y=0.5 * 1000, color='r', linestyle='--', alpha=0.7, 
                      label='Resample threshold')
    axes[0, 1].set_title('(b) Effective Sample Size\nParticle Degeneracy Monitoring', fontweight='bold')
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('ESS')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # (c) Resampling events
    if pf_results['resample_events']:
        axes[1, 0].scatter(pf_results['resample_events'], [1] * len(pf_results['resample_events']), 
                           color='red', s=50, alpha=0.8, label='Resample events')
        axes[1, 0].set_title('(c) Resampling Events\nDegeneracy Correction', fontweight='bold')
    else:
        axes[1, 0].text(0.5, 0.5, 'No resampling needed', ha='center', va='center', 
                        transform=axes[1, 0].transAxes, fontsize=14)
        axes[1, 0].set_title('(c) Resampling Events\nNo Degeneracy Detected', fontweight='bold')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Resample')
    axes[1, 0].set_ylim(0.5, 1.5)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # (d) Position error
    pos_error = np.sqrt((pf_results['states'][:, 0] - states_true[:, 0])**2 + 
                       (pf_results['states'][:, 1] - states_true[:, 1])**2)
    axes[1, 1].plot(t, pos_error, 'b-', linewidth=2, label='Position error', alpha=0.8)
    axes[1, 1].set_title('(d) Position Error\nTracking Accuracy', fontweight='bold')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Position Error')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Range-Bearing Model: Particle Filter Analysis\n'
                f'Sensor at ({sensor_pos[0]}, {sensor_pos[1]}), '
                f'Target start at ({states_true[0,0]:.1f}, {states_true[0,1]:.1f})', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "range_bearing_pf_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Range-Bearing PF analysis saved to: {output_path}")
    
    plt.close()
    
    # Print performance metrics
    rmse_pf = np.sqrt(np.mean(pos_error**2))
    
    print(f"\n=== Range-Bearing Model Particle Filter Performance ===")
    print(f"PF RMSE: {rmse_pf:.4f}")
    print(f"Mean ESS: {np.mean(pf_results['ess_history']):.1f}")
    print(f"Min ESS: {np.min(pf_results['ess_history']):.1f}")
    print(f"Resample events: {len(pf_results['resample_events'])}")
    print(f"Resample frequency: {len(pf_results['resample_events'])/len(states_true):.3f}")
    
    return states_true, observations, pf_results, params

if __name__ == "__main__":
    states_true, observations, pf_results, params = visualize_range_bearing_pf()
