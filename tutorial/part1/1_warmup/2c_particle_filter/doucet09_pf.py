#!/usr/bin/env python3
"""
Doucet(09) Example 4: Particle Filter Analysis
Standard particle filter for Stochastic Volatility model
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
from typing import Tuple, Dict

# Import Doucet(09) model
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import doucet09_sv_model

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

def doucet09_particle_filter(y_obs: np.ndarray, phi: float, sigma: float, beta: float,
                            N: int = 1000, resample_threshold: float = 0.5, 
                            seed: int = 42) -> Dict:
    """
    Particle filter for Doucet(09) Example 4 SV model
    
    Args:
        y_obs: Observations
        phi, sigma, beta: Model parameters
        N: Number of particles
        resample_threshold: ESS threshold for resampling
        seed: Random seed
        
    Returns:
        results: Dictionary with filter results and diagnostics
    """
    rng = np.random.RandomState(seed)
    T = len(y_obs)
    
    # Initialize particles
    particles = rng.normal(0, sigma / np.sqrt(1 - phi**2), N)  # Stationary distribution
    weights = np.ones(N) / N
    
    # Storage
    h_filt = np.zeros(T)
    ess_history = np.zeros(T)
    resample_events = []
    weight_history = []
    
    # Initial state
    h_filt[0] = np.average(particles, weights=weights)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    
    # Run particle filter
    for t in range(1, T):
        # Propagate particles: h_t = φ*h_{t-1} + σ*η_t
        eta_t = rng.normal(0, 1, N)
        particles = phi * particles + sigma * eta_t
        
        # Calculate weights: p(y_t | h_t) = N(0, β²*exp(h_t))
        # Log-likelihood: -0.5 * (y_t² / (β²*exp(h_t)) + log(2π*β²*exp(h_t)))
        log_weights = -0.5 * (y_obs[t]**2 / (beta**2 * np.exp(particles)) + 
                             np.log(2 * np.pi * beta**2 * np.exp(particles)))
        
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
        h_filt[t] = np.average(particles, weights=weights)
    
    return {
        'states': h_filt,
        'particles': particles,
        'weights': weights,
        'ess_history': ess_history,
        'resample_events': resample_events,
        'weight_history': weight_history
    }

def visualize_doucet09_pf():
    """Visualize particle filter results on Doucet(09) Example 4"""
    
    # Generate Doucet(09) data
    h_true, y_obs, params = doucet09_sv_model(T=500, phi=0.91, sigma=0.5, beta=0.5, seed=42)
    
    # Run particle filter
    pf_results = doucet09_particle_filter(y_obs, params['phi'], params['sigma'], params['beta'], 
                                         N=1000, resample_threshold=0.5, seed=42)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    t = np.arange(len(h_true))
    
    # (a) State estimation
    axes[0, 0].plot(t, h_true, 'k-', linewidth=2, label='True h_t', alpha=0.8)
    axes[0, 0].plot(t, pf_results['states'], 'r--', linewidth=2, label='PF Estimate', alpha=0.8)
    axes[0, 0].set_title('(a) State Estimation\nDoucet(09) Example 4 PF', fontweight='bold')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('h_t (log-volatility)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # (b) ESS evolution
    axes[0, 1].plot(t, pf_results['ess_history'], 'g-', linewidth=2, label='ESS', alpha=0.8)
    axes[0, 1].axhline(y=0.5 * 1000, color='r', linestyle='--', alpha=0.7, label='Resample threshold')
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
    
    # (d) Final particle distribution
    axes[1, 1].hist(pf_results['particles'], weights=pf_results['weights'], bins=30, 
                   alpha=0.7, color='blue', label='Particle weights')
    axes[1, 1].axvline(x=h_true[-1], color='red', linestyle='--', linewidth=2, 
                      label='True state', alpha=0.8)
    axes[1, 1].set_title('(d) Final Particle Distribution\nWeight Concentration', fontweight='bold')
    axes[1, 1].set_xlabel('State value')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Doucet(09) Example 4: Particle Filter Analysis\n'
                f'φ={params["phi"]}, σ={params["sigma"]}, β={params["beta"]}', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "doucet09_pf_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Doucet(09) PF analysis saved to: {output_path}")
    
    plt.close()
    
    # Print performance metrics
    rmse_pf = np.sqrt(np.mean((pf_results['states'] - h_true)**2))
    
    print(f"\n=== Doucet(09) Example 4 Particle Filter Performance ===")
    print(f"PF RMSE: {rmse_pf:.4f}")
    print(f"Mean ESS: {np.mean(pf_results['ess_history']):.1f}")
    print(f"Min ESS: {np.min(pf_results['ess_history']):.1f}")
    print(f"Resample events: {len(pf_results['resample_events'])}")
    print(f"Resample frequency: {len(pf_results['resample_events'])/len(h_true):.3f}")
    
    return h_true, y_obs, pf_results, params

if __name__ == "__main__":
    h_true, y_obs, pf_results, params = visualize_doucet09_pf()
