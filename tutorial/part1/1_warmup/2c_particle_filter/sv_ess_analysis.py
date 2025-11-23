#!/usr/bin/env python3
"""
Part 2c: Particle Filter Analysis for Stochastic Volatility Model
Comprehensive ESS analysis and particle degeneracy monitoring
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

# Import SV model from 2a
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import simulate_sv_model

def systematic_resample(weights, rng):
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

def effective_sample_size(weights):
    """Calculate effective sample size (ESS)"""
    return 1.0 / np.sum(weights**2)

def sv_proposal_sampler(x_prev, mu, phi, sigma, rng):
    """SV model proposal sampler"""
    mean = mu + phi * (x_prev - mu)
    return rng.normal(mean, sigma)

def sv_likelihood(y, h):
    """SV model likelihood"""
    variance = np.exp(h)
    return -0.5 * (y**2 / variance + np.log(2 * np.pi * variance))

def bootstrap_particle_filter_sv(y_obs, x0, P0, mu, phi, sigma, 
                                N=1000, resample_threshold=0.5, rng=None):
    """Bootstrap particle filter for SV model"""
    if rng is None:
        rng = np.random.RandomState(42)
    
    T = len(y_obs)
    
    # Initialize particles
    particles = rng.multivariate_normal(x0, P0, N)
    weights = np.ones(N) / N
    
    # Storage
    x_filt = np.zeros((T, 1))
    ess_history = np.zeros(T)
    resample_events = []
    weight_history = []
    
    # Initial state
    x_filt[0] = np.average(particles, weights=weights, axis=0)
    ess_history[0] = effective_sample_size(weights)
    weight_history.append(weights.copy())
    
    # Run particle filter
    for t in range(1, T):
        # Propagate particles
        new_particles = np.array([sv_proposal_sampler(particles[i], mu, phi, sigma, rng) 
                                 for i in range(N)])
        
        # Calculate weights
        log_weights = np.array([sv_likelihood(y_obs[t], new_particles[i]) 
                               for i in range(N)])
        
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
            particles = new_particles[indices]
            weights = np.ones(N) / N
            resample_events.append(t)
        else:
            particles = new_particles
        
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

def create_sv_ess_analysis():
    """Create SV model ESS analysis plot"""
    
    # Set larger font sizes
    plt.rcParams.update({'font.size': 14})
    plt.rcParams.update({'axes.labelsize': 16})
    plt.rcParams.update({'axes.titlesize': 18})
    plt.rcParams.update({'xtick.labelsize': 14})
    plt.rcParams.update({'ytick.labelsize': 14})
    plt.rcParams.update({'legend.fontsize': 14})
    
    print("=== SV Model ESS Analysis ===")
    
    # Generate SV data
    h_sv, y_sv, params_sv = simulate_sv_model()
    print(f"SV Parameters: mu={params_sv['mu']:.3f}, phi={params_sv['phi']:.3f}, sigma={params_sv['sigma']:.3f}")
    
    # PF parameters for SV
    x0_sv = np.array([params_sv['mu']])
    P0_sv = np.array([[0.1]])
    
    # Run PF
    rng = np.random.RandomState(42)
    pf_results = bootstrap_particle_filter_sv(
        y_sv, x0_sv, P0_sv, params_sv['mu'], params_sv['phi'], params_sv['sigma'],
        N=1000, resample_threshold=0.5, rng=rng
    )
    
    # Analyze results
    ess_history = pf_results['ess_history']
    resample_events = pf_results['resample_events']
    weight_history = pf_results['weight_history']
    
    print(f"Mean ESS: {np.mean(ess_history):.1f}")
    print(f"Min ESS: {np.min(ess_history):.1f}")
    print(f"Resampling count: {len(resample_events)}")
    print(f"Resampling frequency: {len(resample_events)/len(ess_history):.3f}")
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    t = np.arange(len(h_sv))
    
    # (a) SV state estimation
    axes[0, 0].plot(t, h_sv, 'k-', linewidth=3, label='True h_t', alpha=0.8)
    axes[0, 0].plot(t, pf_results['states'][:, 0], 'r--', linewidth=2, label='PF Estimate', alpha=0.8)
    axes[0, 0].set_xlabel('Time Step')
    axes[0, 0].set_ylabel('Log-Volatility h_t')
    axes[0, 0].set_title('(a) SV State Estimation\nParticle Filter vs True State', fontweight='bold')
    axes[0, 0].legend(fontsize=14, frameon=False)
    axes[0, 0].grid(False)
    
    # (b) ESS evolution
    axes[0, 1].plot(t, ess_history, 'g-', linewidth=2, label='ESS', alpha=0.8)
    axes[0, 1].axhline(y=0.5 * 1000, color='r', linestyle='--', alpha=0.7, label='Resampling Threshold (50%)')
    axes[0, 1].axhline(y=0.1 * 1000, color='orange', linestyle=':', alpha=0.7, label='Severe Degeneracy Threshold (10%)')
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Effective Sample Size')
    axes[0, 1].set_title('(b) ESS Evolution\nParticle Degeneracy Monitoring', fontweight='bold')
    axes[0, 1].legend(fontsize=14, frameon=False)
    axes[0, 1].grid(False)
    
    # (c) Resampling events
    if resample_events:
        axes[1, 0].scatter(resample_events, [1] * len(resample_events), 
                           color='red', s=100, alpha=0.8, label='Resampling Events')
        axes[1, 0].set_title('(c) Resampling Events\nDegeneracy Correction Timing', fontweight='bold')
    else:
        axes[1, 0].text(0.5, 0.5, 'No Resampling Needed', ha='center', va='center', 
                        transform=axes[1, 0].transAxes, fontsize=14)
        axes[1, 0].set_title('(c) Resampling Events\nNo Degeneracy Detected', fontweight='bold')
    axes[1, 0].set_xlabel('Time Step')
    axes[1, 0].set_ylabel('Resampling')
    axes[1, 0].set_ylim(0.5, 1.5)
    axes[1, 0].legend(fontsize=14, frameon=False)
    axes[1, 0].grid(False)
    
    # (d) Final particle distribution
    axes[1, 1].hist(pf_results['particles'], weights=pf_results['weights'], 
                   bins=30, alpha=0.7, color='blue', label='Particle Weight Distribution')
    axes[1, 1].axvline(x=h_sv[-1], color='red', linestyle='--', linewidth=2, 
                      label='True State', alpha=0.8)
    axes[1, 1].set_title('(d) Final Particle Distribution\nWeight Concentration Analysis', fontweight='bold')
    axes[1, 1].set_xlabel('State Value')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].legend(fontsize=14, frameon=False)
    axes[1, 1].grid(False)
    
    plt.suptitle('Part 2c: SV Model Particle Degeneracy Analysis (ESS Monitoring)', fontsize=20, fontweight='bold')
    plt.tight_layout()
    
    # Save the plot
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "figure_2c_sv_ess_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"SV ESS analysis plot saved to: {output_path}")
    
    plt.close()
    
    # Print detailed analysis
    print("\n=== Detailed ESS Analysis ===")
    print(f"ESS Statistics:")
    print(f"  Mean ESS: {np.mean(ess_history):.1f} / 1000")
    print(f"  Min ESS: {np.min(ess_history):.1f} / 1000")
    print(f"  ESS Ratio: {np.mean(ess_history)/1000:.3f}")
    print(f"  Degeneracy Events: {np.sum(ess_history < 100)} times")
    print(f"  Degeneracy Ratio: {np.sum(ess_history < 100)/len(ess_history):.3f}")
    
    if resample_events:
        print(f"\nResampling Analysis:")
        print(f"  Resampling Count: {len(resample_events)}")
        print(f"  Resampling Frequency: {len(resample_events)/len(ess_history):.3f}")
        print(f"  First Resampling: Step {resample_events[0]}")
        print(f"  Last Resampling: Step {resample_events[-1]}")
    
    print(f"\nParticle Weight Analysis:")
    final_weights = pf_results['weights']
    print(f"  Max Weight: {np.max(final_weights):.6f}")
    print(f"  Weight Std: {np.std(final_weights):.6f}")
    print(f"  Effective Particles: {1/np.sum(final_weights**2):.1f}")

if __name__ == "__main__":
    create_sv_ess_analysis()
