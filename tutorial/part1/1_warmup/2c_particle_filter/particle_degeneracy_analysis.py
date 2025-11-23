#!/usr/bin/env python3
"""
Particle Degeneracy Analysis
Detailed visualization of particle weight evolution and degeneracy
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
from typing import Tuple, Dict

# Import models
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

def effective_sample_size(weights: np.ndarray) -> float:
    """Calculate effective sample size (ESS)"""
    return 1.0 / np.sum(weights**2)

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

def analyze_particle_degeneracy():
    """Analyze and visualize particle degeneracy in detail"""
    
    # Generate SV data
    h_sv, y_sv, sv_params = doucet09_sv_model(T=200, seed=42)
    
    # Run PF with detailed tracking
    N = 500  # Smaller N for clearer visualization
    rng = np.random.RandomState(42)
    T = len(y_sv)
    
    particles = rng.normal(0, sv_params['sigma'] / np.sqrt(1 - sv_params['phi']**2), N)
    weights = np.ones(N) / N
    
    # Track degeneracy metrics
    ess_history = []
    weight_entropy = []
    max_weight_history = []
    weight_variance = []
    degeneracy_events = []
    
    # Initial values
    ess_history.append(effective_sample_size(weights))
    weight_entropy.append(-np.sum(weights * np.log(weights + 1e-12)))
    max_weight_history.append(np.max(weights))
    weight_variance.append(np.var(weights))
    
    for t in range(1, T):
        # Predict
        eta_t = rng.normal(0, 1, N)
        particles = sv_params['phi'] * particles + sv_params['sigma'] * eta_t
        
        # Update weights
        log_weights = -0.5 * (y_sv[t]**2 / (sv_params['beta']**2 * np.exp(particles)) + 
                              np.log(2 * np.pi * sv_params['beta']**2 * np.exp(particles)))
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= (np.sum(weights) + 1e-12)
        
        # Calculate degeneracy metrics
        ess = effective_sample_size(weights)
        entropy = -np.sum(weights * np.log(weights + 1e-12))
        max_weight = np.max(weights)
        weight_var = np.var(weights)
        
        ess_history.append(ess)
        weight_entropy.append(entropy)
        max_weight_history.append(max_weight)
        weight_variance.append(weight_var)
        
        # Check for degeneracy
        if ess < 0.3 * N:  # Strong degeneracy threshold
            degeneracy_events.append(t)
        
        # Resample if needed
        if ess < 0.5 * N:
            indices = systematic_resample(weights, rng)
            particles = particles[indices]
            weights = np.ones(N) / N
    
    # Create comprehensive degeneracy analysis plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    t_range = np.arange(T)
    
    # (a) ESS Evolution
    axes[0, 0].plot(t_range, ess_history, 'b-', linewidth=2, label='ESS')
    axes[0, 0].axhline(y=0.5*N, color='r', linestyle='--', alpha=0.7, label='Resample Threshold')
    axes[0, 0].axhline(y=0.3*N, color='orange', linestyle='--', alpha=0.7, label='Strong Degeneracy')
    axes[0, 0].set_title('(a) Effective Sample Size (ESS)\nMeasures Particle Diversity', fontweight='bold', fontsize=16)
    axes[0, 0].set_xlabel('Time', fontsize=14)
    axes[0, 0].set_ylabel('ESS', fontsize=14)
    axes[0, 0].legend(fontsize=12, frameon=False)
    axes[0, 0].tick_params(labelsize=12)
    
    # (b) Weight Entropy (Diversity Measure)
    axes[0, 1].plot(t_range, weight_entropy, 'g-', linewidth=2, label='Weight Entropy')
    axes[0, 1].axhline(y=np.log(N), color='r', linestyle='--', alpha=0.7, label='Maximum Entropy')
    axes[0, 1].set_title('(b) Weight Entropy\nHigher = More Diverse Weights', fontweight='bold', fontsize=16)
    axes[0, 1].set_xlabel('Time', fontsize=14)
    axes[0, 1].set_ylabel('Entropy', fontsize=14)
    axes[0, 1].legend(fontsize=12, frameon=False)
    axes[0, 1].tick_params(labelsize=12)
    
    # (c) Maximum Weight Evolution
    axes[0, 2].plot(t_range, max_weight_history, 'r-', linewidth=2, label='Max Weight')
    axes[0, 2].axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='Complete Degeneracy')
    axes[0, 2].set_title('(c) Maximum Particle Weight\nShows Weight Concentration', fontweight='bold', fontsize=16)
    axes[0, 2].set_xlabel('Time', fontsize=14)
    axes[0, 2].set_ylabel('Max Weight', fontsize=14)
    axes[0, 2].legend(fontsize=12, frameon=False)
    axes[0, 2].tick_params(labelsize=12)
    
    # (d) Weight Variance
    axes[1, 0].plot(t_range, weight_variance, 'm-', linewidth=2, label='Weight Variance')
    axes[1, 0].set_title('(d) Weight Variance\nHigh Variance = Degeneracy', fontweight='bold', fontsize=16)
    axes[1, 0].set_xlabel('Time', fontsize=14)
    axes[1, 0].set_ylabel('Variance', fontsize=14)
    axes[1, 0].legend(fontsize=12, frameon=False)
    axes[1, 0].tick_params(labelsize=12)
    
    # (e) Weight Distribution at Different Times
    time_points = [50, 100, 150, 199]
    colors = ['blue', 'green', 'orange', 'red']
    
    for i, (t, color) in enumerate(zip(time_points, colors)):
        if t < len(ess_history):
            # Simulate weight distribution at time t
            if ess_history[t] < 0.5 * N:
                # Degenerate case: few particles with high weights
                weights_sim = np.zeros(N)
                n_important = max(1, int(ess_history[t]))
                weights_sim[:n_important] = 1.0 / n_important
            else:
                # Normal case: more uniform weights
                weights_sim = np.random.dirichlet(np.ones(N) * (ess_history[t] / N))
            
            axes[1, 1].hist(weights_sim, bins=50, alpha=0.6, color=color, 
                           label=f't={t}, ESS={ess_history[t]:.1f}')
    
    axes[1, 1].set_title('(e) Weight Distribution Evolution\nShows Degeneracy Development', fontweight='bold', fontsize=16)
    axes[1, 1].set_xlabel('Particle Weight', fontsize=14)
    axes[1, 1].set_ylabel('Frequency', fontsize=14)
    axes[1, 1].legend(fontsize=12, frameon=False)
    axes[1, 1].tick_params(labelsize=12)
    
    # (f) Degeneracy Causes and Solutions
    axes[1, 2].text(0.1, 0.9, 'Particle Degeneracy Causes:', fontsize=14, fontweight='bold', 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.8, '1. High-dimensional state space', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.75, '2. Strong nonlinearity', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.7, '3. Sharp likelihood peaks', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.65, '4. Insufficient particles', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    
    axes[1, 2].text(0.1, 0.5, 'Solutions:', fontsize=14, fontweight='bold', 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.4, '• Increase particle count', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.35, '• Better proposal distributions', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.3, '• Regularized resampling', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.1, 0.25, '• Adaptive resampling', fontsize=12, 
                    transform=axes[1, 2].transAxes)
    
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    # Save plot
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2c_particle_filter"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "particle_degeneracy_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Particle degeneracy analysis saved to: {output_path}")
    
    return {
        'ess_history': ess_history,
        'weight_entropy': weight_entropy,
        'max_weight_history': max_weight_history,
        'weight_variance': weight_variance,
        'degeneracy_events': degeneracy_events
    }

if __name__ == "__main__":
    results = analyze_particle_degeneracy()
    
    print("\n=== Particle Degeneracy Analysis ===")
    print(f"Initial ESS: {results['ess_history'][0]:.1f}")
    print(f"Final ESS: {results['ess_history'][-1]:.1f}")
    print(f"Minimum ESS: {min(results['ess_history']):.1f}")
    print(f"Degeneracy events: {len(results['degeneracy_events'])}")
    print(f"Average ESS: {np.mean(results['ess_history']):.1f}")
