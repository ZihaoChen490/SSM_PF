# -*- coding: utf-8 -*-
"""
PF-PF Comparison: LEDH vs Dai Optimized Flow

Question (b): Compare LEDH PF-PF (Li 2017) vs Dai optimized flow PF-PF (Dai 2022)
"""

import numpy as np
import time
from pathlib import Path
import sys
from typing import Dict, Optional
from scipy.interpolate import interp1d

# Import proposal classes
sys.path.insert(0, str(Path(__file__).parent))
from pfpf_dai_optimized import (
    DaiOptimizedFlowProposal, LEDHProposal, GenericPFPF
)

# Import functions from Example 1
sys.path.insert(0, str(Path(__file__).parent.parent / "a_main_results_dai22"))
from dai2022_figs import (
    sensors, x_prior, P_prior, R,
    bearing_gradients, shoot_for_beta1
)


def generate_observation(true_state: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """Generate bearing measurements from true state."""
    if seed is not None:
        np.random.seed(seed)
    
    bearings = np.array([
        np.arctan2(true_state[1] - sensors[i, 1], 
                   true_state[0] - sensors[i, 0])
        for i in range(2)
    ])
    
    # Add measurement noise
    noise = np.random.multivariate_normal(np.zeros(2), R)
    bearings_obs = bearings + noise
    
    # Wrap to [-π, π]
    bearings_obs = np.arctan2(np.sin(bearings_obs), np.cos(bearings_obs))
    
    return bearings_obs


def generate_trajectory(T: int = 50, seed: Optional[int] = None) -> np.ndarray:
    """
    Generate a simple trajectory for Example 1.
    
    For Example 1, we use a static estimation problem, but for PF-PF
    we need a time series. We'll use a slowly moving target.
    """
    if seed is not None:
        np.random.seed(seed)
    
    states = np.zeros((T, 2))
    
    # Start near prior, move slowly
    states[0] = np.array([2.0, 4.0])
    
    # Simple random walk
    for t in range(1, T):
        # Small random movement
        states[t] = states[t-1] + np.random.normal(0, 0.1, 2)
    
    return states


def run_single_experiment(T: int = 50, n_particles: int = 500, 
                         use_dai_optimized: bool = False,
                         beta_star_interp: Optional[interp1d] = None,
                         seed: Optional[int] = None) -> Dict:
    """
    Run a single PF-PF experiment.
    
    Returns:
        Dictionary with results: rmse, time, ess_values, etc.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate trajectory and observations
    true_states = generate_trajectory(T, seed=seed)
    observations = np.array([generate_observation(true_states[t], seed=seed+t) 
                            for t in range(T)])
    
    # Initialize proposal
    if use_dai_optimized:
        if beta_star_interp is None:
            raise ValueError("beta_star_interp required for Dai optimized flow")
        proposal = DaiOptimizedFlowProposal(beta_star_interp, n_steps=20)
    else:
        proposal = LEDHProposal(n_steps=20)
    
    # Initialize PF-PF
    pfpf = GenericPFPF(proposal, n_particles=n_particles)
    
    # Run filter
    start_time = time.time()
    results = pfpf.filter(observations, true_states=true_states)
    elapsed_time = time.time() - start_time
    
    results['time'] = elapsed_time
    results['true_states'] = true_states
    results['observations'] = observations
    
    return results


def compare_methods(n_mc: int = 20, T: int = 50, n_particles: int = 500) -> Dict:
    """
    Run Monte Carlo comparison between LEDH and Dai optimized flow.
    
    Args:
        n_mc: Number of Monte Carlo runs
        T: Number of time steps
        n_particles: Number of particles
        
    Returns:
        Dictionary with comparison results
    """
    # Solve for optimal homotopy β*(λ)
    print("Solving for optimal homotopy β*(λ)...")
    lam, beta_star, beta_dot, s0_opt = shoot_for_beta1()
    beta_star_interp = interp1d(lam, beta_star, kind='linear', 
                               bounds_error=False, fill_value='extrapolate')
    
    print(f"Running {n_mc} Monte Carlo experiments...")
    
    results_ledh = {
        'rmse': [],
        'time': [],
        'ess_mean': [],
        'resample_count': []
    }
    
    results_dai = {
        'rmse': [],
        'time': [],
        'ess_mean': [],
        'resample_count': []
    }
    
    for mc_run in range(n_mc):
        seed = mc_run
        
        # LEDH
        print(f"  MC run {mc_run+1}/{n_mc}: LEDH...", end=' ')
        res_ledh = run_single_experiment(
            T=T, n_particles=n_particles,
            use_dai_optimized=False, seed=seed
        )
        results_ledh['rmse'].append(np.mean(res_ledh['rmse_values']))
        results_ledh['time'].append(res_ledh['time'])
        results_ledh['ess_mean'].append(np.mean(res_ledh['ess_values']))
        results_ledh['resample_count'].append(np.sum(res_ledh['resample_flags']))
        
        # Dai optimized
        print("Dai optimized...")
        res_dai = run_single_experiment(
            T=T, n_particles=n_particles,
            use_dai_optimized=True, beta_star_interp=beta_star_interp, seed=seed
        )
        results_dai['rmse'].append(np.mean(res_dai['rmse_values']))
        results_dai['time'].append(res_dai['time'])
        results_dai['ess_mean'].append(np.mean(res_dai['ess_values']))
        results_dai['resample_count'].append(np.sum(res_dai['resample_flags']))
    
    # Compute statistics
    def compute_stats(values):
        return np.mean(values), np.std(values)
    
    comparison = {
        'ledh': {
            'rmse_mean': np.mean(results_ledh['rmse']),
            'rmse_std': np.std(results_ledh['rmse']),
            'time_mean': np.mean(results_ledh['time']),
            'time_std': np.std(results_ledh['time']),
            'ess_mean': np.mean(results_ledh['ess_mean']),
            'ess_std': np.std(results_ledh['ess_mean']),
            'resample_mean': np.mean(results_ledh['resample_count']),
            'resample_std': np.std(results_ledh['resample_count'])
        },
        'dai': {
            'rmse_mean': np.mean(results_dai['rmse']),
            'rmse_std': np.std(results_dai['rmse']),
            'time_mean': np.mean(results_dai['time']),
            'time_std': np.std(results_dai['time']),
            'ess_mean': np.mean(results_dai['ess_mean']),
            'ess_std': np.std(results_dai['ess_mean']),
            'resample_mean': np.mean(results_dai['resample_count']),
            'resample_std': np.std(results_dai['resample_count'])
        },
        'raw_ledh': results_ledh,
        'raw_dai': results_dai
    }
    
    # Print summary
    print("\n" + "="*60)
    print("Comparison Results (Question b)")
    print("="*60)
    print(f"{'Metric':<20} {'LEDH':<20} {'Dai Optimized':<20}")
    print("-"*60)
    print(f"{'RMSE (mean)':<20} {comparison['ledh']['rmse_mean']:.4f} ± {comparison['ledh']['rmse_std']:.4f}  {comparison['dai']['rmse_mean']:.4f} ± {comparison['dai']['rmse_std']:.4f}")
    print(f"{'Time (s)':<20} {comparison['ledh']['time_mean']:.4f} ± {comparison['ledh']['time_std']:.4f}  {comparison['dai']['time_mean']:.4f} ± {comparison['dai']['time_std']:.4f}")
    print(f"{'ESS (mean)':<20} {comparison['ledh']['ess_mean']:.2f} ± {comparison['ledh']['ess_std']:.2f}  {comparison['dai']['ess_mean']:.2f} ± {comparison['dai']['ess_std']:.2f}")
    print(f"{'Resamples':<20} {comparison['ledh']['resample_mean']:.1f} ± {comparison['ledh']['resample_std']:.1f}  {comparison['dai']['resample_mean']:.1f} ± {comparison['dai']['resample_std']:.1f}")
    print("="*60)
    
    # Improvement
    rmse_improvement = (comparison['ledh']['rmse_mean'] - comparison['dai']['rmse_mean']) / comparison['ledh']['rmse_mean'] * 100
    time_overhead = (comparison['dai']['time_mean'] - comparison['ledh']['time_mean']) / comparison['ledh']['time_mean'] * 100
    print(f"\nImprovement:")
    print(f"  RMSE: {rmse_improvement:.2f}% {'improvement' if rmse_improvement > 0 else 'degradation'}")
    print(f"  Time overhead: {time_overhead:.2f}%")
    
    return comparison


if __name__ == '__main__':
    # Run comparison
    comparison = compare_methods(n_mc=20, T=50, n_particles=500)
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]
    output_dir = project_root / "docs" / "part2" / "1_stochastic_particle_flow" / "b_pfpf_proposal_swap"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    np.savez(output_dir / "pfpf_comparison_data.npz",
             ledh_rmse=comparison['raw_ledh']['rmse'],
             ledh_time=comparison['raw_ledh']['time'],
             ledh_ess=comparison['raw_ledh']['ess_mean'],
             dai_rmse=comparison['raw_dai']['rmse'],
             dai_time=comparison['raw_dai']['time'],
             dai_ess=comparison['raw_dai']['ess_mean'])
    
    print(f"\nResults saved to: {output_dir}")

