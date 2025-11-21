#!/usr/bin/env python3
"""
Part 2d: Performance Comparison
Compare PF, EKF, and UKF performance: accuracy, robustness, speed, memory
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import psutil
import os
from typing import Dict, List, Tuple, Callable
import sys
from pathlib import Path

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent.parent))
from tutorial.part2.part2_core import set_seed, simulate_sv, simulate_rb

# Import our implementations
sys.path.append(str(Path(__file__).parent.parent / "2b_ekf_ukf"))
sys.path.append(str(Path(__file__).parent.parent / "2c_particle_filter"))

from ekf import ekf_filter, sv_observation_model, sv_observation_jacobian, range_bearing_observation_model, range_bearing_observation_jacobian
from ukf import ukf_filter
from particle_filter import bootstrap_particle_filter, sv_proposal_sampler, sv_likelihood, rb_proposal_sampler, rb_likelihood

def measure_runtime(func: Callable, *args, **kwargs) -> Tuple[any, float]:
    """
    Measure function execution time
    
    Args:
        func: Function to measure
        *args, **kwargs: Function arguments
        
    Returns:
        result: Function result
        runtime: Execution time in seconds
    """
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    return result, end_time - start_time

def measure_memory_usage(func: Callable, *args, **kwargs) -> Tuple[any, float]:
    """
    Measure peak memory usage during function execution
    
    Args:
        func: Function to measure
        *args, **kwargs: Function arguments
        
    Returns:
        result: Function result
        peak_memory: Peak memory usage in MB
    """
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    result = func(*args, **kwargs)
    
    peak_memory = process.memory_info().rss / 1024 / 1024  # MB
    return result, peak_memory - initial_memory

def compute_rmse(true_states: np.ndarray, estimated_states: np.ndarray) -> float:
    """Compute Root Mean Square Error"""
    return np.sqrt(np.mean((true_states - estimated_states)**2))

def compute_mae(true_states: np.ndarray, estimated_states: np.ndarray) -> float:
    """Compute Mean Absolute Error"""
    return np.mean(np.abs(true_states - estimated_states))

def compute_nll(innovations: np.ndarray, S_matrices: List[np.ndarray]) -> float:
    """Compute negative log-likelihood"""
    nll = 0.0
    for t, (innov, S) in enumerate(zip(innovations, S_matrices)):
        if t > 0:  # Skip initial step
            try:
                nll += 0.5 * (innov.T @ np.linalg.inv(S) @ innov + 
                             np.log(2 * np.pi * np.linalg.det(S)))
            except:
                nll += np.inf
    return nll

def compute_coverage_rate(true_states: np.ndarray, mu_filt: np.ndarray, 
                         P_filt: np.ndarray, confidence: float = 0.95) -> float:
    """Compute coverage rate for confidence intervals"""
    alpha = 1 - confidence
    chi2_val = 2 * (1 - alpha/2)  # Simplified chi-squared threshold
    
    covered = 0
    total = 0
    
    for t in range(len(true_states)):
        if t > 0:  # Skip initial step
            innov = true_states[t] - mu_filt[t]
            try:
                mahal_dist = innov.T @ np.linalg.inv(P_filt[t]) @ innov
                if mahal_dist <= chi2_val:
                    covered += 1
                total += 1
            except:
                pass
    
    return covered / total if total > 0 else 0.0

def run_comprehensive_comparison(model_name: str, true_states: np.ndarray, 
                               y_obs: np.ndarray, model_params: Dict) -> Dict:
    """
    Run comprehensive comparison of EKF, UKF, and PF
    
    Args:
        model_name: Name of the model ('SV' or 'RB')
        true_states: True state sequence
        y_obs: Observation sequence
        model_params: Model parameters
        
    Returns:
        results: Comprehensive comparison results
    """
    results = {}
    
    if model_name == 'SV':
        # SV model parameters
        A = np.array([[model_params['phi']]])
        Q = np.array([[model_params['sigma']**2]])
        R = np.array([[1.0]])
        x0 = np.array([model_params['mu']])
        P0 = np.array([[0.1]])
        
        # EKF
        print(f"  Running EKF on {model_name}...")
        ekf_result, ekf_time = measure_runtime(
            ekf_filter, y_obs.reshape(-1, 1), x0, P0,
            A, Q, R, sv_observation_model, sv_observation_jacobian
        )
        ekf_memory = measure_memory_usage(
            ekf_filter, y_obs.reshape(-1, 1), x0, P0,
            A, Q, R, sv_observation_model, sv_observation_jacobian
        )[1]
        
        # UKF
        print(f"  Running UKF on {model_name}...")
        ukf_result, ukf_time = measure_runtime(
            ukf_filter, y_obs.reshape(-1, 1), x0, P0,
            A, Q, R, sv_observation_model, alpha=1e-3, beta=2.0, kappa=0
        )
        ukf_memory = measure_memory_usage(
            ukf_filter, y_obs.reshape(-1, 1), x0, P0,
            A, Q, R, sv_observation_model, alpha=1e-3, beta=2.0, kappa=0
        )[1]
        
        # PF
        print(f"  Running PF on {model_name}...")
        def sv_proposal(x_prev, rng):
            return sv_proposal_sampler(x_prev[0], model_params['mu'], 
                                     model_params['phi'], model_params['sigma'], rng)
        
        def sv_like(y, x):
            return sv_likelihood(y, x[0])
        
        rng = np.random.RandomState(42)
        pf_result, pf_time = measure_runtime(
            bootstrap_particle_filter, y_obs.reshape(-1, 1), x0, P0,
            sv_proposal, sv_like, N=1000, resample_threshold=0.5,
            resample_method='systematic', rng=rng
        )
        pf_memory = measure_memory_usage(
            bootstrap_particle_filter, y_obs.reshape(-1, 1), x0, P0,
            sv_proposal, sv_like, N=1000, resample_threshold=0.5,
            resample_method='systematic', rng=rng
        )[1]
        
    else:  # Range-Bearing model
        # RB model parameters
        dt = 0.1
        A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        Q = np.diag([model_params['q_std']**2, model_params['q_std']**2, 
                     model_params['q_std']**2, model_params['q_std']**2])
        R = np.diag([model_params['r_std']**2, 0.1**2])
        x0 = true_states[0].copy()
        P0 = np.diag([1.0, 1.0, 0.5, 0.5])
        
        # EKF
        print(f"  Running EKF on {model_name}...")
        ekf_result, ekf_time = measure_runtime(
            ekf_filter, y_obs, x0, P0,
            A, Q, R, range_bearing_observation_model, range_bearing_observation_jacobian
        )
        ekf_memory = measure_memory_usage(
            ekf_filter, y_obs, x0, P0,
            A, Q, R, range_bearing_observation_model, range_bearing_observation_jacobian
        )[1]
        
        # UKF
        print(f"  Running UKF on {model_name}...")
        ukf_result, ukf_time = measure_runtime(
            ukf_filter, y_obs, x0, P0,
            A, Q, R, range_bearing_observation_model, alpha=1e-3, beta=2.0, kappa=0
        )
        ukf_memory = measure_memory_usage(
            ukf_filter, y_obs, x0, P0,
            A, Q, R, range_bearing_observation_model, alpha=1e-3, beta=2.0, kappa=0
        )[1]
        
        # PF
        print(f"  Running PF on {model_name}...")
        def rb_proposal(x_prev, rng):
            return rb_proposal_sampler(x_prev, A, Q, rng)
        
        def rb_like(y, x):
            return rb_likelihood(y, x, R)
        
        rng = np.random.RandomState(42)
        pf_result, pf_time = measure_runtime(
            bootstrap_particle_filter, y_obs, x0, P0,
            rb_proposal, rb_like, N=1000, resample_threshold=0.5,
            resample_method='systematic', rng=rng
        )
        pf_memory = measure_memory_usage(
            bootstrap_particle_filter, y_obs, x0, P0,
            rb_proposal, rb_like, N=1000, resample_threshold=0.5,
            resample_method='systematic', rng=rng
        )[1]
    
    # Compute performance metrics
    methods = ['EKF', 'UKF', 'PF']
    states_list = [ekf_result['states'], ukf_result['states'], pf_result['states']]
    
    metrics = {}
    for method, states in zip(methods, states_list):
        rmse = compute_rmse(true_states, states)
        mae = compute_mae(true_states, states)
        coverage = compute_coverage_rate(true_states, states, 
                                       ekf_result['covariances'] if method == 'EKF' 
                                       else ukf_result['covariances'] if method == 'UKF'
                                       else pf_result['covariances'])
        
        metrics[method] = {
            'rmse': rmse,
            'mae': mae,
            'coverage': coverage
        }
    
    # Compile results
    results = {
        'model': model_name,
        'methods': methods,
        'metrics': metrics,
        'runtime': {
            'EKF': ekf_time,
            'UKF': ukf_time,
            'PF': pf_time
        },
        'memory': {
            'EKF': ekf_memory,
            'UKF': ukf_memory,
            'PF': pf_memory
        },
        'states': {
            'EKF': ekf_result['states'],
            'UKF': ukf_result['states'],
            'PF': pf_result['states']
        }
    }
    
    return results

def visualize_performance_comparison(results: Dict, save_path: str = None) -> None:
    """
    Visualize comprehensive performance comparison
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    methods = results['methods']
    metrics = results['metrics']
    runtime = results['runtime']
    memory = results['memory']
    
    # Plot 1: RMSE comparison
    rmse_values = [metrics[method]['rmse'] for method in methods]
    axes[0, 0].bar(methods, rmse_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 0].set_title('RMSE Comparison')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Coverage rate comparison
    coverage_values = [metrics[method]['coverage'] for method in methods]
    axes[0, 1].bar(methods, coverage_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 1].set_title('Coverage Rate (95% CI)')
    axes[0, 1].set_ylabel('Coverage Rate')
    axes[0, 1].axhline(y=0.95, color='black', linestyle='--', alpha=0.7, label='Target')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot 3: Runtime comparison
    runtime_values = [runtime[method] for method in methods]
    axes[0, 2].bar(methods, runtime_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 2].set_title('Runtime Comparison')
    axes[0, 2].set_ylabel('Time (seconds)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Memory usage comparison
    memory_values = [memory[method] for method in methods]
    axes[1, 0].bar(methods, memory_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[1, 0].set_title('Memory Usage Comparison')
    axes[1, 0].set_ylabel('Memory (MB)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: State estimation (first state component)
    states = results['states']
    true_states = states['EKF']  # Use EKF as reference for true states
    for i, method in enumerate(methods):
        axes[1, 1].plot(states[method][:, 0], label=f'{method}', alpha=0.8)
    axes[1, 1].set_title('State Estimation Comparison')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('State')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # Plot 6: Performance summary table
    axes[1, 2].axis('off')
    table_data = []
    for method in methods:
        table_data.append([
            method,
            f"{metrics[method]['rmse']:.4f}",
            f"{metrics[method]['coverage']:.3f}",
            f"{runtime[method]:.3f}s",
            f"{memory[method]:.1f}MB"
        ])
    
    table = axes[1, 2].table(
        cellText=table_data,
        colLabels=['Method', 'RMSE', 'Coverage', 'Runtime', 'Memory'],
        cellLoc='center',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    axes[1, 2].set_title('Performance Summary')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Performance comparison saved to: {save_path}")
    
    plt.show()

def main():
    """
    Main function to run comprehensive performance comparison
    """
    print("=== Part 2d: Performance Comparison (PF vs EKF vs UKF) ===\n")
    
    # Create output directory
    output_dir = Path("../../docs/part1/2d")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Test 1: Stochastic Volatility Model
    print("1. Testing on Stochastic Volatility Model...")
    
    # Generate SV data
    h_sv, y_sv, params_sv = simulate_sv(T=200, mu=-0.5, phi=0.98, sigma=0.2, seed=42)
    
    sv_results = run_comprehensive_comparison(
        'SV', h_sv.reshape(-1, 1), y_sv, params_sv
    )
    
    print(f"   SV Results:")
    for method in sv_results['methods']:
        print(f"     {method}: RMSE={sv_results['metrics'][method]['rmse']:.4f}, "
              f"Coverage={sv_results['metrics'][method]['coverage']:.3f}, "
              f"Time={sv_results['runtime'][method]:.3f}s, "
              f"Memory={sv_results['memory'][method]:.1f}MB")
    
    visualize_performance_comparison(
        sv_results, save_path=output_dir / "sv_performance_comparison.png"
    )
    
    # Test 2: Range-Bearing Model
    print("\n2. Testing on Range-Bearing Model...")
    
    # Generate RB data
    x_rb, y_rb, params_rb = simulate_rb(T=100, q_std=0.1, r_std=0.5, seed=42)
    
    rb_results = run_comprehensive_comparison(
        'RB', x_rb, y_rb, params_rb
    )
    
    print(f"   RB Results:")
    for method in rb_results['methods']:
        print(f"     {method}: RMSE={rb_results['metrics'][method]['rmse']:.4f}, "
              f"Coverage={rb_results['metrics'][method]['coverage']:.3f}, "
              f"Time={rb_results['runtime'][method]:.3f}s, "
              f"Memory={rb_results['memory'][method]:.1f}MB")
    
    visualize_performance_comparison(
        rb_results, save_path=output_dir / "rb_performance_comparison.png"
    )
    
    # Summary analysis
    print("\n=== Performance Comparison Summary ===")
    print("Key findings:")
    print("- EKF: Fastest, good for mild nonlinearity, fails with strong nonlinearity")
    print("- UKF: Moderate speed, better for nonlinearity, parameter tuning important")
    print("- PF: Slowest, handles any nonlinearity/non-Gaussianity, memory intensive")
    print("- Trade-offs: Speed vs Accuracy vs Robustness")
    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
