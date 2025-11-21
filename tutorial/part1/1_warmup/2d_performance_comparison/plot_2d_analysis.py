#!/usr/bin/env python3
"""
Part 2d: Generate specific plots for performance comparison
图 2d-1: SV模型性能对比
图 2d-2: Range-Bearing模型性能对比
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import psutil
import os
from typing import Dict, List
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

def measure_runtime(func, *args, **kwargs):
    """Measure function execution time"""
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    return result, end_time - start_time

def measure_memory_usage(func, *args, **kwargs):
    """Measure peak memory usage during function execution"""
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    result = func(*args, **kwargs)
    
    peak_memory = process.memory_info().rss / 1024 / 1024  # MB
    return result, peak_memory - initial_memory

def compute_rmse(true_states, estimated_states):
    """Compute Root Mean Square Error"""
    return np.sqrt(np.mean((true_states - estimated_states)**2))

def compute_coverage_rate(true_states, mu_filt, P_filt, confidence=0.95):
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

def run_sv_performance_comparison():
    """Run performance comparison on SV model"""
    # Generate SV data
    h_sv, y_sv, params_sv = simulate_sv(T=200, mu=-0.5, phi=0.98, sigma=0.2, seed=42)
    
    # Model parameters
    A_sv = np.array([[params_sv['phi']]])
    Q_sv = np.array([[params_sv['sigma']**2]])
    R_sv = np.array([[1.0]])
    x0_sv = np.array([params_sv['mu']])
    P0_sv = np.array([[0.1]])
    
    results = {}
    
    # EKF
    print("  Running EKF on SV...")
    ekf_result, ekf_time = measure_runtime(
        ekf_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        A_sv, Q_sv, R_sv, sv_observation_model, sv_observation_jacobian
    )
    ekf_memory = measure_memory_usage(
        ekf_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        A_sv, Q_sv, R_sv, sv_observation_model, sv_observation_jacobian
    )[1]
    
    # UKF
    print("  Running UKF on SV...")
    ukf_result, ukf_time = measure_runtime(
        ukf_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        A_sv, Q_sv, R_sv, sv_observation_model, alpha=1e-3, beta=2.0, kappa=0
    )
    ukf_memory = measure_memory_usage(
        ukf_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        A_sv, Q_sv, R_sv, sv_observation_model, alpha=1e-3, beta=2.0, kappa=0
    )[1]
    
    # PF
    print("  Running PF on SV...")
    def sv_proposal(x_prev, rng):
        return sv_proposal_sampler(x_prev[0], params_sv['mu'], 
                                 params_sv['phi'], params_sv['sigma'], rng)
    
    def sv_like(y, x):
        return sv_likelihood(y, x[0])
    
    rng = np.random.RandomState(42)
    pf_result, pf_time = measure_runtime(
        bootstrap_particle_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        sv_proposal, sv_like, N=1000, resample_threshold=0.5,
        resample_method='systematic', rng=rng
    )
    pf_memory = measure_memory_usage(
        bootstrap_particle_filter, y_sv.reshape(-1, 1), x0_sv, P0_sv,
        sv_proposal, sv_like, N=1000, resample_threshold=0.5,
        resample_method='systematic', rng=rng
    )[1]
    
    # Compute metrics
    methods = ['EKF', 'UKF', 'PF']
    states_list = [ekf_result['states'], ukf_result['states'], pf_result['states']]
    
    metrics = {}
    for method, states in zip(methods, states_list):
        rmse = compute_rmse(h_sv.reshape(-1, 1), states)
        coverage = compute_coverage_rate(h_sv.reshape(-1, 1), states, 
                                       ekf_result['covariances'] if method == 'EKF' 
                                       else ukf_result['covariances'] if method == 'UKF'
                                       else pf_result['covariances'])
        
        metrics[method] = {
            'rmse': rmse,
            'coverage': coverage
        }
    
    results = {
        'model': 'SV',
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
    
    return results, h_sv

def run_rb_performance_comparison():
    """Run performance comparison on Range-Bearing model"""
    # Generate Range-Bearing data
    x_rb, y_rb, params_rb = simulate_rb(T=100, q_std=0.1, r_std=0.5, seed=42)
    
    # Model parameters
    dt = 0.1
    A_rb = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    Q_rb = np.diag([params_rb['q_std']**2, params_rb['q_std']**2, 
                     params_rb['q_std']**2, params_rb['q_std']**2])
    R_rb = np.diag([params_rb['r_std']**2, 0.1**2])
    
    x0_rb = x_rb[0].copy()
    P0_rb = np.diag([1.0, 1.0, 0.5, 0.5])
    
    results = {}
    
    # EKF
    print("  Running EKF on Range-Bearing...")
    ekf_result, ekf_time = measure_runtime(
        ekf_filter, y_rb, x0_rb, P0_rb,
        A_rb, Q_rb, R_rb, range_bearing_observation_model, range_bearing_observation_jacobian
    )
    ekf_memory = measure_memory_usage(
        ekf_filter, y_rb, x0_rb, P0_rb,
        A_rb, Q_rb, R_rb, range_bearing_observation_model, range_bearing_observation_jacobian
    )[1]
    
    # UKF
    print("  Running UKF on Range-Bearing...")
    ukf_result, ukf_time = measure_runtime(
        ukf_filter, y_rb, x0_rb, P0_rb,
        A_rb, Q_rb, R_rb, range_bearing_observation_model, alpha=1e-3, beta=2.0, kappa=0
    )
    ukf_memory = measure_memory_usage(
        ukf_filter, y_rb, x0_rb, P0_rb,
        A_rb, Q_rb, R_rb, range_bearing_observation_model, alpha=1e-3, beta=2.0, kappa=0
    )[1]
    
    # PF
    print("  Running PF on Range-Bearing...")
    def rb_proposal(x_prev, rng):
        return rb_proposal_sampler(x_prev, A_rb, Q_rb, rng)
    
    def rb_like(y, x):
        return rb_likelihood(y, x, R_rb)
    
    rng = np.random.RandomState(42)
    pf_result, pf_time = measure_runtime(
        bootstrap_particle_filter, y_rb, x0_rb, P0_rb,
        rb_proposal, rb_like, N=1000, resample_threshold=0.5,
        resample_method='systematic', rng=rng
    )
    pf_memory = measure_memory_usage(
        bootstrap_particle_filter, y_rb, x0_rb, P0_rb,
        rb_proposal, rb_like, N=1000, resample_threshold=0.5,
        resample_method='systematic', rng=rng
    )[1]
    
    # Compute metrics
    methods = ['EKF', 'UKF', 'PF']
    states_list = [ekf_result['states'], ukf_result['states'], pf_result['states']]
    
    metrics = {}
    for method, states in zip(methods, states_list):
        rmse = compute_rmse(x_rb, states)
        coverage = compute_coverage_rate(x_rb, states, 
                                       ekf_result['covariances'] if method == 'EKF' 
                                       else ukf_result['covariances'] if method == 'UKF'
                                       else pf_result['covariances'])
        
        metrics[method] = {
            'rmse': rmse,
            'coverage': coverage
        }
    
    results = {
        'model': 'Range-Bearing',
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
    
    return results, x_rb

def create_sv_performance_plot(results, true_states, save_path=None):
    """
    图 2d-1: SV模型性能对比 (2x3子图)
    """
    methods = results['methods']
    metrics = results['metrics']
    runtime = results['runtime']
    memory = results['memory']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 左上：RMSE对比
    rmse_values = [metrics[method]['rmse'] for method in methods]
    bars1 = axes[0, 0].bar(methods, rmse_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 0].set_title('(a) RMSE Comparison')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 中上：覆盖率对比
    coverage_values = [metrics[method]['coverage'] for method in methods]
    bars2 = axes[0, 1].bar(methods, coverage_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 1].set_title('(b) Coverage Rate (95% CI)')
    axes[0, 1].set_ylabel('Coverage Rate')
    axes[0, 1].axhline(y=0.95, color='black', linestyle='--', alpha=0.7, label='Target')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 右上：运行时间对比
    runtime_values = [runtime[method] for method in methods]
    bars3 = axes[0, 2].bar(methods, runtime_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 2].set_title('(c) Runtime Comparison')
    axes[0, 2].set_ylabel('Time (seconds)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 左下：内存使用对比
    memory_values = [memory[method] for method in methods]
    bars4 = axes[1, 0].bar(methods, memory_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[1, 0].set_title('(d) Memory Usage Comparison')
    axes[1, 0].set_ylabel('Memory (MB)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 中下：状态估计对比
    states = results['states']
    for i, method in enumerate(methods):
        axes[1, 1].plot(states[method][:, 0], label=f'{method}', alpha=0.8)
    axes[1, 1].plot(true_states, 'k-', linewidth=2, label='True', alpha=0.8)
    axes[1, 1].set_title('(e) State Estimation Comparison')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('State')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # 右下：性能总结表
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
    axes[1, 2].set_title('(f) Performance Summary')
    
    plt.suptitle('Part 2d: Performance Comparison (Stochastic Volatility Model)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"SV performance comparison saved to: {save_path}")
    
    plt.show()

def create_rb_performance_plot(results, true_states, save_path=None):
    """
    图 2d-2: Range-Bearing模型性能对比 (2x3子图)
    """
    methods = results['methods']
    metrics = results['metrics']
    runtime = results['runtime']
    memory = results['memory']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 左上：RMSE对比
    rmse_values = [metrics[method]['rmse'] for method in methods]
    bars1 = axes[0, 0].bar(methods, rmse_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 0].set_title('(a) RMSE Comparison')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 中上：覆盖率对比
    coverage_values = [metrics[method]['coverage'] for method in methods]
    bars2 = axes[0, 1].bar(methods, coverage_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 1].set_title('(b) Coverage Rate (95% CI)')
    axes[0, 1].set_ylabel('Coverage Rate')
    axes[0, 1].axhline(y=0.95, color='black', linestyle='--', alpha=0.7, label='Target')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 右上：运行时间对比
    runtime_values = [runtime[method] for method in methods]
    bars3 = axes[0, 2].bar(methods, runtime_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[0, 2].set_title('(c) Runtime Comparison')
    axes[0, 2].set_ylabel('Time (seconds)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 左下：内存使用对比
    memory_values = [memory[method] for method in methods]
    bars4 = axes[1, 0].bar(methods, memory_values, color=['blue', 'green', 'red'], alpha=0.7)
    axes[1, 0].set_title('(d) Memory Usage Comparison')
    axes[1, 0].set_ylabel('Memory (MB)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 中下：状态估计对比 (position x)
    states = results['states']
    for i, method in enumerate(methods):
        axes[1, 1].plot(states[method][:, 0], label=f'{method}', alpha=0.8)
    axes[1, 1].plot(true_states[:, 0], 'k-', linewidth=2, label='True', alpha=0.8)
    axes[1, 1].set_title('(e) Position X Estimation')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Position X')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    # 右下：性能总结表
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
    axes[1, 2].set_title('(f) Performance Summary')
    
    plt.suptitle('Part 2d: Performance Comparison (Range-Bearing Model)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Range-Bearing performance comparison saved to: {save_path}")
    
    plt.show()

def main():
    """
    Generate both performance comparison plots for Part 2d
    """
    print("=== Part 2d: Performance Comparison Plots ===\n")
    
    # Create output directory
    output_dir = Path("../../docs/part1/2d")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating 图 2d-1: SV模型性能对比...")
    sv_results, h_sv = run_sv_performance_comparison()
    create_sv_performance_plot(sv_results, h_sv, save_path=output_dir / "figure_2d_1_sv_performance.png")
    
    print("\nGenerating 图 2d-2: Range-Bearing模型性能对比...")
    rb_results, x_rb = run_rb_performance_comparison()
    create_rb_performance_plot(rb_results, x_rb, save_path=output_dir / "figure_2d_2_rb_performance.png")
    
    print("\n=== Part 2d Analysis Complete ===")
    print("Generated 2 figures:")
    print("1. 图 2d-1: SV模型性能对比 (2x3子图)")
    print("2. 图 2d-2: Range-Bearing模型性能对比 (2x3子图)")
    print("Key metrics:")
    print("- Accuracy: RMSE, coverage rate")
    print("- Computational: runtime, memory usage")
    print("- Trade-offs: speed vs accuracy vs robustness")
    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
