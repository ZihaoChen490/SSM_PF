#!/usr/bin/env python3
"""
Task 14: Upgrade OT-Sinkhorn differentiable resampling
Output: dpf/ot_sinkhorn.py (epsilon, iterations K, stop threshold)
Figures: epsilon×K sensitivity heatmap; training curves
Acceptance: Smaller epsilon -> lower bias but slower; curves as expected
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils.ssm import LGSSM, generate_lgssm_data
from dpf.ot_sinkhorn import OTSinkhornResampling, OTSinkhornResamplingLayer
from utils.metrics import compute_rmse, compute_mae
from utils.seed import set_seed

def main():
    """Run OT-Sinkhorn experiment"""
    print("=" * 60)
    print("Task 14: Upgrade OT-Sinkhorn differentiable resampling")
    print("=" * 60)
    
    # Set seed
    set_seed(42)
    
    # Parameters
    state_dim = 2
    obs_dim = 1
    seq_len = 15
    batch_size = 1
    num_particles = 100
    
    # Create LGSSM model
    ssm = LGSSM(state_dim=state_dim, obs_dim=obs_dim)
    
    # Generate synthetic data
    print("Generating synthetic data...")
    true_states, observations = generate_lgssm_data(ssm, seq_len=seq_len, batch_size=batch_size)
    
    # Test parameters
    print("Testing epsilon and K...")
    epsilon_values = [0.01, 0.05, 0.1, 0.2, 0.5]
    max_iter_values = [10, 20, 50, 100]
    
    results = test_parameter_sensitivity(epsilon_values, max_iter_values, observations, true_states, ssm)
    
    # Sensitivity heatmap
    generate_sensitivity_heatmap(results, epsilon_values, max_iter_values)
    
    # Training curves
    print("Testing training curves...")
    test_training_curves(observations, true_states, ssm)
    
    print("✓ OT-Sinkhorn experiment completed")

def test_parameter_sensitivity(epsilon_values, max_iter_values, observations, true_states, ssm):
    """Test parameter sensitivity"""
    results = {}
    
    for epsilon in epsilon_values:
        for max_iter in max_iter_values:
            print(f"Testing epsilon={epsilon}, K={max_iter}...")
            
            # 创建OT-Sinkhorn重采样
            ot_resampling = OTSinkhornResamplingLayer(epsilon=epsilon, max_iter=max_iter)
            
            # 运行实验
            result = run_ot_experiment(ot_resampling, observations, true_states, ssm)
            
            # 记录结果
            results[(epsilon, max_iter)] = result
    
    return results

def run_ot_experiment(ot_resampling, observations, true_states, ssm):
    """Run OT experiment for a sequence"""
    batch_size, seq_len, _ = observations.shape
    num_particles = 100
    
    # Storage
    states = torch.zeros(batch_size, seq_len, ssm.state_dim)
    convergence_info = []
    
    # Initialize particles
    particles = torch.randn(batch_size, num_particles, ssm.state_dim, requires_grad=True)
    weights = torch.ones(batch_size, num_particles) / num_particles
    
    for t in range(seq_len):
        # Predict particles
        particles = ssm.state_transition(particles)
        
        # Compute weights
        obs_pred = ssm.observation_model(particles)
        residual = observations[:, t, :].unsqueeze(1) - obs_pred
        log_weights = -0.5 * torch.sum(residual ** 2, dim=-1)
        weights = F.softmax(log_weights, dim=-1)
        
        # OT-Sinkhorn resampling
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        if start_time:
            start_time.record()
        
        particles, log_jacobian = ot_resampling(particles, weights)
        
        if end_time:
            end_time.record()
            torch.cuda.synchronize()
            elapsed_time = start_time.elapsed_time(end_time)
        else:
            elapsed_time = 0
        
        # Record convergence info
        convergence_info.append({
            'time': elapsed_time,
            'log_jacobian': log_jacobian.mean().item()
        })
        
        # State estimate
        states[:, t, :] = particles.mean(dim=1)
    
    # Compute errors
    rmse = compute_rmse(states, true_states)
    mae = compute_mae(states, true_states)
    
    return {
        'states': states,
        'rmse': rmse,
        'mae': mae,
        'convergence_info': convergence_info
    }

def generate_sensitivity_heatmap(results, epsilon_values, max_iter_values):
    """Generate sensitivity heatmap figure"""
    # Output directory (tutorial path)
    output_dir = Path("tutorial/part2/2_differentiable_pf/figs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare matrices
    rmse_matrix = np.zeros((len(epsilon_values), len(max_iter_values)))
    mae_matrix = np.zeros((len(epsilon_values), len(max_iter_values)))
    
    for i, epsilon in enumerate(epsilon_values):
        for j, max_iter in enumerate(max_iter_values):
            result = results[(epsilon, max_iter)]
            rmse_matrix[i, j] = result['rmse'].item()
            mae_matrix[i, j] = result['mae'].item()
    
    # Plot heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # RMSE热图
    im1 = axes[0].imshow(rmse_matrix, cmap='viridis', aspect='auto')
    axes[0].set_title('RMSE Sensitivity (ε × K)')
    axes[0].set_xlabel('Max Iterations (K)')
    axes[0].set_ylabel('Epsilon (ε)')
    axes[0].set_xticks(range(len(max_iter_values)))
    axes[0].set_xticklabels(max_iter_values)
    axes[0].set_yticks(range(len(epsilon_values)))
    axes[0].set_yticklabels(epsilon_values)
    
    # MAE热图
    im2 = axes[1].imshow(mae_matrix, cmap='viridis', aspect='auto')
    axes[1].set_title('MAE Sensitivity (ε × K)')
    axes[1].set_xlabel('Max Iterations (K)')
    axes[1].set_ylabel('Epsilon (ε)')
    axes[1].set_xticks(range(len(max_iter_values)))
    axes[1].set_xticklabels(max_iter_values)
    axes[1].set_yticks(range(len(epsilon_values)))
    axes[1].set_yticklabels(epsilon_values)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'ot_sinkhorn_sensitivity.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved heatmap to tutorial/part2/2_differentiable_pf/figs/ot_sinkhorn_sensitivity.png")

def test_training_curves(observations, true_states, ssm):
    """Generate training curves figure"""
    # Output directory (tutorial path)
    output_dir = Path("tutorial/part2/2_differentiable_pf/figs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Test training curves for different epsilons
    epsilon_values = [0.01, 0.1, 0.5]
    colors = ['red', 'green', 'blue']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    for i, epsilon in enumerate(epsilon_values):
        # 创建OT-Sinkhorn重采样
        ot_resampling = OTSinkhornResamplingLayer(epsilon=epsilon, max_iter=50)
        
        # 运行实验
        result = run_ot_experiment(ot_resampling, observations, true_states, ssm)
        
        # 绘制结果
        axes[0, 0].plot(result['states'][0, :, 0].numpy(), color=colors[i], 
                       label=f'ε={epsilon}', linewidth=2)
        axes[0, 1].plot(result['states'][0, :, 1].numpy(), color=colors[i], 
                       label=f'ε={epsilon}', linewidth=2)
        
        # 绘制收敛信息
        convergence_times = [info['time'] for info in result['convergence_info']]
        axes[1, 0].plot(convergence_times, color=colors[i], 
                       label=f'ε={epsilon}', linewidth=2)
        
        # 绘制log Jacobian
        log_jacobians = [info['log_jacobian'] for info in result['convergence_info']]
        axes[1, 1].plot(log_jacobians, color=colors[i], 
                       label=f'ε={epsilon}', linewidth=2)
    
    # Labels/styles
    axes[0, 0].set_title('State 1')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(False)
    
    axes[0, 1].set_title('State 2')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(False)
    
    axes[1, 0].set_title('Convergence Time')
    axes[1, 0].set_xlabel('Time Step')
    axes[1, 0].set_ylabel('Time (ms)')
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(False)
    
    axes[1, 1].set_title('Log Jacobian')
    axes[1, 1].set_xlabel('Time Step')
    axes[1, 1].set_ylabel('Log Jacobian')
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(False)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'ot_sinkhorn_training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved curves to tutorial/part2/2_differentiable_pf/figs/ot_sinkhorn_training_curves.png")

if __name__ == "__main__":
    main()
