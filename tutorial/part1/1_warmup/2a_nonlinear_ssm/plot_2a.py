#!/usr/bin/env python3
"""
Plot 2a: Comprehensive Model Visualizations
SV Doucet(09) Example 4 + Range-Bearing Model
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

def create_2a_plot():
    """Create comprehensive 2a plot with both SV and Range-Bearing models"""
    
    # Generate data
    h_sv, y_sv, sv_params = doucet09_sv_model(T=500, seed=42)
    rb_results = range_bearing_model(T=200, seed=42)
    
    # Create figure with 2x3 subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    t_sv = np.arange(len(h_sv))
    
    # SV Model plots
    # (a) SV: True log-volatility
    axes[0, 0].plot(t_sv, h_sv, 'b-', linewidth=2, label='True h_t', alpha=0.8)
    axes[0, 0].set_title('(a) SV: True Log-Volatility\nDoucet(09) Example 4', fontweight='bold', fontsize=16)
    axes[0, 0].set_xlabel('Time', fontsize=14)
    axes[0, 0].set_ylabel('h_t', fontsize=14)
    axes[0, 0].legend(fontsize=12, frameon=False)
    axes[0, 0].tick_params(labelsize=12)
    
    # (b) SV: Observations
    axes[0, 1].plot(t_sv, y_sv, 'r-', linewidth=1, alpha=0.7, label='Observations y_t')
    axes[0, 1].set_title('(b) SV: Non-Gaussian Observations\ny_t = β*exp(h_t/2)*ε_t', fontweight='bold', fontsize=16)
    axes[0, 1].set_xlabel('Time', fontsize=14)
    axes[0, 1].set_ylabel('y_t', fontsize=14)
    axes[0, 1].legend(fontsize=12, frameon=False)
    axes[0, 1].tick_params(labelsize=12)
    
    # (c) SV: Volatility
    volatility = np.exp(h_sv / 2)
    axes[0, 2].plot(t_sv, volatility, 'g-', linewidth=2, label='Volatility exp(h_t/2)', alpha=0.8)
    axes[0, 2].set_title('(c) SV: Time-Varying Volatility\nVolatility Evolution', fontweight='bold', fontsize=16)
    axes[0, 2].set_xlabel('Time', fontsize=14)
    axes[0, 2].set_ylabel('Volatility', fontsize=14)
    axes[0, 2].legend(fontsize=12, frameon=False)
    axes[0, 2].tick_params(labelsize=12)
    
    # Range-Bearing Model plots
    states_rb = rb_results['states']
    obs_rb = rb_results['observations']
    sensor_pos = rb_results['params']['sensor_pos']
    t_rb = np.arange(len(states_rb))
    
    # (d) RB: 2D trajectory
    axes[1, 0].plot(states_rb[:, 0], states_rb[:, 1], 'b-', linewidth=3, label='Target trajectory', alpha=0.8)
    axes[1, 0].scatter(sensor_pos[0], sensor_pos[1], color='red', s=150, marker='s', 
                       label='Sensor', zorder=5)
    axes[1, 0].scatter(states_rb[0, 0], states_rb[0, 1], color='green', s=150, marker='o', 
                      label='Start', zorder=5)
    axes[1, 0].scatter(states_rb[-1, 0], states_rb[-1, 1], color='orange', s=150, marker='^', 
                      label='End', zorder=5)
    axes[1, 0].set_title('(d) RB: 2D Target Trajectory\nComplex Nonlinear Path', fontweight='bold', fontsize=16)
    axes[1, 0].set_xlabel('X position', fontsize=14)
    axes[1, 0].set_ylabel('Y position', fontsize=14)
    axes[1, 0].legend(fontsize=12, frameon=False)
    axes[1, 0].tick_params(labelsize=12)
    axes[1, 0].axis('equal')
    
    # (e) RB: Range observations - now more nonlinear
    axes[1, 1].plot(t_rb, obs_rb[:, 0], 'g-', linewidth=2, label='Range observations', alpha=0.8)
    axes[1, 1].set_title('(e) RB: Range Observations\nNonlinear Distance Function', fontweight='bold', fontsize=16)
    axes[1, 1].set_xlabel('Time', fontsize=14)
    axes[1, 1].set_ylabel('Range', fontsize=14)
    axes[1, 1].legend(fontsize=12, frameon=False)
    axes[1, 1].tick_params(labelsize=12)
    
    # (f) RB: Bearing observations
    axes[1, 2].plot(t_rb, obs_rb[:, 1], 'm-', linewidth=2, label='Bearing observations', alpha=0.8)
    axes[1, 2].set_title('(f) RB: Bearing Observations\nNonlinear Angle Function', fontweight='bold', fontsize=16)
    axes[1, 2].set_xlabel('Time', fontsize=14)
    axes[1, 2].set_ylabel('Bearing (rad)', fontsize=14)
    axes[1, 2].legend(fontsize=12, frameon=False)
    axes[1, 2].tick_params(labelsize=12)
    
    # Remove overall title as per prompt requirement
    plt.tight_layout()
    
    # Save results
    output_dir = "/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/1_warmup/2a_nonlinear_ssm"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "comprehensive_2a_models.png")
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"2a models saved to: {output_path}")
    
    plt.close()

if __name__ == "__main__":
    create_2a_plot()
