#!/usr/bin/env python3
"""
Plot 2a: Comprehensive Model Visualizations
SV Doucet(09) Example 4 + Range-Bearing Model
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

def create_2a_plot():
    """Create comprehensive 2a plot with both SV and Range-Bearing models"""
    
    # Generate data
    h_sv, y_sv, sv_params = doucet09_sv_model(T=500, seed=42)
    rb_results = range_bearing_model(T=200, seed=42)
    
    # Create figure with 1x6 subplots (single row)
    fig, axes = plt.subplots(1, 6, figsize=(16, 4))
    
    t_sv = np.arange(len(h_sv))
    
    # SV Model plots
    # (a) SV: True log-volatility
    axes[0].plot(t_sv, h_sv, 'b-', linewidth=2, label='True h_t', alpha=0.8)
    axes[0].set_title('(a) SV: Log-Volatility', fontweight='bold', fontsize=16)
    axes[0].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('h_t', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[0].tick_params(labelsize=14, width=2)
    
    # (b) SV: Observations
    axes[1].plot(t_sv, y_sv, 'r-', linewidth=1, alpha=0.7, label='Observations y_t')
    axes[1].set_title('(b) SV: Observations', fontweight='bold', fontsize=16)
    axes[1].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('y_t', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[1].tick_params(labelsize=14, width=2)
    
    # (c) SV: Volatility
    volatility = np.exp(h_sv / 2)
    axes[2].plot(t_sv, volatility, 'g-', linewidth=2, label='Volatility exp(h_t/2)', alpha=0.8)
    axes[2].set_title('(c) SV: Volatility', fontweight='bold', fontsize=16)
    axes[2].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Volatility', fontsize=12, fontweight='bold')
    axes[2].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[2].tick_params(labelsize=14, width=2)
    
    # Range-Bearing Model plots
    states_rb = rb_results['states']
    obs_rb = rb_results['observations']
    sensor_pos = rb_results['params']['sensor_pos']
    t_rb = np.arange(len(states_rb))
    
    # (d) RB: 2D trajectory
    axes[3].plot(states_rb[:, 0], states_rb[:, 1], 'b-', linewidth=3, label='Target trajectory', alpha=0.8)
    axes[3].scatter(sensor_pos[0], sensor_pos[1], color='red', s=150, marker='s', 
                       label='Sensor', zorder=5)
    axes[3].scatter(states_rb[0, 0], states_rb[0, 1], color='green', s=150, marker='o', 
                      label='Start', zorder=5)
    axes[3].scatter(states_rb[-1, 0], states_rb[-1, 1], color='orange', s=150, marker='^', 
                      label='End', zorder=5)
    axes[3].set_title('(d) RB: Trajectory', fontweight='bold', fontsize=16)
    axes[3].set_xlabel('X position', fontsize=12, fontweight='bold')
    axes[3].set_ylabel('Y position', fontsize=12, fontweight='bold')
    axes[3].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[3].tick_params(labelsize=14, width=2)
    axes[3].axis('equal')
    
    # (e) RB: Range observations
    axes[4].plot(t_rb, obs_rb[:, 0], 'g-', linewidth=2, label='Range observations', alpha=0.8)
    axes[4].set_title('(e) RB: Range', fontweight='bold', fontsize=16)
    axes[4].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[4].set_ylabel('Range', fontsize=12, fontweight='bold')
    axes[4].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[4].tick_params(labelsize=14, width=2)
    
    # (f) RB: Bearing observations
    axes[5].plot(t_rb, obs_rb[:, 1], 'm-', linewidth=2, label='Bearing observations', alpha=0.8)
    axes[5].set_title('(f) RB: Bearing', fontweight='bold', fontsize=16)
    axes[5].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[5].set_ylabel('Bearing (rad)', fontsize=12, fontweight='bold')
    axes[5].legend(fontsize=14, frameon=False, prop={'weight': 'bold'})
    axes[5].tick_params(labelsize=14, width=2)
    
    # Remove overall title as per prompt requirement
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2a_nonlinear_ssm"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comprehensive_2a_models.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"2a models saved to: {output_path}")
    
    plt.close()

if __name__ == "__main__":
    create_2a_plot()
