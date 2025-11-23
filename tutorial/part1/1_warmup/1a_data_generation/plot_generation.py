#!/usr/bin/env python3
"""
Plot generation script for Part 1a: LGSSM Data and KF Results Visualization.
This script generates the combined visualization plot for Part 1a.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import os
import sys
from pathlib import Path

# Import LGSSM from local module
from lgssm import create_example_lgssm

# Add the parent directory to the path to import from b_kf_analysis
sys.path.append(str(Path(__file__).parent.parent / "1b_kf_analysis"))
from kalman_filter import KalmanFilter


def setup_beautiful_style():
    """Setup beautiful matplotlib style"""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.linewidth'] = 0
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    
    # Define beautiful colors
    colors = {
        'primary': '#FFC107',      # Yellow
        'secondary': '#4CAF50',    # Green
        'accent': '#FF9800',       # Orange
        'silver': '#C0C0C0',       # Silver
        'blue': '#1E90FF',         # Blue
        'purple': '#8A2BE2',       # Purple
        'dark': '#424242',         # Dark gray
        'light': '#F5F5F5'         # Light gray
    }
    return colors


def create_part1a_plot(states, observations, kf_results, output_path):
    """Create Part 1a plot: 2 columns 3 rows layout - model, data comparison, filtering results"""
    colors = setup_beautiful_style()
    
    # Create 2 columns 3 rows layout figure
    fig, axes = plt.subplots(3, 2, figsize=(16, 10))
    
    time = np.arange(len(states))
    
    # First row: subplot a - LGSSM model (spanning two columns, setting xlim and ylim)
    ax1 = fig.add_subplot(3, 2, (1, 2))  # Span two columns
    ax1.set_xlim(0, 4.7)  # Set appropriate x range to make the plot larger
    ax1.set_ylim(0, 10)   # Set appropriate y range to give ellipses more vertical space
    ax1.set_title('(a) LGSSM Model & Mathematical Formulation', fontsize=20, fontweight='bold', color=colors['dark'])
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.axis('off') 
    # Draw probability graph (adjust x-axis size to make the plot longer, states larger)
    time_points = [0.5, 1.3, 2.1, 2.9, 3.7]  # Adjust positions, spacing larger
    
    time_labels = ['t-2', 't-1', 't', 't+1', 't+2']
    # If the above method doesn't work, use white background blocking method
    # Draw a white rectangle on ax1 covering the entire area, then redraw content
    ax1.add_patch(plt.Rectangle((-4, -4), 12, 18, facecolor='white', edgecolor='none', zorder=1))
    # Completely hide axes
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    
    # Redraw probability graph (on white background)
    for i, (x, label) in enumerate(zip(time_points, time_labels)):
        # State nodes - use blue ellipses, larger
        ellipse = Ellipse((x, 6), 0.8, 2.2, color=colors['blue'], alpha=0.7, zorder=3)
        ax1.add_patch(ellipse)
        ax1.text(x, 6, f'x_{label}', ha='center', va='center', fontsize=16, fontweight='bold', color='white')
        
        # Observation nodes - use green ellipses
        ellipse_obs = Ellipse((x, 3), 0.6, 1.5, color=colors['secondary'], alpha=0.7, zorder=3)
        ax1.add_patch(ellipse_obs)
        ax1.text(x, 3, f'y_{label}', ha='center', va='center', fontsize=16, fontweight='bold', color='white')
        
        # Noise nodes - use orange ellipses
        ellipse_noise1 = Ellipse((x+0.3, 8), 0.4, 1.1, color=colors['accent'], alpha=0.7, zorder=3)
        ax1.add_patch(ellipse_noise1)
        ax1.text(x+0.3, 8, f'v_{label}', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        
        ellipse_noise2 = Ellipse((x+0.3, 1.5), 0.4, 1.1, color=colors['accent'], alpha=0.7, zorder=3)
        ax1.add_patch(ellipse_noise2)
        ax1.text(x+0.3, 1.5, f'w_{label}', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Redraw arrows (on white background)
    for i in range(len(time_points)-1):
        # Arrows between state nodes - shorten, reduce arrow size, from past to future
        ax1.arrow(time_points[i+1]-0.6, 6, -(time_points[i+1]-time_points[i]-1.2), 0, 
                head_width=0.08, head_length=0.04, fc=colors['dark'], ec=colors['dark'], linewidth=1.5, zorder=3)
        # Arrows from state to observation - correct direction
        ax1.arrow(time_points[i], 5.4, 0, -1.0, 
                head_width=0.12, head_length=0.06, fc=colors['dark'], ec=colors['dark'], linewidth=2, zorder=3)
        # Arrows from noise to state - correct direction, shorten
        ax1.arrow(time_points[i]+0.3, 7.7, -0.15, -0.3, 
                head_width=0.06, head_length=0.03, fc=colors['dark'], ec=colors['dark'], linewidth=1, zorder=3)
        ax1.arrow(time_points[i]+0.3, 1.8, -0.15, 0.3, 
                head_width=0.06, head_length=0.03, fc=colors['dark'], ec=colors['dark'], linewidth=1, zorder=3)
    
    # Re-add equations (on white background)
    ax1.text(0.85, 0.5, r'$\mathbf{x}_t = \mathbf{A}\mathbf{x}_{t-1} + \mathbf{v}_t$', 
             fontsize=18, color=colors['dark'], fontweight='bold', transform=ax1.transAxes, zorder=3)
    ax1.text(0.85, 0.4, r'$\mathbf{y}_t = \mathbf{C}\mathbf{x}_t + \mathbf{w}_t$', 
             fontsize=18, color=colors['dark'], fontweight='bold', transform=ax1.transAxes, zorder=3)
    ax1.text(0.85, 0.3, r'$\mathbf{v}_t \sim \mathcal{N}(0, \mathbf{Q})$', 
             fontsize=18, color=colors['dark'], fontweight='bold', transform=ax1.transAxes, zorder=3)
    ax1.text(0.85, 0.2, r'$\mathbf{w}_t \sim \mathcal{N}(0, \mathbf{R})$', 
             fontsize=18, color=colors['dark'], fontweight='bold', transform=ax1.transAxes, zorder=3)
    ax1.grid(False)
    # Set tick labels to empty strings
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    
    # Second row: bc - data comparison (true values + observations)
    # Subplot b: X position data comparison
    ax2 = axes[1, 0]
    ax2.plot(time, states[:, 0], color=colors['primary'], linewidth=4, 
             label='True X', alpha=0.8)
    ax2.plot(time, observations[:, 0], color=colors['secondary'], linewidth=2, 
             alpha=0.7, label='Observed X')
    ax2.set_xlabel('Time', fontsize=20, color=colors['dark'], fontweight='bold')
    ax2.set_ylabel('X Position (m)', fontsize=20, color=colors['dark'], fontweight='bold')
    ax2.set_title('(b) X Position Data', fontsize=20, fontweight='bold', color=colors['dark'])
    legend2 = ax2.legend(frameon=False, fontsize=14)
    for text in legend2.get_texts():
        text.set_fontweight('bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_visible(True)
    ax2.spines['bottom'].set_visible(True)
    ax2.spines['left'].set_color(colors['dark'])
    ax2.spines['bottom'].set_color(colors['dark'])
    ax2.spines['left'].set_linewidth(1)
    ax2.spines['bottom'].set_linewidth(1)
    ax2.grid(False)
    # Set axis font size to ensure coordinate display
    ax2.tick_params(axis='both', which='major', labelsize=20, colors=colors['dark'])
    ax2.tick_params(axis='both', which='minor', labelsize=16, colors=colors['dark'])
    
    # Subplot c: Y position data comparison
    ax3 = axes[1, 1]
    ax3.plot(time, states[:, 1], color=colors['primary'], linewidth=4, 
             label='True Y', alpha=0.8)
    ax3.plot(time, observations[:, 1], color=colors['secondary'], linewidth=2, 
             alpha=0.7, label='Observed Y')
    ax3.set_xlabel('Time', fontsize=20, color=colors['dark'], fontweight='bold')
    ax3.set_ylabel('Y Position (m)', fontsize=20, color=colors['dark'], fontweight='bold')
    ax3.set_title('(c) Y Position Data', fontsize=20, fontweight='bold', color=colors['dark'])
    legend3 = ax3.legend(frameon=False, fontsize=14)
    for text in legend3.get_texts():
        text.set_fontweight('bold')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.spines['left'].set_visible(True)
    ax3.spines['bottom'].set_visible(True)
    ax3.spines['left'].set_color(colors['dark'])
    ax3.spines['bottom'].set_color(colors['dark'])
    ax3.spines['left'].set_linewidth(1)
    ax3.spines['bottom'].set_linewidth(1)
    ax3.grid(False)
    ax3.tick_params(axis='both', which='major', labelsize=20, colors=colors['dark'])
    ax3.tick_params(axis='both', which='minor', labelsize=16, colors=colors['dark'])
    
    # Third row: de - filtering results
    # Subplot d: X position filtering results
    ax4 = axes[2, 0]
    ax4.plot(time, states[:, 0], color=colors['primary'], linewidth=4, 
             label='True X', alpha=0.8)
    ax4.plot(time, kf_results['states'][:, 0], color=colors['secondary'], linewidth=3, 
             label='KF X', alpha=0.8)
    
    # Calculate RMSE
    rmse_x = np.sqrt(np.mean((kf_results['states'][:, 0] - states[:, 0])**2))
    ax4.text(0.05, 0.95, f'RMSE: {rmse_x:.3f}', transform=ax4.transAxes, 
             fontsize=16, fontweight='bold', color=colors['dark'],
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax4.set_xlabel('Time', fontsize=20, color=colors['dark'], fontweight='bold')
    ax4.set_ylabel('X Position (m)', fontsize=20, color=colors['dark'], fontweight='bold')
    ax4.set_title('(d) X Position Filtering', fontsize=20, fontweight='bold', color=colors['dark'])
    legend4 = ax4.legend(frameon=False, fontsize=14)
    for text in legend4.get_texts():
        text.set_fontweight('bold')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['left'].set_visible(True)
    ax4.spines['bottom'].set_visible(True)
    ax4.spines['left'].set_color(colors['dark'])
    ax4.spines['bottom'].set_color(colors['dark'])
    ax4.spines['left'].set_linewidth(1)
    ax4.spines['bottom'].set_linewidth(1)
    ax4.grid(False)
    ax4.tick_params(axis='both', which='major', labelsize=20, colors=colors['dark'])
    ax4.tick_params(axis='both', which='minor', labelsize=16, colors=colors['dark'])
    
    # Subplot e: Y position filtering results
    ax5 = axes[2, 1]
    ax5.plot(time, states[:, 1], color=colors['primary'], linewidth=4, 
             label='True Y', alpha=0.8)
    ax5.plot(time, kf_results['states'][:, 1], color=colors['secondary'], linewidth=3, 
             label='KF Y', alpha=0.8)
    
    # Calculate RMSE
    rmse_y = np.sqrt(np.mean((kf_results['states'][:, 1] - states[:, 1])**2))
    ax5.text(0.05, 0.95, f'RMSE: {rmse_y:.3f}', transform=ax5.transAxes, 
             fontsize=16, fontweight='bold', color=colors['dark'],
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax5.set_xlabel('Time', fontsize=20, color=colors['dark'], fontweight='bold')
    ax5.set_ylabel('Y Position (m)', fontsize=20, color=colors['dark'], fontweight='bold')
    ax5.set_title('(e) Y Position Filtering', fontsize=20, fontweight='bold', color=colors['dark'])
    legend5 = ax5.legend(frameon=False, fontsize=14)
    for text in legend5.get_texts():
        text.set_fontweight('bold')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.spines['left'].set_visible(True)
    ax5.spines['bottom'].set_visible(True)
    ax5.spines['left'].set_color(colors['dark'])
    ax5.spines['bottom'].set_color(colors['dark'])
    ax5.spines['left'].set_linewidth(1)
    ax5.spines['bottom'].set_linewidth(1)
    ax5.grid(False)
    ax5.tick_params(axis='both', which='major', labelsize=20, colors=colors['dark'])
    ax5.tick_params(axis='both', which='minor', labelsize=16, colors=colors['dark'])
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated Part 1a plot: {output_path}")


def main():
    """Main function"""
    print("Generating beautiful Part 1a plot...")
    
    # Create output directory
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1a"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate example data
    ssm = create_example_lgssm(n_x=2, n_y=2, n_v=2, n_w=2, seed=42)
    kf = KalmanFilter(ssm, use_joseph=True)
    states, observations = ssm.generate_data(T=100)
    kf_results = kf.filter(observations)
    
    # Generate figure
    output_path = output_dir / "lgssm_data_and_kf_results_seed42.png"
    create_part1a_plot(states, observations, kf_results, output_path)
    
    print("Beautiful Part 1a plot generated successfully!")


if __name__ == "__main__":
    main()
