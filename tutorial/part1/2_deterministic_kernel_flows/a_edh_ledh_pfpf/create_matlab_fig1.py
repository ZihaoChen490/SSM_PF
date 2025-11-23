#!/usr/bin/env python3
"""
Create Fig.1 based on MATLAB code and trajectory data
This generates the exact figure as shown in Li(17) Fig.1

Note: All targets use linear dynamics (constant-velocity state transition).
The observation model is nonlinear (acoustic amplitude superposition).
The four colors distinguish 4 different targets, not linear vs nonlinear cases.
"""

import math
import random
import os
import sys

# Add utils to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import get_docs_path, save_figure, setup_matplotlib_style


def get_model_config():
    """
    Unified model configuration function.
    Returns F_full (state transition), V_full (simulation noise), Q_full (filtering noise).
    """
    import numpy as np
    
    n_targets = 4
    
    # Single-target state transition matrix (constant-velocity model)
    F_single = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    F_full = np.kron(np.eye(n_targets), F_single)
    
    # Process noise for simulation (from Li(17) paper)
    Gamma = np.array([
        [1/3, 0,   0.5, 0],
        [0,   1/3, 0,   0.5],
        [0.5, 0,   1,   0],
        [0,   0.5, 0,   1]
    ])
    gammavar_real = 0.05
    V_full = gammavar_real * np.kron(np.eye(n_targets), Gamma)
    
    # Process noise for filtering (Qii from Li(17) paper)
    Q_single = np.array([
        [3, 0,   0.1,  0],
        [0, 3,   0,    0.1],
        [0.1, 0, 0.03, 0],
        [0, 0.1, 0,    0.03]
    ])
    Q_full = np.kron(np.eye(n_targets), Q_single)
    
    return F_full, V_full, Q_full


def make_sensor_positions():
    """
    Unified sensor position function.
    Returns 25 sensor positions in 5x5 grid following Li(17) paper.
    """
    import numpy as np
    
    # Use consistent grid: sensors at (0, 10, 20, 30, 40) for both simulation and plotting
    # This matches the actual tracking area [0, 40] x [0, 40]
    coords = [(i * 10, j * 10) for i in range(5) for j in range(5)]
    return np.array(coords)


def generate_matlab_trajectories():
    """Generate trajectories following Li(17) paper exactly."""
    import numpy as np
    
    T = 40
    n_targets = 4
    dim_state_all = 16
    
    # Get unified model configuration
    F_full, V_full, _ = get_model_config()
    
    # Initial states (from Li(17) paper)
    x0 = np.array([
        12, 6, 0.001, 0.001,      # Target 1
        32, 32, -0.001, -0.005,    # Target 2  
        20, 13, -0.1, 0.01,        # Target 3
        15, 35, 0.002, 0.002       # Target 4
    ])
    
    # Generate trajectories with bouncing boundaries (like MATLAB GenerateTracks_bounce.m)
    sim_area_size = 40  # MATLAB: simAreaSize = 40
    max_speed = 1.0  # MATLAB: max_speed = 1
    
    states = np.zeros((dim_state_all, T))
    states[:, 0] = x0
    
    for t in range(1, T):
        # State transition: x_t = F * x_{t-1} + v_t
        # where v_t ~ N(0, V_full)
        states[:, t] = np.random.multivariate_normal(
            F_full @ states[:, t-1], 
            V_full
        )
        
        # Apply bouncing boundaries (like MATLAB GenerateTracks_bounce.m)
        # Position indices: x coordinates are 0, 4, 8, 12; y coordinates are 1, 5, 9, 13
        pos_ix_x = np.arange(0, dim_state_all, 4)  # x coordinates: 0, 4, 8, 12
        pos_ix_y = np.arange(1, dim_state_all, 4)  # y coordinates: 1, 5, 9, 13
        vel_ix_x = np.arange(2, dim_state_all, 4)  # x velocities: 2, 6, 10, 14
        vel_ix_y = np.arange(3, dim_state_all, 4)  # y velocities: 3, 7, 11, 15
        
        # Handle x-coordinate boundaries
        for i in range(n_targets):
            x_pos = states[pos_ix_x[i], t]
            x_vel = states[vel_ix_x[i], t]
            
            # Lower bound bouncing: if x < 0.05*simAreaSize (2), bounce to 0.1*simAreaSize - x (4 - x)
            if x_pos < 0.05 * sim_area_size:
                states[pos_ix_x[i], t] = 0.1 * sim_area_size - x_pos  # 4 - x
                states[vel_ix_x[i], t] = -x_vel  # Reverse x-velocity
            
            # Upper bound bouncing: if x > 0.95*simAreaSize (38), bounce to 1.9*simAreaSize - x (76 - x)
            if x_pos > 0.95 * sim_area_size:
                states[pos_ix_x[i], t] = 1.9 * sim_area_size - x_pos  # 76 - x
                states[vel_ix_x[i], t] = -x_vel  # Reverse x-velocity
        
        # Handle y-coordinate boundaries
        for i in range(n_targets):
            y_pos = states[pos_ix_y[i], t]
            y_vel = states[vel_ix_y[i], t]
            
            # Lower bound bouncing: if y < 0.05*simAreaSize (2), bounce to 0.1*simAreaSize - y (4 - y)
            if y_pos < 0.05 * sim_area_size:
                states[pos_ix_y[i], t] = 0.1 * sim_area_size - y_pos  # 4 - y
                states[vel_ix_y[i], t] = -y_vel  # Reverse y-velocity
            
            # Upper bound bouncing: if y > 0.95*simAreaSize (38), bounce to 1.9*simAreaSize - y (76 - y)
            if y_pos > 0.95 * sim_area_size:
                states[pos_ix_y[i], t] = 1.9 * sim_area_size - y_pos  # 76 - y
                states[vel_ix_y[i], t] = -y_vel  # Reverse y-velocity
        
        # Handle velocity constraints (like MATLAB)
        for i in range(n_targets):
            x_vel = states[vel_ix_x[i], t]
            y_vel = states[vel_ix_y[i], t]
            
            # Limit x-velocity to max_speed
            if x_vel > max_speed:
                states[vel_ix_x[i], t] = 2 * max_speed - x_vel
            
            # Limit y-velocity to max_speed  
            if y_vel > max_speed:
                states[vel_ix_y[i], t] = 2 * max_speed - y_vel
    
    return states


# Removed create_matlab_fig1() - functionality now in plot_matlab_fig1()


def generate_pfpf_estimates(states):
    """Generate PF-PF(LEDH) estimates using complete algorithm."""
    import numpy as np
    from pfpf_ledh_complete import pfpf_ledh_filter
    from acoustic_model import AcousticMeasurementModel
    
    # Use unified sensor positions
    sensors_pos = make_sensor_positions()
    
    # Create measurement model
    measurement_model = AcousticMeasurementModel(sensors_pos)
    
    # Generate measurements using acoustic model
    T = states.shape[1]
    measurements = np.zeros((25, T))
    
    # Measurement noise variance (from Li(17) paper: sigma_w^2 = 0.01)
    meas_noise_std = np.sqrt(0.01) 

    for t in range(T):
        # Generate measurements using the measurement model
        h = measurement_model.h_func(states[:, t:t+1])
        measurements[:, t] = h.flatten() + np.random.normal(0, meas_noise_std, 25)
    
    # Get unified model configuration (use Q_full for filtering)
    F_full, _, Q_full = get_model_config()
    
    # Measurement noise variance (from Li(17): measvar = 0.01)
    R = 0.01 * np.eye(25)
    
    # Run complete PF-PF(LEDH) algorithm
    estimates = pfpf_ledh_filter(states, measurements, measurement_model, F_full, Q_full, R, n_particles=500, n_lambda=29)
    
    # Debug: Print some statistics
    print(f"PF-PF estimates shape: {estimates.shape}")
    print(f"True states shape: {states.shape}")
    
    # Calculate RMSE for each target
    for i in range(4):
        target_idx = i * 4
        true_pos = states[target_idx:target_idx+2, :]
        est_pos = estimates[target_idx:target_idx+2, :]
        rmse = np.sqrt(np.mean(np.sum((true_pos - est_pos)**2, axis=0)))
        print(f"Target {i+1} RMSE: {rmse:.3f}")
    
    return estimates


def plot_matlab_fig1():
    """Create the actual Fig.1 plot with both true and estimated trajectories."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Setup matplotlib
        setup_matplotlib_style()
        
        # Generate data
        states = generate_matlab_trajectories()
        estimates = generate_pfpf_estimates(states)
        
        # Use unified sensor positions
        sensors_pos = make_sensor_positions()
        sensors = sensors_pos.tolist()  # Convert to list for compatibility
        
        # Create figure (larger size)
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        
        # Plot sensors
        sensor_x = [s[0] for s in sensors]
        sensor_y = [s[1] for s in sensors]
        ax.scatter(sensor_x, sensor_y, c='blue', marker='o', s=80, 
                  label='Sensors', alpha=0.7, zorder=3)
        
        # Colors for targets (Target 3 is cyan, Target 4 is purple)
        colors = ['red', 'green', 'cyan', 'purple']
        
        # Plot target trajectories
        for i in range(4):
            target_idx = i * 4
            
            # True trajectory (solid line with markers)
            x_true = states[target_idx, :]
            y_true = states[target_idx + 1, :]
            ax.plot(x_true, y_true, '-s', color=colors[i], linewidth=2, 
                   markersize=4, label=f'Target {i+1}', zorder=2)
            
            # PF-PF estimated trajectory (dotted line with all points)
            x_est = estimates[target_idx, :]
            y_est = estimates[target_idx + 1, :]
            # Plot every point, not just markers
            ax.plot(x_est, y_est, ':', color=colors[i], linewidth=2, 
                   markersize=2, marker='o', markevery=1, 
                   label=f'PF-PF {i+1}', zorder=1)
            
            # Starting position (cross) - all black as per Li(17)
            ax.plot(x_true[0], y_true[0], 'x', color='black', 
                   markersize=15, markeredgewidth=2, zorder=4)
        
        # Set plot properties
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 40)
        ax.set_xlabel('X (m)', fontsize=24)
        ax.set_ylabel('Y (m)', fontsize=24)
        ax.set_title('Multi-Target Acoustic Tracking\nLi(17) Fig.1 Replication', 
                    fontsize=24, pad=20)
        ax.grid(True, alpha=0.3)
        
        # Create detailed legend with target colors
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='blue', linestyle='None', markersize=8, label='Sensors'),
            Line2D([0], [0], marker='s', color='red', linestyle='-', markersize=4, label='True Target 1'),
            Line2D([0], [0], marker='s', color='green', linestyle='-', markersize=4, label='True Target 2'),
            Line2D([0], [0], marker='s', color='cyan', linestyle='-', markersize=4, label='True Target 3'),
            Line2D([0], [0], marker='s', color='purple', linestyle='-', markersize=4, label='True Target 4'),
            Line2D([0], [0], marker='None', color='red', linestyle=':', linewidth=2, label='PF-PF Target 1'),
            Line2D([0], [0], marker='None', color='green', linestyle=':', linewidth=2, label='PF-PF Target 2'),
            Line2D([0], [0], marker='None', color='cyan', linestyle=':', linewidth=2, label='PF-PF Target 3'),
            Line2D([0], [0], marker='None', color='purple', linestyle=':', linewidth=2, label='PF-PF Target 4'),
            Line2D([0], [0], marker='x', color='black', linestyle='None', markersize=8, label='Starting positions')
        ]
        ax.legend(handles=legend_elements, fontsize=14, loc='upper right', ncol=2)
        
        # Set ticks
        ax.set_xticks(range(0, 41, 10))
        ax.set_yticks(range(0, 41, 10))
        ax.tick_params(labelsize=24)
        
        ax.set_aspect('equal')
        
        # Save figure to correct path
        from pathlib import Path
        project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
        output_dir = project_root / "docs" / "part1" / "2_deterministic_kernel_flows" / "a_edh_ledh_pfpf"
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "matlab_style_fig1.png"
        plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
        
        plt.show()
        
        return save_path
        
    except ImportError:
        print("Matplotlib not available. Creating text-based plot instead.")
        return create_text_plot()


def create_text_plot():
    """Create a text-based plot when matplotlib is not available."""
    import numpy as np
    
    # Generate data
    states = generate_matlab_trajectories()
    sensors_pos = make_sensor_positions()
    
    # Create text plot
    plot_lines = []
    plot_lines.append("MATLAB-Style Fig.1 - Li(17) Replication")
    plot_lines.append("=" * 50)
    plot_lines.append("")
    
    # Plot sensors
    plot_lines.append("Sensors (25 total):")
    for i, (x, y) in enumerate(sensors_pos):
        if i % 5 == 0:
            plot_lines.append("")
        plot_lines.append(f"  ({x:2d},{y:2d})")
    plot_lines.append("")
    plot_lines.append("")
    
    # Plot target trajectories
    plot_lines.append("Target Trajectories:")
    n_targets = 4
    for i in range(n_targets):
        target_idx = i * 4
        x_pos = states[target_idx, :]
        y_pos = states[target_idx + 1, :]
        plot_lines.append(f"Target {i+1}: Start({x_pos[0]:.1f}, {y_pos[0]:.1f})")
        plot_lines.append(f"  End: ({x_pos[-1]:.1f}, {y_pos[-1]:.1f})")
        plot_lines.append("  Trajectory points:")
        
        # Show every 5th point
        for t in range(0, 40, 5):
            plot_lines.append(f"    t={t:2d}: ({x_pos[t]:6.1f}, {y_pos[t]:6.1f})")
        plot_lines.append("")
    
    # Save text plot
    from pathlib import Path
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "2_deterministic_kernel_flows" / "a_edh_ledh_pfpf"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "matlab_style_fig1.txt"
    with open(str(save_path), 'w') as f:
        f.write('\n'.join(plot_lines))
    
    print(f"Text plot saved to: {save_path}")
    return save_path


def main():
    """Generate MATLAB-style Fig.1."""
    print("Creating MATLAB-Style Fig.1 from Li(17)")
    print("=" * 50)
    
    # Create the figure (this already includes trajectory summary)
    save_path = plot_matlab_fig1()
    
    print(f"\nFig.1 generated successfully!")
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()
