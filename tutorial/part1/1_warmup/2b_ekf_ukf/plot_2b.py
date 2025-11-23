#!/usr/bin/env python3
"""
Plot 2b: EKF vs UKF Analysis
SV Doucet(09) Example 4 + Range-Bearing Model
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

# Import models
sys.path.append(str(Path(__file__).parent.parent / "2a_nonlinear_ssm"))
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

def ekf_doucet09_sv(h_prev: float, P_prev: float, y_obs: float, 
                   phi: float, sigma: float, beta: float) -> tuple:
    """EKF for Doucet(09) Example 4 SV model"""
    # Predict
    h_pred = phi * h_prev
    P_pred = phi**2 * P_prev + sigma**2
    
    # Update with improved numerical stability
    h_pred_clipped = np.clip(h_pred, -5, 5)  # Less aggressive clipping
    exp_half = np.exp(h_pred_clipped / 2)
    
    # Jacobian of observation function
    H = (beta / 2) * exp_half
    y_pred = beta * exp_half
    
    # Innovation
    innovation = y_obs - y_pred
    
    # Innovation covariance with better numerical handling
    S = H**2 * P_pred + (beta * exp_half)**2
    
    # Kalman gain with regularization
    K = P_pred * H / (S + 1e-8)
    
    # State update
    h_new = h_pred + K * innovation
    P_new = (1 - K * H) * P_pred
    
    # Ensure positive definite covariance
    P_new = max(P_new, 1e-12)
    
    return h_new, P_new

def ukf_doucet09_sv(h_prev: float, P_prev: float, y_obs: float,
                   phi: float, sigma: float, beta: float,
                   alpha: float = 0.5, beta_param: float = 2, kappa: float = 0) -> tuple:
    """UKF for Doucet(09) Example 4 SV model"""
    n = 1
    lambda_param = alpha**2 * (n + kappa) - n
    
    h_pred = phi * h_prev
    P_pred = phi**2 * P_prev + sigma**2
    
    # Generate sigma points
    sigma_points = np.zeros(2*n+1)
    weights_m = np.zeros(2*n+1)
    weights_c = np.zeros(2*n+1)
    
    sigma_points[0] = h_pred
    weights_m[0] = lambda_param / (n + lambda_param)
    weights_c[0] = lambda_param / (n + lambda_param) + (1 - alpha**2 + beta_param)
    
    sqrt_P = np.sqrt((n + lambda_param) * P_pred)
    sigma_points[1] = h_pred + sqrt_P
    sigma_points[2] = h_pred - sqrt_P
    weights_m[1] = weights_m[2] = 1 / (2 * (n + lambda_param))
    weights_c[1] = weights_c[2] = 1 / (2 * (n + lambda_param))
    
    # Transform through observation function
    sigma_points_clipped = np.clip(sigma_points, -5, 5)  # Moderate clipping
    y_sigma = np.array([beta * np.exp(sp / 2) for sp in sigma_points_clipped])
    
    y_mean = np.sum(weights_m * y_sigma)
    h_pred_clipped = np.clip(h_pred, -5, 5)  # Moderate clipping
    y_cov = np.sum(weights_c * (y_sigma - y_mean)**2) + (beta * np.exp(h_pred_clipped / 2))**2
    
    Pxy = np.sum(weights_c * (sigma_points - h_pred) * (y_sigma - y_mean))
    K = Pxy / (y_cov + 1e-12)
    innovation = y_obs - y_mean
    h_new = h_pred + K * innovation
    P_new = P_pred - K * y_cov * K
    
    return h_new, P_new

def ekf_range_bearing(x_prev: np.ndarray, P_prev: np.ndarray, z_obs: np.ndarray,
                     dt: float, process_noise: float, obs_noise: float,
                     sensor_pos: tuple) -> tuple:
    """EKF for Range-Bearing model"""
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                    [0, dt**4/4, 0, dt**3/2],
                                    [dt**3/2, 0, dt**2, 0],
                                    [0, dt**3/2, 0, dt**2]])
    
    x_pred = F @ x_prev
    P_pred = F @ P_prev @ F.T + Q
    
    x, y, vx, vy = x_pred
    x_s, y_s = sensor_pos
    
    range_pred = np.sqrt((x - x_s)**2 + (y - y_s)**2)
    bearing_pred = np.arctan2(y - y_s, x - x_s)
    z_pred = np.array([range_pred, bearing_pred])
    
    dx = x - x_s
    dy = y - y_s
    r = np.sqrt(dx**2 + dy**2)
    
    # Improved numerical stability for Jacobian
    r_safe = max(r, 1e-6)
    if r > 1e-6:
        H = np.array([[dx/r_safe, dy/r_safe, 0, 0],
                      [-dy/r_safe**2, dx/r_safe**2, 0, 0]])
    else:
        H = np.zeros((2, 4))
    
    innovation = z_obs - z_pred
    innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))
    
    R = obs_noise**2 * np.eye(2)
    S = H @ P_pred @ H.T + R
    
    # More robust matrix inversion
    S_reg = S + 1e-6 * np.eye(2)
    try:
        K = P_pred @ H.T @ np.linalg.inv(S_reg)
    except np.linalg.LinAlgError:
        K = P_pred @ H.T @ np.linalg.pinv(S_reg)
    
    x_new = x_pred + K @ innovation
    P_new = (np.eye(4) - K @ H) @ P_pred
    
    return x_new, P_new

def ukf_range_bearing(x_prev: np.ndarray, P_prev: np.ndarray, z_obs: np.ndarray,
                     dt: float, process_noise: float, obs_noise: float,
                     sensor_pos: tuple, alpha: float = 0.1,
                     beta: float = 2, kappa: float = 3) -> tuple:
    """UKF for Range-Bearing model with improved sigma point sampling"""
    n = 4
    lambda_param = alpha**2 * (n + kappa) - n
    
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                    [0, dt**4/4, 0, dt**3/2],
                                    [dt**3/2, 0, dt**2, 0],
                                    [0, dt**3/2, 0, dt**2]])
    
    x_pred = F @ x_prev
    P_pred = F @ P_prev @ F.T + Q
    
    # Generate improved sigma points for 4D state
    # Use 2n+1 = 9 sigma points with better distribution
    sigma_points = np.zeros((2*n+1, n))
    weights_m = np.zeros(2*n+1)
    weights_c = np.zeros(2*n+1)
    
    # Center point
    sigma_points[0] = x_pred
    weights_m[0] = lambda_param / (n + lambda_param)
    weights_c[0] = lambda_param / (n + lambda_param) + (1 - alpha**2 + beta)
    
    # Regularize covariance matrix
    P_reg = P_pred + 1e-6 * np.eye(n)
    try:
        sqrt_P = np.linalg.cholesky((n + lambda_param) * P_reg)
    except np.linalg.LinAlgError:
        # Use eigenvalue decomposition if Cholesky fails
        eigenvals, eigenvecs = np.linalg.eigh((n + lambda_param) * P_reg)
        eigenvals = np.maximum(eigenvals, 1e-12)
        sqrt_P = eigenvecs @ np.diag(np.sqrt(eigenvals))
    
    # Generate symmetric sigma points
    for i in range(n):
        sigma_points[1+i] = x_pred + sqrt_P[i]
        sigma_points[1+n+i] = x_pred - sqrt_P[i]
        weights_m[1+i] = weights_m[1+n+i] = 1 / (2 * (n + lambda_param))
        weights_c[1+i] = weights_c[1+n+i] = 1 / (2 * (n + lambda_param))
    
    # Transform through observation function
    z_sigma = np.zeros((2*n+1, 2))
    x_s, y_s = sensor_pos
    
    for i in range(2*n+1):
        x, y, vx, vy = sigma_points[i]
        range_val = np.sqrt((x - x_s)**2 + (y - y_s)**2)
        bearing_val = np.arctan2(y - y_s, x - x_s)
        z_sigma[i] = [range_val, bearing_val]
    
    z_mean = np.sum(weights_m.reshape(-1, 1) * z_sigma, axis=0)
    z_cov = np.zeros((2, 2))
    for i in range(2*n+1):
        diff = z_sigma[i] - z_mean
        z_cov += weights_c[i] * np.outer(diff, diff)
    z_cov += obs_noise**2 * np.eye(2)
    
    Pxz = np.zeros((n, 2))
    for i in range(2*n+1):
        x_diff = sigma_points[i] - x_pred
        z_diff = z_sigma[i] - z_mean
        Pxz += weights_c[i] * np.outer(x_diff, z_diff)
    
    K = Pxz @ np.linalg.inv(z_cov + 1e-12 * np.eye(2))
    innovation = z_obs - z_mean
    innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))
    
    x_new = x_pred + K @ innovation
    P_new = P_pred - K @ z_cov @ K.T
    
    return x_new, P_new

def sv_ekf(y_obs: np.ndarray, phi: float, sigma: float, beta: float) -> np.ndarray:
    """Run EKF on SV model for full sequence using ekf_doucet09_sv"""
    T = len(y_obs)
    h_filt = np.zeros(T)
    P_filt = np.zeros(T)
    
    # Initialize
    h_filt[0] = 0.0
    P_filt[0] = sigma**2 / (1 - phi**2)
    
    # Run filter using single-step function
    for t in range(1, T):
        h_filt[t], P_filt[t] = ekf_doucet09_sv(
            h_filt[t-1], P_filt[t-1], y_obs[t], phi, sigma, beta
        )
    
    return h_filt


def sv_ukf(y_obs: np.ndarray, phi: float, sigma: float, beta: float) -> np.ndarray:
    """Run UKF on SV model for full sequence using ukf_doucet09_sv"""
    T = len(y_obs)
    h_filt = np.zeros(T)
    P_filt = np.zeros(T)
    
    # Initialize
    h_filt[0] = 0.0
    P_filt[0] = sigma**2 / (1 - phi**2)
    
    # Run filter using single-step function
    for t in range(1, T):
        h_filt[t], P_filt[t] = ukf_doucet09_sv(
            h_filt[t-1], P_filt[t-1], y_obs[t], phi, sigma, beta
        )
    
    return h_filt


def rb_ekf(observations: np.ndarray, dt: float, process_noise: float,
           obs_noise: float, sensor_pos: tuple) -> np.ndarray:
    """Run EKF on Range-Bearing model for full sequence using ekf_range_bearing"""
    T = len(observations)
    x_filt = np.zeros((T, 4))
    P_filt = np.zeros((T, 4, 4))
    
    # Initialize (use first observation to initialize position estimate)
    if T > 0:
        range_obs, bearing_obs = observations[0]
        x_s, y_s = sensor_pos
        x_filt[0] = np.array([
            x_s + range_obs * np.cos(bearing_obs),
            y_s + range_obs * np.sin(bearing_obs),
            0.5, 0.3  # Initial velocities
        ])
        P_filt[0] = np.eye(4) * 1.0
    
    # Run filter using single-step function
    for t in range(1, T):
        x_filt[t], P_filt[t] = ekf_range_bearing(
            x_filt[t-1], P_filt[t-1], observations[t],
            dt, process_noise, obs_noise, sensor_pos
        )
    
    return x_filt


def rb_ukf(observations: np.ndarray, dt: float, process_noise: float,
           obs_noise: float, sensor_pos: tuple) -> np.ndarray:
    """Run UKF on Range-Bearing model for full sequence using ukf_range_bearing"""
    T = len(observations)
    x_filt = np.zeros((T, 4))
    P_filt = np.zeros((T, 4, 4))
    
    # Initialize (use first observation to initialize position estimate)
    if T > 0:
        range_obs, bearing_obs = observations[0]
        x_s, y_s = sensor_pos
        x_filt[0] = np.array([
            x_s + range_obs * np.cos(bearing_obs),
            y_s + range_obs * np.sin(bearing_obs),
            0.5, 0.3  # Initial velocities
        ])
        P_filt[0] = np.eye(4) * 1.0
    
    # Run filter using single-step function
    for t in range(1, T):
        x_filt[t], P_filt[t] = ukf_range_bearing(
            x_filt[t-1], P_filt[t-1], observations[t],
            dt, process_noise, obs_noise, sensor_pos
        )
    
    return x_filt


def visualize_sigma_points():
    """Visualize sigma point selection for UKF"""
    # Example: 1D state with sigma points
    x_mean = 0.0
    P = 1.0
    n = 1
    alpha = 0.5
    beta = 2
    kappa = 0
    lambda_param = alpha**2 * (n + kappa) - n
    
    # Generate sigma points
    sigma_points = np.zeros(2*n+1)
    weights_m = np.zeros(2*n+1)
    weights_c = np.zeros(2*n+1)
    
    sigma_points[0] = x_mean
    weights_m[0] = lambda_param / (n + lambda_param)
    weights_c[0] = lambda_param / (n + lambda_param) + (1 - alpha**2 + beta)
    
    sqrt_P = np.sqrt((n + lambda_param) * P)
    sigma_points[1] = x_mean + sqrt_P
    sigma_points[2] = x_mean - sqrt_P
    weights_m[1] = weights_m[2] = 1 / (2 * (n + lambda_param))
    weights_c[1] = weights_c[2] = 1 / (2 * (n + lambda_param))
    
    return sigma_points, weights_m, weights_c, lambda_param

def create_2b_plot():
    """Create comprehensive 2b EKF/UKF analysis with sigma point visualization"""
    
    # Generate data
    h_sv, y_sv, sv_params = doucet09_sv_model(T=500, seed=42)
    rb_results = range_bearing_model(T=200, seed=42)
    
    # Run SV filters
    T_sv = len(h_sv)
    h_ekf_sv = np.zeros(T_sv)
    P_ekf_sv = np.zeros(T_sv)
    h_ukf_sv = np.zeros(T_sv)
    P_ukf_sv = np.zeros(T_sv)
    
    h_ekf_sv[0] = 0.0
    P_ekf_sv[0] = sv_params['sigma']**2 / (1 - sv_params['phi']**2)
    h_ukf_sv[0] = 0.0
    P_ukf_sv[0] = sv_params['sigma']**2 / (1 - sv_params['phi']**2)
    
    for t in range(1, T_sv):
        h_ekf_sv[t], P_ekf_sv[t] = ekf_doucet09_sv(h_ekf_sv[t-1], P_ekf_sv[t-1], y_sv[t],
                                                   sv_params['phi'], sv_params['sigma'], sv_params['beta'])
        h_ukf_sv[t], P_ukf_sv[t] = ukf_doucet09_sv(h_ukf_sv[t-1], P_ukf_sv[t-1], y_sv[t],
                                                   sv_params['phi'], sv_params['sigma'], sv_params['beta'])
    
    # Run RB filters
    states_rb = rb_results['states']
    obs_rb = rb_results['observations']
    params_rb = rb_results['params']
    T_rb = len(states_rb)
    
    x_ekf_rb = np.zeros((T_rb, 4))
    P_ekf_rb = np.zeros((T_rb, 4, 4))
    x_ukf_rb = np.zeros((T_rb, 4))
    P_ukf_rb = np.zeros((T_rb, 4, 4))
    
    x_ekf_rb[0] = states_rb[0] + np.random.normal(0, 0.5, 4)
    P_ekf_rb[0] = np.eye(4) * 1.0
    x_ukf_rb[0] = x_ekf_rb[0].copy()
    P_ukf_rb[0] = P_ekf_rb[0].copy()
    
    for t in range(1, T_rb):
        x_ekf_rb[t], P_ekf_rb[t] = ekf_range_bearing(x_ekf_rb[t-1], P_ekf_rb[t-1], obs_rb[t],
                                                    params_rb['dt'], params_rb['process_noise'], 
                                                    params_rb['obs_noise'], params_rb['sensor_pos'])
        x_ukf_rb[t], P_ukf_rb[t] = ukf_range_bearing(x_ukf_rb[t-1], P_ukf_rb[t-1], obs_rb[t],
                                                    params_rb['dt'], params_rb['process_noise'], 
                                                    params_rb['obs_noise'], params_rb['sensor_pos'])
    
    # Get sigma points for visualization
    sigma_points, weights_m, weights_c, lambda_param = visualize_sigma_points()
    
    # Create figure with 1x6 subplots (single row)
    fig, axes = plt.subplots(1, 6, figsize=(16, 4))
    t_sv = np.arange(T_sv)
    t_rb = np.arange(T_rb)
    
    # (a) SV: State estimation
    axes[0].plot(t_sv, h_sv, 'b-', linewidth=2, label='True h_t', alpha=0.8)  # Blue to match plot_2a
    axes[0].plot(t_sv, h_ekf_sv, color='#FF69B4', linestyle='--', linewidth=2, label='EKF', alpha=0.8)  # Pink
    axes[0].plot(t_sv, h_ukf_sv, color='#87CEEB', linestyle=':', linewidth=2, label='UKF', alpha=0.8)  # Sky blue
    axes[0].set_title('(a) SV: EKF vs UKF', fontweight='bold', fontsize=16)
    axes[0].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('h_t', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[0].tick_params(labelsize=12)
    
    # (b) SV: Estimation errors
    ekf_error_sv = np.abs(h_ekf_sv - h_sv)
    ukf_error_sv = np.abs(h_ukf_sv - h_sv)
    axes[1].plot(t_sv, ekf_error_sv, color='#FF69B4', linewidth=2, label='EKF Error', alpha=0.8)  # Pink
    axes[1].plot(t_sv, ukf_error_sv, color='#87CEEB', linewidth=2, label='UKF Error', alpha=0.8)  # Sky blue
    axes[1].set_title('(b) SV: Error', fontweight='bold', fontsize=16)
    axes[1].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Absolute Error', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[1].tick_params(labelsize=12)
    
    # (c) SV: Linearization vs Sigma Points
    x_range = np.linspace(-3, 3, 100)
    y_range = np.exp(x_range / 2)  # True nonlinear function
    
    # EKF linearization at x=0 (Taylor series)
    x_linear = 0.0
    y_linear = np.exp(x_linear / 2)
    dy_dx = 0.5 * np.exp(x_linear / 2)  # Derivative at x=0
    linear_approx = y_linear + dy_dx * (x_range - x_linear)
    
    # True function is exp(x/2) because SV observation model: y = beta * exp(h/2) * epsilon
    axes[2].plot(x_range, y_range, 'b-', linewidth=3, label='True', alpha=0.8)  # Blue to match plot_2a
    axes[2].plot(x_range, linear_approx, color='#FF69B4', linestyle='--', linewidth=2, label='EKF', alpha=0.8)  # Pink
    axes[2].scatter(sigma_points, np.exp(sigma_points / 2), color='#87CEEB', s=100, 
                       label='UKF', zorder=5, alpha=0.8)  # Sky blue
    axes[2].scatter(0, np.exp(0 / 2), color='#FF69B4', s=150, marker='s', 
                       label='EKF Point', zorder=5, alpha=0.8)  # Pink
    axes[2].set_title('(c) Linearization', fontweight='bold', fontsize=16)
    axes[2].set_xlabel('State x', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Observation y', fontsize=12, fontweight='bold')
    axes[2].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[2].tick_params(labelsize=12)
    
    # (d) RB: 2D trajectory
    axes[3].plot(states_rb[:, 0], states_rb[:, 1], 'b-', linewidth=3, label='True trajectory', alpha=0.8)  # Blue to match plot_2a
    axes[3].plot(x_ekf_rb[:, 0], x_ekf_rb[:, 1], color='#FF69B4', linestyle='--', linewidth=2, label='EKF', alpha=0.8)  # Pink
    axes[3].plot(x_ukf_rb[:, 0], x_ukf_rb[:, 1], color='#87CEEB', linestyle=':', linewidth=2, label='UKF', alpha=0.8)  # Sky blue
    axes[3].scatter(params_rb['sensor_pos'][0], params_rb['sensor_pos'][1], color='#FF69B4', s=100, marker='s', 
                       label='Sensor', zorder=5)  # Pink
    axes[3].set_title('(d) RB: Trajectory', fontweight='bold', fontsize=16)
    axes[3].set_xlabel('X position', fontsize=12, fontweight='bold')
    axes[3].set_ylabel('Y position', fontsize=12, fontweight='bold')
    axes[3].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[3].tick_params(labelsize=12)
    axes[3].axis('equal')
    
    # (e) RB: Position errors
    ekf_pos_error = np.sqrt((x_ekf_rb[:, 0] - states_rb[:, 0])**2 + 
                           (x_ekf_rb[:, 1] - states_rb[:, 1])**2)
    ukf_pos_error = np.sqrt((x_ukf_rb[:, 0] - states_rb[:, 0])**2 + 
                           (x_ukf_rb[:, 1] - states_rb[:, 1])**2)
    axes[4].plot(t_rb, ekf_pos_error, color='#FF69B4', linewidth=2, label='EKF Error', alpha=0.8)  # Pink
    axes[4].plot(t_rb, ukf_pos_error, color='#87CEEB', linewidth=2, label='UKF Error', alpha=0.8)  # Sky blue
    axes[4].set_title('(e) RB: Error', fontweight='bold', fontsize=16)
    axes[4].set_xlabel('Time', fontsize=12, fontweight='bold')
    axes[4].set_ylabel('Position Error', fontsize=12, fontweight='bold')
    axes[4].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[4].tick_params(labelsize=12)
    
    # (f) RB: Linearization vs Sigma Points in 2D
    # Create a grid for range-bearing function with much expanded range for better visibility
    x_grid = np.linspace(-5, 25, 30)
    y_grid = np.linspace(-5, 15, 20)
    X, Y = np.meshgrid(x_grid, y_grid)
    R = np.sqrt(X**2 + Y**2)
    B = np.arctan2(Y, X)
    
    # Show true nonlinear functions
    axes[5].contour(X, Y, R, levels=8, colors='gray', alpha=0.6, linestyles='-')
    axes[5].contour(X, Y, B, levels=8, colors='gray', alpha=0.6, linestyles='--')
    
    # Example sigma points for 2D state with wider spread
    x_mean = np.array([10, 5])
    P = np.array([[4, 0], [0, 3]])  # Further increased covariance to spread sigma points more
    n = 2
    alpha = 0.6  # Further increased alpha for better distribution
    kappa = 3    # Further increased kappa for better sampling
    lambda_param = alpha**2 * (n + kappa) - n
    
    # Generate 2D sigma points (2n+1 = 5 points)
    sigma_2d = np.zeros((2*n+1, 2))
    sigma_2d[0] = x_mean
    sqrt_P = np.linalg.cholesky((n + lambda_param) * P)
    sigma_2d[1] = x_mean + sqrt_P[0]
    sigma_2d[2] = x_mean - sqrt_P[0]
    sigma_2d[3] = x_mean + sqrt_P[1]
    sigma_2d[4] = x_mean - sqrt_P[1]
    
    
    # EKF linearization at x_mean
    x_lin, y_lin = x_mean
    r_lin = np.sqrt(x_lin**2 + y_lin**2)
    b_lin = np.arctan2(y_lin, x_lin)
    
    # Jacobian of range-bearing function
    dr_dx = x_lin / r_lin
    dr_dy = y_lin / r_lin
    db_dx = -y_lin / (x_lin**2 + y_lin**2)
    db_dy = x_lin / (x_lin**2 + y_lin**2)
    
    # Linear approximation lines with expanded range
    dx = 6
    dy = 5
    x_linear_range = np.linspace(x_lin - dx, x_lin + dx, 10)
    y_linear_range = np.linspace(y_lin - dy, y_lin + dy, 10)
    
    # Show linearization region
    axes[5].plot([x_lin - dx, x_lin + dx], [y_lin, y_lin], color='#FF69B4', linestyle='--', linewidth=2, alpha=0.8)  # Pink
    axes[5].plot([x_lin, x_lin], [y_lin - dy, y_lin + dy], color='#FF69B4', linestyle='--', linewidth=2, alpha=0.8)  # Pink
    
    axes[5].scatter(sigma_2d[:, 0], sigma_2d[:, 1], color='#87CEEB', s=120,
                       label='UKF', zorder=5, alpha=0.8)  # Sky blue, larger size
    axes[5].scatter(x_mean[0], x_mean[1], color='#FF69B4', s=180, marker='s',
                       label='EKF', zorder=5, alpha=0.8)  # Pink, larger size
    
    # Set much expanded axis limits to make sigma points and linearization point clearly visible
    axes[5].set_xlim(-5, 25)  # Much wider x-axis range
    axes[5].set_ylim(-5, 15)
    axes[5].set_title('(f) Linearization 2D', fontweight='bold', fontsize=16)
    axes[5].set_xlabel('X position', fontsize=12, fontweight='bold')
    axes[5].set_ylabel('Y position', fontsize=12, fontweight='bold')
    # Make x-axis ticks more visible
    axes[5].tick_params(axis='x', labelsize=12, width=1.5, length=6)
    axes[5].legend(fontsize=12, frameon=False, prop={'weight': 'bold'})
    axes[5].tick_params(labelsize=12)
    
    # Remove overall title as per prompt requirement
    plt.tight_layout()
    
    # Save results
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "1_warmup" / "2b_ekf_ukf"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comprehensive_2b_analysis.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ 2b analysis saved to: {output_path}")
    
    plt.close()

if __name__ == "__main__":
    create_2b_plot()
