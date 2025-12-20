# -*- coding: utf-8 -*-
"""
Dai (2022) Example 1: Generate Table I - Performance Comparison

Table I shows RMSE and tr(P) comparison between:
- Baseline: β(λ) = λ (straight-line homotopy)
- Optimized: β*(λ) (optimal homotopy from BVP solution)

Runs 20 Monte Carlo experiments and reports mean ± std.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from scipy.interpolate import interp1d

# Import functions from dai2022_figs.py
import sys
sys.path.insert(0, str(Path(__file__).parent))
from dai2022_figs import (
    sensors, x_prior, P_prior, M0, R, Rinv,
    bearing_gradients, shoot_for_beta1, integrate_beta
)

# ------------------------------
# Stochastic Particle Flow Implementation
# ------------------------------

def compute_flow_velocity(particles, observation, beta_val, beta_star_interp=None, n_steps=20):
    """
    Compute flow velocity for stochastic particle flow.
    
    Args:
        particles: Current particles (N, 2)
        observation: Bearing measurements (2,)
        beta_val: Current homotopy parameter value
        beta_star_interp: Interpolator for β*(λ), if None uses β(λ)=λ
        n_steps: Number of flow steps (for Jacobian approximation)
        
    Returns:
        velocity: Flow velocity (N, 2)
        log_det_jacobian: Log determinant of Jacobian
    """
    N = particles.shape[0]
    
    # Compute sample mean and covariance
    x_mean = np.mean(particles, axis=0)
    x_centered = particles - x_mean
    P_sample = np.cov(x_centered.T)
    
    # Regularize covariance
    P_reg = P_sample + 1e-6 * np.eye(2)
    
    # Compute measurement Jacobian at sample mean (Gauss-Newton approximation)
    J = bearing_gradients(x_mean, sensors)  # (2, 2)
    
    # Compute M(β) = M0 + β * ΔM
    if beta_star_interp is not None:
        # Use optimal homotopy: interpolate β*(λ) at current λ
        beta_effective = beta_star_interp(beta_val)
    else:
        # Use baseline: β(λ) = λ
        beta_effective = beta_val
    
    DeltaM = J.T @ Rinv @ J - M0
    M_beta = M0 + beta_effective * DeltaM
    
    # Compute flow velocity: f(x, λ) = -0.5 * M(β(λ))^{-1} * ∇_x log p(x, λ)
    # For bearings-only: log p(x, λ) = -0.5 * (x - x_prior)^T M0 (x - x_prior)
    #                                - 0.5 * λ * (h(x) - z)^T R^{-1} (h(x) - z)
    
    # Simplified flow: use linearized measurement model
    # f(x, λ) ≈ -0.5 * M(β)^{-1} * [M0 (x - x_prior) + λ * J^T R^{-1} (J*(x - x_mean) - (z - h(x_mean)))]
    
    Minv = np.linalg.inv(M_beta)
    
    # Prior term
    prior_term = M0 @ (particles - x_prior).T
    
    # Likelihood term (linearized)
    h_mean = np.array([np.arctan2(x_mean[1] - sensors[i, 1], 
                                   x_mean[0] - sensors[i, 0]) 
                       for i in range(2)])
    innovation = observation - h_mean
    innovation = np.arctan2(np.sin(innovation), np.cos(innovation))  # Wrap to [-π, π]
    
    likelihood_term = beta_effective * J.T @ Rinv @ (J @ (particles - x_mean).T - innovation[:, None])
    
    # Total velocity
    velocity = -0.5 * Minv @ (prior_term + likelihood_term)
    velocity = velocity.T  # (N, 2)
    
    # Approximate log determinant of Jacobian (for weight correction)
    # For small step size, log det ≈ trace of velocity Jacobian
    # Note: This is a simplified approximation; full implementation would track Jacobian
    A_approx = -0.5 * Minv @ (M0 + beta_effective * J.T @ Rinv @ J)
    log_det_jacobian = np.trace(A_approx) * (1.0 / n_steps)
    
    return velocity, log_det_jacobian


def stochastic_particle_flow_filter(particles_init, observation, n_steps=20, 
                                   beta_star_interp=None, Q_diffusion=None):
    """
    Run stochastic particle flow from prior to posterior.
    
    Args:
        particles_init: Initial particles from prior (N, 2)
        observation: Bearing measurements (2,)
        n_steps: Number of flow steps
        beta_star_interp: Interpolator for β*(λ), if None uses β(λ)=λ
        Q_diffusion: Diffusion matrix (2, 2), if None uses default
        
    Returns:
        particles_final: Final particles (N, 2)
        P_final: Final covariance estimate (2, 2)
        total_time: Total computation time
    """
    if Q_diffusion is None:
        Q_diffusion = 0.01 * np.eye(2)  # Small diffusion for stability
    
    particles = particles_init.copy()
    start_time = time.time()
    
    # Homotopy parameter range
    lambda_vals = np.linspace(0.0, 1.0, n_steps + 1)
    step_size = 1.0 / n_steps
    
    for i in range(n_steps):
        lambda_curr = lambda_vals[i]
        lambda_next = lambda_vals[i + 1]
        delta_lambda = lambda_next - lambda_curr
        
        # Compute flow velocity
        velocity, log_det_jac = compute_flow_velocity(
            particles, observation, lambda_curr, beta_star_interp, n_steps=n_steps
        )
        
        # Drift term
        drift = delta_lambda * velocity
        
        # Diffusion term (Wiener process)
        diffusion = np.random.multivariate_normal(
            np.zeros(2), 
            delta_lambda * Q_diffusion, 
            size=particles.shape[0]
        )
        
        # Update particles
        particles = particles + drift + diffusion
    
    total_time = time.time() - start_time
    
    # Compute final covariance
    x_mean_final = np.mean(particles, axis=0)
    x_centered_final = particles - x_mean_final
    P_final = np.cov(x_centered_final.T)
    
    return particles, P_final, total_time


# ------------------------------
# Monte Carlo Experiments
# ------------------------------

def generate_observation(true_state, seed=None):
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


def run_single_experiment(true_state, n_particles=500, n_steps=20, 
                          use_optimal_homotopy=False, beta_star_interp=None,
                          seed=None):
    """
    Run a single filtering experiment.
    
    Returns:
        rmse: RMSE of final estimate
        tr_P: Trace of final covariance
        comp_time: Computation time
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Initialize particles from prior
    particles_init = np.random.multivariate_normal(x_prior, P_prior, n_particles)
    
    # Generate observation
    observation = generate_observation(true_state, seed=seed)
    
    # Run filter
    particles_final, P_final, comp_time = stochastic_particle_flow_filter(
        particles_init, observation, n_steps=n_steps,
        beta_star_interp=beta_star_interp if use_optimal_homotopy else None
    )
    
    # Compute RMSE
    x_est = np.mean(particles_final, axis=0)
    rmse = np.linalg.norm(x_est - true_state)
    
    # Compute trace of covariance
    tr_P = np.trace(P_final)
    
    return rmse, tr_P, comp_time


# ------------------------------
# Main: Generate Table I
# ------------------------------

# Solve for optimal homotopy β*(λ)
print("Solving for optimal homotopy β*(λ)...")
lam, beta_star, beta_dot, s0_opt = shoot_for_beta1()
beta_star_interp = interp1d(lam, beta_star, kind='linear', 
                           bounds_error=False, fill_value='extrapolate')

# True state (for generating observations)
# In Example 1, we estimate a static target, so true_state is fixed
# Following Dai (2022), use a reasonable true state
true_state = np.array([2.0, 4.0])  # Close to prior but different

# Monte Carlo parameters
n_mc = 20
n_particles = 500
n_steps = 20

print(f"Running {n_mc} Monte Carlo experiments...")
print("Baseline (β(λ)=λ):")
results_baseline = {
    'rmse': [],
    'tr_P': [],
    'time': []
}

results_optimal = {
    'rmse': [],
    'tr_P': [],
    'time': []
}

for mc_run in range(n_mc):
    seed = mc_run
    
    # Baseline
    rmse_b, tr_P_b, time_b = run_single_experiment(
        true_state, n_particles=n_particles, n_steps=n_steps,
        use_optimal_homotopy=False, seed=seed
    )
    results_baseline['rmse'].append(rmse_b)
    results_baseline['tr_P'].append(tr_P_b)
    results_baseline['time'].append(time_b)
    
    # Optimal
    rmse_o, tr_P_o, time_o = run_single_experiment(
        true_state, n_particles=n_particles, n_steps=n_steps,
        use_optimal_homotopy=True, beta_star_interp=beta_star_interp, seed=seed
    )
    results_optimal['rmse'].append(rmse_o)
    results_optimal['tr_P'].append(tr_P_o)
    results_optimal['time'].append(time_o)
    
    if (mc_run + 1) % 5 == 0:
        print(f"  Completed {mc_run + 1}/{n_mc} runs...")

# Compute statistics
def compute_stats(values):
    return np.mean(values), np.std(values)

rmse_b_mean, rmse_b_std = compute_stats(results_baseline['rmse'])
tr_P_b_mean, tr_P_b_std = compute_stats(results_baseline['tr_P'])
time_b_mean, time_b_std = compute_stats(results_baseline['time'])

rmse_o_mean, rmse_o_std = compute_stats(results_optimal['rmse'])
tr_P_o_mean, tr_P_o_std = compute_stats(results_optimal['tr_P'])
time_o_mean, time_o_std = compute_stats(results_optimal['time'])

# Print Table I
print("\n" + "="*60)
print("Table I: Performance Comparison (Example 1)")
print("="*60)
print(f"{'Method':<20} {'RMSE':<20} {'tr(P)':<20}")
print("-"*60)
print(f"{'Baseline (β=λ)':<20} {rmse_b_mean:.4f} ± {rmse_b_std:.4f}  {tr_P_b_mean:.4f} ± {tr_P_b_std:.4f}")
print(f"{'Optimal (β*)':<20} {rmse_o_mean:.4f} ± {rmse_o_std:.4f}  {tr_P_o_mean:.4f} ± {tr_P_o_std:.4f}")
print("="*60)

# Improvement percentages
rmse_improvement = (rmse_b_mean - rmse_o_mean) / rmse_b_mean * 100
tr_P_improvement = (tr_P_b_mean - tr_P_o_mean) / tr_P_b_mean * 100
print(f"\nImprovement:")
print(f"  RMSE: {rmse_improvement:.2f}% reduction")
print(f"  tr(P): {tr_P_improvement:.2f}% reduction")

# Save results to file
project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
output_dir = project_root / "docs" / "part2" / "1_stochastic_particle_flow" / "a_main_results_dai22"
output_dir.mkdir(parents=True, exist_ok=True)

# Save as text file
table_path = output_dir / "table1_results.txt"
with open(table_path, 'w') as f:
    f.write("Table I: Performance Comparison (Example 1)\n")
    f.write("="*60 + "\n")
    f.write(f"{'Method':<20} {'RMSE':<20} {'tr(P)':<20}\n")
    f.write("-"*60 + "\n")
    f.write(f"{'Baseline (β=λ)':<20} {rmse_b_mean:.4f} ± {rmse_b_std:.4f}  {tr_P_b_mean:.4f} ± {tr_P_b_std:.4f}\n")
    f.write(f"{'Optimal (β*)':<20} {rmse_o_mean:.4f} ± {rmse_o_std:.4f}  {tr_P_o_mean:.4f} ± {tr_P_o_std:.4f}\n")
    f.write("="*60 + "\n")
    f.write(f"\nImprovement:\n")
    f.write(f"  RMSE: {rmse_improvement:.2f}% reduction\n")
    f.write(f"  tr(P): {tr_P_improvement:.2f}% reduction\n")
    f.write(f"\nComputation Time:\n")
    f.write(f"  Baseline: {time_b_mean:.4f} ± {time_b_std:.4f} s\n")
    f.write(f"  Optimal: {time_o_mean:.4f} ± {time_o_std:.4f} s\n")
    f.write(f"  Overhead: {time_o_mean - time_b_mean:.4f} s ({((time_o_mean - time_b_mean) / time_b_mean * 100):.2f}%)\n")

print(f"\nResults saved to: {table_path}")

# Also save raw data for Fig. 3
np.savez(output_dir / "table1_data.npz",
         baseline_rmse=results_baseline['rmse'],
         baseline_tr_P=results_baseline['tr_P'],
         baseline_time=results_baseline['time'],
         optimal_rmse=results_optimal['rmse'],
         optimal_tr_P=results_optimal['tr_P'],
         optimal_time=results_optimal['time'])

print("Raw data saved for Fig. 3 generation.")

