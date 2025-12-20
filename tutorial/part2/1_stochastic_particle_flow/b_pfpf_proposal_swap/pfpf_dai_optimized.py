# -*- coding: utf-8 -*-
"""
Dai (2022) Optimized Flow as Proposal for PF-PF

This module implements a generic PF-PF framework that can use either:
- LEDH proposal (Li 2017 baseline)
- Dai optimized stochastic flow proposal (Dai 2022)

For question (b): Compare LEDH PF-PF vs Dai optimized flow PF-PF
"""

import numpy as np
from typing import Dict, Tuple, Optional, Callable
from scipy.interpolate import interp1d
from pathlib import Path
import sys

# Import functions from Example 1
sys.path.insert(0, str(Path(__file__).parent.parent / "a_main_results_dai22"))
from dai2022_figs import (
    sensors, x_prior, P_prior, M0, R, Rinv,
    bearing_gradients, shoot_for_beta1
)


class DaiOptimizedFlowProposal:
    """
    Dai (2022) optimized stochastic particle flow as PF-PF proposal.
    
    Uses optimal homotopy path β*(λ) instead of linear β(λ)=λ.
    """
    
    def __init__(self, beta_star_interp: interp1d, n_steps: int = 20, 
                 Q_diffusion: Optional[np.ndarray] = None):
        """
        Initialize Dai optimized flow proposal.
        
        Args:
            beta_star_interp: Interpolator for β*(λ)
            n_steps: Number of flow steps
            Q_diffusion: Diffusion matrix (Q ≻ 0), default: 0.01 * I
        """
        self.beta_star_interp = beta_star_interp
        self.n_steps = n_steps
        self.Q_diffusion = Q_diffusion if Q_diffusion is not None else 0.01 * np.eye(2)
    
    def compute_flow_velocity(self, particles: np.ndarray, observation: np.ndarray,
                            lambda_val: float) -> Tuple[np.ndarray, float]:
        """
        Compute flow velocity using optimal homotopy β*(λ).
        
        Args:
            particles: Current particles (N, d)
            observation: Bearing measurements (m,)
            lambda_val: Current homotopy parameter
            
        Returns:
            velocity: Flow velocity (N, d)
            log_det_jacobian: Log determinant of Jacobian
        """
        N = particles.shape[0]
        
        # Compute sample mean and covariance
        x_mean = np.mean(particles, axis=0)
        x_centered = particles - x_mean
        P_sample = np.cov(x_centered.T)
        P_reg = P_sample + 1e-6 * np.eye(2)
        
        # Get optimal beta value
        beta_effective = self.beta_star_interp(lambda_val)
        
        # Compute measurement Jacobian at sample mean
        J = bearing_gradients(x_mean, sensors)  # (2, 2)
        
        # Compute M(β*(λ)) = M0 + β*(λ) * ΔM
        DeltaM = J.T @ Rinv @ J - M0
        M_beta = M0 + beta_effective * DeltaM
        Minv = np.linalg.inv(M_beta)
        
        # Prior term
        prior_term = M0 @ (particles - x_prior).T
        
        # Likelihood term (linearized)
        h_mean = np.array([np.arctan2(x_mean[1] - sensors[i, 1], 
                                       x_mean[0] - sensors[i, 0]) 
                           for i in range(2)])
        innovation = observation - h_mean
        innovation = np.arctan2(np.sin(innovation), np.cos(innovation))
        
        likelihood_term = beta_effective * J.T @ Rinv @ (J @ (particles - x_mean).T - innovation[:, None])
        
        # Total velocity
        velocity = -0.5 * Minv @ (prior_term + likelihood_term)
        velocity = velocity.T  # (N, 2)
        
        # Approximate log determinant
        A_approx = -0.5 * Minv @ (M0 + beta_effective * J.T @ Rinv @ J)
        log_det_jacobian = np.trace(A_approx) * (1.0 / self.n_steps)
        
        return velocity, log_det_jacobian
    
    def flow(self, particles: np.ndarray, observation: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Apply stochastic particle flow with optimal homotopy.
        
        Args:
            particles: Initial particles (N, d)
            observation: Observation (m,)
            
        Returns:
            particles_new: Updated particles (N, d)
            total_log_det_jacobian: Total log determinant of Jacobian
        """
        x = particles.copy()
        total_log_det_jacobian = 0.0
        
        lambda_vals = np.linspace(0.0, 1.0, self.n_steps + 1)
        
        for i in range(self.n_steps):
            lambda_curr = lambda_vals[i]
            lambda_next = lambda_vals[i + 1]
            delta_lambda = lambda_next - lambda_curr
            
            # Compute flow velocity
            velocity, log_det_jac = self.compute_flow_velocity(x, observation, lambda_curr)
            total_log_det_jacobian += log_det_jac
            
            # Drift term
            drift = delta_lambda * velocity
            
            # Diffusion term
            diffusion = np.random.multivariate_normal(
                np.zeros(2),
                delta_lambda * self.Q_diffusion,
                size=x.shape[0]
            )
            
            # Update particles
            x = x + drift + diffusion
        
        return x, total_log_det_jacobian


class LEDHProposal:
    """
    LEDH (Li 2017) proposal for PF-PF.
    
    Uses linear homotopy β(λ) = λ.
    """
    
    def __init__(self, n_steps: int = 20):
        """
        Initialize LEDH proposal.
        
        Args:
            n_steps: Number of flow steps
        """
        self.n_steps = n_steps
    
    def compute_flow_velocity(self, particles: np.ndarray, observation: np.ndarray,
                            lambda_val: float) -> Tuple[np.ndarray, float]:
        """
        Compute flow velocity using linear homotopy β(λ) = λ.
        
        Args:
            particles: Current particles (N, d)
            observation: Bearing measurements (m,)
            lambda_val: Current homotopy parameter (same as beta for linear case)
            
        Returns:
            velocity: Flow velocity (N, d)
            log_det_jacobian: Log determinant of Jacobian
        """
        N = particles.shape[0]
        
        # Compute sample mean and covariance
        x_mean = np.mean(particles, axis=0)
        x_centered = particles - x_mean
        P_sample = np.cov(x_centered.T)
        P_reg = P_sample + 1e-6 * np.eye(2)
        
        # For linear homotopy: beta = lambda
        beta_effective = lambda_val
        
        # Compute measurement Jacobian at sample mean
        J = bearing_gradients(x_mean, sensors)  # (2, 2)
        
        # Compute M(β(λ)) = M0 + λ * ΔM
        DeltaM = J.T @ Rinv @ J - M0
        M_beta = M0 + beta_effective * DeltaM
        Minv = np.linalg.inv(M_beta)
        
        # Prior term
        prior_term = M0 @ (particles - x_prior).T
        
        # Likelihood term (linearized)
        h_mean = np.array([np.arctan2(x_mean[1] - sensors[i, 1], 
                                       x_mean[0] - sensors[i, 0]) 
                           for i in range(2)])
        innovation = observation - h_mean
        innovation = np.arctan2(np.sin(innovation), np.cos(innovation))
        
        likelihood_term = beta_effective * J.T @ Rinv @ (J @ (particles - x_mean).T - innovation[:, None])
        
        # Total velocity
        velocity = -0.5 * Minv @ (prior_term + likelihood_term)
        velocity = velocity.T  # (N, 2)
        
        # Approximate log determinant
        A_approx = -0.5 * Minv @ (M0 + beta_effective * J.T @ Rinv @ J)
        log_det_jacobian = np.trace(A_approx) * (1.0 / self.n_steps)
        
        return velocity, log_det_jacobian
    
    def flow(self, particles: np.ndarray, observation: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Apply LEDH particle flow.
        
        Args:
            particles: Initial particles (N, d)
            observation: Observation (m,)
            
        Returns:
            particles_new: Updated particles (N, d)
            total_log_det_jacobian: Total log determinant of Jacobian
        """
        x = particles.copy()
        total_log_det_jacobian = 0.0
        
        lambda_vals = np.linspace(0.0, 1.0, self.n_steps + 1)
        
        for i in range(self.n_steps):
            lambda_curr = lambda_vals[i]
            lambda_next = lambda_vals[i + 1]
            delta_lambda = lambda_next - lambda_curr
            
            # Compute flow velocity
            velocity, log_det_jac = self.compute_flow_velocity(x, observation, lambda_curr)
            total_log_det_jacobian += log_det_jac
            
            # Drift term (no diffusion for LEDH - deterministic flow)
            drift = delta_lambda * velocity
            
            # Update particles
            x = x + drift
        
        return x, total_log_det_jacobian


class GenericPFPF:
    """
    Generic Particle Flow Particle Filter (PF-PF) framework.
    
    Can use different proposals: LEDH or Dai optimized flow.
    """
    
    def __init__(self, proposal, n_particles: int = 500, resample_threshold: float = 0.5):
        """
        Initialize PF-PF.
        
        Args:
            proposal: Proposal object (LEDHProposal or DaiOptimizedFlowProposal)
            n_particles: Number of particles
            resample_threshold: ESS threshold for resampling
        """
        self.proposal = proposal
        self.n_particles = n_particles
        self.resample_threshold = resample_threshold
    
    def compute_ess(self, weights: np.ndarray) -> float:
        """Compute effective sample size."""
        weights_norm = weights / np.sum(weights)
        return 1.0 / np.sum(weights_norm**2)
    
    def systematic_resample(self, particles: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Systematic resampling."""
        N = len(weights)
        cumsum = np.cumsum(weights)
        cumsum[-1] = 1.0  # Ensure last is exactly 1
        
        u = (np.arange(N) + np.random.rand()) / N
        indices = np.searchsorted(cumsum, u)
        indices = np.clip(indices, 0, N - 1)
        
        return particles[indices], np.ones(N) / N
    
    def filter(self, observations: np.ndarray, true_states: Optional[np.ndarray] = None) -> Dict:
        """
        Run PF-PF on observations.
        
        Args:
            observations: Observations (T, m)
            true_states: True states (T, d) for computing RMSE (optional)
            
        Returns:
            Dictionary with filtering results
        """
        T = observations.shape[0]
        
        # Initialize particles from prior
        particles = np.random.multivariate_normal(x_prior, P_prior, self.n_particles)
        log_weights = np.zeros(self.n_particles)
        
        # Storage
        estimates = np.zeros((T, 2))
        rmse_values = np.zeros(T) if true_states is not None else None
        ess_values = np.zeros(T)
        resample_flags = np.zeros(T, dtype=bool)
        
        for t in range(T):
            # Apply particle flow (proposal)
            particles_new, log_det_jac = self.proposal.flow(particles, observations[t])
            
            # Update weights (log space)
            # For PF-PF, weights are updated based on Jacobian determinant
            log_weights = log_weights + log_det_jac
            
            # Normalize weights
            log_weights_max = np.max(log_weights)
            weights = np.exp(log_weights - log_weights_max)
            weights = weights / np.sum(weights)
            log_weights = np.log(weights + 1e-10)
            
            # Compute estimate
            estimates[t] = np.average(particles_new, axis=0, weights=weights)
            
            # Compute RMSE if true states provided
            if true_states is not None:
                rmse_values[t] = np.linalg.norm(estimates[t] - true_states[t])
            
            # Compute ESS
            ess = self.compute_ess(weights)
            ess_values[t] = ess
            
            # Resample if needed
            if ess < self.resample_threshold * self.n_particles:
                particles, _ = self.systematic_resample(particles_new, weights)
                log_weights = np.log(np.ones(self.n_particles) / self.n_particles)
                resample_flags[t] = True
            else:
                particles = particles_new
        
        results = {
            'estimates': estimates,
            'ess_values': ess_values,
            'resample_flags': resample_flags
        }
        
        if rmse_values is not None:
            results['rmse_values'] = rmse_values
        
        return results

