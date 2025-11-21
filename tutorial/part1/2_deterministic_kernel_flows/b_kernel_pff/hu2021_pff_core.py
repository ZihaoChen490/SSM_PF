"""
Hu(2021) PFF Core Implementation
核嵌入粒子流滤波器核心实现

Reference:
Hu, C.-C., & van Leeuwen, P.J. (2021). A particle flow filter for 
high-dimensional system applications. QJRMS, 147(738), 2774-2796.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')


class Hu2021PFF:
    """
    Hu(2021) Particle Flow Filter Implementation
    
    Key innovation: Diagonal matrix-valued kernels to prevent 
    observation dimension collapse in high-dimensional sparse 
    observation scenarios.
    """
    
    def __init__(self, n_particles: int, n_x: int, alpha: float = 0.05, 
                 r_in: float = 4.0, max_steps: int = 100, 
                 kernel_type: str = "diagonal"):
        """
        Initialize Hu(2021) PFF filter.
        
        Args:
            n_particles: Number of particles
            n_x: State dimension
            alpha: Kernel width parameter
            r_in: Localization radius
            max_steps: Maximum pseudo-time steps
            kernel_type: "scalar" or "diagonal"
        """
        self.n_particles = n_particles
        self.n_x = n_x
        self.alpha = alpha
        self.r_in = r_in
        self.max_steps = max_steps
        self.kernel_type = kernel_type
        
        # Initialize particles and prior
        self.particles = None
        self.prior_mean = None
        self.prior_cov = None
        
    def initialize_particles(self, prior_mean: np.ndarray, prior_cov: np.ndarray):
        """Initialize particles from prior distribution."""
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.particles = np.random.multivariate_normal(
            prior_mean, prior_cov, self.n_particles
        )
    
    def scalar_kernel_flow(self, particles: np.ndarray, grads: np.ndarray, 
                          B: np.ndarray) -> np.ndarray:
        """
        Scalar kernel particle flow (traditional approach).
        
        Flow equation: f_s(x) = (1/N) * B * Σ_j [k(x_j,x) * ∇_j log p + ∇_j · k]
        where k(x,z) = exp(-0.5 * (x-z)^T A (x-z))
        """
        N, d = particles.shape
        A_inv = np.linalg.inv(self.alpha * B)
        
        # Pairwise differences
        Δ = particles[None, :, :] - particles[:, None, :]  # (N, N, d)
        
        # Scalar kernel values
        quad = np.einsum('...i,ij,...j->...', Δ, A_inv, Δ)  # (N, N)
        k = np.exp(-0.5 * quad)
        
        # Attraction term: k * grads
        attract = k @ grads  # (N, d)
        
        # Repulsion term (divergence): -A(x_i - x_j) * k
        repulse = -np.einsum('ij,ijc->ic', k, (Δ @ A_inv.T))  # (N, d)
        
        # Total flow with preconditioning D=B
        flow = (B @ (attract + repulse).T / N).T
        return flow
    
    def diagonal_kernel_flow(self, particles: np.ndarray, grads: np.ndarray,
                           B: np.ndarray) -> np.ndarray:
        """
        Diagonal matrix-valued kernel particle flow (Hu 2021 innovation).
        
        Flow equation: f_s(x) = (1/N) * B * Σ_j [K(x_j,x) * ∇_j log p + ∇_j · K]
        where K^(a)(x,z) = exp(-0.5 * (x^(a)-z^(a))^2 / (α*σ_a^2))
        """
        N, d = particles.shape
        sigma = np.sqrt(np.diag(B))
        
        # Pairwise differences
        Δ = particles[None, :, :] - particles[:, None, :]  # (N, N, d)
        
        # Diagonal kernel: per-dimension Gaussian
        invvar = 1.0 / (self.alpha * (sigma**2 + 1e-12))  # (d,)
        K = np.exp(-0.5 * (Δ**2) * invvar)  # (N, N, d)
        
        # Attraction term: per-dimension
        attract = np.einsum('ijc,jc->ic', K, grads)  # (N, d)
        
        # Repulsion term: per-dimension divergence
        repulse = -np.einsum('ijc,c,ijc->ic', Δ, invvar, K)  # (N, d)
        
        # Total flow with preconditioning D=B
        flow = (B @ (attract + repulse).T / N).T
        return flow
    
    def compute_gradients(self, observation: np.ndarray, obs_indices: np.ndarray,
                         obs_noise_cov: np.ndarray, obs_operator: str = "linear") -> np.ndarray:
        """
        Compute gradients ∇_x log p(x|y) for all particles.
        
        Args:
            observation: Observed values
            obs_indices: Indices of observed variables
            obs_noise_cov: Observation noise covariance
            obs_operator: Observation operator type
        """
        n_obs = len(obs_indices)
        grads = np.zeros((self.n_particles, self.n_x))
        
        # Compute observation predictions and Jacobians
        obs_pred = np.zeros((self.n_particles, n_obs))
        jacobians = np.zeros((self.n_particles, n_obs, self.n_x))
        
        for i, particle in enumerate(self.particles):
            # Observation prediction
            if obs_operator == "linear":
                obs_pred[i] = particle[obs_indices]
                jacobians[i, np.arange(n_obs), obs_indices] = 1.0
            elif obs_operator == "abs":
                obs_pred[i] = np.abs(particle[obs_indices])
                jacobians[i, np.arange(n_obs), obs_indices] = np.sign(particle[obs_indices])
            elif obs_operator == "exp":
                obs_pred[i] = np.exp(particle[obs_indices])
                jacobians[i, np.arange(n_obs), obs_indices] = np.exp(particle[obs_indices])
            elif obs_operator == "square":
                obs_pred[i] = particle[obs_indices]**2
                jacobians[i, np.arange(n_obs), obs_indices] = 2.0 * particle[obs_indices]
        
        # Innovation: y - H(x)
        innovation = observation - obs_pred  # (n_particles, n_obs)
        
        # Gradient from likelihood: H^T R^{-1} (y - H(x))
        R_inv = np.linalg.inv(obs_noise_cov)
        likelihood_grad = np.zeros((self.n_particles, self.n_x))
        for i in range(self.n_particles):
            likelihood_grad[i] = jacobians[i].T @ (R_inv @ innovation[i])
        
        # Gradient from prior: -B^{-1} (x - x_b)
        particle_diff = self.particles - self.prior_mean
        prior_grad = np.zeros((self.n_particles, self.n_x))
        for i in range(self.n_particles):
            prior_grad[i] = -np.linalg.solve(self.prior_cov, particle_diff[i])
        
        # Total gradient
        grads = likelihood_grad + prior_grad
        return grads
    
    def localize_covariance(self, B: np.ndarray) -> np.ndarray:
        """Apply Gaussian localization to covariance matrix."""
        B_localized = B.copy()
        n_x = B.shape[0]
        
        for i in range(n_x):
            for j in range(n_x):
                # Distance between grid points (periodic)
                d = min(abs(i - j), n_x - abs(i - j))
                if d > 3 * self.r_in:  # Only keep neighbors within 3*r_in
                    B_localized[i, j] = 0.0
                else:
                    B_localized[i, j] *= np.exp(-d**2 / (2 * self.r_in**2))
        
        return B_localized
    
    def adaptive_step_size(self, flow_strength: float, prev_strength: float, 
                          step_size: float) -> float:
        """Adaptive step size based on flow strength evolution."""
        if prev_strength is None:
            return step_size
        
        min_step, max_step = 1e-6, 1.0
        growth_factor = 1.4
        
        if flow_strength < prev_strength:
            return min(step_size * growth_factor, max_step)
        else:
            return max(step_size / growth_factor, min_step)
    
    def assimilate_observation(self, observation: np.ndarray, obs_indices: np.ndarray,
                             obs_noise_cov: np.ndarray, obs_operator: str = "linear") -> Dict[str, Any]:
        """
        Assimilate single observation using Hu(2021) PFF.
        
        Returns:
            Dictionary with assimilation results
        """
        # Localize prior covariance
        B_localized = self.localize_covariance(self.prior_cov)
        
        # Compute gradients
        grads = self.compute_gradients(observation, obs_indices, obs_noise_cov, obs_operator)
        
        # PFF integration with adaptive step size
        step_size = 0.05
        prev_flow_strength = None
        flow_strengths = []
        step_sizes = []
        
        for step in range(self.max_steps):
            # Compute flow
            if self.kernel_type == "scalar":
                flow = self.scalar_kernel_flow(self.particles, grads, B_localized)
            else:  # diagonal
                flow = self.diagonal_kernel_flow(self.particles, grads, B_localized)
            
            # Flow strength
            flow_strength = np.sqrt(np.mean(np.sum(flow**2, axis=1)))
            
            # Adaptive step size
            if prev_flow_strength is not None:
                step_size = self.adaptive_step_size(flow_strength, prev_flow_strength, step_size)
            
            # Update particles
            self.particles += step_size * flow
            
            # Update gradients (for nonlinear observations)
            if obs_operator in ["abs", "exp", "square"]:
                grads = self.compute_gradients(observation, obs_indices, obs_noise_cov, obs_operator)
            
            # Store diagnostics
            flow_strengths.append(flow_strength)
            step_sizes.append(step_size)
            prev_flow_strength = flow_strength
            
            # Check convergence
            if flow_strength < 1e-6:
                break
        
        # Update prior for next assimilation
        self.prior_mean = np.mean(self.particles, axis=0)
        self.prior_cov = np.cov(self.particles.T)
        
        return {
            'particles': self.particles.copy(),
            'mean': self.prior_mean,
            'cov': self.prior_cov,
            'flow_strengths': flow_strengths,
            'step_sizes': step_sizes,
            'n_steps': len(flow_strengths)
        }
    
    def get_posterior_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get posterior mean and covariance."""
        mean = np.mean(self.particles, axis=0)
        cov = np.cov(self.particles.T)
        return mean, cov
