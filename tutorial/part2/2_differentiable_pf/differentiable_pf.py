"""
Differentiable Particle Filter with Optimal Transport Resampling.

This module implements differentiable particle filters using various
resampling strategies including soft-resampling and OT-Sinkhorn resampling.
"""

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from typing import Tuple, Optional, Dict, Any, List
import time
import matplotlib.pyplot as plt

tfd = tfp.distributions


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    import random
    import os
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def soft_resample_tf(particles: tf.Tensor, log_weights: tf.Tensor, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Soft resampling with uniform mixing.
    
    Args:
        particles: Particles (N, d)
        log_weights: Log weights (N,)
        alpha: Mixing parameter (0 = no mixing, 1 = full mixing)
        
    Returns:
        resampled_particles: Resampled particles (N, d)
        new_log_weights: New log weights (N,)
    """
    N = tf.shape(particles)[0]
    
    # Normalize weights
    log_weights_norm = log_weights - tf.reduce_logsumexp(log_weights, axis=0)
    weights_norm = tf.exp(log_weights_norm)
    
    # Soft weights: mix with uniform distribution
    soft_weights = (1 - alpha) * weights_norm + alpha / tf.cast(N, tf.float32)
    
    # Compute weighted mean
    weighted_mean = tf.matmul(tf.expand_dims(soft_weights, 0), particles)  # (1, d)
    
    # Resample by tiling the weighted mean
    resampled_particles = tf.tile(weighted_mean, [N, 1])  # (N, d)
    
    # Reset weights to uniform
    new_log_weights = tf.fill([N], -tf.math.log(tf.cast(N, tf.float32)))
    
    return resampled_particles, new_log_weights


def sinkhorn_resample_tf(particles: tf.Tensor, log_weights: tf.Tensor, 
                        epsilon: float, n_iterations: int) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Sinkhorn resampling for optimal transport.
    
    Args:
        particles: Particles (N, d)
        log_weights: Log weights (N,)
        epsilon: Regularization parameter
        n_iterations: Number of Sinkhorn iterations
        
    Returns:
        resampled_particles: Resampled particles (N, d)
        new_log_weights: New log weights (N,)
    """
    N = tf.shape(particles)[0]
    
    # Normalize weights
    log_weights_norm = log_weights - tf.reduce_logsumexp(log_weights, axis=0)
    weights_norm = tf.exp(log_weights_norm)
    
    # Compute cost matrix (squared distances)
    particles_expanded = tf.expand_dims(particles, 1)  # (N, 1, d)
    particles_transposed = tf.expand_dims(particles, 0)  # (1, N, d)
    cost_matrix = tf.reduce_sum((particles_expanded - particles_transposed)**2, axis=2)  # (N, N)
    
    # Initialize dual variables
    log_u = tf.zeros([N], dtype=tf.float32)
    log_v = tf.zeros([N], dtype=tf.float32)
    
    # Sinkhorn iterations
    for _ in range(n_iterations):
        # Update u (row constraints)
        log_u = tf.math.log(weights_norm) - tf.reduce_logsumexp(
            -cost_matrix / epsilon + tf.expand_dims(log_v, 0), axis=1
        )
        
        # Update v (column constraints)
        log_v = -tf.math.log(tf.cast(N, tf.float32)) - tf.reduce_logsumexp(
            -cost_matrix / epsilon + tf.expand_dims(log_u, 1), axis=0
        )
    
    # Compute transport plan
    log_transport_plan = -cost_matrix / epsilon + tf.expand_dims(log_u, 1) + tf.expand_dims(log_v, 0)
    transport_plan = tf.exp(log_transport_plan)
    
    # Resample particles
    resampled_particles = tf.matmul(transport_plan, particles)
    
    # Reset weights to uniform
    new_log_weights = tf.fill([N], -tf.math.log(tf.cast(N, tf.float32)))
    
    return resampled_particles, new_log_weights


def gumbel_softmax_resample_tf(particles: tf.Tensor, log_weights: tf.Tensor, 
                              temperature: float) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Gumbel-Softmax resampling for differentiable discrete sampling.
    
    Args:
        particles: Particles (N, d)
        log_weights: Log weights (N,)
        temperature: Gumbel-Softmax temperature
        
    Returns:
        resampled_particles: Resampled particles (N, d)
        new_log_weights: New log weights (N,)
    """
    N = tf.shape(particles)[0]
    
    # Normalize weights
    log_weights_norm = log_weights - tf.reduce_logsumexp(log_weights, axis=0)
    
    # Generate Gumbel noise
    gumbel_noise = -tf.math.log(-tf.math.log(tf.random.uniform([N], dtype=tf.float32)))
    
    # Gumbel-Softmax
    logits = log_weights_norm + gumbel_noise
    soft_weights = tf.nn.softmax(logits / temperature)
    
    # Resample particles
    resampled_particles = tf.matmul(tf.expand_dims(soft_weights, 0), particles)
    resampled_particles = tf.tile(resampled_particles, [N, 1])
    
    # Reset weights to uniform
    new_log_weights = tf.fill([N], -tf.math.log(tf.cast(N, tf.float32)))
    
    return resampled_particles, new_log_weights


class DifferentiableParticleFilter:
    """
    Differentiable Particle Filter implementation.
    
    This implementation supports various differentiable resampling strategies
    including soft-resampling, OT-Sinkhorn, and Gumbel-Softmax.
    """
    
    def __init__(self, model, N: int, resample_method: str = "soft", 
                 alpha: float = 0.1, epsilon: float = 0.1, n_sinkhorn_iter: int = 50,
                 temperature: float = 1.0, resample_threshold: float = 0.5):
        """
        Initialize Differentiable Particle Filter.
        
        Args:
            model: State space model
            N: Number of particles
            resample_method: Resampling method ("soft", "sinkhorn", "gumbel_softmax")
            alpha: Mixing parameter for soft resampling
            epsilon: Regularization for Sinkhorn
            n_sinkhorn_iter: Number of Sinkhorn iterations
            temperature: Temperature for Gumbel-Softmax
            resample_threshold: ESS threshold for resampling
        """
        self.model = model
        self.N = N
        self.resample_method = resample_method
        self.alpha = alpha
        self.epsilon = epsilon
        self.n_sinkhorn_iter = n_sinkhorn_iter
        self.temperature = temperature
        self.resample_threshold = resample_threshold
        
    def compute_ess(self, weights: tf.Tensor) -> tf.Tensor:
        """Compute effective sample size."""
        weights_norm = weights / tf.reduce_sum(weights)
        return 1.0 / tf.reduce_sum(weights_norm**2)
        
    def initialize_particles(self, x0: tf.Tensor, P0: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Initialize particles from prior."""
        particles = tf.random.normal([self.N, tf.shape(x0)[0]], dtype=tf.float32)
        particles = particles * tf.sqrt(tf.linalg.diag_part(P0)) + x0
        weights = tf.ones([self.N], dtype=tf.float32) / tf.cast(self.N, tf.float32)
        return particles, weights
        
    def predict(self, particles: tf.Tensor, weights: tf.Tensor, t: int) -> Tuple[tf.Tensor, tf.Tensor]:
        """Prediction step."""
        # Sample from transition
        new_particles = tf.zeros_like(particles)
        for i in range(self.N):
            new_particles = new_particles + tf.expand_dims(
                self.model.transition(particles[i], t), 0
            )
        new_particles = new_particles / tf.cast(self.N, tf.float32)
        
        return new_particles, weights
        
    def update(self, particles: tf.Tensor, weights: tf.Tensor, 
               observation: tf.Tensor, t: int) -> Tuple[tf.Tensor, tf.Tensor]:
        """Update step."""
        # Compute likelihoods
        log_likelihoods = tf.zeros([self.N], dtype=tf.float32)
        for i in range(self.N):
            if hasattr(self.model, 'observation_likelihood'):
                log_likelihoods = log_likelihoods + tf.expand_dims(
                    self.model.observation_likelihood(particles[i], observation, t), 0
                )
            else:
                # Default likelihood computation
                y_pred = self.model.observation(particles[i], t)
                innovation = observation - y_pred
                R = getattr(self.model, 'R', tf.eye(self.model.n_y, dtype=tf.float32))
                log_likelihood = -0.5 * (tf.matmul(tf.matmul(innovation, tf.linalg.inv(R)), 
                                                 tf.expand_dims(innovation, 1)) + 
                                       tf.math.log(tf.linalg.det(2 * np.pi * R)))
                log_likelihoods = log_likelihoods + tf.expand_dims(log_likelihood, 0)
        
        # Update weights
        log_weights = tf.math.log(weights) + log_likelihoods
        log_weights = log_likelihoods - tf.reduce_max(log_likelihoods)
        weights = tf.exp(log_weights)
        weights = weights / tf.reduce_sum(weights)
        
        return particles, weights
        
    def resample(self, particles: tf.Tensor, weights: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Differentiable resampling step."""
        log_weights = tf.math.log(weights)
        
        if self.resample_method == "soft":
            return soft_resample_tf(particles, log_weights, self.alpha)
        elif self.resample_method == "sinkhorn":
            return sinkhorn_resample_tf(particles, log_weights, self.epsilon, self.n_sinkhorn_iter)
        elif self.resample_method == "gumbel_softmax":
            return gumbel_softmax_resample_tf(particles, log_weights, self.temperature)
        else:
            raise ValueError(f"Unknown resampling method: {self.resample_method}")
        
    def filter_step(self, particles: tf.Tensor, weights: tf.Tensor, 
                   observation: tf.Tensor, transition_fn, observation_fn) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Single filter step.
        
        Args:
            particles: Current particles (N, d)
            weights: Current weights (N,)
            observation: Observation (d_y,)
            transition_fn: Transition function
            observation_fn: Observation function
            
        Returns:
            new_particles: Updated particles (N, d)
            new_weights: Updated weights (N,)
        """
        # Prediction
        new_particles = tf.zeros_like(particles)
        for i in range(self.N):
            new_particles = new_particles + tf.expand_dims(
                transition_fn(particles[i]), 0
            )
        new_particles = new_particles / tf.cast(self.N, tf.float32)
        
        # Update
        log_likelihoods = tf.zeros([self.N], dtype=tf.float32)
        for i in range(self.N):
            log_likelihood = observation_fn(new_particles[i], observation)
            log_likelihoods = log_likelihoods + tf.expand_dims(log_likelihood, 0)
        
        # Update weights
        log_weights = tf.math.log(weights) + log_likelihoods
        log_weights = log_likelihoods - tf.reduce_max(log_likelihoods)
        new_weights = tf.exp(log_weights)
        new_weights = new_weights / tf.reduce_sum(new_weights)
        
        # Resampling
        ess = self.compute_ess(new_weights)
        if ess < self.resample_threshold * self.N:
            new_particles, new_weights = self.resample(new_particles, new_weights)
            
        return new_particles, new_weights
        
    def filter(self, observations: tf.Tensor, x0: tf.Tensor, P0: tf.Tensor,
               transition_fn, observation_fn) -> Dict[str, Any]:
        """
        Run differentiable particle filter on observations.
        
        Args:
            observations: Observations (T, n_y)
            x0: Initial state mean (n_x,)
            P0: Initial state covariance (n_x, n_x)
            transition_fn: Transition function
            observation_fn: Observation function
            
        Returns:
            Dictionary containing filtering results and diagnostics
        """
        T = tf.shape(observations)[0]
        
        # Initialize
        particles, weights = self.initialize_particles(x0, P0)
        
        # Storage
        all_particles = tf.TensorArray(tf.float32, size=T, dynamic_size=False)
        all_weights = tf.TensorArray(tf.float32, size=T, dynamic_size=False)
        ess_values = tf.TensorArray(tf.float32, size=T, dynamic_size=False)
        resample_flags = tf.TensorArray(tf.bool, size=T, dynamic_size=False)
        log_likelihoods = tf.TensorArray(tf.float32, size=T, dynamic_size=False)
        
        start_time = time.time()
        
        for t in range(T):
            # Filter step
            particles, weights = self.filter_step(
                particles, weights, observations[t], transition_fn, observation_fn
            )
            
            # Store results
            all_particles = all_particles.write(t, particles)
            all_weights = all_weights.write(t, weights)
            
            # Compute ESS
            ess = self.compute_ess(weights)
            ess_values = ess_values.write(t, ess)
            
            # Compute log-likelihood
            log_likelihood = tf.reduce_logsumexp(
                tf.math.log(weights) + tf.stack([
                    observation_fn(particles[i], observations[t]) for i in range(self.N)
                ])
            )
            log_likelihoods = log_likelihoods.write(t, log_likelihood)
            
            # Resampling flag
            resample_flag = ess < self.resample_threshold * self.N
            resample_flags = resample_flags.write(t, resample_flag)
            
        end_time = time.time()
        
        # Convert to numpy for analysis
        all_particles = all_particles.stack().numpy()
        all_weights = all_weights.stack().numpy()
        ess_values = ess_values.stack().numpy()
        resample_flags = resample_flags.stack().numpy()
        log_likelihoods = log_likelihoods.stack().numpy()
        
        # Compute state estimates
        state_estimates = np.sum(all_particles * all_weights[:, :, np.newaxis], axis=1)
        
        # Compute state covariances
        state_covariances = np.zeros((T, self.model.n_x, self.model.n_x))
        for t in range(T):
            diff = all_particles[t] - state_estimates[t]
            state_covariances[t] = np.sum(all_weights[t, :, np.newaxis, np.newaxis] * 
                                        np.einsum('ni,nj->nij', diff, diff), axis=0)
        
        return {
            'particles': all_particles,
            'weights': all_weights,
            'state_estimates': state_estimates,
            'state_covariances': state_covariances,
            'ess_values': ess_values,
            'resample_flags': resample_flags,
            'log_likelihoods': log_likelihoods,
            'runtime': end_time - start_time,
            'num_resamples': np.sum(resample_flags)
        }


def compare_dpf_methods(model_name: str, true_states: np.ndarray, observations: np.ndarray,
                       dpf_results: Dict[str, Dict]) -> Dict[str, Any]:
    """
    Compare different DPF methods.
    
    Args:
        model_name: Name of the model
        true_states: True states (T, n_x)
        observations: Observations (T, n_y)
        dpf_results: Dictionary of DPF results for different methods
        
    Returns:
        Performance comparison dictionary
    """
    T = len(true_states)
    
    comparison = {
        'model': model_name,
        'methods': {},
        'metrics': {
            'RMSE': {},
            'MAE': {},
            'LogLikelihood': {},
            'Runtime': {},
            'AvgESS': {},
            'NumResamples': {}
        }
    }
    
    for method_name, results in dpf_results.items():
        # Compute metrics
        rmse = np.sqrt(np.mean((results['state_estimates'] - true_states)**2))
        mae = np.mean(np.abs(results['state_estimates'] - true_states))
        log_likelihood = np.sum(results['log_likelihoods'])
        runtime = results['runtime']
        avg_ess = np.mean(results['ess_values'])
        num_resamples = results['num_resamples']
        
        comparison['methods'][method_name] = {
            'rmse': rmse,
            'mae': mae,
            'log_likelihood': log_likelihood,
            'runtime': runtime,
            'avg_ess': avg_ess,
            'num_resamples': num_resamples
        }
        
        comparison['metrics']['RMSE'][method_name] = rmse
        comparison['metrics']['MAE'][method_name] = mae
        comparison['metrics']['LogLikelihood'][method_name] = log_likelihood
        comparison['metrics']['Runtime'][method_name] = runtime
        comparison['metrics']['AvgESS'][method_name] = avg_ess
        comparison['metrics']['NumResamples'][method_name] = num_resamples
    
    return comparison
