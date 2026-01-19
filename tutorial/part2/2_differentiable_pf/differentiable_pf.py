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

# Type hints for better code clarity
Optional = Optional


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    import random
    import os
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _normalize_log_weights(log_weights: tf.Tensor) -> tf.Tensor:
    return log_weights - tf.reduce_logsumexp(log_weights, axis=0)


def _sample_soft_assignment(logits: tf.Tensor, temperature: float) -> tf.Tensor:
    # Gumbel-Softmax relaxation for differentiable categorical sampling.
    gumbel = -tf.math.log(-tf.math.log(tf.random.uniform(tf.shape(logits))))
    return tf.nn.softmax((logits + gumbel) / temperature, axis=-1)


def soft_resample_tf(particles: tf.Tensor,
                     log_weights: tf.Tensor,
                     alpha: float,
                     temperature: float = 0.5,
                     straight_through: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Soft resampling with uniform mixing (Chen23, PFNet-style).
    
    Algorithm (Chen23):
    1. Mix normalized weights with uniform: W_tilde = λ*W + (1-λ)/N
    2. Sample ancestors ~ Categorical(W_tilde) (discrete multinomial)
    3. Apply weight correction: w_new ∝ W / W_tilde at selected indices
    
    This keeps gradients through the weight correction term, even though
    the multinomial sampling itself is discrete.
    
    Args:
        particles: [N, D] particle positions
        log_weights: [N] unnormalized log weights
        alpha: mixing parameter λ (0=uniform, 1=original weights)
        temperature: for Gumbel-Softmax relaxation (if used)
        straight_through: use straight-through estimator
    
    Returns:
        resampled_particles: [N, D]
        new_log_weights: [N] corrected log weights
    """
    N = tf.shape(particles)[0]
    eps = 1e-12

    # Normalize weights: W = exp(log_weights - logsumexp(log_weights))
    log_weights_norm = _normalize_log_weights(log_weights)
    weights_norm = tf.exp(log_weights_norm)  # [N]
    
    # Mix with uniform: W_tilde = λ*W + (1-λ)/N (Chen23 Eq.)
    uniform = tf.fill([N], 1.0 / tf.cast(N, tf.float32))
    W_tilde = alpha * weights_norm + (1.0 - alpha) * uniform
    W_tilde = W_tilde / tf.reduce_sum(W_tilde)  # Renormalize
    
    # Sample ancestors using multinomial (discrete, but we'll correct weights)
    # For differentiable version, we use Gumbel-Softmax relaxation
    logits = tf.math.log(W_tilde + eps)  # [N]
    
    # Gumbel-Softmax: sample soft assignment matrix
    # Each row i samples from W_tilde to get ancestor for particle i
    logits_tiled = tf.tile(tf.expand_dims(logits, 0), [N, 1])  # [N, N]
    assign = _sample_soft_assignment(logits_tiled, temperature)  # [N, N]
    
    if straight_through:
        # Straight-through: hard in forward, soft in backward
        hard_idx = tf.argmax(assign, axis=-1)  # [N]
        hard = tf.one_hot(hard_idx, depth=N, dtype=assign.dtype)  # [N, N]
        assign = tf.stop_gradient(hard - assign) + assign
    
    # Barycentric projection: resampled = assign @ particles
    resampled_particles = tf.matmul(assign, particles)  # [N, D]
    
    # Weight correction (Chen23): w_new ∝ W / W_tilde at selected ancestors
    # For soft assignment, we take expectation: w_new = sum_j assign_ij * (W_j / W_tilde_j)
    W_ratio = weights_norm / (W_tilde + eps)  # [N]
    # For each resampled particle i, weight = sum_j assign_ij * (W_j / W_tilde_j)
    new_weights = tf.reduce_sum(assign * tf.expand_dims(W_ratio, 0), axis=1)  # [N]
    new_weights = new_weights / (tf.reduce_sum(new_weights) + eps)  # Renormalize
    new_log_weights = tf.math.log(new_weights + eps)
    
    return resampled_particles, new_log_weights


def sinkhorn_resample_tf(particles: tf.Tensor,
                         log_weights: tf.Tensor,
                         epsilon: float,
                         n_iterations: int,
                         max_cost: Optional[float] = None) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Entropy-regularized OT resampling via Sinkhorn algorithm (Corenflos21).
    
    Algorithm (Corenflos21 Algorithm 2 & 3):
    1. Solve entropy-regularized OT: min_P <P,C> + ε*H(P) s.t. P1=a, P^T1=b
       where:
         a = uniform = (1/N, ..., 1/N)  [source: resampled particles]
         b = W (normalized weights)     [target: original weighted particles]
         C_ij = ||x_i - x_j||^2         [cost matrix]
    2. Compute coupling: P = diag(u) * K * diag(v) where K = exp(-C/ε)
    3. Barycentric projection: X_new = N * P @ X (Corenflos21 Algorithm 3)
    
    This is fully differentiable by unrolling Sinkhorn iterations.
    
    Args:
        particles: [N, D] particle positions
        log_weights: [N] unnormalized log weights
        epsilon: regularization strength ε (larger = smoother, faster, more bias)
        n_iterations: number of Sinkhorn iterations
        max_cost: optional clipping for cost matrix (for numerical stability)
    
    Returns:
        resampled_particles: [N, D] barycentrically projected particles
        new_log_weights: [N] uniform log weights (1/N)
    """
    N = tf.shape(particles)[0]
    eps = 1e-12
    dtype = particles.dtype
    
    # Normalize target weights: b = W (target distribution)
    log_weights_norm = _normalize_log_weights(log_weights)
    weights_norm = tf.exp(log_weights_norm)  # [N]
    b = weights_norm / (tf.reduce_sum(weights_norm) + eps)  # [N], ensure sum=1
    
    # Source distribution: a = uniform (1/N, ..., 1/N)
    a = tf.fill([N], 1.0 / tf.cast(N, dtype))  # [N]
    
    # Cost matrix: C_ij = ||x_i - x_j||^2
    # Efficient computation: ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2*x_i·x_j
    x_norm_sq = tf.reduce_sum(particles ** 2, axis=1, keepdims=True)  # [N, 1]
    cost_matrix = x_norm_sq + tf.transpose(x_norm_sq) - 2.0 * tf.matmul(particles, particles, transpose_b=True)  # [N, N]
    cost_matrix = tf.maximum(cost_matrix, 0.0)  # Ensure non-negative
    
    if max_cost is not None:
        cost_matrix = tf.minimum(cost_matrix, max_cost)
    
    # Log-domain Sinkhorn for numerical stability (Corenflos21 Algorithm 2)
    # We solve: P = diag(u) * K * diag(v) where K = exp(-C/ε)
    # Constraints: P @ 1 = a, P^T @ 1 = b
    # In log domain: logP = logu + logK + logv, where logK = -C/ε
    
    epsilon_tf = tf.cast(epsilon, dtype)
    logK = -cost_matrix / (epsilon_tf + eps)  # [N, N]
    
    loga = tf.math.log(a + eps)  # [N]
    logb = tf.math.log(b + eps)  # [N]
    
    # Initialize dual variables
    logu = tf.zeros_like(loga)  # [N]
    logv = tf.zeros_like(logb)  # [N]
    
    # Sinkhorn iterations (alternating updates)
    for _ in range(n_iterations):
        # Update logu: logu = loga - logsumexp(logK + logv, dim=1)
        # This ensures: sum_j exp(logu_i + logK_ij + logv_j) = a_i
        logu = loga - tf.reduce_logsumexp(
            logK + tf.expand_dims(logv, 0), axis=1  # [N, N] -> [N]
        )
        
        # Update logv: logv = logb - logsumexp(logK + logu, dim=0)
        # This ensures: sum_i exp(logu_i + logK_ij + logv_j) = b_j
        logv = logb - tf.reduce_logsumexp(
            logK + tf.expand_dims(logu, 1), axis=0  # [N, N] -> [N]
        )
    
    # Recover coupling matrix: P = exp(logu + logK + logv)
    log_transport = tf.expand_dims(logu, 1) + logK + tf.expand_dims(logv, 0)  # [N, N]
    transport = tf.exp(log_transport)  # [N, N]
    
    # This helps with numerical drift from log-domain computation
    # Note: This normalization can cause gradient issues if transport has extreme values
    row_sums = tf.reduce_sum(transport, axis=1, keepdims=True) + eps  # [N, 1]
    col_sums = tf.reduce_sum(transport, axis=0, keepdims=True) + eps  # [1, N]
    # Normalize rows and columns to exact marginals
    # a / row_sums: [N] / [N, 1] -> [N, 1] via broadcasting
    row_norm = (a / (row_sums + eps))  # [N, 1]
    transport = transport * row_norm  # [N, N] * [N, 1] -> [N, N]
    # b / col_sums: [N] / [1, N] -> [1, N] via broadcasting  
    col_norm = (b / (col_sums + eps))  # [1, N]
    transport = transport * col_norm  # [N, N] * [1, N] -> [N, N]
    
    # Barycentric projection (Corenflos21 Algorithm 3): X_new = N * P @ X
    # The factor N comes from the fact that we're transporting from uniform (1/N) to weighted distribution
    resampled_particles = tf.cast(N, dtype) * tf.matmul(transport, particles)  # [N, D]
    
    # Resampled particles are equally weighted
    new_log_weights = tf.fill([N], -tf.math.log(tf.cast(N, dtype)))
    
    return resampled_particles, new_log_weights


def gumbel_softmax_resample_tf(particles: tf.Tensor,
                               log_weights: tf.Tensor,
                               temperature: float,
                               straight_through: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Gumbel-Softmax resampling for differentiable discrete sampling.
    """
    N = tf.shape(particles)[0]
    log_weights_norm = _normalize_log_weights(log_weights)
    logits = tf.tile(tf.expand_dims(log_weights_norm, 0), [N, 1])
    assign = _sample_soft_assignment(logits, temperature)

    if straight_through:
        hard_idx = tf.argmax(assign, axis=-1)
        hard = tf.one_hot(hard_idx, depth=N, dtype=assign.dtype)
        assign = tf.stop_gradient(hard - assign) + assign

    resampled_particles = tf.matmul(assign, particles)
    new_log_weights = tf.fill([N], -tf.math.log(tf.cast(N, tf.float32)))
    return resampled_particles, new_log_weights


class WeightedAttention(tf.keras.layers.Layer):
    """Weighted multi-head attention with optional log-weight bias on keys."""

    def __init__(self, d_model: int, n_heads: int = 4, name: str = "weighted_attention"):
        super().__init__(name=name)
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.Wq = tf.keras.layers.Dense(d_model, use_bias=False)
        self.Wk = tf.keras.layers.Dense(d_model, use_bias=False)
        self.Wv = tf.keras.layers.Dense(d_model, use_bias=False)
        self.Wo = tf.keras.layers.Dense(d_model, use_bias=False)

    def call(self, q: tf.Tensor, k: tf.Tensor, v: tf.Tensor, w_kv: Optional[tf.Tensor] = None) -> tf.Tensor:
        B = tf.shape(q)[0]
        Nq = tf.shape(q)[1]
        Nk = tf.shape(k)[1]
        q_proj = self.Wq(q)
        k_proj = self.Wk(k)
        v_proj = self.Wv(v)

        qh = tf.reshape(q_proj, [B, Nq, self.n_heads, self.d_head])
        kh = tf.reshape(k_proj, [B, Nk, self.n_heads, self.d_head])
        vh = tf.reshape(v_proj, [B, Nk, self.n_heads, self.d_head])
        qh = tf.transpose(qh, [0, 2, 1, 3])
        kh = tf.transpose(kh, [0, 2, 1, 3])
        vh = tf.transpose(vh, [0, 2, 1, 3])

        scores = tf.matmul(qh, kh, transpose_b=True) / tf.math.sqrt(tf.cast(self.d_head, qh.dtype))
        if w_kv is not None:
            logw = tf.math.log(w_kv + 1e-12)
            logw = tf.reshape(logw, [B, 1, 1, Nk])
            scores = scores + logw
        attn = tf.nn.softmax(scores, axis=-1)
        out = tf.matmul(attn, vh)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [B, Nq, self.d_model])
        return self.Wo(out)


class ParticleTransformerResampler(tf.keras.Model):
    """
    Particle Transformer resampler (untrained skeleton).

    This mirrors the weighted-attention encoder/decoder structure and
    outputs uniformly-weighted resampled particles.
    """

    def __init__(self, d_in: int, d_model: int = 64, n_heads: int = 4, max_particles: int = 512):
        super().__init__(name="particle_transformer_resampler")
        self.d_in = d_in
        self.d_model = d_model
        self.max_particles = max_particles
        self.in_proj = tf.keras.layers.Dense(d_model)
        self.out_proj = tf.keras.layers.Dense(d_in)
        self.enc_attn = WeightedAttention(d_model, n_heads=n_heads, name="enc_attn")
        self.dec_self = WeightedAttention(d_model, n_heads=n_heads, name="dec_self")
        self.dec_cross = WeightedAttention(d_model, n_heads=n_heads, name="dec_cross")
        self.ffn = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(2 * d_model, activation="relu"),
                tf.keras.layers.Dense(d_model),
            ],
            name="ffn",
        )
        self.seed = self.add_weight(
            name="seed",
            shape=(max_particles, d_model),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )

    @staticmethod
    def _scale_to_unit(x: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        xmin = tf.reduce_min(x, axis=1, keepdims=True)
        xmax = tf.reduce_max(x, axis=1, keepdims=True)
        denom = tf.maximum(xmax - xmin, 1e-12)
        x01 = (x - xmin) / denom
        x11 = 2.0 * x01 - 1.0
        return x11, xmin, xmax

    @staticmethod
    def _unscale_from_unit(x11: tf.Tensor, xmin: tf.Tensor, xmax: tf.Tensor) -> tf.Tensor:
        x01 = 0.5 * (x11 + 1.0)
        return x01 * (xmax - xmin) + xmin

    def call(self, particles: tf.Tensor, log_weights: tf.Tensor, training=None) -> tf.Tensor:
        x = tf.expand_dims(particles, 0)
        logw = tf.expand_dims(log_weights, 0)
        w = tf.exp(logw - tf.reduce_logsumexp(logw, axis=1, keepdims=True))

        x_scaled, xmin, xmax = self._scale_to_unit(x)
        h = self.in_proj(x_scaled)
        h = h + self.enc_attn(h, h, h, w_kv=w)
        h = h + self.ffn(h)

        N = tf.shape(x)[1]
        if self.max_particles is not None:
            tf.debugging.assert_less_equal(N, self.max_particles)
        z = self.seed[:N]
        z = tf.expand_dims(z, 0)
        z = z + self.dec_self(z, z, z, w_kv=None)
        z = z + self.dec_cross(z, h, h, w_kv=w)
        z = z + self.ffn(z)

        x_new_scaled = self.out_proj(z)
        x_new = self._unscale_from_unit(x_new_scaled, xmin, xmax)
        return tf.squeeze(x_new, axis=0)


def transformer_resample_tf(
    particles: tf.Tensor,
    log_weights: tf.Tensor,
    model: ParticleTransformerResampler,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Particle transformer resampling with uniform output weights."""
    resampled_particles = model(particles, log_weights)
    N = tf.shape(particles)[0]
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
                 temperature: float = 1.0, resample_threshold: float = 0.5,
                 transformer_model: Optional[ParticleTransformerResampler] = None):
        """
        Initialize Differentiable Particle Filter.
        
        Args:
            model: State space model
            N: Number of particles
            resample_method: Resampling method ("soft", "sinkhorn", "gumbel_softmax", "transformer")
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
        self.transformer_model = transformer_model
        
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
            return sinkhorn_resample_tf(particles, log_weights, self.epsilon, self.n_sinkhorn_iter, max_cost=None)
        elif self.resample_method == "gumbel_softmax":
            return gumbel_softmax_resample_tf(particles, log_weights, self.temperature)
        elif self.resample_method == "transformer":
            if self.transformer_model is None:
                self.transformer_model = ParticleTransformerResampler(
                    d_in=int(particles.shape[1]), max_particles=self.N
                )
            return transformer_resample_tf(particles, log_weights, model=self.transformer_model)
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
