"""
Neural Acceleration of OT Resampling (Bonus Question 2)

This module implements amortized OT resampling using neural networks to predict
warm-start initialization for Sinkhorn iterations, avoiding full Sinkhorn computation.

Based on:
- Chaudhari(25): Neural OT map learning via pushforward constraints
- Jha(25): Neural operator theory for PDE solution learning
- Corenflos(21): Sinkhorn-based OT resampling for DPF

Core idea:
  - Train a permutation-invariant network to predict Sinkhorn dual variables (logu0, logv0)
  - Use warm-start to run only 3-5 Sinkhorn iterations instead of 50-100
  - Distill from teacher (full Sinkhorn) to student (warm-start + few iters)
"""

import numpy as np
import tensorflow as tf
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


def log_normalize_tf(logw: tf.Tensor, axis: int = -1, eps: float = 1e-12) -> Tuple[tf.Tensor, tf.Tensor]:
    """Normalize log weights."""
    logZ = tf.reduce_logsumexp(logw, axis=axis, keepdims=True)
    logW = logw - logZ
    W = tf.exp(logW)
    W = W / (tf.reduce_sum(W, axis=axis, keepdims=True) + eps)
    return logW, W


def pairwise_sqeuclidean_tf(X: tf.Tensor) -> tf.Tensor:
    """Compute pairwise squared Euclidean distances.
    
    Args:
        X: [B, N, D] particle positions
    
    Returns:
        C: [B, N, N] cost matrix
    """
    x2 = tf.reduce_sum(X ** 2, axis=-1, keepdims=True)  # [B, N, 1]
    C = x2 + tf.transpose(x2, [0, 2, 1]) - 2.0 * tf.matmul(X, X, transpose_b=True)
    return tf.maximum(C, 0.0)


def sinkhorn_log_domain_tf(
    logK: tf.Tensor,  # [B, N, N]
    loga: tf.Tensor,  # [B, N]
    logb: tf.Tensor,  # [B, N]
    n_iters: int,
    logu0: Optional[tf.Tensor] = None,
    logv0: Optional[tf.Tensor] = None,
    eps: float = 1e-12,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Log-domain Sinkhorn algorithm with optional warm-start.
    
    Returns:
        logu: [B, N] dual variable
        logv: [B, N] dual variable
        logP: [B, N, N] log coupling matrix
    """
    logu = tf.zeros_like(loga) if logu0 is None else logu0
    logv = tf.zeros_like(logb) if logv0 is None else logv0
    
    for _ in range(n_iters):
        # Update logu: logu = loga - logsumexp(logK + logv, dim=1)
        logu = loga - tf.reduce_logsumexp(
            logK + tf.expand_dims(logv, 1), axis=2
        )
        # Update logv: logv = logb - logsumexp(logK + logu, dim=0)
        logv = logb - tf.reduce_logsumexp(
            logK + tf.expand_dims(logu, 2), axis=1
        )
    
    # Recover coupling: logP = logu + logK + logv
    logP = tf.expand_dims(logu, 2) + logK + tf.expand_dims(logv, 1)
    return logu, logv, logP


def make_ot_problem_tf(
    X: tf.Tensor,         # [B, N, D]
    logw: tf.Tensor,      # [B, N]
    epsilon: float,
    max_cost: Optional[float] = None,
    eps: float = 1e-12,
) -> Dict[str, tf.Tensor]:
    """
    Build OT problem ingredients for resampling.
    
    Returns:
        Dictionary with a, b, C, logK, loga, logb
    """
    B = tf.shape(X)[0]
    N = tf.shape(X)[1]
    dtype = X.dtype
    
    # Normalize weights: b = W (target distribution)
    _, W = log_normalize_tf(logw, axis=-1, eps=eps)
    b = W / (tf.reduce_sum(W, axis=-1, keepdims=True) + eps)
    
    # Source distribution: a = uniform
    a = tf.fill([B, N], 1.0 / tf.cast(N, dtype))
    
    # Cost matrix: C_ij = ||x_i - x_j||^2
    C = pairwise_sqeuclidean_tf(X)
    if max_cost is not None:
        C = tf.minimum(C, max_cost)
    
    # Log kernel: logK = -C / epsilon
    epsilon_tf = tf.cast(epsilon, dtype)
    logK = -C / (epsilon_tf + eps)
    
    loga = tf.math.log(a + eps)
    logb = tf.math.log(b + eps)
    
    return {
        "a": a,
        "b": b,
        "C": C,
        "logK": logK,
        "loga": loga,
        "logb": logb,
    }


def barycentric_resample_tf(X: tf.Tensor, P: tf.Tensor) -> tf.Tensor:
    """
    Barycentric projection: X_new = N * P @ X
    
    Args:
        X: [B, N, D] particles
        P: [B, N, N] transport coupling
    
    Returns:
        X_new: [B, N, D] resampled particles
    """
    B = tf.shape(X)[0]
    N = tf.shape(X)[1]
    dtype = X.dtype
    return tf.cast(N, dtype) * tf.matmul(P, X)


class DeepSetsWarmStart(tf.keras.Model):
    """
    Permutation-invariant network to predict Sinkhorn warm-start (logu0, logv0).
    
    Architecture: DeepSets (permutation-invariant set network)
    - Input: particles X [B,N,D], weights w [B,N], optional context ctx [B,C]
    - Output: logu0 [B,N], logv0 [B,N]
    """
    
    def __init__(self, D: int, hidden: int = 128, ctx_dim: int = 0, name="deep_sets_warm_start"):
        super().__init__(name=name)
        self.ctx_dim = ctx_dim
        
        in_dim = D + 1 + (ctx_dim if ctx_dim > 0 else 0)
        
        # Feature extraction per particle
        self.phi = tf.keras.Sequential([
            tf.keras.layers.Dense(hidden, activation='relu'),
            tf.keras.layers.Dense(hidden, activation='relu'),
        ], name="phi")
        
        # Global aggregation
        self.rho = tf.keras.Sequential([
            tf.keras.layers.Dense(hidden, activation='relu'),
            tf.keras.layers.Dense(hidden, activation='relu'),
        ], name="rho")
        
        # Per-particle output heads
        self.head_u = tf.keras.Sequential([
            tf.keras.layers.Dense(hidden, activation='relu'),
            tf.keras.layers.Dense(1),
        ], name="head_u")
        
        self.head_v = tf.keras.Sequential([
            tf.keras.layers.Dense(hidden, activation='relu'),
            tf.keras.layers.Dense(1),
        ], name="head_v")
    
    def call(self, X: tf.Tensor, w: tf.Tensor, ctx: Optional[tf.Tensor] = None, training=None):
        """
        Args:
            X: [B, N, D] particles
            w: [B, N] normalized weights
            ctx: [B, C] optional context (model params, observations, etc.)
        
        Returns:
            logu0: [B, N], logv0: [B, N]
        """
        B = tf.shape(X)[0]
        N = tf.shape(X)[1]
        w = tf.expand_dims(w, -1)  # [B, N, 1]
        
        if self.ctx_dim > 0:
            assert ctx is not None
            ctx_tiled = tf.expand_dims(ctx, 1)  # [B, 1, C]
            ctx_tiled = tf.tile(ctx_tiled, [1, N, 1])  # [B, N, C]
            feats = tf.concat([X, w, ctx_tiled], axis=-1)
        else:
            feats = tf.concat([X, w], axis=-1)
        
        # Per-particle features
        h = self.phi(feats, training=training)  # [B, N, H]
        
        # Global aggregation (mean pooling)
        g = tf.reduce_mean(h, axis=1)  # [B, H]
        g = self.rho(g, training=training)  # [B, H]
        g = tf.expand_dims(g, 1)  # [B, 1, H]
        g = tf.tile(g, [1, N, 1])  # [B, N, H]
        
        # Concatenate local and global features
        z = tf.concat([h, g], axis=-1)  # [B, N, 2H]
        
        # Predict dual variables
        logu0 = tf.squeeze(self.head_u(z, training=training), axis=-1)  # [B, N]
        logv0 = tf.squeeze(self.head_v(z, training=training), axis=-1)  # [B, N]
        
        return logu0, logv0


class AmortizedOTResampler(tf.keras.Model):
    """
    Neural-accelerated OT resampling using warm-start prediction.
    
    Workflow:
      1. Network predicts warm-start (logu0, logv0) from (X, w, ctx)
      2. Run K Sinkhorn iterations (small K, e.g., 3-5)
      3. Output barycentric resampling: X_new = N * P @ X
    """
    
    def __init__(
        self,
        D: int,
        ctx_dim: int = 0,
        hidden: int = 128,
        sinkhorn_iters_student: int = 5,
        epsilon: float = 0.05,
        max_cost: Optional[float] = 50.0,
        eps: float = 1e-12,
        name="amortized_ot_resampler",
    ):
        super().__init__(name=name)
        self.net = DeepSetsWarmStart(D=D, hidden=hidden, ctx_dim=ctx_dim)
        self.K = sinkhorn_iters_student
        self.epsilon = epsilon
        self.max_cost = max_cost
        self.eps = eps
    
    def call(self, X: tf.Tensor, logw: tf.Tensor, ctx: Optional[tf.Tensor] = None, training=None):
        """
        Args:
            X: [B, N, D] particles
            logw: [B, N] unnormalized log weights
            ctx: [B, C] optional context
        
        Returns:
            Dictionary with X_new, P, logu, logv
        """
        # Build OT problem
        prob = make_ot_problem_tf(X, logw, epsilon=self.epsilon, max_cost=self.max_cost, eps=self.eps)
        a, b, logK, loga, logb = prob["a"], prob["b"], prob["logK"], prob["loga"], prob["logb"]
        
        # Predict warm-start
        logu0, logv0 = self.net(X, b, ctx=ctx, training=training)
        
        # Run few Sinkhorn iterations
        logu, logv, logP = sinkhorn_log_domain_tf(
            logK, loga, logb, n_iters=self.K, logu0=logu0, logv0=logv0, eps=self.eps
        )
        P = tf.exp(logP)
        P = tf.maximum(P, self.eps)
        
        # Optional: mild normalization for numerical stability
        row_sums = tf.reduce_sum(P, axis=2, keepdims=True) + self.eps  # [B, N, 1]
        a_expanded = tf.expand_dims(a, 2)  # [B, N, 1]
        P = P * (a_expanded / row_sums)
        
        # Barycentric projection
        X_new = barycentric_resample_tf(X, P)
        
        return {
            "X_new": X_new,
            "P": P,
            "logu": logu,
            "logv": logv,
        }


@tf.function
def compute_monge_ampere_loss(
    m_grad_net: tf.keras.Model,
    x: tf.Tensor,
    log_p_x: tf.Tensor,
    log_q_func,
    eps: float = 1e-6,
) -> tf.Tensor:
    """
    Monge-Ampere loss for GradNet OT.

    Args:
        m_grad_net: network mapping x -> T(x)
        x: [B, D] samples from source distribution
        log_p_x: [B] log-density of source at x
        log_q_func: callable mapping y -> log q(y)
        eps: jitter for numerical stability
    """
    dim = tf.shape(x)[1]
    with tf.GradientTape(persistent=True) as outer_tape:
        outer_tape.watch(x)
        with tf.GradientTape() as inner_tape:
            inner_tape.watch(x)
            y = m_grad_net(x)
        jac = inner_tape.batch_jacobian(y, x)

    eye = tf.eye(dim, dtype=x.dtype)
    log_det_j = tf.linalg.logdet(jac + eps * eye)
    log_q_y = log_q_func(y)
    loss = tf.reduce_mean(tf.square(log_det_j - (log_p_x - log_q_y)))
    return loss


class GradNetOTResampler(tf.keras.Model):
    """
    mGradNet-style OT map with PSD Jacobian structure.
    T(x) = W * sigma(W^T x + b) + A x, where A = L L^T (PSD).
    """

    def __init__(self, D: int, hidden: int = 128, name="gradnet_ot_resampler"):
        super().__init__(name=name)
        self.D = D
        self.hidden = hidden
        self.W = self.add_weight(
            name="W",
            shape=(D, hidden),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="b",
            shape=(hidden,),
            initializer="zeros",
            trainable=True,
        )
        self.L = self.add_weight(
            name="L",
            shape=(D, D),
            initializer="identity",
            trainable=True,
        )
        self.activation = tf.nn.softplus

    def call(self, x: tf.Tensor, training=None) -> tf.Tensor:
        # A = L L^T ensures PSD
        A = tf.matmul(self.L, self.L, transpose_b=True)
        linear_part = tf.matmul(x, A)
        nonlinear = self.activation(tf.matmul(x, self.W) + self.b)
        nonlinear_part = tf.matmul(nonlinear, self.W, transpose_b=True)
        return linear_part + nonlinear_part

    def monge_ampere_loss(
        self,
        x: tf.Tensor,
        log_p_x: tf.Tensor,
        log_q_func,
        eps: float = 1e-6,
    ) -> tf.Tensor:
        return compute_monge_ampere_loss(self, x, log_p_x, log_q_func, eps=eps)


@tf.function
def teacher_sinkhorn_resample_tf(
    X: tf.Tensor,
    logw: tf.Tensor,
    epsilon: float,
    sinkhorn_iters_teacher: int = 80,
    max_cost: Optional[float] = 50.0,
    eps: float = 1e-12,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Full Sinkhorn (teacher) for distillation.
    
    Returns:
        X_teacher: [B, N, D] resampled particles
        P_teacher: [B, N, N] transport coupling
    """
    prob = make_ot_problem_tf(X, logw, epsilon=epsilon, max_cost=max_cost, eps=eps)
    logu, logv, logP = sinkhorn_log_domain_tf(
        prob["logK"], prob["loga"], prob["logb"], 
        n_iters=sinkhorn_iters_teacher, eps=eps
    )
    P = tf.exp(logP)
    P = tf.maximum(P, eps)
    
    # Normalize to exact marginals
    row_sums = tf.reduce_sum(P, axis=2, keepdims=True) + eps  # [B, N, 1]
    col_sums = tf.reduce_sum(P, axis=1, keepdims=True) + eps  # [B, 1, N]
    a = tf.expand_dims(prob["a"], 2)  # [B, N, 1]
    b = tf.expand_dims(prob["b"], 1)  # [B, 1, N]
    P = P * (a / row_sums)  # [B, N, N] * [B, N, 1]
    P = P * (b / col_sums)  # [B, N, N] * [B, 1, N]
    
    X_new = barycentric_resample_tf(X, P)
    return X_new, P


def marginal_errors_tf(P: tf.Tensor, a: tf.Tensor, b: tf.Tensor, eps: float = 1e-12) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Compute marginal constraint violations.
    
    Returns:
        row_err: [B] ||P @ 1 - a||_1
        col_err: [B] ||P^T @ 1 - b||_1
    """
    row = tf.reduce_sum(P, axis=2)  # [B, N]
    col = tf.reduce_sum(P, axis=1)  # [B, N]
    row_err = tf.reduce_sum(tf.abs(row - a), axis=1)
    col_err = tf.reduce_sum(tf.abs(col - b), axis=1)
    return row_err, col_err


def coupling_entropy_tf(P: tf.Tensor, eps: float = 1e-12) -> tf.Tensor:
    """Compute entropy of coupling matrix."""
    return -tf.reduce_sum(P * tf.math.log(P + eps), axis=[1, 2])
