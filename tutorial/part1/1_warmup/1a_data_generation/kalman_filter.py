"""
Kalman Filter Implementation.

This module implements the Kalman filter for multidimensional linear-Gaussian SSMs
without using tfp.distributions.LinearGaussianStateSpaceModel, following the
requirements for classical filtering methods.
"""

import numpy as np
import tensorflow as tf
from typing import Tuple, Optional, Dict, Any, Sequence
import time
import matplotlib.pyplot as plt
import os
import random
from dataclasses import dataclass

# Import LGSSM from a_data_generation module
from lgssm import LinearGaussianSSM, create_example_lgssm




class KalmanFilter:
    """
    Kalman Filter implementation with Joseph stabilized covariance updates.
    """
    
    def __init__(self, ssm: LinearGaussianSSM, use_joseph: bool = True):
        """
        Initialize Kalman Filter using Doucet(09) LGSSM.
        
        Args:
            ssm: LinearGaussianSSM instance following Doucet(09) standard
            use_joseph: Whether to use Joseph stabilized covariance updates
        """
        self.ssm = ssm
        self.A = ssm.A
        self.C = ssm.C  # Observation matrix (was H)
        self.Q = ssm.Q  # Process noise covariance = BB^T
        self.R = ssm.R  # Observation noise covariance = DD^T
        self.x0 = ssm.x0
        self.P0 = ssm.P0
        self.use_joseph = use_joseph
        
        # Dimensions
        self.n_x = ssm.n_x
        self.n_y = ssm.n_y
        
    def predict(self, x: tf.Tensor, P: tf.Tensor, u: Optional[tf.Tensor] = None) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Prediction step of Kalman filter.
        
        Args:
            x: Current state estimate (n_x,)
            P: Current state covariance (n_x, n_x)
            u: Control input (n_u,) or None
            
        Returns:
            x_pred: Predicted state (n_x,)
            P_pred: Predicted covariance (n_x, n_x)
        """
        # State prediction
        if u is not None:
            x_pred = tf.matmul(self.A, tf.expand_dims(x, 1)) + tf.matmul(self.B, tf.expand_dims(u, 1))
            x_pred = tf.squeeze(x_pred, 1)
        else:
            x_pred = tf.matmul(self.A, tf.expand_dims(x, 1))
            x_pred = tf.squeeze(x_pred, 1)
            
        # Covariance prediction
        P_pred = tf.matmul(tf.matmul(self.A, P), tf.transpose(self.A)) + self.Q
        
        return x_pred, P_pred
    
    def update(self, x_pred: tf.Tensor, P_pred: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Update step of Kalman filter.
        
        Args:
            x_pred: Predicted state (n_x,)
            P_pred: Predicted covariance (n_x, n_x)
            y: Observation (n_y,)
            
        Returns:
            x_upd: Updated state (n_x,)
            P_upd: Updated covariance (n_x, n_x)
        """
        # Innovation
        y_pred = tf.matmul(self.C, tf.expand_dims(x_pred, 1))
        y_pred = tf.squeeze(y_pred, 1)
        innovation = y - y_pred
        
        # Innovation covariance
        S = tf.matmul(tf.matmul(self.C, P_pred), tf.transpose(self.C)) + self.R
        
        # Kalman gain
        K = tf.matmul(tf.matmul(P_pred, tf.transpose(self.C)), tf.linalg.inv(S))
        
        # State update
        x_upd = x_pred + tf.squeeze(tf.matmul(K, tf.expand_dims(innovation, 1)), 1)
        
        # Covariance update
        if self.use_joseph:
            # Joseph stabilized form
            I = tf.eye(self.n_x, dtype=tf.float32)
            P_upd = (tf.matmul(tf.matmul(I - tf.matmul(K, self.C), P_pred), tf.transpose(I - tf.matmul(K, self.C))) + 
                    tf.matmul(tf.matmul(K, self.R), tf.transpose(K)))
        else:
            # Naive form
            I = tf.eye(self.n_x, dtype=tf.float32)
            P_upd = tf.matmul(I - tf.matmul(K, self.C), P_pred)
            
        return x_upd, P_upd
    
    def filter(self, observations: np.ndarray, control_inputs: Optional[np.ndarray] = None) -> dict:
        """
        Run Kalman filter on observations.
        
        Args:
            observations: Observations (T, n_y)
            control_inputs: Control inputs (T, n_u) or None
            
        Returns:
            Dictionary containing filtering results
        """
        T = observations.shape[0]
        
        # Initialize
        x = self.x0
        P = self.P0
        
        # Storage
        states = np.zeros((T, self.n_x))
        covariances = np.zeros((T, self.n_x, self.n_x))
        innovations = np.zeros((T, self.n_y))
        innovation_covs = np.zeros((T, self.n_y, self.n_y))
        kalman_gains = np.zeros((T, self.n_x, self.n_y))
        log_likelihoods = np.zeros(T)
        
        start_time = time.time()
        
        for t in range(T):
            # Prediction
            u_t = tf.constant(control_inputs[t], dtype=tf.float32) if control_inputs is not None else None
            x_pred, P_pred = self.predict(x, P, u_t)
            
            # Update
            y_t = tf.constant(observations[t], dtype=tf.float32)
            x, P = self.update(x_pred, P_pred, y_t)
            
            # Store results
            states[t] = x.numpy()
            covariances[t] = P.numpy()
            
            # Innovation and likelihood
            y_pred = tf.matmul(self.C, tf.expand_dims(x_pred, 1))
            y_pred = tf.squeeze(y_pred, 1)
            innovation = y_t - y_pred
            S = tf.matmul(tf.matmul(self.C, P_pred), tf.transpose(self.C)) + self.R
            
            innovations[t] = innovation.numpy()
            innovation_covs[t] = S.numpy()
            
            # Kalman gain
            K = tf.matmul(tf.matmul(P_pred, tf.transpose(self.C)), tf.linalg.inv(S))
            kalman_gains[t] = K.numpy()
            
            # Log-likelihood
            log_likelihood = -0.5 * (tf.linalg.logdet(2 * np.pi * S) + 
                                    tf.matmul(tf.matmul(tf.expand_dims(innovation, 0), tf.linalg.inv(S)), tf.expand_dims(innovation, 1)))
            log_likelihoods[t] = log_likelihood.numpy()
            
        end_time = time.time()
        
        return {
            'states': states,
            'covariances': covariances,
            'innovations': innovations,
            'innovation_covs': innovation_covs,
            'kalman_gains': kalman_gains,
            'log_likelihoods': log_likelihoods,
            'runtime': end_time - start_time
        }
    
    def compute_condition_number(self, P: tf.Tensor) -> tf.Tensor:
        """
        Compute condition number of covariance matrix.
        
        Args:
            P: Covariance matrix (n_x, n_x)
            
        Returns:
            Condition number
        """
        eigenvals = tf.linalg.eigvals(P)
        eigenvals_real = tf.math.real(eigenvals)
        return tf.reduce_max(eigenvals_real) / tf.reduce_min(eigenvals_real)




# ==================== Utility Functions ====================

def set_seed(seed: int) -> None:
    """Set random seed"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def logsumexp(a: np.ndarray, axis: int = None) -> np.ndarray:
    """Numerically stable logsumexp"""
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if axis is None:
        return res.squeeze()
    return res


def save_ess_curve(path: str, ess_values: Sequence[float]) -> None:
    """Save ESS curve"""
    plt.figure(figsize=(6, 3))
    plt.plot(np.arange(len(ess_values)), ess_values, marker="o", lw=1)
    plt.xlabel("time")
    plt.ylabel("ESS")
    plt.title("Effective Sample Size over time")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_nis_curve(path: str, nis: np.ndarray, obs_dim: int) -> None:
    """Save NIS curve"""
    plt.figure(figsize=(8, 4))
    plt.plot(nis, 'b-', lw=1, label='NIS')
    plt.axhline(y=obs_dim, color='r', linestyle='--', label=f'Expected ({obs_dim})')
    plt.xlabel("time")
    plt.ylabel("NIS")
    plt.title("Normalized Innovation Squared")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_coverage_bar(path: str, coverage_rate: float) -> None:
    """Save coverage bar chart"""
    plt.figure(figsize=(6, 4))
    bars = plt.bar(['Coverage Rate'], [coverage_rate], color='skyblue', alpha=0.7)
    plt.axhline(y=0.95, color='r', linestyle='--', label='Target (95%)')
    plt.ylabel("Coverage Rate")
    plt.title("Confidence Coverage Rate")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()



def create_example_lgssm_with_kf(n_x: int = 2, n_y: int = 1, n_v: int = None, n_w: int = None, seed: int = 42) -> Tuple[LinearGaussianSSM, 'KalmanFilter']:
    """
    Create example LGSSM with Kalman Filter following Doucet(09) standard.
    
    Args:
        n_x: State dimension
        n_y: Observation dimension
        n_v: Process noise dimension (default: n_x)
        n_w: Observation noise dimension (default: n_y)
        seed: Random seed
        
    Returns:
        ssm: LinearGaussianSSM instance
        kf: KalmanFilter instance
    """
    # Create LGSSM
    ssm = create_example_lgssm(n_x, n_y, n_v, n_w, seed)
    
    # Create Kalman Filter
    kf = KalmanFilter(ssm, use_joseph=True)
    
    return ssm, kf
