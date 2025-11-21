"""
Linear-Gaussian State Space Model (LGSSM) Implementation.

This module implements the Linear-Gaussian State Space Model following
the Doucet(09) standard, separated from the Kalman filter implementation.
"""

import numpy as np
import tensorflow as tf
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class LGSSM:
    """Legacy LGSSM dataclass for compatibility."""
    F: np.ndarray    # State transition matrix (state_dim × state_dim)
    H: np.ndarray    # Observation matrix (obs_dim × state_dim)  
    Q: np.ndarray    # Process noise covariance (state_dim × state_dim)
    R: np.ndarray    # Observation noise covariance (obs_dim × obs_dim)
    mu0: np.ndarray  # Initial state mean (state_dim,)
    P0: np.ndarray   # Initial state covariance (state_dim × state_dim)


class LinearGaussianSSM:
    """
    Linear-Gaussian State Space Model following Doucet(09) standard.
    
    Doucet(09) standard model:
    X₁ ~ N(0, Σ₀)
    Xₙ = AXₙ₋₁ + BVₙ
    Yₙ = CXₙ + DWₙ
    where Vₙ ~ N(0, I_nv), Wₙ ~ N(0, I_nw)
    """
    
    def __init__(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray,
                 x0: np.ndarray, P0: np.ndarray):
        """
        Initialize Doucet(09) LGSSM parameters.
        
        Args:
            A: State transition matrix (n_x, n_x)
            B: Process noise matrix (n_x, n_v) - transforms standard noise Vₙ
            C: Observation matrix (n_y, n_x) 
            D: Observation noise matrix (n_y, n_w) - transforms standard noise Wₙ
            x0: Initial state mean (n_x,)
            P0: Initial state covariance (n_x, n_x)
        """
        self.A = tf.constant(A, dtype=tf.float32)
        self.B = tf.constant(B, dtype=tf.float32)
        self.C = tf.constant(C, dtype=tf.float32)
        self.D = tf.constant(D, dtype=tf.float32)
        self.x0 = tf.constant(x0, dtype=tf.float32)
        self.P0 = tf.constant(P0, dtype=tf.float32)
        
        # Dimensions
        self.n_x = A.shape[0]  # State dimension
        self.n_y = C.shape[0]  # Observation dimension
        self.n_v = B.shape[1]  # Process noise dimension
        self.n_w = D.shape[1]  # Observation noise dimension
        
        # Compute noise covariances following Doucet(09)
        self.Q = tf.matmul(self.B, tf.transpose(self.B))  # Process noise covariance = BB^T
        self.R = tf.matmul(self.D, tf.transpose(self.D))  # Observation noise covariance = DD^T
        
    def generate_data(self, T: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic data from the Doucet(09) LGSSM.
        
        Args:
            T: Number of time steps
            seed: Random seed for reproducibility
            
        Returns:
            states: True states (T, n_x)
            observations: Observations (T, n_y)
        """
        if seed is not None:
            tf.random.set_seed(seed)
            np.random.seed(seed)
            
        states = np.zeros((T, self.n_x))
        observations = np.zeros((T, self.n_y))
        
        # Initial state: X₁ ~ N(0, Σ₀)
        states[0] = np.random.multivariate_normal(self.x0.numpy(), self.P0.numpy())
        
        for t in range(1, T):
            # State transition: Xₙ = AXₙ₋₁ + BVₙ
            # where Vₙ ~ N(0, I_nv)
            v_n = np.random.multivariate_normal(np.zeros(self.n_v), np.eye(self.n_v))
            states[t] = (self.A.numpy() @ states[t-1] + 
                        self.B.numpy() @ v_n)
            
            # Observation: Yₙ = CXₙ + DWₙ
            # where Wₙ ~ N(0, I_nw)
            w_n = np.random.multivariate_normal(np.zeros(self.n_w), np.eye(self.n_w))
            observations[t] = (self.C.numpy() @ states[t] + 
                             self.D.numpy() @ w_n)
            
        return states, observations
    
    def get_noise_covariances(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the effective noise covariances.
        
        Returns:
            Q: Process noise covariance (n_x, n_x) = BB^T
            R: Observation noise covariance (n_y, n_y) = DD^T
        """
        return self.Q.numpy(), self.R.numpy()


def create_example_lgssm(n_x: int = 2, n_y: int = 1, n_v: int = None, n_w: int = None, seed: int = 42) -> LinearGaussianSSM:
    """
    Create example LGSSM following Doucet(09) standard.
    
    Args:
        n_x: State dimension
        n_y: Observation dimension
        n_v: Process noise dimension (default: n_x)
        n_w: Observation noise dimension (default: n_y)
        seed: Random seed
        
    Returns:
        ssm: LinearGaussianSSM instance
    """
    if n_v is None:
        n_v = n_x
    if n_w is None:
        n_w = n_y
        
    np.random.seed(seed)
    
    # State transition matrix (slightly stable)
    A = np.eye(n_x) * 0.9 + 0.1 * np.random.randn(n_x, n_x)
    A = A / (np.linalg.norm(A) + 0.1)  # Ensure stability
    
    # Process noise matrix B (n_x, n_v)
    B = 0.3 * np.random.randn(n_x, n_v)
    
    # Observation matrix C (n_y, n_x)
    C = np.random.randn(n_y, n_x)
    
    # Observation noise matrix D (n_y, n_w)
    D = 0.4 * np.random.randn(n_y, n_w)
    
    # Initial state
    x0 = np.zeros(n_x)
    P0 = np.eye(n_x)
    
    # Create instance
    ssm = LinearGaussianSSM(A, B, C, D, x0, P0)
    
    return ssm
