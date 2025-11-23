#!/usr/bin/env python3
"""
SV Doucet(09) Example 4: Stochastic Volatility Model
Implementation following the original paper specifications
"""

import numpy as np
from typing import Tuple, Dict

def doucet09_sv_model(T: int = 500, phi: float = 0.91, sigma: float = 0.5, 
                     beta: float = 0.5, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Doucet(09) Example 4: Stochastic Volatility Model
    
    State equation: h_t = φ*h_{t-1} + σ*η_t,  η_t ~ N(0,1)
    Observation:   y_t = β*exp(h_t/2)*ε_t,   ε_t ~ N(0,1)
    
    This is the exact model from Doucet & Johansen (2009) Example 4
    
    Args:
        T: Number of time steps
        phi: Persistence parameter (0.91 in paper)
        sigma: Volatility of volatility (0.5 in paper)  
        beta: Scale parameter (0.5 in paper)
        seed: Random seed
        
    Returns:
        h_true: True log-volatility states (T,)
        y_obs: Observations (T,)
        params: Model parameters
    """
    np.random.seed(seed)
    
    # Initialize
    h_true = np.zeros(T)
    y_obs = np.zeros(T)
    
    # Initial state (stationary distribution)
    h_true[0] = np.random.normal(0, sigma / np.sqrt(1 - phi**2))
    
    # Generate state and observation sequences
    for t in range(1, T):
        # State equation: h_t = φ*h_{t-1} + σ*η_t
        eta_t = np.random.normal(0, 1)
        h_true[t] = phi * h_true[t-1] + sigma * eta_t
        
        # Observation equation: y_t = β*exp(h_t/2)*ε_t
        epsilon_t = np.random.normal(0, 1)
        y_obs[t] = beta * np.exp(h_true[t] / 2) * epsilon_t
    
    params = {
        'phi': phi,
        'sigma': sigma, 
        'beta': beta,
        'T': T,
        'seed': seed
    }
    
    return h_true, y_obs, params


def simulate_sv_model(T: int = 500, mu: float = 0.0, phi: float = 0.91, 
                      sigma: float = 0.5, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    SV model simulation function compatible with sv_ess_analysis.py
    
    This is a wrapper around doucet09_sv_model that adds the 'mu' parameter
    for compatibility with the particle filter analysis code.
    
    Args:
        T: Number of time steps
        mu: Mean parameter (default 0.0, as Doucet(09) model is centered)
        phi: Persistence parameter (0.91 in paper)
        sigma: Volatility of volatility (0.5 in paper)
        seed: Random seed
        
    Returns:
        h_true: True log-volatility states (T,)
        y_obs: Observations (T,)
        params: Model parameters including 'mu', 'phi', 'sigma'
    """
    # Use doucet09_sv_model with beta=0.5 (default)
    h_true, y_obs, params_doucet = doucet09_sv_model(T=T, phi=phi, sigma=sigma, 
                                                      beta=0.5, seed=seed)
    
    # Add mu parameter for compatibility
    params = {
        'mu': mu,
        'phi': phi,
        'sigma': sigma,
        'beta': params_doucet['beta'],
        'T': T,
        'seed': seed
    }
    
    return h_true, y_obs, params
