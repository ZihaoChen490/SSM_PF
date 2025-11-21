#!/usr/bin/env python3
"""
Range-Bearing Model Implementation
Standard target tracking model with nonlinear observations
"""

import numpy as np
from typing import Tuple, Dict

def range_bearing_model(T: int = 200, dt: float = 0.1, sensor_pos: Tuple[float, float] = (0.0, 0.0),
                       target_init: Tuple[float, float, float, float] = (15.0, 10.0, 0.5, 0.3),
                       process_noise: float = 0.1, obs_noise: float = 0.05, seed: int = 42) -> Dict:
    """
    Range-Bearing target tracking model with complex trajectory
    
    State: [x, y, vx, vy] - position and velocity
    Observation: [range, bearing] - distance and angle to sensor
    
    Args:
        T: Number of time steps
        dt: Time step
        sensor_pos: Sensor position (x_s, y_s)
        target_init: Initial target state (x0, y0, vx0, vy0)
        process_noise: Process noise standard deviation
        obs_noise: Observation noise standard deviation
        seed: Random seed
        
    Returns:
        results: Dictionary with states, observations, and parameters
    """
    np.random.seed(seed)
    
    # Initialize arrays
    states = np.zeros((T, 4))  # [x, y, vx, vy]
    observations = np.zeros((T, 2))  # [range, bearing]
    
    states[0] = np.array(target_init)
    
    # State transition matrix (constant velocity model)
    F = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]])
    
    # Process noise covariance
    Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                    [0, dt**4/4, 0, dt**3/2],
                                    [dt**3/2, 0, dt**2, 0],
                                    [0, dt**3/2, 0, dt**2]])
    
    # Generate trajectory with complex motion
    for t in range(1, T):
        # Add turning motion to make trajectory more interesting
        if t < T//3:
            # Initial straight motion
            noise = np.random.multivariate_normal(np.zeros(4), Q)
            states[t] = F @ states[t-1] + noise
        elif t < 2*T//3:
            # Turning motion
            turn_force = np.array([0, 0, -0.1 * np.sin(0.1 * t), 0.1 * np.cos(0.1 * t)])
            noise = np.random.multivariate_normal(np.zeros(4), Q)
            states[t] = F @ states[t-1] + turn_force + noise
        else:
            # Final straight motion
            noise = np.random.multivariate_normal(np.zeros(4), Q)
            states[t] = F @ states[t-1] + noise
        
        # Observation model: range and bearing
        x, y, vx, vy = states[t]
        x_s, y_s = sensor_pos
        
        # Range: distance to sensor
        range_true = np.sqrt((x - x_s)**2 + (y - y_s)**2)
        
        # Bearing: angle to sensor (atan2 for correct quadrant)
        bearing_true = np.arctan2(y - y_s, x - x_s)
        
        # Add observation noise
        range_obs = range_true + np.random.normal(0, obs_noise)
        bearing_obs = bearing_true + np.random.normal(0, obs_noise)
        
        observations[t] = [range_obs, bearing_obs]
    
    # Parameters
    params = {
        'T': T,
        'dt': dt,
        'sensor_pos': sensor_pos,
        'target_init': target_init,
        'process_noise': process_noise,
        'obs_noise': obs_noise,
        'seed': seed
    }
    
    return {
        'states': states,
        'observations': observations,
        'params': params
    }