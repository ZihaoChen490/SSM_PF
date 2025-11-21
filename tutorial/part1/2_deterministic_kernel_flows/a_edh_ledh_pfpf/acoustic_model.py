#!/usr/bin/env python3
"""
Acoustic measurement model implementation
Based on MATLAB files: Acoustic_hfunc.m, Acoustic_dh_dxfunc.m
"""

import numpy as np
from typing import Tuple


class AcousticMeasurementModel:
    """Acoustic measurement model for multi-target tracking."""
    
    def __init__(self, sensors_pos: np.ndarray, amp: float = 10.0, d0: float = 0.1, 
                 inv_pow: float = 1.0, n_target: int = 4):
        """
        Initialize acoustic measurement model.
        
        Args:
            sensors_pos: Sensor positions (n_sensor, 2)
            amp: Amplitude of sound source
            d0: Distance threshold
            inv_pow: Inverse power (rate of decay)
            n_target: Number of targets
        """
        self.sensors_pos = sensors_pos  # (n_sensor, 2)
        self.amp = amp
        self.d0 = d0
        self.inv_pow = inv_pow
        self.n_target = n_target
        self.n_sensor = sensors_pos.shape[0]
        
    def h_func(self, xp: np.ndarray) -> np.ndarray:
        """
        Measurement function: h(x) = sum(Amp / (r^inv_pow + d0))
        Based on Acoustic_hfunc.m
        
        Args:
            xp: State particles (dim, n_particles) where dim = 4 * n_target
            
        Returns:
            y: Measurements (n_sensor, n_particles)
        """
        n_particles = xp.shape[1]
        y = np.zeros((self.n_sensor, n_particles))
        
        # Extract x and y positions for all targets
        xx = xp[0::4, :]  # x positions (n_target, n_particles)
        xy = xp[1::4, :]  # y positions (n_target, n_particles)
        
        for s in range(self.n_sensor):
            sensor_pos = self.sensors_pos[s]  # (2,)
            
            # Calculate distances for all targets and particles
            # xx, xy shape: (n_target, n_particles)
            # sensor_pos shape: (2,)
            
            # Broadcasting: (n_target, n_particles, 2) - (2,) = (n_target, n_particles, 2)
            target_pos = np.stack([xx, xy], axis=2)  # (n_target, n_particles, 2)
            diff = target_pos - sensor_pos  # (n_target, n_particles, 2)
            distances = np.sqrt(np.sum(diff**2, axis=2))  # (n_target, n_particles)
            
            # Calculate measurement: Amp / (r^inv_pow + d0)
            measurements = self.amp / (distances**self.inv_pow + self.d0)
            
            # Sum over all targets
            y[s, :] = np.sum(measurements, axis=0)
            
        return y
    
    def dh_dx_func(self, xp: np.ndarray) -> np.ndarray:
        """
        Derivative of measurement function with respect to state.
        Based on Acoustic_dh_dxfunc.m
        
        Args:
            xp: State particles (dim, n_particles)
            
        Returns:
            dhdx: Derivatives (n_sensor, dim, n_particles)
        """
        n_particles = xp.shape[1]
        dim = xp.shape[0]
        
        # Extract x and y positions
        xx = xp[0::4, :]  # x positions (n_target, n_particles)
        xy = xp[1::4, :]  # y positions (n_target, n_particles)
        
        dhdx = np.zeros((self.n_sensor, dim, n_particles))
        
        for s in range(self.n_sensor):
            sensor_pos = self.sensors_pos[s]  # (2,)
            
            # Calculate distances and derivatives
            target_pos = np.stack([xx, xy], axis=2)  # (n_target, n_particles, 2)
            diff = target_pos - sensor_pos  # (n_target, n_particles, 2)
            distances = np.sqrt(np.sum(diff**2, axis=2))  # (n_target, n_particles)
            
            # Derivative calculation: -Amp * (x-s) / [r * (r+d0)^2]
            for t in range(self.n_target):
                x_idx = t * 4
                y_idx = t * 4 + 1
                
                for p in range(n_particles):
                    r = distances[t, p]
                    if r > 1e-10:  # Avoid division by zero
                        deriv_factor = -self.amp / (r * (r + self.d0)**2)
                        
                        # x derivative
                        dhdx[s, x_idx, p] = deriv_factor * diff[t, p, 0]
                        # y derivative  
                        dhdx[s, y_idx, p] = deriv_factor * diff[t, p, 1]
        
        return dhdx


def test_acoustic_model():
    """Test the acoustic measurement model."""
    print("Testing Acoustic Measurement Model")
    print("=" * 40)
    
    # Create sensor positions (5x5 grid)
    sensors_pos = np.array([[i*10, j*10] for i in range(5) for j in range(5)])
    print(f"Sensor positions shape: {sensors_pos.shape}")
    
    # Create measurement model
    model = AcousticMeasurementModel(sensors_pos)
    
    # Test with single particle
    xp_single = np.array([[12, 6, 0.001, 0.001,  # Target 1
                          32, 32, -0.001, -0.005,  # Target 2
                          20, 13, -0.1, 0.01,      # Target 3
                          15, 35, 0.002, 0.002]]).T  # Target 4
    
    # Test measurement function
    h = model.h_func(xp_single)
    print(f"Measurement function output shape: {h.shape}")
    print(f"Sample measurements: {h[:5, 0]}")
    
    # Test derivative function
    dhdx = model.dh_dx_func(xp_single)
    print(f"Derivative shape: {dhdx.shape}")
    print(f"Sample derivatives: {dhdx[0, :4, 0]}")
    
    print("Acoustic model test completed!")


if __name__ == "__main__":
    test_acoustic_model()
