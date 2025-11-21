"""
L96 (Lorenz 96) model implementation for PFF experiments.
Based on Hu(2021) paper specifications.
"""

import numpy as np
from typing import Tuple, Callable, Optional
import matplotlib.pyplot as plt


class L96Model:
    """
    Lorenz 96 model: dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F
    
    Parameters:
    - n_x: number of variables (default 1000)
    - F: forcing parameter (default 8.0)
    - dt: time step (default 0.01)
    """
    
    def __init__(self, n_x: int = 1000, F: float = 8.0, dt: float = 0.01):
        self.n_x = n_x
        self.F = F
        self.dt = dt
        
    def rhs(self, x: np.ndarray) -> np.ndarray:
        """Right-hand side of L96 equations"""
        dx = np.zeros_like(x)
        for i in range(self.n_x):
            dx[i] = ((x[(i+1) % self.n_x] - x[(i-2) % self.n_x]) * 
                    x[(i-1) % self.n_x] - x[i] + self.F)
        return dx
    
    def integrate(self, x0: np.ndarray, n_steps: int) -> np.ndarray:
        """Integrate L96 model for n_steps"""
        x = x0.copy()
        trajectory = [x.copy()]
        
        for _ in range(n_steps):
            # 4th order Runge-Kutta
            k1 = self.rhs(x)
            k2 = self.rhs(x + 0.5 * self.dt * k1)
            k3 = self.rhs(x + 0.5 * self.dt * k2)
            k4 = self.rhs(x + self.dt * k3)
            
            x = x + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            trajectory.append(x.copy())
            
        return np.array(trajectory)


class ObservationOperator:
    """Observation operators for L96 experiments"""
    
    @staticmethod
    def linear(x: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
        """Linear observation: y = Hx + noise"""
        return x[obs_indices]
    
    @staticmethod
    def abs_obs(x: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
        """Absolute value observation: y = |Hx| + noise"""
        return np.abs(x[obs_indices])
    
    @staticmethod
    def exp_obs(x: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
        """Exponential observation: y = exp(Hx) + noise"""
        return np.exp(x[obs_indices])
    
    @staticmethod
    def square_obs(x: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
        """Square observation: y = (Hx)^2 + noise"""
        return x[obs_indices]**2
    
    @staticmethod
    def get_jacobian(obs_type: str, x: np.ndarray, obs_indices: np.ndarray) -> np.ndarray:
        """Get Jacobian matrix H(x) = dH/dx for nonlinear observations"""
        n_obs = len(obs_indices)
        n_x = len(x)
        H = np.zeros((n_obs, n_x))
        
        if obs_type == "linear":
            for i, idx in enumerate(obs_indices):
                H[i, idx] = 1.0
        elif obs_type == "abs":
            for i, idx in enumerate(obs_indices):
                H[i, idx] = np.sign(x[idx])
        elif obs_type == "exp":
            for i, idx in enumerate(obs_indices):
                H[i, idx] = np.exp(x[idx])
        elif obs_type == "square":
            for i, idx in enumerate(obs_indices):
                H[i, idx] = 2.0 * x[idx]
        
        return H


def generate_obs_indices(n_x: int, obs_ratio: float = 0.25) -> np.ndarray:
    """Generate observation indices for L96 (every 4th point for 25% obs)"""
    return np.arange(0, n_x, int(1/obs_ratio))


def localize_covariance(B: np.ndarray, r_in: float = 4.0) -> np.ndarray:
    """
    Apply Gaussian localization to covariance matrix B.
    Localization function: exp(-d^2 / (2 * r_in^2))
    """
    n_x = B.shape[0]
    B_localized = B.copy()
    
    for i in range(n_x):
        for j in range(n_x):
            # Distance between grid points (periodic)
            d = min(abs(i - j), n_x - abs(i - j))
            if d > 3 * r_in:  # Only keep neighbors within 3*r_in
                B_localized[i, j] = 0.0
            else:
                B_localized[i, j] *= np.exp(-d**2 / (2 * r_in**2))
    
    return B_localized


def generate_truth_trajectory(n_x: int = 1000, n_steps: int = 1000, 
                            spinup: int = 1000) -> np.ndarray:
    """Generate truth trajectory for L96 model"""
    model = L96Model(n_x=n_x)
    
    # Initial condition (random)
    np.random.seed(42)
    x0 = np.random.randn(n_x) * 0.1
    
    # Spinup
    x_spinup = model.integrate(x0, spinup)
    x_start = x_spinup[-1]
    
    # Main trajectory
    trajectory = model.integrate(x_start, n_steps)
    return trajectory


def main():
    """Main function for L96 model testing."""
    # Test L96 model
    model = L96Model(n_x=40, F=8.0)
    x0 = np.random.randn(40) * 0.1
    trajectory = model.integrate(x0, 1000)
    
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(trajectory[:, 0], label='x_0')
    plt.plot(trajectory[:, 1], label='x_1')
    plt.plot(trajectory[:, 2], label='x_2')
    plt.legend()
    plt.title('L96 Time Series (n_x=40)')
    
    plt.subplot(2, 1, 2)
    plt.imshow(trajectory.T, aspect='auto', cmap='RdBu_r')
    plt.colorbar()
    plt.title('L96 Spatiotemporal Pattern')
    plt.xlabel('Time')
    plt.ylabel('Grid Point')
    
    plt.tight_layout()
    plt.savefig('/vast/projects/dyer1/lab/user/zihao/SSM_PF/experiments/l96_test.png', dpi=150)
    plt.show()
    
    print("L96 model test completed!")

if __name__ == "__main__":
    main()
