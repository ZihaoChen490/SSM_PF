"""
EDH, LEDH, and Kernel PFF Comparison Analysis (Compact Version)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve
from numpy.linalg import norm, cond
import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'a_edh_ledh_pfpf'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'b_kernel_pff'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '1_warmup', '2a_nonlinear_ssm'))

from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model
from pff_kernels import scalar_kernel_flow, diagonal_kernel_flow


def create_sv_ssm_from_model(phi=0.91, sigma=0.5, beta=0.5, n_assets=5, seed=42):
    """
    Create multi-dimensional Stochastic Volatility model (multi-asset volatility).
    Increased complexity: n_assets-dimensional state space.
    """
    _, _, sv_params = doucet09_sv_model(T=1, phi=phi, sigma=sigma, beta=beta, seed=seed)
    class SSMObject: pass
    ssm = SSMObject()
    ssm.phi, ssm.sigma, ssm.beta = sv_params['phi'], sv_params['sigma'], sv_params['beta']
    ssm.n_assets = n_assets
    ssm.dim_x, ssm.dim_y = n_assets, n_assets
    
    # Multi-dimensional transition: each asset has correlated volatility
    # Transition matrix with coupling between assets
    phi_matrix = np.eye(n_assets) * phi
    # Add weak coupling between adjacent assets
    for i in range(n_assets - 1):
        phi_matrix[i, i+1] = 0.05
        phi_matrix[i+1, i] = 0.05
    
    # Process noise covariance with correlation
    Q_base = sigma**2 * np.eye(n_assets)
    Q_corr = 0.1 * sigma**2 * (np.ones((n_assets, n_assets)) - np.eye(n_assets))
    ssm.Q = Q_base + Q_corr
    
    # Observation noise covariance
    ssm.R = 0.01 * np.eye(n_assets)
    
    # Transition model: correlated volatility evolution
    ssm.transition_model = lambda x: phi_matrix @ x
    
    # Observation model: each asset has its own volatility observation
    ssm.observation_model = lambda x: np.array([beta * np.exp(x[i] / 2) for i in range(n_assets)])
    
    # Transition Jacobian
    ssm.transition_jacobian = lambda x: phi_matrix.copy()
    
    # Observation Jacobian: diagonal with exponential terms
    def obs_jac(x):
        H = np.zeros((n_assets, n_assets))
        for i in range(n_assets):
            H[i, i] = beta * 0.5 * np.exp(x[i] / 2)
        return H
    ssm.observation_jacobian = obs_jac
    
    return ssm


def create_rb_ssm_from_model(dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05, include_acceleration=True, seed=42):
    """
    Create Range-Bearing tracking model with increased complexity.
    If include_acceleration=True: 6D state (x, y, vx, vy, ax, ay) - constant acceleration model
    If include_acceleration=False: 4D state (x, y, vx, vy) - constant velocity model
    """
    rb_results = range_bearing_model(T=1, dt=dt, sensor_pos=sensor_pos, process_noise=process_noise, obs_noise=obs_noise, seed=seed)
    params = rb_results['params']
    class SSMObject: pass
    ssm = SSMObject()
    ssm.dt, ssm.sensor_pos, ssm.process_noise, ssm.obs_noise = params['dt'], np.array(params['sensor_pos']), params['process_noise'], params['obs_noise']
    ssm.include_acceleration = include_acceleration
    
    if include_acceleration:
        # 6D state: [x, y, vx, vy, ax, ay] - constant acceleration model
        ssm.dim_x, ssm.dim_y = 6, 2
        
        # Transition matrix for constant acceleration model
        ssm.F = np.array([
            [1, 0, dt, 0, dt**2/2, 0],
            [0, 1, 0, dt, 0, dt**2/2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        
        # Process noise covariance for constant acceleration model
        q = process_noise**2
        ssm.Q = q * np.array([
            [dt**6/36, 0, dt**5/12, 0, dt**4/6, 0],
            [0, dt**6/36, 0, dt**5/12, 0, dt**4/6],
            [dt**5/12, 0, dt**4/4, 0, dt**3/2, 0],
            [0, dt**5/12, 0, dt**4/4, 0, dt**3/2],
            [dt**4/6, 0, dt**3/2, 0, dt**2, 0],
            [0, dt**4/6, 0, dt**3/2, 0, dt**2]
        ])
    else:
        # 4D state: [x, y, vx, vy] - constant velocity model (original)
        ssm.dim_x, ssm.dim_y = 4, 2
        ssm.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        ssm.Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0], [0, dt**4/4, 0, dt**3/2], [dt**3/2, 0, dt**2, 0], [0, dt**3/2, 0, dt**2]])
    
    ssm.R = np.eye(2) * obs_noise**2
    F, sensor_pos_arr = ssm.F, ssm.sensor_pos
    
    ssm.transition_model = lambda x: F @ x
    ssm.observation_model = lambda x: np.array([np.sqrt((x[0]-sensor_pos_arr[0])**2 + (x[1]-sensor_pos_arr[1])**2), np.arctan2(x[1]-sensor_pos_arr[1], x[0]-sensor_pos_arr[0])])
    ssm.transition_jacobian = lambda x: F.copy()
    
    def obs_jac(x):
        dx, dy = x[0]-sensor_pos_arr[0], x[1]-sensor_pos_arr[1]
        r_sq = max(dx**2 + dy**2, 1e-20)
        H = np.zeros((2, ssm.dim_x))
        H[0, 0], H[0, 1] = dx/np.sqrt(r_sq), dy/np.sqrt(r_sq)
        H[1, 0], H[1, 1] = -dy/r_sq, dx/r_sq
        # Velocity and acceleration don't directly affect range/bearing measurements
        return H
    ssm.observation_jacobian = obs_jac
    
    return ssm


class SSMMeasurementModelAdapter:
    def __init__(self, ssm): self.ssm = ssm
    def h_func(self, x):
        if x.ndim == 1: x = x.reshape(-1, 1)
        return np.column_stack([self.ssm.observation_model(x[:, p]) for p in range(x.shape[1])]).T
    def dh_dx_func(self, x):
        if x.ndim == 1: x = x.reshape(-1, 1)
        return np.array([self.ssm.observation_jacobian(x[:, p]) for p in range(x.shape[1])]).transpose(1, 2, 0)


class EDHFlow:
    def __init__(self, ssm):
        self.ssm, self.measurement_model = ssm, SSMMeasurementModelAdapter(ssm)
    def compute_flow(self, particles, observation, lambda_val, prior_mean=None, prior_cov=None):
        N, dim_x = particles.shape
        if prior_mean is None: prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            if prior_cov.ndim == 0: prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1: prior_cov = np.diag(prior_cov)
            if prior_cov.ndim == 2 and np.linalg.cond(prior_cov) > 1e12: prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        
        # EDH: Use mean as linearization point (homotopy_Mean.m)
        xp_m = prior_mean
        H_mean = self.ssm.observation_jacobian(xp_m)
        h_mean = self.ssm.observation_model(xp_m)
        
        # Error term: e = h(x_mean) - H_mean * x_mean
        e = h_mean - H_mean @ xp_m
        
        # Corrected measurement: zc = z - e
        zc = observation - e
        
        # Calculate A matrix: A = -0.5 * PP * H' * inv(λ * H * PP * H' + R) * H
        S = prior_cov @ H_mean.T
        A = -0.5 * S @ np.linalg.solve(lambda_val * H_mean @ S + self.ssm.R, H_mean)
        
        # Calculate b vector: b = (I + 2*λ*A) * ((I + λ*A) * S * inv(R) * zc + A * μ_0)
        I = np.eye(dim_x)
        term1 = (I + lambda_val * A) @ S @ np.linalg.solve(self.ssm.R, zc)
        term2 = A @ prior_mean
        b = (I + 2 * lambda_val * A) @ (term1 + term2)
        
        # Calculate slope for all particles: slope = A * x + b (same A and b for all)
        slope = (A @ particles.T).T + b  # (N, dim_x)
        return slope
    def compute_jacobian_conditioning(self, particles, observation, lambda_val, prior_mean=None, prior_cov=None):
        if prior_mean is None: prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            if prior_cov.ndim == 0: prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1: prior_cov = np.diag(prior_cov)
            if prior_cov.ndim == 2 and np.linalg.cond(prior_cov) > 1e12: prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        H_mean, PP, R = self.ssm.observation_jacobian(prior_mean), prior_cov, self.ssm.R
        S = PP @ H_mean.T
        A = -0.5 * S @ np.linalg.solve(lambda_val * H_mean @ S + R, H_mean)
        return cond(A)


class LEDHFlow:
    def __init__(self, ssm):
        self.ssm, self.measurement_model = ssm, SSMMeasurementModelAdapter(ssm)
    def compute_flow(self, particles, observation, lambda_val, prior_means=None, prior_covs=None):
        N, dim_x = particles.shape
        if prior_means is None: linearization_points = particles.copy()
        else: linearization_points = prior_means
        if prior_covs is None:
            global_cov = np.cov(particles.T, ddof=1)
            if global_cov.ndim == 0: global_cov = np.array([[global_cov]])
            elif global_cov.ndim == 1: global_cov = np.diag(global_cov)
            if global_cov.ndim == 2 and np.linalg.cond(global_cov) > 1e12: global_cov += 1e-6 * np.eye(global_cov.shape[0])
            prior_covs = np.tile(global_cov[None, :, :], (N, 1, 1))
        
        # LEDH: Per-particle linearization (homotopy_Local.m)
        slope = np.zeros_like(particles)
        R = self.ssm.R
        I = np.eye(dim_x)
        
        for i in range(N):
            # Linearization point and covariance for this particle
            xp_lin = linearization_points[i]
            PP = prior_covs[i]
            mu_0 = linearization_points[i]  # Use linearization point as prior mean
            
            # Calculate measurement function and Jacobian at linearization point
            H_i = self.ssm.observation_jacobian(xp_lin)
            h_i = self.ssm.observation_model(xp_lin)
            
            # Error term: e = h(xp_lin) - H_i * xp_lin
            e = h_i - H_i @ xp_lin
            
            # Corrected measurement: zc = z - e
            zc = observation - e
            
            # Calculate A_i matrix: A_i = -0.5 * PP * H_i' * inv(λ * H_i * PP * H_i' + R) * H_i
            PP_HiTranspose = PP @ H_i.T
            A_i = -0.5 * PP_HiTranspose @ np.linalg.solve(lambda_val * H_i @ PP_HiTranspose + R, H_i)
            
            # Calculate b_i vector: b_i = (I + 2*λ*A_i) * ((I + λ*A_i) * PP_HiTranspose * inv(R) * zc + A_i * μ_0)
            term1 = (I + lambda_val * A_i) @ PP_HiTranspose @ np.linalg.solve(R, zc)
            term2 = A_i @ mu_0
            b_i = (I + 2 * lambda_val * A_i) @ (term1 + term2)
            
            # Calculate slope for this particle: slope = A_i * x + b_i
            slope[i] = A_i @ particles[i] + b_i
        
        return slope
    def compute_jacobian_conditioning(self, particles, observation, lambda_val, prior_means=None, prior_covs=None):
        if prior_means is None: linearization_points = particles.copy()
        else: linearization_points = prior_means
        if prior_covs is None:
            global_cov = np.cov(particles.T, ddof=1)
            if global_cov.ndim == 0: global_cov = np.array([[global_cov]])
            elif global_cov.ndim == 1: global_cov = np.diag(global_cov)
            if global_cov.ndim == 2 and np.linalg.cond(global_cov) > 1e12: global_cov += 1e-6 * np.eye(global_cov.shape[0])
            prior_covs = np.tile(global_cov[None, :, :], (len(particles), 1, 1))
        conditioning_numbers = []
        R = self.ssm.R
        for i in range(len(particles)):
            H_i, PP = self.ssm.observation_jacobian(linearization_points[i]), prior_covs[i]
            PP_HiTranspose = PP @ H_i.T
            A_i = -0.5 * PP_HiTranspose @ np.linalg.solve(lambda_val * H_i @ PP_HiTranspose + R, H_i)
            conditioning_numbers.append(cond(A_i))
        return np.mean(conditioning_numbers)


class KernelPFFFlow:
    def __init__(self, ssm, kernel_type='scalar'):
        self.ssm, self.kernel_type = ssm, kernel_type
    def compute_flow(self, particles, observation, s, prior_mean=None, prior_cov=None):
        """
        Compute Kernel PFF flow field (Hu 2021).
        
        Key fixes:
        1. Use proper prior gradient: -B^{-1}(x - μ_0) where B is prior covariance
        2. Ensure numerical stability for matrix inversions
        3. Proper bandwidth selection for diagonal kernel
        """
        N, dim_x = particles.shape
        if prior_mean is None: prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            if prior_cov.ndim == 0: prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1: prior_cov = np.diag(prior_cov)
            if prior_cov.ndim == 2 and np.linalg.cond(prior_cov) > 1e12: prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        
        # Pre-compute inverses with regularization for numerical stability
        try: 
            R_inv = np.linalg.inv(self.ssm.R)
        except np.linalg.LinAlgError: 
            R_inv = np.linalg.inv(self.ssm.R + 1e-6 * np.eye(self.ssm.dim_y))
        
        try:
            B_inv = np.linalg.inv(prior_cov)
        except np.linalg.LinAlgError:
            B_inv = np.linalg.inv(prior_cov + 1e-6 * np.eye(prior_cov.shape[0]))
        
        # Compute gradients: ∇ log π_λ(x) = ∇ log p_0(x) + λ ∇ log p(y|x)
        # where λ = s (pseudo-time parameter)
        grads = np.zeros_like(particles)
        for i in range(N):
            x = particles[i]
            
            # Gradient of log-likelihood: ∇ log p(y|x) = H^T R^{-1} (y - h(x))
            H = self.ssm.observation_jacobian(x)
            innovation = observation - self.ssm.observation_model(x)
            grad_likelihood = H.T @ (R_inv @ innovation)
            
            # Gradient of log-prior: ∇ log p_0(x) = -B^{-1}(x - μ_0)
            # This is the correct form for Gaussian prior with covariance B
            grad_prior = -B_inv @ (x - prior_mean)
            
            # Total gradient with pseudo-time tempering (Hu 2021 Algorithm 1)
            grads[i] = grad_prior + s * grad_likelihood
        
        # Use prior covariance as preconditioner B
        B = prior_cov
        
        # Compute kernel flow
        if self.kernel_type == 'scalar':
            # Scalar kernel: adaptive bandwidth using median trick
            flow = scalar_kernel_flow(particles, grads, B, bandwidth=None)
        else:
            # Diagonal kernel: use per-dimension bandwidths based on prior covariance
            # Bandwidth should be proportional to standard deviation of each dimension
            sigma = np.sqrt(np.clip(np.diag(B), 1e-12, None))
            # Use sqrt(2) factor for RBF kernel bandwidth (standard choice)
            bandwidths = sigma * np.sqrt(2.0)
            flow = diagonal_kernel_flow(particles, grads, B, bandwidths=bandwidths)
        
        return flow
    def compute_jacobian_conditioning(self, particles, observation, s, prior_mean=None, prior_cov=None):
        if prior_mean is None: prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            if prior_cov.ndim == 0: prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1: prior_cov = np.diag(prior_cov)
            if prior_cov.ndim == 2 and np.linalg.cond(prior_cov) > 1e12: prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        try: R_inv = np.linalg.inv(self.ssm.R)
        except np.linalg.LinAlgError: R_inv = np.linalg.inv(self.ssm.R + 1e-6 * np.eye(self.ssm.dim_y))
        try: B_inv = np.linalg.inv(prior_cov)
        except np.linalg.LinAlgError: B_inv = np.linalg.inv(prior_cov + 1e-6 * np.eye(prior_cov.shape[0]))
        conditioning_numbers = []
        for i in range(len(particles)):
            H = self.ssm.observation_jacobian(particles[i])
            A_kernel = H.T @ R_inv @ H + B_inv
            conditioning_numbers.append(cond(A_kernel))
        return np.mean(conditioning_numbers)


class FlowComparisonAnalyzer:
    def __init__(self): self.results = {}
    
    def run_comparison_experiment(self, ssm, ssm_name, n_particles=100, kernel_pff_multiplier=3, test_conditions=None, seed=42):
        """
        Run comparison experiment for different flow methods.
        
        Args:
            ssm: State space model
            ssm_name: Name of the SSM ('StochasticVolatility' or 'RangeBearing')
            n_particles: Number of particles for EDH/LEDH methods
            kernel_pff_multiplier: Multiplier for Kernel PFF particles (default: 3, meaning 3x more particles)
            test_conditions: Optional test conditions (default: None, uses test_observations)
            seed: Random seed
        """
        np.random.seed(seed)
        kernel_pff_n_particles = n_particles * kernel_pff_multiplier
        print(f"  Using {n_particles} particles for EDH/LEDH, {kernel_pff_n_particles} particles for Kernel PFF (x{kernel_pff_multiplier})")
        
        if ssm_name == 'StochasticVolatility':
            particles = np.random.randn(n_particles, ssm.dim_x) * 0.5
            # Multi-dimensional observations
            test_observations = [
                np.array([0.1] * ssm.dim_y),
                np.array([0.5] * ssm.dim_y),
                np.array([1.0] * ssm.dim_y),
                np.array([-0.5] * ssm.dim_y)
            ]
        elif ssm_name == 'RangeBearing':
            particles = np.random.randn(n_particles, ssm.dim_x)
            # Initialize based on state dimension
            particles[:, 0] += 10.0  # x
            particles[:, 1] += 5.0   # y
            particles[:, 2] += 0.5   # vx
            particles[:, 3] += 0.3   # vy
            if ssm.dim_x >= 6:
                particles[:, 4] += 0.1  # ax
                particles[:, 5] += 0.05  # ay
            test_observations = [np.array([15.0, 0.5]), np.array([20.0, 1.0]), np.array([10.0, -0.5]), np.array([25.0, 1.5])]
        else:
            particles = np.random.randn(n_particles, ssm.dim_x) * 0.5
            test_observations = [np.random.randn(ssm.dim_y) * 0.3 for _ in range(4)]
        
        if test_conditions is None: test_conditions = test_observations
        
        ground_truth_states = []
        for observation in test_conditions:
            observation = np.array(observation)
            if ssm_name == 'StochasticVolatility':
                # Multi-dimensional ground truth
                gt_state = np.array([np.log(np.abs(obs) + 0.1) for obs in observation])
            elif ssm_name == 'RangeBearing':
                r, theta = observation[0], observation[1]
                if ssm.dim_x >= 6:
                    # 6D state with acceleration
                    gt_state = np.array([r * np.cos(theta), r * np.sin(theta), 0.0, 0.0, 0.0, 0.0])
                else:
                    # 4D state
                    gt_state = np.array([r * np.cos(theta), r * np.sin(theta), 0.0, 0.0])
            else:
                gt_state = observation.copy() if observation.shape[0] == ssm.dim_x else np.mean(particles, axis=0)
            ground_truth_states.append(gt_state)
        
        results = {m: {'flow_magnitude': [], 'conditioning': [], 'stability': [], 'mae': [], 'mse': [], 'rmse': [], 'r2': []} 
                  for m in ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']}
        
        methods = {'edh': EDHFlow(ssm), 'ledh': LEDHFlow(ssm), 'kernel_scalar': KernelPFFFlow(ssm, 'scalar'), 'kernel_diagonal': KernelPFFFlow(ssm, 'diagonal')}
        
        for i, observation in enumerate(test_conditions):
            observation, ground_truth = np.array(observation), ground_truth_states[i]
            for method_name, method in methods.items():
                if method_name in ['kernel_scalar', 'kernel_diagonal']:
                    kernel_particles = np.random.randn(kernel_pff_n_particles, ssm.dim_x)
                    if ssm_name == 'StochasticVolatility': 
                        kernel_particles = kernel_particles * 0.5
                    elif ssm_name == 'RangeBearing':
                        kernel_particles[:, 0] += 10.0  # x
                        kernel_particles[:, 1] += 5.0   # y
                        kernel_particles[:, 2] += 0.5   # vx
                        kernel_particles[:, 3] += 0.3   # vy
                        if ssm.dim_x >= 6:
                            kernel_particles[:, 4] += 0.1   # ax
                            kernel_particles[:, 5] += 0.05  # ay
                    else: 
                        kernel_particles = kernel_particles * 0.5
                    method_particles = kernel_particles
                else: method_particles = particles
                
                prior_mean = np.mean(method_particles, axis=0)
                prior_cov = np.cov(method_particles.T, ddof=1)
                if prior_cov.ndim == 0: prior_cov = np.array([[prior_cov]])
                elif prior_cov.ndim == 1: prior_cov = np.diag(prior_cov)
                if prior_cov.ndim == 2 and np.linalg.cond(prior_cov) > 1e12: prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
                
                lambda_val = 1.0 if method_name in ['kernel_scalar', 'kernel_diagonal'] else 0.5
                
                # Initialize x_current for Kernel PFF (will be used later)
                x_current = None
                
                if method_name == 'edh':
                    flow_field = method.compute_flow(method_particles, observation, lambda_val, prior_mean, prior_cov)
                elif method_name == 'ledh':
                    flow_field = method.compute_flow(method_particles, observation, lambda_val, None, None)
                else:
                    # Kernel PFF: integrate flow from λ=0 to λ=1.0
                    x_current = method_particles.copy()
                    n_steps = 100
                    step_size = lambda_val / n_steps
                    total_displacement = np.zeros_like(method_particles)
                    
                    for step in range(n_steps):
                        lambda_current = step * step_size  # Use step instead of (step + 0.5)
                        flow_step = method.compute_flow(x_current, observation, lambda_current, prior_mean, prior_cov)
                        flow_mag = np.mean(norm(flow_step, axis=1))
                        # Adaptive step size to prevent instability
                        step_size_adaptive = step_size * min(1.0, 20.0 / max(flow_mag, 1e-6))
                        x_current = x_current + step_size_adaptive * flow_step
                        total_displacement += step_size_adaptive * flow_step
                    
                    flow_field = total_displacement  # Total displacement after integration
                
                flow_mag = np.mean(norm(flow_field, axis=1))
                if method_name == 'edh':
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, prior_mean, prior_cov)
                elif method_name == 'ledh':
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, None, None)
                else:
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, prior_mean, prior_cov)
                
                # For Kernel PFF, use x_current directly (more accurate than method_particles + flow_field)
                if method_name in ['kernel_scalar', 'kernel_diagonal']:
                    posterior_estimate = np.mean(x_current, axis=0)
                else:
                    posterior_estimate = np.mean(method_particles + flow_field, axis=0)
                if ground_truth.shape[0] != posterior_estimate.shape[0]:
                    min_dim = min(ground_truth.shape[0], posterior_estimate.shape[0])
                    ground_truth_eval, posterior_estimate_eval = ground_truth[:min_dim], posterior_estimate[:min_dim]
                else:
                    ground_truth_eval, posterior_estimate_eval = ground_truth, posterior_estimate
                
                mae = np.mean(np.abs(ground_truth_eval - posterior_estimate_eval))
                mse = np.mean((ground_truth_eval - posterior_estimate_eval) ** 2)
                rmse = np.sqrt(mse)
                ss_res = np.sum((ground_truth_eval - posterior_estimate_eval) ** 2)
                ss_tot = np.sum((ground_truth_eval - np.mean(ground_truth_eval)) ** 2)
                r2 = max(0, min(1, 1 - (ss_res / ss_tot))) if ss_tot > 1e-10 else 0.0
                stability = (1.0 if flow_mag < 1.0 else 0.8 if flow_mag < 5.0 else 0.6 if flow_mag < 10.0 else 0.4 if flow_mag < 20.0 else 0.2) * 0.5 + (1.0 if np.log10(conditioning) < 2 else 0.8 if np.log10(conditioning) < 3 else 0.6 if np.log10(conditioning) < 4 else 0.4 if np.log10(conditioning) < 6 else 0.2) * 0.5
                
                results[method_name]['flow_magnitude'].append(flow_mag)
                results[method_name]['conditioning'].append(conditioning)
                results[method_name]['stability'].append(stability)
                results[method_name]['mae'].append(mae)
                results[method_name]['mse'].append(mse)
                results[method_name]['rmse'].append(rmse)
                results[method_name]['r2'].append(r2)
        
        self.results[ssm_name] = results
        return results
    
    def plot_comparison_results(self, ssm_name=None, save_path=None):
        if not self.results: return
        if ssm_name is None: ssm_names = list(self.results.keys())
        else: ssm_names = [ssm_name] if ssm_name in self.results else []
        if not ssm_names: return
        
        methods, method_labels = ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal'], ['EDH', 'LEDH', 'Kernel\nScalar', 'Kernel\nDiagonal']
        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))
        fig.suptitle('EDH, LEDH, and Kernel PFF Comparison', fontsize=16, fontweight='bold', y=1.02)
        x_pos, width = np.arange(len(method_labels)), 0.6
        
        # Calculate averages across all conditions for each SSM
        all_avg_mae, all_avg_mse, all_avg_rmse, all_avg_r2 = [], [], [], []
        all_avg_flow_mag, all_avg_conditioning, all_avg_stability = [], [], []
        
        for ssm_name in ssm_names:
            results = self.results[ssm_name]
            all_avg_mae.append([np.nanmean(results[m]['mae']) for m in methods])
            all_avg_mse.append([np.nanmean(results[m]['mse']) for m in methods])
            all_avg_rmse.append([np.nanmean(results[m]['rmse']) for m in methods])
            all_avg_r2.append([np.nanmean(results[m]['r2']) for m in methods])
            all_avg_flow_mag.append([np.nanmean(results[m]['flow_magnitude']) for m in methods])
            all_avg_conditioning.append([np.nanmean(results[m]['conditioning']) for m in methods])
            all_avg_stability.append([np.mean(results[m]['stability']) for m in methods])
        
        # Final averages across all SSMs
        final_avg_mae = np.nanmean(all_avg_mae, axis=0) if len(ssm_names) > 1 else all_avg_mae[0]
        final_avg_mse = np.nanmean(all_avg_mse, axis=0) if len(ssm_names) > 1 else all_avg_mse[0]
        final_avg_rmse = np.nanmean(all_avg_rmse, axis=0) if len(ssm_names) > 1 else all_avg_rmse[0]
        final_avg_r2 = np.nanmean(all_avg_r2, axis=0) if len(ssm_names) > 1 else all_avg_r2[0]
        final_avg_flow_mag = np.nanmean(all_avg_flow_mag, axis=0) if len(ssm_names) > 1 else all_avg_flow_mag[0]
        final_avg_conditioning = np.nanmean(all_avg_conditioning, axis=0) if len(ssm_names) > 1 else all_avg_conditioning[0]
        final_avg_stability = np.mean(all_avg_stability, axis=0) if len(ssm_names) > 1 else all_avg_stability[0]
        
        # First row: Average metrics across all conditions (MSE, MAE, RMSE, R²)
        row1_metrics = [
            (final_avg_mse, 'Mean Squared Error (MSE)\n(Average across Conditions)', 'MSE', axes[0, 0]),
            (final_avg_mae, 'Mean Absolute Error (MAE)\n(Average across Conditions)', 'MAE', axes[0, 1]),
            (final_avg_rmse, 'Root Mean Squared Error (RMSE)\n(Average across Conditions)', 'RMSE', axes[0, 2]),
            (final_avg_r2, 'Coefficient of Determination (R²)\n(Average across Conditions)', 'R²', axes[0, 3]),
        ]
        
        for idx, (values, title, ylabel, ax) in enumerate(row1_metrics):
            bars = ax.bar(x_pos, values, width, color=colors, alpha=0.8)
            ax.set_title(title, fontweight='bold', fontsize=13)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
            ax.tick_params(axis='y', labelsize=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            if idx == 3: ax.set_ylim([0, 1.1])
            if idx == 2: ax.set_yscale('log')
            for bar, value in zip(bars, values):
                if not np.isnan(value):
                    fmt = f'{value:.4f}' if idx < 3 else f'{value:.3f}'
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), fmt, ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Second row: Average flow properties
        row2_metrics = [
            (final_avg_flow_mag, 'Flow Magnitude\n(Average)', 'Magnitude', axes[1, 0]),
            (final_avg_conditioning, 'Jacobian Conditioning\n(Average)', 'Condition Number', axes[1, 1]),
            (final_avg_stability, 'Stability Score\n(Average)', 'Score (0-1)', axes[1, 2]),
            (final_avg_r2 * final_avg_stability, 'Combined Score (R² × Stability)\n(Average)', 'Score', axes[1, 3]),
        ]
        
        for idx, (values, title, ylabel, ax) in enumerate(row2_metrics):
            bars = ax.bar(x_pos, values, width, color=colors, alpha=0.8)
            ax.set_title(title, fontweight='bold', fontsize=13)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
            ax.tick_params(axis='y', labelsize=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            if idx == 1: ax.set_yscale('log')
            if idx == 2 or idx == 3: ax.set_ylim([0, 1.1])
            for bar, value in zip(bars, values):
                if not np.isnan(value):
                    fmt = f'{value:.3f}' if idx != 1 else f'{value:.2e}'
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(), fmt, ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        plt.close()


def main():
    print("=" * 60)
    print("EDH, LEDH, and Kernel PFF Comparison Analysis")
    print("Kernel PFF uses 5x particles (configurable via kernel_pff_multiplier)")
    print("and lambda=1.0 for full posterior")
    print("=" * 60)
    
    analyzer = FlowComparisonAnalyzer()
    
    print("\n" + "-" * 60)
    print("Testing Stochastic Volatility Model (Multi-Asset, Increased Complexity)")
    print("-" * 60)
    # Increased complexity: 5D multi-asset volatility model
    sv_ssm = create_sv_ssm_from_model(phi=0.91, sigma=0.5, beta=0.5, n_assets=5)
    print(f"SV Model: {sv_ssm.dim_x}D state space, {sv_ssm.dim_y}D observations")
    # Use more particles for Kernel PFF: 5x multiplier (500 particles for Kernel PFF vs 100 for EDH/LEDH)
    sv_results = analyzer.run_comparison_experiment(ssm=sv_ssm, ssm_name='StochasticVolatility', 
                                                     n_particles=100, kernel_pff_multiplier=5)
    
    print("\n" + "-" * 60)
    print("Testing Range-Bearing Tracking Model (Constant Acceleration, Increased Complexity)")
    print("-" * 60)
    # Increased complexity: 6D constant acceleration model
    rb_ssm = create_rb_ssm_from_model(dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05, include_acceleration=True)
    print(f"RB Model: {rb_ssm.dim_x}D state space (x, y, vx, vy, ax, ay), {rb_ssm.dim_y}D observations")
    # Use more particles for Kernel PFF: 5x multiplier (500 particles for Kernel PFF vs 100 for EDH/LEDH)
    rb_results = analyzer.run_comparison_experiment(ssm=rb_ssm, ssm_name='RangeBearing', 
                                                     n_particles=100, kernel_pff_multiplier=5)
    
    project_root = Path(__file__).resolve().parents[4]
    output_dir = project_root / "docs" / "part1" / "2_deterministic_kernel_flows" / "c_kernel_pff_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    combined_plot_path = output_dir / "edh_ledh_kernel_pff_comparison.png"
    analyzer.plot_comparison_results(ssm_name=None, save_path=str(combined_plot_path))
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

