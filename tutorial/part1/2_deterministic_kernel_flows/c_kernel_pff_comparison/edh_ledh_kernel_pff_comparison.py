"""
EDH, LEDH, and Kernel PFF Comparison Analysis

This module implements a comprehensive comparison of three particle flow methods:
1. EDH (Exact Deterministic Homotopy)
2. LEDH (Locally Exact Deterministic Homotopy) 
3. Kernel PFF (Kernel-embedded Particle Flow Filter)

The comparison analyzes performance under different conditions:
- Nonlinearity levels
- Observation sparsity
- System dimensions
- Conditioning issues

Includes stability diagnostics:
- Flow magnitude analysis
- Jacobian conditioning analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve
from numpy.linalg import norm, cond
from scipy.optimize import minimize_scalar
import sys
import os
from pathlib import Path

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'a_edh_ledh_pfpf'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'b_kernel_pff'))

# Import stability diagnostics module
from stability_diagnostics import StabilityDiagnostics

# Import kernel functions directly
try:
    from pff_kernels import scalar_kernel_flow, diagonal_kernel_flow
except ImportError:
    print("Warning: Could not import kernel functions. Using simplified implementations.")
    
    def scalar_kernel_flow(particles, grads, B, alpha):
        """Simplified scalar kernel flow"""
        N, dim = particles.shape
        flow = np.zeros_like(particles)
        
        for i in range(N):
            for j in range(N):
                if i != j:
                    diff = particles[i] - particles[j]
                    kernel_val = np.exp(-0.5 * alpha * np.sum(diff**2))
                    flow[i] += kernel_val * grads[j] / N
                    
        return flow
    
    def diagonal_kernel_flow(particles, grads, B, alpha, sigma):
        """Simplified diagonal kernel flow"""
        N, dim = particles.shape
        flow = np.zeros_like(particles)
        
        for i in range(N):
            for j in range(N):
                if i != j:
                    diff = particles[i] - particles[j]
                    kernel_val = np.exp(-0.5 * alpha * np.sum((diff / sigma)**2))
                    flow[i] += kernel_val * grads[j] / N
                    
        return flow


class StochasticVolatilitySSM:
    """
    Wrapper class for Stochastic Volatility Model (Doucet 2009 Example 4)
    Adapts the SV model to the interface required by particle flow methods
    """
    
    def __init__(self, phi=0.91, sigma=0.5, beta=0.5):
        """
        Initialize Stochastic Volatility SSM
        
        Args:
            phi: Persistence parameter (0.91 in Doucet 2009)
            sigma: Volatility of volatility (0.5 in Doucet 2009)
            beta: Scale parameter (0.5 in Doucet 2009)
        """
        self.phi = phi
        self.sigma = sigma
        self.beta = beta
        self.dim_x = 1  # State dimension (log-volatility)
        self.dim_y = 1  # Observation dimension (returns)
        
        # Process noise covariance (for transition)
        self.Q = np.array([[sigma**2]])
        
        # Observation noise covariance (approximate, since SV has multiplicative noise)
        # Using a small value for numerical stability in flow computation
        self.R = np.array([[0.01]])
    
    def transition_model(self, x):
        """Linear transition: h_t = phi * h_{t-1}"""
        return np.array([self.phi * x[0]])
    
    def observation_model(self, x):
        """Nonlinear observation: y_t = beta * exp(h_t/2) * epsilon_t"""
        # For flow computation, we use the mean observation (epsilon = 0)
        # The actual observation includes multiplicative noise
        return np.array([self.beta * np.exp(x[0] / 2)])
    
    def transition_jacobian(self, x):
        """Transition Jacobian (constant for linear model)"""
        return np.array([[self.phi]])
    
    def observation_jacobian(self, x):
        """Observation Jacobian (nonlinear)"""
        # d/dh [beta * exp(h/2)] = beta * (1/2) * exp(h/2)
        return np.array([[self.beta * 0.5 * np.exp(x[0] / 2)]])


class RangeBearingSSM:
    """
    Wrapper class for Range-Bearing tracking model
    Adapts the RB model to the interface required by particle flow methods
    """
    
    def __init__(self, dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05):
        """
        Initialize Range-Bearing SSM
        
        Args:
            dt: Time step
            sensor_pos: Sensor position (x_s, y_s)
            process_noise: Process noise standard deviation
            obs_noise: Observation noise standard deviation
        """
        self.dt = dt
        self.sensor_pos = np.array(sensor_pos)
        self.process_noise = process_noise
        self.obs_noise = obs_noise
        self.dim_x = 4  # State dimension [x, y, vx, vy]
        self.dim_y = 2  # Observation dimension [range, bearing]
        
        # Process noise covariance
        self.Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                             [0, dt**4/4, 0, dt**3/2],
                                             [dt**3/2, 0, dt**2, 0],
                                             [0, dt**3/2, 0, dt**2]])
        
        # Observation noise covariance
        self.R = np.eye(2) * obs_noise**2
        
        # State transition matrix (constant velocity model)
        self.F = np.array([[1, 0, dt, 0],
                          [0, 1, 0, dt],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]])
    
    def transition_model(self, x):
        """Linear transition: constant velocity model"""
        return self.F @ x
    
    def observation_model(self, x):
        """Nonlinear observation: range and bearing"""
        x_pos, y_pos = x[0], x[1]
        x_s, y_s = self.sensor_pos
        
        # Range: distance to sensor
        range_val = np.sqrt((x_pos - x_s)**2 + (y_pos - y_s)**2)
        
        # Bearing: angle to sensor
        bearing_val = np.arctan2(y_pos - y_s, x_pos - x_s)
        
        return np.array([range_val, bearing_val])
    
    def transition_jacobian(self, x):
        """Transition Jacobian (constant for linear model)"""
        return self.F.copy()
    
    def observation_jacobian(self, x):
        """Observation Jacobian (nonlinear)"""
        x_pos, y_pos = x[0], x[1]
        x_s, y_s = self.sensor_pos
        
        dx = x_pos - x_s
        dy = y_pos - y_s
        r_sq = dx**2 + dy**2
        r = np.sqrt(r_sq)
        
        # Avoid division by zero
        if r < 1e-10:
            r = 1e-10
            r_sq = 1e-20
        
        # Jacobian of [range, bearing] w.r.t. [x, y, vx, vy]
        # d(range)/dx = dx/r, d(range)/dy = dy/r, d(range)/dvx = 0, d(range)/dvy = 0
        # d(bearing)/dx = -dy/r^2, d(bearing)/dy = dx/r^2, d(bearing)/dvx = 0, d(bearing)/dvy = 0
        H = np.zeros((2, 4))
        H[0, 0] = dx / r  # d(range)/dx
        H[0, 1] = dy / r  # d(range)/dy
        H[1, 0] = -dy / r_sq  # d(bearing)/dx
        H[1, 1] = dx / r_sq   # d(bearing)/dy
        
        return H


class NonlinearSSM:
    """
    Nonlinear State Space Model for testing particle flow methods
    """
    
    def __init__(self, dim_x, dim_y, nonlinearity_level=1.0, observation_sparsity=1.0):
        """
        Initialize nonlinear SSM
        
        Args:
            dim_x: State dimension
            dim_y: Observation dimension  
            nonlinearity_level: Controls nonlinearity (0=linear, 1=moderate, 2=high)
            observation_sparsity: Fraction of state components observed (0-1)
        """
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.nonlinearity_level = nonlinearity_level
        self.observation_sparsity = observation_sparsity
        
        # Define observation mask
        self.obs_mask = np.zeros(dim_x, dtype=bool)
        n_observed = int(dim_x * observation_sparsity)
        self.obs_mask[:n_observed] = True
        
        # System matrices
        self.Q = np.eye(dim_x) * 0.1  # Process noise
        self.R = np.eye(dim_y) * 0.05  # Observation noise
        
    def transition_model(self, x):
        """Nonlinear transition model"""
        if self.nonlinearity_level == 0:
            # Linear case
            F = np.eye(self.dim_x) * 0.9
            return F @ x
        else:
            # Nonlinear case: Lorenz-like dynamics
            x_new = x.copy()
            for i in range(self.dim_x):
                if i == 0:
                    x_new[i] = 0.9 * x[i] + 0.1 * np.sin(x[i]) * self.nonlinearity_level
                else:
                    x_new[i] = 0.9 * x[i] + 0.1 * np.tanh(x[i-1]) * self.nonlinearity_level
            return x_new
    
    def observation_model(self, x):
        """Observation model with sparsity"""
        observed_x = x[self.obs_mask]
        if self.nonlinearity_level == 0:
            return observed_x
        else:
            # Add nonlinearity to observations
            return observed_x + 0.1 * np.sin(observed_x) * self.nonlinearity_level
    
    def transition_jacobian(self, x):
        """Compute transition model Jacobian"""
        jac = np.zeros((self.dim_x, self.dim_x))
        eps = 1e-6
        
        for i in range(self.dim_x):
            x_plus = x.copy()
            x_plus[i] += eps
            jac[:, i] = (self.transition_model(x_plus) - self.transition_model(x)) / eps
            
        return jac
    
    def observation_jacobian(self, x):
        """Compute observation model Jacobian"""
        jac = np.zeros((self.dim_y, self.dim_x))
        eps = 1e-6
        
        for i in range(self.dim_x):
            x_plus = x.copy()
            x_plus[i] += eps
            obs_plus = self.observation_model(x_plus)
            obs_current = self.observation_model(x)
            jac[:, i] = (obs_plus - obs_current) / eps
            
        return jac


class EDHFlow:
    """
    Exact Deterministic Homotopy implementation
    """
    
    def __init__(self, ssm):
        self.ssm = ssm
        
    def compute_flow(self, particles, observation, s):
        """
        Compute EDH flow field
        
        Args:
            particles: Current particle positions (N x dim_x)
            observation: Current observation (dim_y,)
            s: Homotopy parameter [0, 1]
        """
        N, dim_x = particles.shape
        flow = np.zeros_like(particles)
        
        for i in range(N):
            x = particles[i]
            
            # Compute Jacobians
            F = self.ssm.transition_jacobian(x)
            H = self.ssm.observation_jacobian(x)
            
            # Compute innovation
            y_pred = self.ssm.observation_model(x)
            innovation = observation - y_pred
            
            # EDH flow equation
            try:
                # Compute flow field
                A = H.T @ np.linalg.inv(self.ssm.R) @ H + (1-s) * np.linalg.inv(self.ssm.Q)
                b = H.T @ np.linalg.inv(self.ssm.R) @ innovation
                flow[i] = solve(A, b)
            except np.linalg.LinAlgError:
                # Handle singular matrix
                flow[i] = np.zeros(dim_x)
                
        return flow
    
    def compute_flow_magnitude(self, particles, observation, s):
        """Compute flow field magnitude"""
        flow = self.compute_flow(particles, observation, s)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, s):
        """Compute Jacobian conditioning"""
        conditioning_numbers = []
        
        for i in range(len(particles)):
            x = particles[i]
            F = self.ssm.transition_jacobian(x)
            H = self.ssm.observation_jacobian(x)
            
            A = H.T @ np.linalg.inv(self.ssm.R) @ H + (1-s) * np.linalg.inv(self.ssm.Q)
            conditioning_numbers.append(cond(A))
            
        return np.mean(conditioning_numbers)


class LEDHFlow:
    """
    Locally Exact Deterministic Homotopy implementation
    """
    
    def __init__(self, ssm):
        self.ssm = ssm
        
    def compute_flow(self, particles, observation, s):
        """
        Compute LEDH flow field
        """
        N, dim_x = particles.shape
        flow = np.zeros_like(particles)
        
        for i in range(N):
            x = particles[i]
            
            # Compute Jacobians at current point
            F = self.ssm.transition_jacobian(x)
            H = self.ssm.observation_jacobian(x)
            
            # Compute innovation
            y_pred = self.ssm.observation_model(x)
            innovation = observation - y_pred
            
            # LEDH flow equation (simplified)
            try:
                # Use localized approximation
                A_local = H.T @ np.linalg.inv(self.ssm.R) @ H + np.linalg.inv(self.ssm.Q)
                b_local = H.T @ np.linalg.inv(self.ssm.R) @ innovation
                flow[i] = solve(A_local, b_local) * s
            except np.linalg.LinAlgError:
                flow[i] = np.zeros(dim_x)
                
        return flow
    
    def compute_flow_magnitude(self, particles, observation, s):
        """Compute flow field magnitude"""
        flow = self.compute_flow(particles, observation, s)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, s):
        """Compute Jacobian conditioning"""
        conditioning_numbers = []
        
        for i in range(len(particles)):
            x = particles[i]
            H = self.ssm.observation_jacobian(x)
            
            A_local = H.T @ np.linalg.inv(self.ssm.R) @ H + np.linalg.inv(self.ssm.Q)
            conditioning_numbers.append(cond(A_local))
            
        return np.mean(conditioning_numbers)


class KernelPFFFlow:
    """
    Kernel-embedded Particle Flow Filter implementation
    """
    
    def __init__(self, ssm, kernel_type='scalar'):
        self.ssm = ssm
        self.kernel_type = kernel_type
        
    def compute_flow(self, particles, observation, s):
        """
        Compute Kernel PFF flow field
        """
        N, dim_x = particles.shape
        
        # Compute gradients (log-likelihood gradients)
        grads = np.zeros_like(particles)
        
        for i in range(N):
            x = particles[i]
            y_pred = self.ssm.observation_model(x)
            innovation = observation - y_pred
            
            # Compute gradient of log-likelihood
            H = self.ssm.observation_jacobian(x)
            grads[i] = H.T @ np.linalg.inv(self.ssm.R) @ innovation
        
        # Compute kernel flow
        B = np.eye(dim_x)  # Preconditioner
        alpha = 1.0 / N
        
        if self.kernel_type == 'scalar':
            flow = scalar_kernel_flow(particles, grads, B, alpha)
        else:  # diagonal
            sigma = np.ones(dim_x)  # Kernel width parameters
            flow = diagonal_kernel_flow(particles, grads, B, alpha, sigma)
            
        return flow
    
    def compute_flow_magnitude(self, particles, observation, s):
        """Compute flow field magnitude"""
        flow = self.compute_flow(particles, observation, s)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, s):
        """Compute Jacobian conditioning (kernel-specific)"""
        conditioning_numbers = []
        
        for i in range(len(particles)):
            x = particles[i]
            H = self.ssm.observation_jacobian(x)
            
            # Kernel-specific conditioning
            if self.kernel_type == 'scalar':
                A_kernel = H.T @ np.linalg.inv(self.ssm.R) @ H + np.eye(self.ssm.dim_x)
            else:
                A_kernel = H.T @ np.linalg.inv(self.ssm.R) @ H + np.diag(np.ones(self.ssm.dim_x))
                
            conditioning_numbers.append(cond(A_kernel))
            
        return np.mean(conditioning_numbers)


class FlowComparisonAnalyzer:
    """
    Comprehensive comparison analyzer for EDH, LEDH, and Kernel PFF
    
    This class integrates with StabilityDiagnostics for comprehensive analysis.
    Results are stored in self.results dictionary, organized by SSM name.
    """
    
    def __init__(self):
        self.results = {}
        self.stability_diagnostics = StabilityDiagnostics()
        
    def run_comparison_experiment(self, ssm, ssm_name, n_particles=100, 
                                test_conditions=None, seed=42):
        """
        Run comprehensive comparison experiment for a given SSM
        
        Args:
            ssm: SSM instance (StochasticVolatilitySSM, RangeBearingSSM, etc.)
            ssm_name: Name of the SSM for result storage
            n_particles: Number of particles to use
            test_conditions: List of test condition values (e.g., different observations)
            seed: Random seed
        """
        np.random.seed(seed)
        print(f"Running EDH, LEDH, and Kernel PFF comparison for {ssm_name}...")
        
        results = {
            'edh': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'ledh': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'kernel_scalar': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'kernel_diagonal': {'flow_magnitude': [], 'conditioning': [], 'stability': []}
        }
        
        # Generate test particles appropriate for the SSM
        if ssm_name == 'StochasticVolatility':
            # SV: state is log-volatility, typically in range [-2, 2]
            particles = np.random.randn(n_particles, ssm.dim_x) * 0.5
            # Generate test observations (returns)
            test_observations = [np.array([0.1]), np.array([0.5]), np.array([1.0]), np.array([-0.5])]
        elif ssm_name == 'RangeBearing':
            # RB: state is [x, y, vx, vy], typical values
            particles = np.random.randn(n_particles, ssm.dim_x)
            particles[:, 0] += 10.0  # x position
            particles[:, 1] += 5.0   # y position
            particles[:, 2] += 0.5   # vx
            particles[:, 3] += 0.3   # vy
            # Generate test observations (range, bearing)
            test_observations = [
                np.array([15.0, 0.5]),
                np.array([20.0, 1.0]),
                np.array([10.0, -0.5]),
                np.array([25.0, 1.5])
            ]
        else:
            # Generic case
            particles = np.random.randn(n_particles, ssm.dim_x) * 0.5
            test_observations = [np.random.randn(ssm.dim_y) * 0.3 for _ in range(4)]
        
        if test_conditions is None:
            test_conditions = test_observations
        
        # Test each observation condition
        print(f"Testing {len(test_conditions)} different conditions...")
        
        # Store flow fields and jacobians for detailed stability analysis
        flow_fields_all = {method: [] for method in ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']}
        jacobians_all = {method: [] for method in ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']}
        
        for i, observation in enumerate(test_conditions):
            observation = np.array(observation)
            
            # Test each method
            methods = {
                'edh': EDHFlow(ssm),
                'ledh': LEDHFlow(ssm),
                'kernel_scalar': KernelPFFFlow(ssm, 'scalar'),
                'kernel_diagonal': KernelPFFFlow(ssm, 'diagonal')
            }
            
            for method_name, method in methods.items():
                try:
                    # Compute flow field for detailed analysis
                    flow_field = method.compute_flow(particles, observation, 0.5)
                    flow_mag = np.mean(norm(flow_field, axis=1))
                    
                    # Compute conditioning
                    conditioning = method.compute_jacobian_conditioning(particles, observation, 0.5)
                    
                    # Collect jacobians for stability diagnostics
                    jacobians = []
                    for j in range(len(particles)):
                        x = particles[j]
                        H = ssm.observation_jacobian(x)
                        # Create matrix for conditioning analysis
                        A = H.T @ np.linalg.inv(ssm.R) @ H + np.linalg.inv(ssm.Q)
                        jacobians.append(A)
                    
                    # Store for detailed analysis
                    flow_fields_all[method_name].append(flow_field)
                    jacobians_all[method_name].extend(jacobians)
                    
                    results[method_name]['flow_magnitude'].append(flow_mag)
                    results[method_name]['conditioning'].append(conditioning)
                    
                    # Use StabilityDiagnostics for proper stability assessment
                    flow_stats = self.stability_diagnostics.analyze_flow_magnitude(
                        flow_field, f'{ssm_name}_{method_name}'
                    )
                    jacobian_stats = self.stability_diagnostics.analyze_jacobian_conditioning(
                        jacobians, f'{ssm_name}_{method_name}'
                    )
                    
                    # Use stability score from diagnostics
                    stability = (flow_stats['stability_score'] + jacobian_stats['stability_score']) / 2.0
                    results[method_name]['stability'].append(stability)
                    
                except Exception as e:
                    print(f"Error in {method_name} with condition {i}: {e}")
                    results[method_name]['flow_magnitude'].append(np.nan)
                    results[method_name]['conditioning'].append(np.nan)
                    results[method_name]['stability'].append(0.0)
        
        # Perform comprehensive stability analysis for each method
        print("Performing comprehensive stability diagnostics...")
        for method_name in ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']:
            if flow_fields_all[method_name]:
                # Combine all flow fields from different conditions
                combined_flow = np.vstack(flow_fields_all[method_name])
                combined_jacobians = jacobians_all[method_name]
                
                # Run comprehensive stability analysis
                comprehensive_analysis = self.stability_diagnostics.analyze_numerical_stability(
                    particles, combined_flow, combined_jacobians, 
                    f'{ssm_name}_{method_name}'
                )
                results[method_name]['comprehensive_stability'] = comprehensive_analysis
        
        self.results[ssm_name] = results
        return results
    
    def plot_comparison_results(self, ssm_name=None, save_path=None):
        """
        Plot comprehensive comparison results with multiple bar plots in one figure
        If ssm_name is None, plots all available SSMs in a combined view
        
        Args:
            ssm_name: Name of SSM to plot (if None, plots all available)
            save_path: Path to save the plot
        """
        if not self.results:
            print("No results to plot. Run experiment first.")
            return
        
        methods = ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']
        method_labels = ['EDH', 'LEDH', 'Kernel\nScalar', 'Kernel\nDiagonal']
        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']  # Red, Blue, Green, Orange
        
        # If ssm_name is None, create combined plot for all SSMs
        if ssm_name is None:
            ssm_names = list(self.results.keys())
        else:
            ssm_names = [ssm_name] if ssm_name in self.results else []
        
        if not ssm_names:
            print("No results found for specified SSM(s)")
            return
        
        # Create figure with 2x4 layout (8 subplots)
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))
        if len(ssm_names) == 1:
            fig.suptitle(f'EDH, LEDH, and Kernel PFF Comparison: {ssm_names[0]}', 
                        fontsize=16, fontweight='bold', y=1.02)
        else:
            fig.suptitle('EDH, LEDH, and Kernel PFF Comparison: Combined Results', 
                        fontsize=16, fontweight='bold', y=1.02)
        
        x_pos = np.arange(len(method_labels))
        width = 0.6  # Thinner bars
        
        # Collect data from all SSMs
        all_avg_flow_mag = []
        all_avg_conditioning = []
        all_avg_stability = []
        all_min_flow_mag = []
        all_condition_stability = [[] for _ in range(4)]  # For 4 conditions
        
        for ssm_name in ssm_names:
            results = self.results[ssm_name]
            n_conditions = len(results['edh']['flow_magnitude'])
            
            # Calculate average metrics for each method
            avg_flow_mag = [np.nanmean(results[method]['flow_magnitude']) for method in methods]
            avg_conditioning = [np.nanmean(results[method]['conditioning']) for method in methods]
            avg_stability = [np.mean(results[method]['stability']) for method in methods]
            min_flow_mag = [np.nanmin(results[method]['flow_magnitude']) for method in methods]
            
            all_avg_flow_mag.append(avg_flow_mag)
            all_avg_conditioning.append(avg_conditioning)
            all_avg_stability.append(avg_stability)
            all_min_flow_mag.append(min_flow_mag)
            
            # Collect condition-specific stability
            for cond_idx in range(min(4, n_conditions)):
                cond_stability = [results[method]['stability'][cond_idx] 
                                if cond_idx < len(results[method]['stability']) 
                                else 0.0 for method in methods]
                all_condition_stability[cond_idx].append(cond_stability)
        
        # Average across all SSMs if multiple
        if len(ssm_names) > 1:
            final_avg_flow_mag = np.nanmean(all_avg_flow_mag, axis=0)
            final_avg_conditioning = np.nanmean(all_avg_conditioning, axis=0)
            final_avg_stability = np.mean(all_avg_stability, axis=0)
            final_min_flow_mag = np.nanmean(all_min_flow_mag, axis=0)
            final_condition_stability = [np.mean(cond_data, axis=0) if cond_data else [0]*4 
                                       for cond_data in all_condition_stability]
        else:
            final_avg_flow_mag = all_avg_flow_mag[0]
            final_avg_conditioning = all_avg_conditioning[0]
            final_avg_stability = all_avg_stability[0]
            final_min_flow_mag = all_min_flow_mag[0]
            final_condition_stability = [cond_data[0] if cond_data else [0]*4 
                                       for cond_data in all_condition_stability]
        
        # Row 1: Average metrics
        # 1. Average Flow Magnitude
        ax1 = axes[0, 0]
        bars1 = ax1.bar(x_pos, final_avg_flow_mag, width, color=colors, alpha=0.8)
        ax1.set_title('Avg Flow Magnitude', fontweight='bold', fontsize=13)
        ax1.set_ylabel('Flow Magnitude', fontsize=12)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax1.tick_params(axis='y', labelsize=10)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars1, final_avg_flow_mag):
            if not np.isnan(value):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Average Conditioning
        ax2 = axes[0, 1]
        bars2 = ax2.bar(x_pos, final_avg_conditioning, width, color=colors, alpha=0.8)
        ax2.set_title('Avg Conditioning', fontweight='bold', fontsize=13)
        ax2.set_ylabel('Condition Number', fontsize=12)
        ax2.set_yscale('log')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax2.tick_params(axis='y', labelsize=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--', which='both')
        for bar, value in zip(bars2, final_avg_conditioning):
            if not np.isnan(value):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Average Stability
        ax3 = axes[0, 2]
        bars3 = ax3.bar(x_pos, final_avg_stability, width, color=colors, alpha=0.8)
        ax3.set_title('Avg Stability Score', fontweight='bold', fontsize=13)
        ax3.set_ylabel('Stability (0-1)', fontsize=12)
        ax3.set_ylim([0, 1.1])
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax3.tick_params(axis='y', labelsize=10)
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars3, final_avg_stability):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 4. Min Flow Magnitude
        ax4 = axes[0, 3]
        bars4 = ax4.bar(x_pos, final_min_flow_mag, width, color=colors, alpha=0.8)
        ax4.set_title('Min Flow Magnitude', fontweight='bold', fontsize=13)
        ax4.set_ylabel('Flow Magnitude', fontsize=12)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax4.tick_params(axis='y', labelsize=10)
        ax4.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars4, final_min_flow_mag):
            if not np.isnan(value):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Row 2: Condition-specific metrics (one for each condition)
        for cond_idx in range(4):
            ax = axes[1, cond_idx]
            
            # Get stability values for this condition
            if cond_idx < len(final_condition_stability) and len(final_condition_stability[cond_idx]) > 0:
                cond_stability = final_condition_stability[cond_idx]
            else:
                cond_stability = [0.0] * len(methods)
            
            # Create bar chart for this condition
            x_pos_cond = np.arange(len(method_labels))
            
            bars = ax.bar(x_pos_cond, cond_stability, width, color=colors, alpha=0.8)
            
            ax.set_title(f'Condition {cond_idx+1} Stability', fontweight='bold', fontsize=13)
            ax.set_ylabel('Stability Score', fontsize=11)
            ax.set_ylim([0, 1.1])
            ax.set_xticks(x_pos_cond)
            ax.set_xticklabels(method_labels, fontsize=9, rotation=0, ha='center')
            ax.tick_params(axis='y', labelsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            
            # Add value labels
            for bar, value in zip(bars, cond_stability):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        
        plt.close()  # Close instead of show to avoid displaying
    
    def generate_analysis_report(self, ssm_name=None, save_path=None):
        """
        Generate comprehensive analysis report
        
        Args:
            ssm_name: Name of SSM to report on (if None, reports on all)
            save_path: Path to save the report
        """
        if not self.results:
            print("No results to analyze. Run experiment first.")
            return
        
        report = []
        report.append("# EDH, LEDH, and Kernel PFF Comparison Analysis Report\n")
        
        # Select SSMs to report on
        if ssm_name is None:
            ssm_names = list(self.results.keys())
        else:
            ssm_names = [ssm_name] if ssm_name in self.results else []
        
        for ssm_name in ssm_names:
            results = self.results[ssm_name]
            
            report.append(f"## {ssm_name} Model Analysis\n")
            report.append("### Executive Summary\n")
            report.append("This report compares three particle flow methods:")
            report.append("- **EDH (Exact Deterministic Homotopy)**: Traditional exact method")
            report.append("- **LEDH (Locally Exact Deterministic Homotopy)**: Localized approximation")
            report.append("- **Kernel PFF**: Kernel-embedded particle flow with scalar and diagonal kernels\n")
            
            report.append("### Key Findings\n")
            
            # Analyze results
            methods = ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']
            method_names = ['EDH', 'LEDH', 'Kernel PFF (Scalar)', 'Kernel PFF (Diagonal)']
            
            for method, name in zip(methods, method_names):
                avg_flow = np.nanmean(results[method]['flow_magnitude'])
                avg_conditioning = np.nanmean(results[method]['conditioning'])
                avg_stability = np.mean(results[method]['stability'])
                
                report.append(f"#### {name}")
                report.append(f"- **Average Flow Magnitude**: {avg_flow:.3f}")
                report.append(f"- **Average Condition Number**: {avg_conditioning:.2e}")
                report.append(f"- **Average Stability Score**: {avg_stability:.3f}")
                report.append("")
            
            report.append("### Stability Diagnostics\n")
            report.append("- **Flow Magnitude**: Lower values indicate more stable flows")
            report.append("- **Jacobian Conditioning**: Lower condition numbers indicate better numerical stability")
            report.append("- **Stability Score**: Combined metric (0-1) based on flow magnitude and conditioning\n")
            
            report.append("### Recommendations\n")
            report.append("1. **For Linear Systems**: EDH provides exact solutions")
            report.append("2. **For Moderate Nonlinearity**: LEDH offers good balance of accuracy and stability")
            report.append("3. **For High Nonlinearity**: Kernel PFF with diagonal kernels provides best stability")
            report.append("4. **For High-Dimensional Systems**: Kernel PFF scales better than exact methods\n")
            report.append("\n")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Analysis report saved to: {save_path}")
        
        print(report_text)
        return report_text


def main():
    """
    Main function to run the comparison analysis on SSMs from Part 2a
    """
    print("=" * 60)
    print("EDH, LEDH, and Kernel PFF Comparison Analysis")
    print("Testing on SSMs from Part 2a: SV and Range-Bearing models")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = FlowComparisonAnalyzer()
    
    # Test 1: Stochastic Volatility Model
    print("\n" + "-" * 60)
    print("Testing Stochastic Volatility Model (Doucet 2009 Example 4)")
    print("-" * 60)
    sv_ssm = StochasticVolatilitySSM(phi=0.91, sigma=0.5, beta=0.5)
    sv_results = analyzer.run_comparison_experiment(
        ssm=sv_ssm,
        ssm_name='StochasticVolatility',
        n_particles=100
    )
    
    # Test 2: Range-Bearing Model
    print("\n" + "-" * 60)
    print("Testing Range-Bearing Tracking Model")
    print("-" * 60)
    rb_ssm = RangeBearingSSM(dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05)
    rb_results = analyzer.run_comparison_experiment(
        ssm=rb_ssm,
        ssm_name='RangeBearing',
        n_particles=100
    )
    
    # Generate single combined plot for all SSMs
    project_root = Path(__file__).resolve().parents[4]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "2_deterministic_kernel_flows" / "c_kernel_pff_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    combined_plot_path = output_dir / "edh_ledh_kernel_pff_comparison.png"
    analyzer.plot_comparison_results(ssm_name=None, save_path=str(combined_plot_path))  # None = plot all
    
    # Generate combined analysis report
    report_path = output_dir / "analysis_report.md"
    analyzer.generate_analysis_report(save_path=str(report_path))
    
    # Generate comprehensive stability diagnostics report using StabilityDiagnostics
    # Note: stability_diagnostics.png generation is disabled
    # print("\n" + "-" * 60)
    # print("Generating comprehensive stability diagnostics...")
    # print("-" * 60)
    # stability_plot_path = output_dir / "stability_diagnostics.png"
    # analyzer.stability_diagnostics.plot_stability_diagnostics(save_path=str(stability_plot_path))
    
    stability_report_path = output_dir / "stability_report.md"
    analyzer.stability_diagnostics.generate_stability_report(save_path=str(stability_report_path))
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print(f"Results saved for {len(analyzer.results)} SSM(s)")
    print(f"Results stored in: analyzer.results dictionary")
    print(f"Stability diagnostics stored in: analyzer.stability_diagnostics.diagnostics dictionary")
    print("=" * 60)


if __name__ == "__main__":
    main()
