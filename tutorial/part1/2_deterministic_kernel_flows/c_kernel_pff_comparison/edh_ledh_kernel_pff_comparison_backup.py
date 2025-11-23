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
from scipy.linalg import solve, block_diag  # >>> CHANGED: add block_diag for high-d RB
from numpy.linalg import norm, cond
from scipy.optimize import minimize_scalar
import sys
import os
from pathlib import Path

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'a_edh_ledh_pfpf'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'b_kernel_pff'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '1_warmup', '2a_nonlinear_ssm'))

# StabilityDiagnostics class is defined below (merged from stability_diagnostics.py)

# Import SSM models from nonlinear SSM files
from sv_doucet09_example4 import doucet09_sv_model
from rb import range_bearing_model

# Import EDH and LEDH implementations from pfpf_ledh_complete
from pfpf_ledh_complete import calculate_slope_edh, calculate_slope_ledh

# Import kernel functions directly
from pff_kernels import scalar_kernel_flow, diagonal_kernel_flow

# Import SSM wrapper classes and flow methods from edh_ledh_kernel_pff_comparison module
# These should be imported from a shared module, but for now we'll create helper functions
# to create SSM objects from the imported functions

def create_sv_ssm_from_model(phi=0.91, sigma=0.5, beta=0.5, seed=42):
    """Create SV SSM object from doucet09_sv_model parameters"""
    # Actually call doucet09_sv_model to get parameters (even if we don't use the data)
    _, _, sv_params = doucet09_sv_model(T=1, phi=phi, sigma=sigma, beta=beta, seed=seed)
    
    # Use parameters from the model function
    phi = sv_params['phi']
    sigma = sv_params['sigma']
    beta = sv_params['beta']
    
    # Create a simple object with required SSM interface
    class SSMObject:
        pass
    
    ssm = SSMObject()
    ssm.phi = phi
    ssm.sigma = sigma
    ssm.beta = beta
    ssm.dim_x = 1
    ssm.dim_y = 1
    ssm.Q = np.array([[sigma**2]])
    ssm.R = np.array([[0.01]])
    
    # Define methods
    def transition_model(x):
        return np.array([phi * x[0]])
    
    def observation_model(x):
        return np.array([beta * np.exp(x[0] / 2)])
    
    def transition_jacobian(x):
        return np.array([[phi]])
    
    def observation_jacobian(x):
        return np.array([[beta * 0.5 * np.exp(x[0] / 2)]])
    
    ssm.transition_model = transition_model
    ssm.observation_model = observation_model
    ssm.transition_jacobian = transition_jacobian
    ssm.observation_jacobian = observation_jacobian
    
    return ssm

def create_rb_ssm_from_model(dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05, seed=42):
    """Create RB SSM object from range_bearing_model parameters"""
    # Actually call range_bearing_model to get parameters (even if we don't use the data)
    rb_results = range_bearing_model(T=1, dt=dt, sensor_pos=sensor_pos, 
                                    process_noise=process_noise, obs_noise=obs_noise, seed=seed)
    
    # Use parameters from the model function
    params = rb_results['params']
    dt = params['dt']
    sensor_pos = params['sensor_pos']
    process_noise = params['process_noise']
    obs_noise = params['obs_noise']
    
    # Create a simple object with required SSM interface
    class SSMObject:
        pass
    
    ssm = SSMObject()
    ssm.dt = dt
    ssm.sensor_pos = np.array(sensor_pos)
    ssm.process_noise = process_noise
    ssm.obs_noise = obs_noise
    ssm.dim_x = 4
    ssm.dim_y = 2
    ssm.Q = process_noise**2 * np.array([[dt**4/4, 0, dt**3/2, 0],
                                        [0, dt**4/4, 0, dt**3/2],
                                        [dt**3/2, 0, dt**2, 0],
                                        [0, dt**3/2, 0, dt**2]])
    ssm.R = np.eye(2) * obs_noise**2
    ssm.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    
    # Store local variables for closure
    F = ssm.F
    sensor_pos_arr = ssm.sensor_pos
    
    # Define methods with proper closure
    def transition_model(x):
        return F @ x
    
    def observation_model(x):
        x_pos, y_pos = x[0], x[1]
        x_s, y_s = sensor_pos_arr
        range_val = np.sqrt((x_pos - x_s)**2 + (y_pos - y_s)**2)
        bearing_val = np.arctan2(y_pos - y_s, x_pos - x_s)
        return np.array([range_val, bearing_val])
    
    def transition_jacobian(x):
        return F.copy()
    
    def observation_jacobian(x):
        x_pos, y_pos = x[0], x[1]
        x_s, y_s = sensor_pos_arr
        dx = x_pos - x_s
        dy = y_pos - y_s
        r_sq = dx**2 + dy**2
        r = np.sqrt(r_sq) if r_sq > 1e-20 else 1e-10
        r_sq = max(r_sq, 1e-20)
        H = np.zeros((2, 4))
        H[0, 0] = dx / r
        H[0, 1] = dy / r
        H[1, 0] = -dy / r_sq
        H[1, 1] = dx / r_sq
        return H
    
    ssm.transition_model = transition_model
    ssm.observation_model = observation_model
    ssm.transition_jacobian = transition_jacobian
    ssm.observation_jacobian = observation_jacobian
    
    return ssm


class StabilityDiagnostics:
    """
    Comprehensive stability diagnostics for particle flow methods
    """
    
    def __init__(self):
        self.diagnostics = {}
        
    def analyze_flow_magnitude(self, flow_field, method_name="Unknown"):
        """
        Analyze flow field magnitude for stability assessment
        
        Args:
            flow_field: Flow field array (N x dim)
            method_name: Name of the method being analyzed
            
        Returns:
            dict: Flow magnitude statistics
        """
        if flow_field.size == 0:
            return {'mean': 0, 'std': 0, 'max': 0, 'min': 0, 'stability_score': 0}
            
        # Compute magnitude for each particle
        magnitudes = norm(flow_field, axis=1)
        
        stats = {
            'mean': np.mean(magnitudes),
            'std': np.std(magnitudes),
            'max': np.max(magnitudes),
            'min': np.min(magnitudes),
            'median': np.median(magnitudes),
            'q75': np.percentile(magnitudes, 75),
            'q25': np.percentile(magnitudes, 25)
        }
        
        # Stability score based on magnitude
        # Lower magnitudes are generally more stable
        if stats['mean'] < 1.0:
            stability_score = 1.0
        elif stats['mean'] < 5.0:
            stability_score = 0.8
        elif stats['mean'] < 10.0:
            stability_score = 0.6
        elif stats['mean'] < 20.0:
            stability_score = 0.4
        else:
            stability_score = 0.2
            
        stats['stability_score'] = stability_score
        
        self.diagnostics[f'{method_name}_flow_magnitude'] = stats
        return stats
    
    def analyze_jacobian_conditioning(self, jacobians, method_name="Unknown"):
        """
        Analyze Jacobian conditioning for numerical stability
        
        Args:
            jacobians: List of Jacobian matrices
            method_name: Name of the method being analyzed
            
        Returns:
            dict: Conditioning statistics
        """
        if not jacobians or len(jacobians) == 0:
            return {'mean': np.inf, 'std': 0, 'max': np.inf, 'min': np.inf, 'stability_score': 0}
            
        # Compute condition numbers
        condition_numbers = []
        for jac in jacobians:
            try:
                cond_num = cond(jac)
                if np.isfinite(cond_num):
                    condition_numbers.append(cond_num)
            except (np.linalg.LinAlgError, ValueError):
                condition_numbers.append(np.inf)
        
        if not condition_numbers:
            return {'mean': np.inf, 'std': 0, 'max': np.inf, 'min': np.inf, 'stability_score': 0}
            
        condition_numbers = np.array(condition_numbers)
        finite_mask = np.isfinite(condition_numbers)
        
        if not np.any(finite_mask):
            return {'mean': np.inf, 'std': 0, 'max': np.inf, 'min': np.inf, 'stability_score': 0}
            
        finite_conditions = condition_numbers[finite_mask]
        
        stats = {
            'mean': np.mean(finite_conditions),
            'std': np.std(finite_conditions),
            'max': np.max(finite_conditions),
            'min': np.min(finite_conditions),
            'median': np.median(finite_conditions),
            'q75': np.percentile(finite_conditions, 75),
            'q25': np.percentile(finite_conditions, 25),
            'log_mean': np.log10(np.mean(finite_conditions))
        }
        
        # Stability score based on condition number
        # Lower condition numbers are more stable
        log_mean = stats['log_mean']
        if log_mean < 2:  # condition < 100
            stability_score = 1.0
        elif log_mean < 3:  # condition < 1000
            stability_score = 0.8
        elif log_mean < 4:  # condition < 10000
            stability_score = 0.6
        elif log_mean < 6:  # condition < 1e6
            stability_score = 0.4
        else:
            stability_score = 0.2
            
        stats['stability_score'] = stability_score
        
        self.diagnostics[f'{method_name}_jacobian_conditioning'] = stats
        return stats
    
    def analyze_numerical_stability(self, particles, flow_field, jacobians, method_name="Unknown"):
        """
        Comprehensive numerical stability analysis
        
        Args:
            particles: Particle positions (N x dim)
            flow_field: Flow field (N x dim)
            jacobians: List of Jacobian matrices
            method_name: Name of the method being analyzed
            
        Returns:
            dict: Comprehensive stability analysis
        """
        # Flow magnitude analysis
        flow_stats = self.analyze_flow_magnitude(flow_field, method_name)
        
        # Jacobian conditioning analysis
        jacobian_stats = self.analyze_jacobian_conditioning(jacobians, method_name)
        
        # Particle spread analysis
        particle_spread = self.analyze_particle_spread(particles, method_name)
        
        # Combined stability score
        combined_score = (
            flow_stats['stability_score'] * 0.4 +
            jacobian_stats['stability_score'] * 0.4 +
            particle_spread['stability_score'] * 0.2
        )
        
        stability_analysis = {
            'flow_magnitude': flow_stats,
            'jacobian_conditioning': jacobian_stats,
            'particle_spread': particle_spread,
            'combined_stability_score': combined_score,
            'method_name': method_name
        }
        
        self.diagnostics[f'{method_name}_comprehensive'] = stability_analysis
        return stability_analysis
    
    def analyze_particle_spread(self, particles, method_name="Unknown"):
        """
        Analyze particle spread for diversity assessment
        
        Args:
            particles: Particle positions (N x dim)
            method_name: Name of the method being analyzed
            
        Returns:
            dict: Particle spread statistics
        """
        if particles.size == 0:
            return {'mean_distance': 0, 'std_distance': 0, 'stability_score': 0}
            
        # Compute pairwise distances
        N = len(particles)
        distances = []
        
        for i in range(N):
            for j in range(i+1, N):
                dist = norm(particles[i] - particles[j])
                distances.append(dist)
        
        distances = np.array(distances)
        
        stats = {
            'mean_distance': np.mean(distances),
            'std_distance': np.std(distances),
            'max_distance': np.max(distances),
            'min_distance': np.min(distances),
            'median_distance': np.median(distances)
        }
        
        # Stability score based on particle spread
        # Moderate spread is ideal (not too clustered, not too spread)
        mean_dist = stats['mean_distance']
        if 0.5 < mean_dist < 2.0:
            stability_score = 1.0
        elif 0.2 < mean_dist < 5.0:
            stability_score = 0.8
        elif 0.1 < mean_dist < 10.0:
            stability_score = 0.6
        else:
            stability_score = 0.4
            
        stats['stability_score'] = stability_score
        
        self.diagnostics[f'{method_name}_particle_spread'] = stats
        return stats
    
    def plot_stability_diagnostics(self, save_path=None):
        """
        Plot comprehensive stability diagnostics
        """
        if not self.diagnostics:
            print("No diagnostics data to plot.")
            return
            
        # Extract method names
        method_names = []
        for key in self.diagnostics.keys():
            if '_comprehensive' in key:
                method_name = key.replace('_comprehensive', '')
                method_names.append(method_name)
        
        if not method_names:
            print("No comprehensive diagnostics found.")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Stability Diagnostics Analysis', fontsize=18, fontweight='bold')
        
        # Plot 1: Flow Magnitude Comparison
        ax1 = axes[0, 0]
        flow_means = []
        flow_stds = []
        
        for method in method_names:
            if f'{method}_flow_magnitude' in self.diagnostics:
                stats = self.diagnostics[f'{method}_flow_magnitude']
                flow_means.append(stats['mean'])
                flow_stds.append(stats['std'])
            else:
                flow_means.append(0)
                flow_stds.append(0)
        
        bars1 = ax1.bar(method_names, flow_means, yerr=flow_stds, 
                       capsize=5, alpha=0.7, color=['red', 'blue', 'green', 'orange'])
        ax1.set_title('Flow Magnitude Analysis', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Average Flow Magnitude', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='both', which='major', labelsize=12)
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Jacobian Conditioning Comparison
        ax2 = axes[0, 1]
        cond_means = []
        cond_stds = []
        
        for method in method_names:
            if f'{method}_jacobian_conditioning' in self.diagnostics:
                stats = self.diagnostics[f'{method}_jacobian_conditioning']
                cond_means.append(stats['log_mean'])
                cond_stds.append(stats['std'])
            else:
                cond_means.append(0)
                cond_stds.append(0)
        
        bars2 = ax2.bar(method_names, cond_means, yerr=cond_stds,
                       capsize=5, alpha=0.7, color=['red', 'blue', 'green', 'orange'])
        ax2.set_title('Jacobian Conditioning Analysis', fontsize=16, fontweight='bold')
        ax2.set_ylabel('Log10(Condition Number)', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='both', which='major', labelsize=12)
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Stability Scores Comparison
        ax3 = axes[1, 0]
        stability_scores = []
        
        for method in method_names:
            if f'{method}_comprehensive' in self.diagnostics:
                score = self.diagnostics[f'{method}_comprehensive']['combined_stability_score']
                stability_scores.append(score)
            else:
                stability_scores.append(0)
        
        bars3 = ax3.bar(method_names, stability_scores, alpha=0.7, 
                       color=['red', 'blue', 'green', 'orange'])
        ax3.set_title('Combined Stability Scores', fontsize=16, fontweight='bold')
        ax3.set_ylabel('Stability Score (0-1)', fontsize=14, fontweight='bold')
        ax3.set_ylim(0, 1)
        ax3.tick_params(axis='both', which='major', labelsize=12)
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars3, stability_scores):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{score:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # Plot 4: Particle Spread Analysis
        ax4 = axes[1, 1]
        spread_means = []
        spread_stds = []
        
        for method in method_names:
            if f'{method}_particle_spread' in self.diagnostics:
                stats = self.diagnostics[f'{method}_particle_spread']
                spread_means.append(stats['mean_distance'])
                spread_stds.append(stats['std_distance'])
            else:
                spread_means.append(0)
                spread_stds.append(0)
        
        bars4 = ax4.bar(method_names, spread_means, yerr=spread_stds,
                       capsize=5, alpha=0.7, color=['red', 'blue', 'green', 'orange'])
        ax4.set_title('Particle Spread Analysis', fontsize=16, fontweight='bold')
        ax4.set_ylabel('Average Inter-Particle Distance', fontsize=14, fontweight='bold')
        ax4.tick_params(axis='both', which='major', labelsize=12)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Stability diagnostics plot saved to: {save_path}")
        
        plt.show()
    
    def generate_stability_report(self, save_path=None):
        """
        Generate comprehensive stability analysis report
        """
        if not self.diagnostics:
            print("No diagnostics data to report.")
            return
            
        report = []
        report.append("# Stability Diagnostics Report\n")
        
        report.append("## Overview")
        report.append("This report provides comprehensive stability analysis for particle flow methods.")
        report.append("The analysis includes flow magnitude, Jacobian conditioning, and particle spread diagnostics.\n")
        
        # Extract method names
        method_names = []
        for key in self.diagnostics.keys():
            if '_comprehensive' in key:
                method_name = key.replace('_comprehensive', '')
                method_names.append(method_name)
        
        report.append("## Methods Analyzed")
        for method in method_names:
            report.append(f"- **{method.upper()}**: {method.replace('_', ' ').title()}")
        report.append("")
        
        report.append("## Detailed Analysis\n")
        
        for method in method_names:
            report.append(f"### {method.upper()}")
            
            # Flow magnitude analysis
            if f'{method}_flow_magnitude' in self.diagnostics:
                flow_stats = self.diagnostics[f'{method}_flow_magnitude']
                report.append(f"**Flow Magnitude Analysis:**")
                report.append(f"- Mean: {flow_stats['mean']:.3f}")
                report.append(f"- Std: {flow_stats['std']:.3f}")
                report.append(f"- Max: {flow_stats['max']:.3f}")
                report.append(f"- Stability Score: {flow_stats['stability_score']:.3f}")
                report.append("")
            
            # Jacobian conditioning analysis
            if f'{method}_jacobian_conditioning' in self.diagnostics:
                cond_stats = self.diagnostics[f'{method}_jacobian_conditioning']
                report.append(f"**Jacobian Conditioning Analysis:**")
                report.append(f"- Mean Condition Number: {cond_stats['mean']:.2e}")
                report.append(f"- Log10 Mean: {cond_stats['log_mean']:.2f}")
                report.append(f"- Stability Score: {cond_stats['stability_score']:.3f}")
                report.append("")
            
            # Particle spread analysis
            if f'{method}_particle_spread' in self.diagnostics:
                spread_stats = self.diagnostics[f'{method}_particle_spread']
                report.append(f"**Particle Spread Analysis:**")
                report.append(f"- Mean Distance: {spread_stats['mean_distance']:.3f}")
                report.append(f"- Std Distance: {spread_stats['std_distance']:.3f}")
                report.append(f"- Stability Score: {spread_stats['stability_score']:.3f}")
                report.append("")
            
            # Combined stability score
            if f'{method}_comprehensive' in self.diagnostics:
                combined_score = self.diagnostics[f'{method}_comprehensive']['combined_stability_score']
                report.append(f"**Combined Stability Score: {combined_score:.3f}**")
                report.append("")
        
        report.append("## Stability Recommendations\n")
        
        # Find best performing method
        best_method = None
        best_score = 0
        
        for method in method_names:
            if f'{method}_comprehensive' in self.diagnostics:
                score = self.diagnostics[f'{method}_comprehensive']['combined_stability_score']
                if score > best_score:
                    best_score = score
                    best_method = method
        
        if best_method:
            report.append(f"**Best Performing Method**: {best_method.upper()}")
            report.append(f"**Stability Score**: {best_score:.3f}")
            report.append("")
        
        report.append("### General Guidelines:")
        report.append("- **Flow Magnitude < 1.0**: Excellent stability")
        report.append("- **Flow Magnitude 1.0-5.0**: Good stability")
        report.append("- **Flow Magnitude 5.0-10.0**: Moderate stability")
        report.append("- **Flow Magnitude > 10.0**: Poor stability")
        report.append("")
        report.append("- **Condition Number < 100**: Excellent numerical stability")
        report.append("- **Condition Number 100-1000**: Good numerical stability")
        report.append("- **Condition Number 1000-10000**: Moderate numerical stability")
        report.append("- **Condition Number > 10000**: Poor numerical stability")
        report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Stability report saved to: {save_path}")
        
        print(report_text)
        return report_text


# Create EDHFlow and LEDHFlow wrapper classes using imported functions
class SSMMeasurementModelAdapter:
    """Adapter to convert SSM interface to measurement_model interface"""
    def __init__(self, ssm):
        self.ssm = ssm
    
    def h_func(self, x):
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        dim, n_particles = x.shape
        zdim = self.ssm.dim_y
        h = np.zeros((zdim, n_particles))
        for p in range(n_particles):
            h[:, p] = self.ssm.observation_model(x[:, p])
        return h
    
    def dh_dx_func(self, x):
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        dim, n_particles = x.shape
        zdim = self.ssm.dim_y
        H = np.zeros((zdim, dim, n_particles))
        for p in range(n_particles):
            H[:, :, p] = self.ssm.observation_jacobian(x[:, p])
        return H

class EDHFlow:
    """EDH implementation using calculate_slope_edh from pfpf_ledh_complete"""
    def __init__(self, ssm):
        self.ssm = ssm
        self.measurement_model = SSMMeasurementModelAdapter(ssm)
    
    def compute_flow(self, particles, observation, lambda_val, prior_mean=None, prior_cov=None):
        N, dim_x = particles.shape
        if prior_mean is None:
            prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if prior_cov.ndim == 0:
                prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1:
                prior_cov = np.diag(prior_cov)
            # Ensure 2D array for condition number check
            if prior_cov.ndim == 2 and prior_cov.shape[0] > 0:
                if np.linalg.cond(prior_cov) > 1e12:
                    prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        xp = particles.T
        vg = {'xp': xp, 'PP': prior_cov, 'mu_0': prior_mean,
              'xp_auxiliary_individual': np.tile(prior_mean[:, np.newaxis], (1, N))}
        ps = {'measurement_model': self.measurement_model, 'R': self.ssm.R, 'Q': self.ssm.Q}
        step_size = 0.01
        slope, _ = calculate_slope_edh(observation, vg, ps, lambda_val, step_size)
        return slope.T
    
    def compute_flow_magnitude(self, particles, observation, lambda_val, prior_mean=None, prior_cov=None):
        flow = self.compute_flow(particles, observation, lambda_val, prior_mean, prior_cov)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, lambda_val, prior_mean=None, prior_cov=None):
        if prior_mean is None:
            prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if prior_cov.ndim == 0:
                prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1:
                prior_cov = np.diag(prior_cov)
            # Ensure 2D array for condition number check
            if prior_cov.ndim == 2 and prior_cov.shape[0] > 0:
                if np.linalg.cond(prior_cov) > 1e12:
                    prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        x_mean = prior_mean
        H_mean = self.ssm.observation_jacobian(x_mean)
        PP = prior_cov
        R = self.ssm.R
        S = PP @ H_mean.T
        A = -0.5 * S @ np.linalg.solve(lambda_val * H_mean @ S + R, H_mean)
        return cond(A)

class LEDHFlow:
    """LEDH implementation using calculate_slope_ledh from pfpf_ledh_complete"""
    def __init__(self, ssm):
        self.ssm = ssm
        self.measurement_model = SSMMeasurementModelAdapter(ssm)
    
    def compute_flow(self, particles, observation, lambda_val, prior_means=None, prior_covs=None):
        N, dim_x = particles.shape
        if prior_means is None:
            linearization_points = particles.copy()
        else:
            linearization_points = prior_means
        if prior_covs is None:
            global_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if global_cov.ndim == 0:
                global_cov = np.array([[global_cov]])
            elif global_cov.ndim == 1:
                global_cov = np.diag(global_cov)
            # Ensure 2D array for condition number check
            if global_cov.ndim == 2 and global_cov.shape[0] > 0:
                if np.linalg.cond(global_cov) > 1e12:
                    global_cov += 1e-6 * np.eye(global_cov.shape[0])
            prior_covs = np.tile(global_cov[None, :, :], (N, 1, 1))
        xp = particles.T
        xp_linearization = linearization_points.T
        vg = {'xp': xp, 'xp_auxiliary_individual': xp_linearization,
              'PP_all': np.transpose(prior_covs, (1, 2, 0)),
              'mu_0_all': xp_linearization, 'M_prior_all': xp_linearization}
        ps = {'measurement_model': self.measurement_model, 'R': self.ssm.R, 'Q': self.ssm.Q}
        step_size = 0.01
        slope, _ = calculate_slope_ledh(observation, vg, ps, lambda_val, step_size)
        return slope.T
    
    def compute_flow_magnitude(self, particles, observation, lambda_val, prior_means=None, prior_covs=None):
        flow = self.compute_flow(particles, observation, lambda_val, prior_means, prior_covs)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, lambda_val, prior_means=None, prior_covs=None):
        if prior_means is None:
            linearization_points = particles.copy()
        else:
            linearization_points = prior_means
        if prior_covs is None:
            global_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if global_cov.ndim == 0:
                global_cov = np.array([[global_cov]])
            elif global_cov.ndim == 1:
                global_cov = np.diag(global_cov)
            # Ensure 2D array for condition number check
            if global_cov.ndim == 2 and global_cov.shape[0] > 0:
                if np.linalg.cond(global_cov) > 1e12:
                    global_cov += 1e-6 * np.eye(global_cov.shape[0])
            prior_covs = np.tile(global_cov[None, :, :], (len(particles), 1, 1))
        conditioning_numbers = []
        R = self.ssm.R
        for i in range(len(particles)):
            x_lin = linearization_points[i]
            PP = prior_covs[i]
            H_i = self.ssm.observation_jacobian(x_lin)
            PP_HiTranspose = PP @ H_i.T
            A_i = -0.5 * PP_HiTranspose @ np.linalg.solve(lambda_val * H_i @ PP_HiTranspose + R, H_i)
            conditioning_numbers.append(cond(A_i))
        return np.mean(conditioning_numbers)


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


class KernelPFFFlow:
    """
    Kernel-embedded Particle Flow Filter implementation
    """
    
    def __init__(self, ssm, kernel_type='scalar'):
        self.ssm = ssm
        self.kernel_type = kernel_type
        
    def compute_flow(self, particles, observation, s, prior_mean=None, prior_cov=None):
        """
        Compute Kernel PFF flow field with pseudo-time integration
        
        Args:
            particles: Prior particles (N, dim_x)
            observation: Current observation (dim_y,)
            s: Pseudo-time parameter (lambda) [0, 1]
            prior_mean: Prior mean (dim_x,) - optional, computed from particles if None
            prior_cov: Prior covariance (dim_x, dim_x) - optional, computed from particles if None
        """
        N, dim_x = particles.shape
        
        # Compute prior statistics if not provided
        if prior_mean is None:
            prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if prior_cov.ndim == 0:
                prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1:
                prior_cov = np.diag(prior_cov)
            # Ensure 2D array for condition number check
            if prior_cov.ndim == 2 and prior_cov.shape[0] > 0:
                if np.linalg.cond(prior_cov) > 1e12:
                    prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        
        # Pre-compute R_inv and Q_inv with regularization for singular matrices
        try:
            R_inv = np.linalg.inv(self.ssm.R)
        except np.linalg.LinAlgError:
            eps = 1e-6
            R_reg = self.ssm.R + eps * np.eye(self.ssm.dim_y)
            R_inv = np.linalg.inv(R_reg)
        
        try:
            Q_inv = np.linalg.inv(self.ssm.Q)
        except np.linalg.LinAlgError:
            eps = 1e-6
            Q_reg = self.ssm.Q + eps * np.eye(dim_x)
            Q_inv = np.linalg.inv(Q_reg)
        
        # Compute gradients: grad = grad_likelihood + grad_prior (Hu 2021 Algorithm 1)
        grads = np.zeros_like(particles)
        
        for i in range(N):
            x = particles[i]
            y_pred = self.ssm.observation_model(x)
            innovation = observation - y_pred
            
            # Gradient of log-likelihood: ∇ log p(z|x) = H^T R^{-1} (z - h(x))
            H = self.ssm.observation_jacobian(x)
            grad_likelihood = H.T @ (R_inv @ innovation)
            
            # Gradient of log-prior: ∇ log p(x) = -Q^{-1} (x - μ_0)
            # For pseudo-time integration, we use: -B^{-1} (x - prior_mean)
            grad_prior = -np.linalg.solve(prior_cov, x - prior_mean)
            
            # Total gradient with λ tempering (Hu 2021 Algorithm 1)
            # Use pseudo-time s to temper likelihood: ∇ log π_λ(x) = ∇ log p_0(x) + λ ∇ log p(y|x)
            # This creates a bridge from prior (s=0) to posterior (s=1)
            grads[i] = s * grad_likelihood + grad_prior
        
        # Use prior covariance as preconditioner B (Hu 2021, not identity matrix)
        B = prior_cov
        
        # Compute kernel flow
        if self.kernel_type == 'scalar':
            # Use scalar kernel flow with adaptive bandwidth (median trick)
            flow = scalar_kernel_flow(particles, grads, B, bandwidth=None)
        else:  # diagonal
            # Use diagonal kernel flow with adaptive bandwidths
            # For diagonal kernel, use sqrt of diagonal of B for bandwidths (Hu 2021)
            # This is critical: diagonal kernel needs per-dimension bandwidths based on prior covariance
            sigma = np.sqrt(np.clip(np.diag(B), 1e-12, None))
            # Convert sigma to bandwidths: bandwidth = sigma * sqrt(2) as in create_comprehensive_figure.py
            bandwidths = sigma * np.sqrt(2.0)
            flow = diagonal_kernel_flow(particles, grads, B, bandwidths=bandwidths)
            
        return flow
    
    def compute_flow_magnitude(self, particles, observation, s):
        """Compute flow field magnitude"""
        flow = self.compute_flow(particles, observation, s)
        return np.mean(norm(flow, axis=1))
    
    def compute_jacobian_conditioning(self, particles, observation, s, prior_mean=None, prior_cov=None):
        """Compute Jacobian conditioning (kernel-specific)"""
        # Compute prior statistics if not provided
        if prior_mean is None:
            prior_mean = np.mean(particles, axis=0)
        if prior_cov is None:
            prior_cov = np.cov(particles.T, ddof=1)
            # Handle 1D case where cov returns a scalar
            if prior_cov.ndim == 0:
                prior_cov = np.array([[prior_cov]])
            elif prior_cov.ndim == 1:
                prior_cov = np.diag(prior_cov)
            # Ensure 2D array for condition number check
            if prior_cov.ndim == 2 and prior_cov.shape[0] > 0:
                if np.linalg.cond(prior_cov) > 1e12:
                    prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
        
        # Pre-compute R_inv with regularization for singular matrices
        try:
            R_inv = np.linalg.inv(self.ssm.R)
        except np.linalg.LinAlgError:
            # R is singular, use regularization
            eps = 1e-6
            R_reg = self.ssm.R + eps * np.eye(self.ssm.dim_y)
            R_inv = np.linalg.inv(R_reg)
        
        try:
            Q_inv = np.linalg.inv(self.ssm.Q)
        except np.linalg.LinAlgError:
            eps = 1e-6
            Q_reg = self.ssm.Q + eps * np.eye(self.ssm.dim_x)
            Q_inv = np.linalg.inv(Q_reg)
        
        conditioning_numbers = []
        
        for i in range(len(particles)):
            x = particles[i]
            H = self.ssm.observation_jacobian(x)
            
            # Kernel-specific conditioning: A = H^T R^{-1} H + B^{-1}
            # Use prior_cov as B (preconditioner)
            try:
                B_inv = np.linalg.inv(prior_cov)
            except np.linalg.LinAlgError:
                eps = 1e-6
                B_reg = prior_cov + eps * np.eye(prior_cov.shape[0])
                B_inv = np.linalg.inv(B_reg)
            
            A_kernel = H.T @ R_inv @ H + B_inv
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
            ssm: SSM instance (created from doucet09_sv_model or range_bearing_model)
            ssm_name: Name of the SSM for result storage
            n_particles: Number of particles to use
            test_conditions: List of test condition values (e.g., different observations)
            seed: Random seed
        """
        np.random.seed(seed)
        print(f"Running EDH, LEDH, and Kernel PFF comparison for {ssm_name}...")
        
        # Pre-compute Q_inv and R_inv with regularization for singular matrices
        # This is needed for stability diagnostics (conditioning analysis)
        # Range-Bearing models have singular Q matrices (rank-deficient), so we need regularization
        try:
            Q_inv = np.linalg.inv(ssm.Q)
        except np.linalg.LinAlgError:
            # Q is singular (e.g., Range-Bearing model), use regularization
            eps = 1e-6
            Q_reg = ssm.Q + eps * np.eye(ssm.dim_x)
            Q_inv = np.linalg.inv(Q_reg)
            # Alternative: use pseudo-inverse for semi-positive definite Q
            # Q_inv = np.linalg.pinv(ssm.Q)
        
        try:
            R_inv = np.linalg.inv(ssm.R)
        except np.linalg.LinAlgError:
            # R is singular (unlikely but handle it)
            eps = 1e-6
            R_reg = ssm.R + eps * np.eye(ssm.dim_y)
            R_inv = np.linalg.inv(R_reg)
        
        results = {
            'edh': {'flow_magnitude': [], 'conditioning': [], 'stability': [], 
                   'mae': [], 'mse': [], 'rmse': [], 'r2': []},
            'ledh': {'flow_magnitude': [], 'conditioning': [], 'stability': [],
                    'mae': [], 'mse': [], 'rmse': [], 'r2': []},
            'kernel_scalar': {'flow_magnitude': [], 'conditioning': [], 'stability': [],
                            'mae': [], 'mse': [], 'rmse': [], 'r2': []},
            'kernel_diagonal': {'flow_magnitude': [], 'conditioning': [], 'stability': [],
                               'mae': [], 'mse': [], 'rmse': [], 'r2': []}
        }
        
        # Generate test particles appropriate for the SSM
        # For kernel PFF methods, use more particles for better performance
        kernel_pff_n_particles = n_particles * 3  # Use 3x particles for kernel PFF
        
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
        
        # Generate ground truth states for accuracy evaluation
        # Use the mean of particles as a proxy for ground truth, or generate from observation
        # NOTE: Ground truth construction is ad-hoc and may bias results
        # The current approach constructs "pseudo-ground-truth" from observations:
        # - SV: Uses heuristic log(|return| + eps) which approximates MAP, not true posterior mean
        # - RB: Assumes zero velocity and inverts observation to position (not unique)
        # This favors EDH/LEDH (which push particles toward observation-inferred states)
        # over Kernel PFF (which balances prior and likelihood more conservatively)
        # For fair comparison, should use actual simulated trajectories from SSM models
        ground_truth_states = []
        for i, observation in enumerate(test_conditions):
            observation = np.array(observation)
            # For ground truth, we'll use the observation to infer a reasonable state
            # This is a simplified approach - in practice, you'd have actual ground truth
            if ssm_name == 'StochasticVolatility':
                # SV: observation is return, state is log-volatility
                # Use observation to estimate state (simplified)
                # NOTE: This is NOT the true posterior mean, just an ad-hoc approximation
                gt_state = np.array([np.log(np.abs(observation[0]) + 0.1)])
            elif ssm_name == 'RangeBearing':
                # RB: observation is [range, bearing], state is [x, y, vx, vy]
                # Convert range/bearing to position
                # NOTE: This assumes zero velocity and is NOT unique - many states satisfy the observation
                r, theta = observation[0], observation[1]
                gt_x = r * np.cos(theta)
                gt_y = r * np.sin(theta)
                gt_state = np.array([gt_x, gt_y, 0.0, 0.0])  # Assume zero velocity
            else:
                # Generic: use observation as state estimate (for 1D case)
                gt_state = observation.copy() if observation.shape[0] == ssm.dim_x else np.mean(particles, axis=0)
            ground_truth_states.append(gt_state)
        
        for i, observation in enumerate(test_conditions):
            observation = np.array(observation)
            ground_truth = ground_truth_states[i]
            
            # Test each method
            methods = {
                'edh': EDHFlow(ssm),
                'ledh': LEDHFlow(ssm),
                'kernel_scalar': KernelPFFFlow(ssm, 'scalar'),
                'kernel_diagonal': KernelPFFFlow(ssm, 'diagonal')
            }
            
            for method_name, method in methods.items():
                # For kernel PFF methods, use more particles for better performance
                if method_name in ['kernel_scalar', 'kernel_diagonal']:
                    # Generate more particles for kernel PFF (3x the base number)
                    kernel_particles = np.random.randn(kernel_pff_n_particles, ssm.dim_x)
                    if ssm_name == 'StochasticVolatility':
                        kernel_particles = kernel_particles * 0.5
                    elif ssm_name == 'RangeBearing':
                        kernel_particles[:, 0] += 10.0
                        kernel_particles[:, 1] += 5.0
                        kernel_particles[:, 2] += 0.5
                        kernel_particles[:, 3] += 0.3
                    else:
                        kernel_particles = kernel_particles * 0.5
                    method_particles = kernel_particles
                else:
                    method_particles = particles
                
                # Compute prior statistics for EDH/LEDH
                prior_mean = np.mean(method_particles, axis=0)
                prior_cov = np.cov(method_particles.T, ddof=1)
                # Handle 1D case where cov returns a scalar
                if prior_cov.ndim == 0:
                    prior_cov = np.array([[prior_cov]])
                elif prior_cov.ndim == 1:
                    prior_cov = np.diag(prior_cov)
                # Ensure 2D array for condition number check
                if prior_cov.ndim == 2 and prior_cov.shape[0] > 0:
                    if np.linalg.cond(prior_cov) > 1e12:
                        prior_cov += 1e-6 * np.eye(prior_cov.shape[0])
                
                # Use lambda=1.0 for kernel PFF to reach full posterior (Hu 2021)
                # EDH/LEDH can use lambda=0.5 as they handle integration internally
                lambda_val = 1.0 if method_name in ['kernel_scalar', 'kernel_diagonal'] else 0.5
                
                # Compute flow field for detailed analysis
                if method_name == 'edh':
                    flow_field = method.compute_flow(method_particles, observation, lambda_val, prior_mean, prior_cov)
                elif method_name == 'ledh':
                    flow_field = method.compute_flow(method_particles, observation, lambda_val, None, None)
                else:
                    # Kernel PFF: use pseudo-time integration from 0 to lambda_val=1.0 (full posterior)
                    x_current = method_particles.copy()
                    n_steps = 100
                    step_size = lambda_val / n_steps  # 1.0/100 = 0.01
                    
                    # Iterate from lambda=0 to lambda=1.0 using midpoint method
                    for step in range(n_steps):
                        lambda_current = (step + 0.5) * step_size  # Midpoint method for better accuracy
                        flow_step = method.compute_flow(x_current, observation, lambda_current, prior_mean, prior_cov)
                        
                        # Adaptive step size for stability
                        flow_mag = np.mean(norm(flow_step, axis=1))
                        step_size_adaptive = step_size * min(1.0, 20.0 / max(flow_mag, 1e-6))
                        x_current = x_current + step_size_adaptive * flow_step
                    
                    flow_field = x_current - method_particles
                
                flow_mag = np.mean(norm(flow_field, axis=1))
                
                # Compute conditioning
                if method_name == 'edh':
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, prior_mean, prior_cov)
                elif method_name == 'ledh':
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, None, None)
                else:
                    # Kernel PFF: use prior_cov for conditioning analysis
                    conditioning = method.compute_jacobian_conditioning(method_particles, observation, lambda_val, prior_mean, prior_cov)
                
                # Compute posterior estimate from flow
                # Apply flow to particles to get posterior particles
                posterior_particles = method_particles + flow_field
                # Compute posterior mean estimate
                posterior_estimate = np.mean(posterior_particles, axis=0)
                
                # Compute accuracy metrics
                # Ensure dimensions match
                if ground_truth.shape[0] != posterior_estimate.shape[0]:
                    # Pad or truncate to match
                    min_dim = min(ground_truth.shape[0], posterior_estimate.shape[0])
                    ground_truth_eval = ground_truth[:min_dim]
                    posterior_estimate_eval = posterior_estimate[:min_dim]
                else:
                    ground_truth_eval = ground_truth
                    posterior_estimate_eval = posterior_estimate
                
                # MAE (Mean Absolute Error) - relative to pseudo-ground-truth
                # NOTE: This measures distance to ad-hoc observation-inferred state, not true filtering accuracy
                mae = np.mean(np.abs(ground_truth_eval - posterior_estimate_eval))
                
                # MSE (Mean Squared Error) - relative to pseudo-ground-truth
                mse = np.mean((ground_truth_eval - posterior_estimate_eval) ** 2)
                
                # RMSE (Root Mean Squared Error) - relative to pseudo-ground-truth
                rmse = np.sqrt(mse)
                
                # R² (Coefficient of Determination) - relative to pseudo-ground-truth
                ss_res = np.sum((ground_truth_eval - posterior_estimate_eval) ** 2)
                ss_tot = np.sum((ground_truth_eval - np.mean(ground_truth_eval)) ** 2)
                if ss_tot > 1e-10:
                    r2 = 1 - (ss_res / ss_tot)
                    r2 = max(0, min(1, r2))  # Clamp to [0, 1]
                else:
                    r2 = 0.0
                
                # Collect jacobians for stability diagnostics
                jacobians = []
                for j in range(len(particles)):
                    x = particles[j]
                    H = ssm.observation_jacobian(x)
                    # Create matrix for conditioning analysis
                    # Use pre-computed Q_inv and R_inv (with regularization for singular matrices)
                    A = H.T @ R_inv @ H + Q_inv
                    jacobians.append(A)
                
                # Store for detailed analysis
                flow_fields_all[method_name].append(flow_field)
                jacobians_all[method_name].extend(jacobians)
                
                results[method_name]['flow_magnitude'].append(flow_mag)
                results[method_name]['conditioning'].append(conditioning)
                results[method_name]['mae'].append(mae)
                results[method_name]['mse'].append(mse)
                results[method_name]['rmse'].append(rmse)
                results[method_name]['r2'].append(r2)
                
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
        
        # Create figure with 3x4 layout (12 subplots)
        # Row 1: Accuracy metrics (MSE, MAE, RMSE, R²)
        # Row 2: Stability metrics (Flow Magnitude, Conditioning, Stability, Combined)
        # Row 3: Condition-specific metrics (4 conditions)
        fig, axes = plt.subplots(3, 4, figsize=(20, 12))
        if len(ssm_names) == 1:
            fig.suptitle(f'EDH, LEDH, and Kernel PFF Comparison: {ssm_names[0]}', 
                        fontsize=16, fontweight='bold', y=1.02)
        else:
            fig.suptitle('EDH, LEDH, and Kernel PFF Comparison: Combined Results', 
                        fontsize=16, fontweight='bold', y=1.02)
        
        x_pos = np.arange(len(method_labels))
        width = 0.6  # Thinner bars
        
        # Collect data from all SSMs
        all_avg_mae = []
        all_avg_mse = []
        all_avg_rmse = []
        all_avg_r2 = []
        all_avg_flow_mag = []
        all_avg_conditioning = []
        all_avg_stability = []
        all_condition_mae = [[] for _ in range(4)]  # For 4 conditions
        all_condition_stability = [[] for _ in range(4)]  # For 4 conditions
        
        for ssm_name in ssm_names:
            results = self.results[ssm_name]
            n_conditions = len(results['edh']['flow_magnitude'])
            
            # Calculate average metrics for each method
            avg_mae = [np.nanmean(results[method]['mae']) for method in methods]
            avg_mse = [np.nanmean(results[method]['mse']) for method in methods]
            avg_rmse = [np.nanmean(results[method]['rmse']) for method in methods]
            avg_r2 = [np.nanmean(results[method]['r2']) for method in methods]
            avg_flow_mag = [np.nanmean(results[method]['flow_magnitude']) for method in methods]
            avg_conditioning = [np.nanmean(results[method]['conditioning']) for method in methods]
            avg_stability = [np.mean(results[method]['stability']) for method in methods]
            
            all_avg_mae.append(avg_mae)
            all_avg_mse.append(avg_mse)
            all_avg_rmse.append(avg_rmse)
            all_avg_r2.append(avg_r2)
            all_avg_flow_mag.append(avg_flow_mag)
            all_avg_conditioning.append(avg_conditioning)
            all_avg_stability.append(avg_stability)
            
            # Collect condition-specific metrics
            for cond_idx in range(min(4, n_conditions)):
                cond_mae = [results[method]['mae'][cond_idx] 
                           if cond_idx < len(results[method]['mae']) 
                           else np.nan for method in methods]
                cond_stability = [results[method]['stability'][cond_idx] 
                                if cond_idx < len(results[method]['stability']) 
                                else 0.0 for method in methods]
                all_condition_mae[cond_idx].append(cond_mae)
                all_condition_stability[cond_idx].append(cond_stability)
        
        # Average across all SSMs if multiple
        if len(ssm_names) > 1:
            final_avg_mae = np.nanmean(all_avg_mae, axis=0)
            final_avg_mse = np.nanmean(all_avg_mse, axis=0)
            final_avg_rmse = np.nanmean(all_avg_rmse, axis=0)
            final_avg_r2 = np.nanmean(all_avg_r2, axis=0)
            final_avg_flow_mag = np.nanmean(all_avg_flow_mag, axis=0)
            final_avg_conditioning = np.nanmean(all_avg_conditioning, axis=0)
            final_avg_stability = np.mean(all_avg_stability, axis=0)
            final_condition_mae = [np.nanmean(cond_data, axis=0) if cond_data else [np.nan]*4 
                                  for cond_data in all_condition_mae]
            final_condition_stability = [np.mean(cond_data, axis=0) if cond_data else [0]*4 
                                         for cond_data in all_condition_stability]
        else:
            final_avg_mae = all_avg_mae[0]
            final_avg_mse = all_avg_mse[0]
            final_avg_rmse = all_avg_rmse[0]
            final_avg_r2 = all_avg_r2[0]
            final_avg_flow_mag = all_avg_flow_mag[0]
            final_avg_conditioning = all_avg_conditioning[0]
            final_avg_stability = all_avg_stability[0]
            final_condition_mae = [cond_data[0] if cond_data else [np.nan]*4 
                                  for cond_data in all_condition_mae]
            final_condition_stability = [cond_data[0] if cond_data else [0]*4 
                                       for cond_data in all_condition_stability]
        
        # Row 1: Accuracy metrics (MSE, MAE, RMSE, R²)
        # 1. MSE
        ax1 = axes[0, 0]
        bars1 = ax1.bar(x_pos, final_avg_mse, width, color=colors, alpha=0.8)
        ax1.set_title('Mean Squared Error (MSE)', fontweight='bold', fontsize=13)
        ax1.set_ylabel('MSE', fontsize=12)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax1.tick_params(axis='y', labelsize=10)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars1, final_avg_mse):
            if not np.isnan(value):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. MAE
        ax2 = axes[0, 1]
        bars2 = ax2.bar(x_pos, final_avg_mae, width, color=colors, alpha=0.8)
        ax2.set_title('Mean Absolute Error (MAE)', fontweight='bold', fontsize=13)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax2.tick_params(axis='y', labelsize=10)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars2, final_avg_mae):
            if not np.isnan(value):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. RMSE
        ax3 = axes[0, 2]
        bars3 = ax3.bar(x_pos, final_avg_rmse, width, color=colors, alpha=0.8)
        ax3.set_title('Root Mean Squared Error (RMSE)', fontweight='bold', fontsize=13)
        ax3.set_ylabel('RMSE', fontsize=12)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax3.tick_params(axis='y', labelsize=10)
        ax3.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars3, final_avg_rmse):
            if not np.isnan(value):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 4. R²
        ax4 = axes[0, 3]
        bars4 = ax4.bar(x_pos, final_avg_r2, width, color=colors, alpha=0.8)
        ax4.set_title('Coefficient of Determination (R²)', fontweight='bold', fontsize=13)
        ax4.set_ylabel('R²', fontsize=12)
        ax4.set_ylim([0, 1.1])
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax4.tick_params(axis='y', labelsize=10)
        ax4.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars4, final_avg_r2):
            if not np.isnan(value):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Row 2: Stability metrics (Flow Magnitude, Conditioning, Stability, Combined)
        # 1. Flow Magnitude
        ax5 = axes[1, 0]
        bars5 = ax5.bar(x_pos, final_avg_flow_mag, width, color=colors, alpha=0.8)
        ax5.set_title('Flow Magnitude', fontweight='bold', fontsize=13)
        ax5.set_ylabel('Magnitude', fontsize=12)
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax5.tick_params(axis='y', labelsize=10)
        ax5.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars5, final_avg_flow_mag):
            if not np.isnan(value):
                height = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 2. Conditioning
        ax6 = axes[1, 1]
        bars6 = ax6.bar(x_pos, final_avg_conditioning, width, color=colors, alpha=0.8)
        ax6.set_title('Jacobian Conditioning', fontweight='bold', fontsize=13)
        ax6.set_ylabel('Condition Number', fontsize=12)
        ax6.set_yscale('log')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax6.tick_params(axis='y', labelsize=10)
        ax6.grid(axis='y', alpha=0.3, linestyle='--', which='both')
        for bar, value in zip(bars6, final_avg_conditioning):
            if not np.isnan(value):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.2e}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 3. Stability Score
        ax7 = axes[1, 2]
        bars7 = ax7.bar(x_pos, final_avg_stability, width, color=colors, alpha=0.8)
        ax7.set_title('Stability Score', fontweight='bold', fontsize=13)
        ax7.set_ylabel('Score (0-1)', fontsize=12)
        ax7.set_ylim([0, 1.1])
        ax7.set_xticks(x_pos)
        ax7.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax7.tick_params(axis='y', labelsize=10)
        ax7.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars7, final_avg_stability):
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 4. Combined Accuracy-Stability (R² * Stability)
        ax8 = axes[1, 3]
        combined_score = final_avg_r2 * final_avg_stability
        bars8 = ax8.bar(x_pos, combined_score, width, color=colors, alpha=0.8)
        ax8.set_title('Combined Score (R² × Stability)', fontweight='bold', fontsize=13)
        ax8.set_ylabel('Score', fontsize=12)
        ax8.set_ylim([0, 1.1])
        ax8.set_xticks(x_pos)
        ax8.set_xticklabels(method_labels, fontsize=10, rotation=0, ha='center')
        ax8.tick_params(axis='y', labelsize=10)
        ax8.grid(axis='y', alpha=0.3, linestyle='--')
        for bar, value in zip(bars8, combined_score):
            if not np.isnan(value):
                height = bar.get_height()
                ax8.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Row 3: Condition-specific metrics (MAE and Stability for each condition)
        for cond_idx in range(4):
            ax = axes[2, cond_idx]
            
            # Get MAE and Stability values for this condition
            if cond_idx < len(final_condition_mae) and len(final_condition_mae[cond_idx]) > 0:
                cond_mae = final_condition_mae[cond_idx]
            else:
                cond_mae = [np.nan] * len(methods)
            
            if cond_idx < len(final_condition_stability) and len(final_condition_stability[cond_idx]) > 0:
                cond_stability = final_condition_stability[cond_idx]
            else:
                cond_stability = [0.0] * len(methods)
            
            # Create grouped bar chart
            x_pos_cond = np.arange(len(method_labels))
            width_group = 0.35
            
            # Normalize MAE for visualization (scale to 0-1 range for comparison)
            max_mae = np.nanmax(cond_mae) if np.any(~np.isnan(cond_mae)) else 1.0
            if max_mae > 0:
                cond_mae_norm = np.array([m / max_mae if not np.isnan(m) else 0 for m in cond_mae])
            else:
                cond_mae_norm = np.zeros(len(cond_mae))
            
            bars1_cond = ax.bar(x_pos_cond - width_group/2, cond_mae_norm, width_group, 
                               label='MAE (norm)', color=colors, alpha=0.6)
            bars2_cond = ax.bar(x_pos_cond + width_group/2, cond_stability, width_group,
                               label='Stability', color=colors, alpha=0.8)
            
            ax.set_title(f'Condition {cond_idx+1}', fontweight='bold', fontsize=13)
            ax.set_ylabel('Normalized Score', fontsize=11)
            ax.set_ylim([0, 1.1])
            ax.set_xticks(x_pos_cond)
            ax.set_xticklabels(method_labels, fontsize=9, rotation=0, ha='center')
            ax.tick_params(axis='y', labelsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.legend(fontsize=8, loc='upper right')
            
            # Add value labels for stability (more important)
            for bar, value in zip(bars2_cond, cond_stability):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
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
    print("Kernel PFF uses 3x particles for better performance")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = FlowComparisonAnalyzer()
    
    # Test 1: Stochastic Volatility Model
    print("\n" + "-" * 60)
    print("Testing Stochastic Volatility Model (Doucet 2009 Example 4)")
    print("-" * 60)
    sv_ssm = create_sv_ssm_from_model(phi=0.91, sigma=0.5, beta=0.5)
    sv_results = analyzer.run_comparison_experiment(
        ssm=sv_ssm,
        ssm_name='StochasticVolatility',
        n_particles=100  # Base particles, kernel PFF will use 300
    )
    
    # Test 2: Range-Bearing Model
    print("\n" + "-" * 60)
    print("Testing Range-Bearing Tracking Model")
    print("-" * 60)
    rb_ssm = create_rb_ssm_from_model(dt=0.1, sensor_pos=(0.0, 0.0), process_noise=0.1, obs_noise=0.05)
    rb_results = analyzer.run_comparison_experiment(
        ssm=rb_ssm,
        ssm_name='RangeBearing',
        n_particles=100  # Base particles, kernel PFF will use 300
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
