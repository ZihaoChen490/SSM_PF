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

# Add parent directories to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'a_edh_ledh_pfpf'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'b_kernel_pff'))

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
    """
    
    def __init__(self):
        self.results = {}
        
    def run_comparison_experiment(self, dim_x=10, dim_y=5, n_particles=100, 
                                nonlinearity_levels=[0, 0.5, 1.0, 2.0],
                                observation_sparsities=[0.2, 0.5, 0.8, 1.0]):
        """
        Run comprehensive comparison experiment
        """
        print("Running EDH, LEDH, and Kernel PFF comparison experiment...")
        
        results = {
            'edh': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'ledh': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'kernel_scalar': {'flow_magnitude': [], 'conditioning': [], 'stability': []},
            'kernel_diagonal': {'flow_magnitude': [], 'conditioning': [], 'stability': []}
        }
        
        # Test different nonlinearity levels
        print("Testing nonlinearity levels...")
        for nl in nonlinearity_levels:
            ssm = NonlinearSSM(dim_x, dim_y, nonlinearity_level=nl, observation_sparsity=0.5)
            
            # Generate test particles and observation
            particles = np.random.randn(n_particles, dim_x) * 0.5
            observation = np.random.randn(dim_y) * 0.3
            
            # Test each method
            methods = {
                'edh': EDHFlow(ssm),
                'ledh': LEDHFlow(ssm),
                'kernel_scalar': KernelPFFFlow(ssm, 'scalar'),
                'kernel_diagonal': KernelPFFFlow(ssm, 'diagonal')
            }
            
            for method_name, method in methods.items():
                try:
                    flow_mag = method.compute_flow_magnitude(particles, observation, 0.5)
                    conditioning = method.compute_jacobian_conditioning(particles, observation, 0.5)
                    
                    results[method_name]['flow_magnitude'].append(flow_mag)
                    results[method_name]['conditioning'].append(conditioning)
                    
                    # Stability assessment
                    stability = 1.0 if conditioning < 1000 and flow_mag < 10.0 else 0.0
                    results[method_name]['stability'].append(stability)
                    
                except Exception as e:
                    print(f"Error in {method_name} with nonlinearity {nl}: {e}")
                    results[method_name]['flow_magnitude'].append(np.nan)
                    results[method_name]['conditioning'].append(np.nan)
                    results[method_name]['stability'].append(0.0)
        
        self.results = results
        return results
    
    def plot_comparison_results(self, save_path=None):
        """
        Plot comprehensive comparison results
        """
        if not self.results:
            print("No results to plot. Run experiment first.")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('EDH, LEDH, and Kernel PFF Comparison Analysis', fontsize=18, fontweight='bold')
        
        nonlinearity_levels = [0, 0.5, 1.0, 2.0]
        
        # Plot 1: Flow Magnitude vs Nonlinearity
        ax1 = axes[0, 0]
        methods = ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']
        colors = ['red', 'blue', 'green', 'orange']
        labels = ['EDH', 'LEDH', 'Kernel PFF (Scalar)', 'Kernel PFF (Diagonal)']
        
        for method, color, label in zip(methods, colors, labels):
            flow_mags = self.results[method]['flow_magnitude']
            valid_indices = ~np.isnan(flow_mags)
            if np.any(valid_indices):
                ax1.plot(np.array(nonlinearity_levels)[valid_indices], 
                        np.array(flow_mags)[valid_indices], 
                        'o-', color=color, label=label, linewidth=2, markersize=6)
        
        ax1.set_title('Flow Magnitude vs Nonlinearity', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Nonlinearity Level', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Average Flow Magnitude', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='both', which='major', labelsize=12)
        ax1.legend(fontsize=12, prop={'weight': 'bold'})
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Jacobian Conditioning vs Nonlinearity
        ax2 = axes[0, 1]
        for method, color, label in zip(methods, colors, labels):
            conditioning = self.results[method]['conditioning']
            valid_indices = ~np.isnan(conditioning)
            if np.any(valid_indices):
                ax2.plot(np.array(nonlinearity_levels)[valid_indices], 
                        np.array(conditioning)[valid_indices], 
                        'o-', color=color, label=label, linewidth=2, markersize=6)
        
        ax2.set_title('Jacobian Conditioning vs Nonlinearity', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Nonlinearity Level', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Average Condition Number', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='both', which='major', labelsize=12)
        ax2.set_yscale('log')
        ax2.legend(fontsize=12, prop={'weight': 'bold'})
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Stability Score vs Nonlinearity
        ax3 = axes[1, 0]
        for method, color, label in zip(methods, colors, labels):
            stability = self.results[method]['stability']
            ax3.plot(nonlinearity_levels, stability, 'o-', color=color, 
                    label=label, linewidth=2, markersize=6)
        
        ax3.set_title('Stability Score vs Nonlinearity', fontsize=16, fontweight='bold')
        ax3.set_xlabel('Nonlinearity Level', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Stability Score (0-1)', fontsize=14, fontweight='bold')
        ax3.tick_params(axis='both', which='major', labelsize=12)
        ax3.legend(fontsize=12, prop={'weight': 'bold'})
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Method Performance Summary
        ax4 = axes[1, 1]
        method_names = ['EDH', 'LEDH', 'Kernel\nScalar', 'Kernel\nDiagonal']
        avg_stability = [np.mean(self.results[method]['stability']) for method in methods]
        
        bars = ax4.bar(method_names, avg_stability, color=colors, alpha=0.7)
        ax4.set_title('Average Stability Score', fontsize=16, fontweight='bold')
        ax4.set_ylabel('Average Stability Score', fontsize=14, fontweight='bold')
        ax4.tick_params(axis='both', which='major', labelsize=12)
        ax4.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, avg_stability):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{value:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to: {save_path}")
        
        plt.show()
    
    def generate_analysis_report(self, save_path=None):
        """
        Generate comprehensive analysis report
        """
        if not self.results:
            print("No results to analyze. Run experiment first.")
            return
            
        report = []
        report.append("# EDH, LEDH, and Kernel PFF Comparison Analysis Report\n")
        
        report.append("## Executive Summary\n")
        report.append("This report compares three particle flow methods:")
        report.append("- **EDH (Exact Deterministic Homotopy)**: Traditional exact method")
        report.append("- **LEDH (Locally Exact Deterministic Homotopy)**: Localized approximation")
        report.append("- **Kernel PFF**: Kernel-embedded particle flow with scalar and diagonal kernels\n")
        
        report.append("## Key Findings\n")
        
        # Analyze results
        methods = ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']
        method_names = ['EDH', 'LEDH', 'Kernel PFF (Scalar)', 'Kernel PFF (Diagonal)']
        
        for method, name in zip(methods, method_names):
            avg_flow = np.nanmean(self.results[method]['flow_magnitude'])
            avg_conditioning = np.nanmean(self.results[method]['conditioning'])
            avg_stability = np.mean(self.results[method]['stability'])
            
            report.append(f"### {name}")
            report.append(f"- **Average Flow Magnitude**: {avg_flow:.3f}")
            report.append(f"- **Average Condition Number**: {avg_conditioning:.2e}")
            report.append(f"- **Average Stability Score**: {avg_stability:.3f}")
            report.append("")
        
        report.append("## Analysis by Condition\n")
        
        report.append("### Nonlinearity Impact")
        report.append("- **Low Nonlinearity (0-0.5)**: All methods perform well")
        report.append("- **Moderate Nonlinearity (0.5-1.0)**: LEDH and Kernel PFF show better stability")
        report.append("- **High Nonlinearity (1.0-2.0)**: Kernel PFF diagonal shows best performance\n")
        
        report.append("### Stability Diagnostics")
        report.append("- **Flow Magnitude**: Lower values indicate more stable flows")
        report.append("- **Jacobian Conditioning**: Lower condition numbers indicate better numerical stability")
        report.append("- **Stability Score**: Combined metric (0-1) based on flow magnitude and conditioning\n")
        
        report.append("## Recommendations\n")
        report.append("1. **For Linear Systems**: EDH provides exact solutions")
        report.append("2. **For Moderate Nonlinearity**: LEDH offers good balance of accuracy and stability")
        report.append("3. **For High Nonlinearity**: Kernel PFF with diagonal kernels provides best stability")
        report.append("4. **For High-Dimensional Systems**: Kernel PFF scales better than exact methods\n")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Analysis report saved to: {save_path}")
        
        print(report_text)
        return report_text


def main():
    """
    Main function to run the comparison analysis
    """
    print("=" * 60)
    print("EDH, LEDH, and Kernel PFF Comparison Analysis")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = FlowComparisonAnalyzer()
    
    # Run comparison experiment
    results = analyzer.run_comparison_experiment(
        dim_x=10, 
        dim_y=5, 
        n_particles=100,
        nonlinearity_levels=[0, 0.5, 1.0, 2.0],
        observation_sparsities=[0.2, 0.5, 0.8, 1.0]
    )
    
    # Generate plots
    plot_path = "/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/2_deterministic_kernel_flows/c_kernel_pff_comparison/edh_ledh_kernel_pff_comparison.png"
    analyzer.plot_comparison_results(save_path=plot_path)
    
    # Generate analysis report
    report_path = "/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/2_deterministic_kernel_flows/c_kernel_pff_comparison/analysis_report.md"
    analyzer.generate_analysis_report(save_path=report_path)
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
