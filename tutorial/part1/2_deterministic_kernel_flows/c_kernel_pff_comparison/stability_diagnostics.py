"""
Stability Diagnostics for Particle Flow Methods

This module provides comprehensive stability analysis tools for:
- Flow magnitude analysis
- Jacobian conditioning analysis  
- Numerical stability assessment
- Performance under different conditions
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve
from numpy.linalg import cond, norm
from scipy.sparse.linalg import spsolve
import warnings
from pathlib import Path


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


def main():
    """
    Example usage of stability diagnostics
    """
    print("Stability Diagnostics Module")
    print("=" * 40)
    
    # Create example data
    n_particles = 50
    dim = 5
    
    # Generate example particles
    particles = np.random.randn(n_particles, dim) * 0.5
    
    # Generate example flow fields
    flow_fields = {
        'edh': np.random.randn(n_particles, dim) * 0.3,
        'ledh': np.random.randn(n_particles, dim) * 0.2,
        'kernel_scalar': np.random.randn(n_particles, dim) * 0.4,
        'kernel_diagonal': np.random.randn(n_particles, dim) * 0.25
    }
    
    # Generate example Jacobians
    jacobians = {
        'edh': [np.random.randn(dim, dim) for _ in range(n_particles)],
        'ledh': [np.random.randn(dim, dim) for _ in range(n_particles)],
        'kernel_scalar': [np.random.randn(dim, dim) for _ in range(n_particles)],
        'kernel_diagonal': [np.random.randn(dim, dim) for _ in range(n_particles)]
    }
    
    # Initialize diagnostics
    diagnostics = StabilityDiagnostics()
    
    # Analyze each method
    for method_name in flow_fields.keys():
        print(f"Analyzing {method_name}...")
        
        stability_analysis = diagnostics.analyze_numerical_stability(
            particles, 
            flow_fields[method_name], 
            jacobians[method_name], 
            method_name
        )
        
        print(f"Combined stability score: {stability_analysis['combined_stability_score']:.3f}")
    
    # Generate plots and report
    project_root = Path(__file__).resolve().parents[5]  # Navigate to SSM_PF root
    output_dir = project_root / "docs" / "part1" / "2_deterministic_kernel_flows" / "c_kernel_pff_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_path = output_dir / "stability_diagnostics.png"
    diagnostics.plot_stability_diagnostics(save_path=str(plot_path))
    
    report_path = output_dir / "stability_report.md"
    diagnostics.generate_stability_report(save_path=str(report_path))


if __name__ == "__main__":
    main()
