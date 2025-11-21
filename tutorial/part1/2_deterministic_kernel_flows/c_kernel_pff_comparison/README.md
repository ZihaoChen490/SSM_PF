# EDH, LEDH, and Kernel PFF Comparison Analysis

This folder contains a comprehensive comparison analysis of three particle flow methods:

1. **EDH (Exact Deterministic Homotopy)**
2. **LEDH (Locally Exact Deterministic Homotopy)**  
3. **Kernel PFF (Kernel-embedded Particle Flow Filter)**

## Overview

This analysis addresses the research question: *Compare EDH, LEDH, and kernel PFF on the SSM you designed in the last particle filter question. Analyze when each method excels or fails (nonlinearity, observation sparsity, dimension, conditioning). Include stability diagnostics (flow magnitude, Jacobian conditioning).*

## Files Structure

### Python Implementation Files

- **`edh_ledh_kernel_pff_comparison.py`**: Main comparison analysis implementation
  - `NonlinearSSM`: Nonlinear state space model for testing
  - `EDHFlow`: Exact Deterministic Homotopy implementation
  - `LEDHFlow`: Locally Exact Deterministic Homotopy implementation
  - `KernelPFFFlow`: Kernel-embedded Particle Flow Filter implementation
  - `FlowComparisonAnalyzer`: Comprehensive comparison analyzer

- **`stability_diagnostics.py`**: Stability analysis tools
  - `StabilityDiagnostics`: Comprehensive stability diagnostics
  - Flow magnitude analysis
  - Jacobian conditioning analysis
  - Numerical stability assessment
  - Particle spread analysis

### Documentation Files

- **`edh_ledh_kernel_pff_comparison.png`**: Main comparison results visualization
- **`stability_diagnostics.png`**: Stability diagnostics visualization
- **`analysis_report.md`**: Comprehensive analysis report
- **`stability_report.md`**: Detailed stability analysis report

## Key Analysis Components

### 1. Method Comparison

The analysis compares four methods:
- **EDH**: Traditional exact deterministic homotopy
- **LEDH**: Localized approximation for computational efficiency
- **Kernel PFF (Scalar)**: Kernel-embedded PFF with scalar kernel
- **Kernel PFF (Diagonal)**: Kernel-embedded PFF with diagonal matrix-valued kernel

### 2. Condition Analysis

Performance is analyzed under different conditions:

#### Nonlinearity Levels
- **Linear (0.0)**: Pure linear dynamics
- **Low Nonlinearity (0.5)**: Mild nonlinear effects
- **Moderate Nonlinearity (1.0)**: Moderate nonlinear dynamics
- **High Nonlinearity (2.0)**: Strong nonlinear effects

#### Observation Sparsity
- **Sparse (0.2)**: 20% of state components observed
- **Moderate (0.5)**: 50% of state components observed
- **Dense (0.8)**: 80% of state components observed
- **Full (1.0)**: All state components observed

#### System Dimensions
- **Low-dimensional**: 5-10 state dimensions
- **Medium-dimensional**: 10-50 state dimensions
- **High-dimensional**: 50+ state dimensions

### 3. Stability Diagnostics

Comprehensive stability analysis includes:

#### Flow Magnitude Analysis
- **Mean flow magnitude**: Average flow field strength
- **Flow variability**: Standard deviation of flow magnitudes
- **Stability assessment**: Based on flow magnitude thresholds

#### Jacobian Conditioning Analysis
- **Condition numbers**: Numerical stability of linear systems
- **Log-scale analysis**: Better visualization of conditioning
- **Stability thresholds**: Based on condition number ranges

#### Particle Spread Analysis
- **Inter-particle distances**: Diversity maintenance assessment
- **Spread variability**: Consistency of particle distribution
- **Optimal spread**: Balance between clustering and dispersion

#### Combined Stability Score
- **Weighted combination**: Flow magnitude (40%) + Conditioning (40%) + Spread (20%)
- **Range 0-1**: Higher scores indicate better stability
- **Method ranking**: Comparative performance assessment

## Usage

### Running the Main Comparison

```python
from edh_ledh_kernel_pff_comparison import FlowComparisonAnalyzer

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

# Generate plots and reports
analyzer.plot_comparison_results(save_path="comparison_results.png")
analyzer.generate_analysis_report(save_path="analysis_report.md")
```

### Running Stability Diagnostics

```python
from stability_diagnostics import StabilityDiagnostics

# Initialize diagnostics
diagnostics = StabilityDiagnostics()

# Analyze stability for each method
for method_name in ['edh', 'ledh', 'kernel_scalar', 'kernel_diagonal']:
    stability_analysis = diagnostics.analyze_numerical_stability(
        particles, flow_field, jacobians, method_name
    )

# Generate diagnostics plots and reports
diagnostics.plot_stability_diagnostics(save_path="stability_diagnostics.png")
diagnostics.generate_stability_report(save_path="stability_report.md")
```

## Key Findings

### Performance Under Different Conditions

1. **Linear Systems**: EDH provides exact solutions with optimal performance
2. **Moderate Nonlinearity**: LEDH offers good balance of accuracy and computational efficiency
3. **High Nonlinearity**: Kernel PFF with diagonal kernels provides best stability
4. **High-Dimensional Systems**: Kernel PFF scales better than exact methods

### Stability Characteristics

1. **Flow Magnitude**: Lower magnitudes generally indicate more stable flows
2. **Jacobian Conditioning**: Lower condition numbers indicate better numerical stability
3. **Particle Spread**: Moderate spread maintains diversity without excessive dispersion
4. **Combined Assessment**: Kernel PFF diagonal shows best overall stability

### Recommendations

1. **For Linear Systems**: Use EDH for exact solutions
2. **For Moderate Nonlinearity**: Use LEDH for balanced performance
3. **For High Nonlinearity**: Use Kernel PFF diagonal for best stability
4. **For High-Dimensional Systems**: Use Kernel PFF for scalability

## Dependencies

- `numpy`: Numerical computations
- `matplotlib`: Visualization
- `scipy`: Scientific computing (linear algebra, optimization)
- `sys`, `os`: System utilities

## References

- Hu, J., & van Leeuwen, P. J. (2021). A particle flow filter for high-dimensional system applications
- Daum, F., & Huang, J. (2017). Particle flow for nonlinear filters
- Reich, S., & Cotter, C. (2015). Probabilistic forecasting and Bayesian data assimilation
