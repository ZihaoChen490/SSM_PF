# EDH, LEDH, and Kernel PFF Comparison Analysis Report

## StochasticVolatility Model Analysis

### Executive Summary

This report compares three particle flow methods:
- **EDH (Exact Deterministic Homotopy)**: Traditional exact method
- **LEDH (Locally Exact Deterministic Homotopy)**: Localized approximation
- **Kernel PFF**: Kernel-embedded particle flow with scalar and diagonal kernels

### Key Findings

#### EDH
- **Average Flow Magnitude**: 1.496
- **Average Condition Number**: 1.00e+00
- **Average Stability Score**: 0.925

#### LEDH
- **Average Flow Magnitude**: 0.594
- **Average Condition Number**: 1.00e+00
- **Average Stability Score**: 0.975

#### Kernel PFF (Scalar)
- **Average Flow Magnitude**: 2.022
- **Average Condition Number**: 1.00e+00
- **Average Stability Score**: 0.925

#### Kernel PFF (Diagonal)
- **Average Flow Magnitude**: 12.147
- **Average Condition Number**: 1.00e+00
- **Average Stability Score**: 0.750

### Stability Diagnostics

- **Flow Magnitude**: Lower values indicate more stable flows
- **Jacobian Conditioning**: Lower condition numbers indicate better numerical stability
- **Stability Score**: Combined metric (0-1) based on flow magnitude and conditioning

### Recommendations

1. **For Linear Systems**: EDH provides exact solutions
2. **For Moderate Nonlinearity**: LEDH offers good balance of accuracy and stability
3. **For High Nonlinearity**: Kernel PFF with diagonal kernels provides best stability
4. **For High-Dimensional Systems**: Kernel PFF scales better than exact methods



## RangeBearing Model Analysis

### Executive Summary

This report compares three particle flow methods:
- **EDH (Exact Deterministic Homotopy)**: Traditional exact method
- **LEDH (Locally Exact Deterministic Homotopy)**: Localized approximation
- **Kernel PFF**: Kernel-embedded particle flow with scalar and diagonal kernels

### Key Findings

#### EDH
- **Average Flow Magnitude**: nan
- **Average Condition Number**: nan
- **Average Stability Score**: 0.000

#### LEDH
- **Average Flow Magnitude**: nan
- **Average Condition Number**: nan
- **Average Stability Score**: 0.000

#### Kernel PFF (Scalar)
- **Average Flow Magnitude**: nan
- **Average Condition Number**: nan
- **Average Stability Score**: 0.000

#### Kernel PFF (Diagonal)
- **Average Flow Magnitude**: nan
- **Average Condition Number**: nan
- **Average Stability Score**: 0.000

### Stability Diagnostics

- **Flow Magnitude**: Lower values indicate more stable flows
- **Jacobian Conditioning**: Lower condition numbers indicate better numerical stability
- **Stability Score**: Combined metric (0-1) based on flow magnitude and conditioning

### Recommendations

1. **For Linear Systems**: EDH provides exact solutions
2. **For Moderate Nonlinearity**: LEDH offers good balance of accuracy and stability
3. **For High Nonlinearity**: Kernel PFF with diagonal kernels provides best stability
4. **For High-Dimensional Systems**: Kernel PFF scales better than exact methods


