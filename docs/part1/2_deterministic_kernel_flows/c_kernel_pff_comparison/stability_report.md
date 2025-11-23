# Stability Diagnostics Report

## Overview
This report provides comprehensive stability analysis for particle flow methods.
The analysis includes flow magnitude, Jacobian conditioning, and particle spread diagnostics.

## Methods Analyzed
- **STOCHASTICVOLATILITY_EDH**: Stochasticvolatility Edh
- **STOCHASTICVOLATILITY_LEDH**: Stochasticvolatility Ledh
- **STOCHASTICVOLATILITY_KERNEL_SCALAR**: Stochasticvolatility Kernel Scalar
- **STOCHASTICVOLATILITY_KERNEL_DIAGONAL**: Stochasticvolatility Kernel Diagonal

## Detailed Analysis

### STOCHASTICVOLATILITY_EDH
**Flow Magnitude Analysis:**
- Mean: 1.496
- Std: 1.022
- Max: 3.031
- Stability Score: 0.800

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 1.00e+00
- Log10 Mean: 0.00
- Stability Score: 1.000

**Particle Spread Analysis:**
- Mean Distance: 0.514
- Std Distance: 0.384
- Stability Score: 1.000

**Combined Stability Score: 0.920**

### STOCHASTICVOLATILITY_LEDH
**Flow Magnitude Analysis:**
- Mean: 0.594
- Std: 0.406
- Max: 1.300
- Stability Score: 1.000

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 1.00e+00
- Log10 Mean: 0.00
- Stability Score: 1.000

**Particle Spread Analysis:**
- Mean Distance: 0.514
- Std Distance: 0.384
- Stability Score: 1.000

**Combined Stability Score: 1.000**

### STOCHASTICVOLATILITY_KERNEL_SCALAR
**Flow Magnitude Analysis:**
- Mean: 2.022
- Std: 1.701
- Max: 6.144
- Stability Score: 0.800

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 1.00e+00
- Log10 Mean: 0.00
- Stability Score: 1.000

**Particle Spread Analysis:**
- Mean Distance: 0.514
- Std Distance: 0.384
- Stability Score: 1.000

**Combined Stability Score: 0.920**

### STOCHASTICVOLATILITY_KERNEL_DIAGONAL
**Flow Magnitude Analysis:**
- Mean: 12.147
- Std: 8.874
- Max: 25.568
- Stability Score: 0.400

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 1.00e+00
- Log10 Mean: 0.00
- Stability Score: 1.000

**Particle Spread Analysis:**
- Mean Distance: 0.514
- Std Distance: 0.384
- Stability Score: 1.000

**Combined Stability Score: 0.760**

## Stability Recommendations

**Best Performing Method**: STOCHASTICVOLATILITY_LEDH
**Stability Score**: 1.000

### General Guidelines:
- **Flow Magnitude < 1.0**: Excellent stability
- **Flow Magnitude 1.0-5.0**: Good stability
- **Flow Magnitude 5.0-10.0**: Moderate stability
- **Flow Magnitude > 10.0**: Poor stability

- **Condition Number < 100**: Excellent numerical stability
- **Condition Number 100-1000**: Good numerical stability
- **Condition Number 1000-10000**: Moderate numerical stability
- **Condition Number > 10000**: Poor numerical stability
