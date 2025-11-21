# Stability Diagnostics Report

## Overview
This report provides comprehensive stability analysis for particle flow methods.
The analysis includes flow magnitude, Jacobian conditioning, and particle spread diagnostics.

## Methods Analyzed
- **EDH**: Edh
- **LEDH**: Ledh
- **KERNEL_SCALAR**: Kernel Scalar
- **KERNEL_DIAGONAL**: Kernel Diagonal

## Detailed Analysis

### EDH
**Flow Magnitude Analysis:**
- Mean: 0.674
- Std: 0.189
- Max: 1.093
- Stability Score: 1.000

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 3.95e+02
- Log10 Mean: 2.60
- Stability Score: 0.800

**Particle Spread Analysis:**
- Mean Distance: 1.456
- Std Distance: 0.471
- Stability Score: 1.000

**Combined Stability Score: 0.920**

### LEDH
**Flow Magnitude Analysis:**
- Mean: 0.419
- Std: 0.118
- Max: 0.709
- Stability Score: 1.000

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 1.04e+02
- Log10 Mean: 2.02
- Stability Score: 0.800

**Particle Spread Analysis:**
- Mean Distance: 1.456
- Std Distance: 0.471
- Stability Score: 1.000

**Combined Stability Score: 0.920**

### KERNEL_SCALAR
**Flow Magnitude Analysis:**
- Mean: 0.853
- Std: 0.301
- Max: 1.426
- Stability Score: 1.000

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 7.49e+01
- Log10 Mean: 1.87
- Stability Score: 1.000

**Particle Spread Analysis:**
- Mean Distance: 1.456
- Std Distance: 0.471
- Stability Score: 1.000

**Combined Stability Score: 1.000**

### KERNEL_DIAGONAL
**Flow Magnitude Analysis:**
- Mean: 0.525
- Std: 0.188
- Max: 1.062
- Stability Score: 1.000

**Jacobian Conditioning Analysis:**
- Mean Condition Number: 2.28e+02
- Log10 Mean: 2.36
- Stability Score: 0.800

**Particle Spread Analysis:**
- Mean Distance: 1.456
- Std Distance: 0.471
- Stability Score: 1.000

**Combined Stability Score: 0.920**

## Stability Recommendations

**Best Performing Method**: KERNEL_SCALAR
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
