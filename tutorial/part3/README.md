# Part III: Deterministic and Kernel Flows

This directory contains the implementation and experiments for **Part III** of the SSM assignment, focusing on deterministic flows and kernel-embedded particle flows.

## 📁 File Structure

```
tutorial/part3/
├── part3_core.py          # Core algorithms (EDH, LEDH, PF-PF, KPFF)
├── part3_demo.py          # Demo and experiment scripts
└── README.md              # This file
```

## 🎯 Objectives

1. **Study EDH/LEDH flows** and implement PF-PF framework
2. **Implement kernel-embedded particle flows** (KPFF)
3. **Compare scalar vs diagonal matrix-valued kernels**
4. **Analyze stability and performance** across different scenarios

## 🔧 Core Algorithms

### 1. EDH (Exact Daum-Huang) Flow
- **Linear Gaussian observations**: Closed-form particle flow
- **Mathematical foundation**: Log-homotopy from prior to posterior
- **Implementation**: Discrete flow steps with Jacobian tracking

### 2. LEDH (Local Exact Daum-Huang) Flow
- **Nonlinear observations**: Local linearization around each particle
- **Adaptive flow**: Particle-specific Jacobian matrices
- **Numerical stability**: Regularization and Joseph form updates

### 3. PF-PF (Particle Flow Particle Filter)
- **Reversible mapping**: Flow-based proposal with log-Jacobian correction
- **Consistency**: Maintains theoretical correctness through weight updates
- **Efficiency**: Combines flow benefits with particle filter robustness

### 4. KPFF (Kernel-Embedded Particle Flow Filter)
- **Scalar kernel**: Uniform velocity field across dimensions
- **Diagonal kernel**: Dimension-specific velocity scaling
- **High-dimensional**: Prevents marginal collapse in complex scenarios

## 📊 Key Features

### Flow Methods
- **EDH**: Exact flow for linear observations
- **LEDH**: Local linearization for nonlinear observations
- **KPFF-Scalar**: Uniform kernel-based flow
- **KPFF-Diagonal**: Anisotropic kernel-based flow

### Stability Diagnostics
- **Flow magnitude**: Step size monitoring
- **Jacobian condition number**: Numerical stability
- **Minimum eigenvalue**: Positive definiteness
- **Runtime and memory**: Performance metrics

### High-Dimensional Analysis
- **Marginal preservation**: Prevents observation collapse
- **Kernel comparison**: Scalar vs diagonal matrix-valued
- **Dimensional scaling**: Performance across state dimensions

## 🚀 Quick Start

### 1. EDH vs LEDH Comparison
```bash
python tutorial/part3/part3_demo.py edh_ledh --seed 0 --T 100 --N 256 --K 10 --model sv
python tutorial/part3/part3_demo.py edh_ledh --seed 0 --T 100 --N 256 --K 10 --model rb
```

### 2. KPFF Kernel Comparison
```bash
python tutorial/part3/part3_demo.py kpff --seed 0 --N 256 --K 10 --step 0.05 --model sv
python tutorial/part3/part3_demo.py kpff --seed 0 --N 256 --K 10 --step 0.05 --model rb
```

### 3. High-Dimensional Marginals
```bash
python tutorial/part3/part3_demo.py highdim --seed 0 --N 512 --d 8 --m 4
```

### 4. Comprehensive Comparison
```bash
python tutorial/part3/part3_demo.py compare
```

## 📈 Generated Outputs

### Flow Comparison Plots
- **EDH vs LEDH**: Flow effectiveness comparison
- **KPFF kernels**: Scalar vs diagonal kernel performance
- **High-dimensional**: Marginal distribution preservation
- **Stability diagnostics**: Flow magnitude and condition numbers

### Performance Tables
- **RMSE comparison**: Accuracy across methods
- **Runtime analysis**: Computational efficiency
- **Stability metrics**: Numerical robustness indicators

## 🔍 Key Analysis Points

### Flow Effectiveness
- **EDH**: Best for linear observations, exact solution
- **LEDH**: Handles nonlinearity through local linearization
- **KPFF**: Kernel-based approach for complex scenarios

### Kernel Comparison
- **Scalar kernel**: Uniform treatment across dimensions
- **Diagonal kernel**: Dimension-specific scaling
- **High-dimensional**: Diagonal kernel prevents marginal collapse

### Stability Analysis
- **Flow magnitude**: Monitors step size appropriateness
- **Jacobian conditioning**: Numerical stability assessment
- **Eigenvalue analysis**: Positive definiteness monitoring

## 📋 Expected Results

### SV Model Results
- **EDH**: Excellent for linearized SV model
- **LEDH**: Good adaptation to nonlinear observations
- **KPFF**: Robust performance with kernel smoothing

### Range-Bearing Results
- **EDH**: Limited by linearization assumption
- **LEDH**: Better handling of nonlinear observations
- **KPFF**: Effective for complex tracking scenarios

### High-Dimensional Results
- **Scalar kernel**: May suffer from marginal collapse
- **Diagonal kernel**: Preserves observation marginals
- **Performance**: Diagonal kernel shows superior high-dimensional behavior

## 🎓 Academic Value

This implementation demonstrates:

1. **Theoretical Understanding**: Flow-based particle methods
2. **Practical Implementation**: Numerical stability and efficiency
3. **Kernel Methods**: RKHS embedding for particle flows
4. **Comparative Analysis**: Method strengths and limitations

## 🔧 Dependencies

- `numpy`: Numerical computations
- `matplotlib`: Plotting and visualization
- `scipy`: Linear algebra and optimization
- `pathlib`: File path handling

## 📝 Notes

- All random seeds are fixed for reproducibility
- Flow steps are discretized for numerical implementation
- Jacobian determinants are tracked for PF-PF consistency
- Kernel parameters are tuned for optimal performance

## 🎯 Next Steps

1. **Run all demos** to generate comprehensive results
2. **Analyze plots** to understand method characteristics
3. **Compare metrics** across different scenarios
4. **Write report** with findings and insights
5. **Discuss practical implications** for real applications

## 📚 References

- **Daum-Huang (2010)**: Exact particle flow foundations
- **Li (2017)**: PF-PF framework implementation
- **Hu (2021)**: Kernel-embedded particle flows
- **Stability analysis**: Numerical robustness in flow methods
