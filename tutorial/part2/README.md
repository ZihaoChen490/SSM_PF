# Part II: Nonlinear/Non-Gaussian SSM with EKF/UKF and Particle Filter

This directory contains the implementation and experiments for **Part II** of the SSM assignment, focusing on nonlinear and non-Gaussian state space models with advanced filtering techniques.

## 📁 File Structure

```
tutorial/part2/
├── part2_core.py          # Core algorithms (EKF, UKF, PF, models, metrics)
├── part2_demo.py          # Demo and experiment scripts
└── README.md              # This file
```

## 🎯 Objectives

1. **Design nonlinear/non-Gaussian SSM models**
2. **Implement Extended Kalman Filter (EKF)**
3. **Implement Unscented Kalman Filter (UKF)**
4. **Implement standard Particle Filter (PF)**
5. **Compare performance and analyze limitations**

## 🧮 Models Implemented

### 1. Stochastic Volatility (SV) Model
- **State**: `x_{t+1} = μ + φ(x_t - μ) + ση_t`
- **Observation**: `y_t | x_t ~ N(0, exp(x_t))`
- **Nonlinearity**: State-dependent observation variance
- **Non-Gaussian**: Observation distribution depends on state

### 2. Range-Bearing Tracking Model
- **State**: `[x, y, vx, vy]` (position and velocity)
- **Observation**: `[range, bearing] = [√(x²+y²), atan2(y,x)]`
- **Nonlinearity**: Strong nonlinear observation function
- **Challenge**: Angle wrapping and near-origin singularities

## 🔧 Core Algorithms

### Extended Kalman Filter (EKF)
- **Linearization**: First-order Taylor expansion
- **Jacobians**: Analytical derivatives of state/observation functions
- **Limitations**: Poor performance under strong nonlinearity

### Unscented Kalman Filter (UKF)
- **Sigma Points**: Deterministic sampling for nonlinear propagation
- **Parameters**: α, β, κ for tuning
- **Advantages**: Better handling of nonlinearity than EKF

### Particle Filter (PF)
- **Particles**: Monte Carlo representation of state distribution
- **Resampling**: Systematic/multinomial to prevent degeneracy
- **ESS**: Effective Sample Size monitoring
- **Advantages**: Handles non-Gaussian distributions

## 📊 Evaluation Metrics

### Accuracy Metrics
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **NLL**: Negative Log-Likelihood

### Consistency Metrics
- **NIS**: Normalized Innovation Squared
- **Coverage Rate**: Confidence interval coverage
- **ESS**: Effective Sample Size (PF only)

### Stability Metrics
- **Condition Number**: Matrix conditioning
- **Symmetry Error**: Covariance symmetry
- **Min Eigenvalue**: Positive definiteness

### Performance Metrics
- **Runtime**: Execution time
- **Peak Memory**: Memory usage

## 🚀 Quick Start

### 1. Stochastic Volatility Demo
```bash
python tutorial/part2/part2_demo.py sv --seed 0 --T 400 --N 512 --phi 0.98 --sigma 0.2
```

### 2. Range-Bearing Demo
```bash
python tutorial/part2/part2_demo.py rb --seed 0 --T 200 --N 512 --q_std 0.1 --r_std 0.5
```

### 3. Linearization Limits Analysis
```bash
python tutorial/part2/part2_demo.py limits
```

### 4. Particle Degeneracy Analysis
```bash
python tutorial/part2/part2_demo.py degeneracy
```

## 📈 Generated Outputs

### Comprehensive Analysis Plots
- **State Estimates**: True vs EKF/UKF/PF
- **Observations**: Raw observation data
- **ESS Curves**: Particle filter degeneracy monitoring
- **Weight Distributions**: Final particle weights

### Individual Analysis Plots
- **RMSE Curves**: Error evolution over time
- **NIS Curves**: Innovation consistency
- **Coverage Bars**: Confidence calibration
- **Stability Curves**: Numerical stability metrics

## 🔍 Key Analysis Points

### Linearization Limits
- **EKF Failure**: Strong nonlinearity → poor linearization
- **UKF Advantages**: Sigma points capture nonlinearity better
- **Parameter Sensitivity**: φ, σ effects on performance

### Sigma Point Failures
- **Multi-modal Distributions**: UKF struggles with complex posteriors
- **Angle Variables**: Wrapping issues in Range-Bearing model
- **State-dependent Noise**: SV model challenges

### Particle Degeneracy
- **ESS Monitoring**: Effective sample size tracking
- **Resampling**: Systematic vs multinomial strategies
- **Particle Count**: N vs performance trade-off

## 📋 Expected Results

### SV Model Results
- **EKF**: Moderate performance, struggles with high φ
- **UKF**: Better than EKF, handles nonlinearity well
- **PF**: Best performance, handles non-Gaussian observations

### Range-Bearing Results
- **EKF**: Poor near origin, angle wrapping issues
- **UKF**: Better tracking, sigma points help
- **PF**: Robust to nonlinearities and singularities

### Performance Comparison
- **Accuracy**: PF > UKF > EKF (typically)
- **Speed**: EKF > UKF > PF
- **Memory**: EKF < UKF < PF
- **Stability**: Depends on nonlinearity strength

## 🎓 Academic Value

This implementation demonstrates:
- **Theoretical Understanding**: Linearization vs sigma points vs particles
- **Practical Implementation**: Numerical stability and efficiency
- **Performance Analysis**: Comprehensive evaluation framework
- **Limitation Analysis**: When each method fails and why

## 🔧 Dependencies

- `numpy`: Numerical computations
- `matplotlib`: Plotting and visualization
- `scipy`: Statistical functions
- `psutil`: Memory monitoring
- `pathlib`: File path handling

## 📝 Notes

- All random seeds are fixed for reproducibility
- Joseph form used for covariance updates (numerical stability)
- Log-weights used in PF (numerical stability)
- Systematic resampling preferred over multinomial
- Comprehensive error handling for singular matrices

## 🎯 Next Steps

1. **Run all demos** to generate comprehensive results
2. **Analyze plots** to understand method limitations
3. **Compare metrics** across different scenarios
4. **Write report** with findings and insights
5. **Discuss practical implications** for real applications
