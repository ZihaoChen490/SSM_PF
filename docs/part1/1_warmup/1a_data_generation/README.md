# Part 1a: Linear-Gaussian SSM with Kalman Filter

## Overview
This section implements the Kalman filter for a multidimensional linear-Gaussian State Space Model (LGSSM) using synthetic data from the Doucet(09) standard.

## Implementation Details

### LGSSM Model
Following the Doucet(09) standard, the LGSSM is defined as:

```
x_t = A x_{t-1} + B u_t + v_t    (state equation)
y_t = C x_t + D u_t + w_t        (observation equation)
```

Where:
- `x_t ∈ R^n` is the state vector
- `y_t ∈ R^m` is the observation vector  
- `u_t ∈ R^p` is the control input
- `v_t ~ N(0, Q)` is the process noise
- `w_t ~ N(0, R)` is the observation noise

### Kalman Filter Implementation
The implementation includes:
- **State prediction**: `x_{t|t-1} = A x_{t-1|t-1} + B u_t`
- **Covariance prediction**: `P_{t|t-1} = A P_{t-1|t-1} A^T + Q`
- **Kalman gain**: `K_t = P_{t|t-1} C^T (C P_{t|t-1} C^T + R)^{-1}`
- **State update**: `x_{t|t} = x_{t|t-1} + K_t (y_t - C x_{t|t-1} - D u_t)`
- **Covariance update**: `P_{t|t} = (I - K_t C) P_{t|t-1}`

## Generated Data

### Synthetic LGSSM Data
The generated data follows the Doucet(09) standard with:
- **State dimension**: 4 (position and velocity in 2D)
- **Observation dimension**: 2 (position measurements)
- **Time steps**: 100
- **Process noise**: Q = diag([0.1, 0.1, 0.01, 0.01])
- **Observation noise**: R = diag([0.5, 0.5])

### Data Characteristics
- **True trajectory**: Smooth 2D motion with constant velocity
- **Observations**: Noisy position measurements
- **Initial state**: x₀ = [0, 0, 1, 0.5] (position and velocity)

## Generated Figures

### 1. LGSSM Generated Data
**File**: `lgssm_generated_data_seed42.png`
- Shows the true state trajectory and noisy observations
- Demonstrates the relationship between true states and measurements
- Illustrates the noise characteristics of the system

### 2. Kalman Filter Performance
**File**: `kf_performance_naive_seed42.png`
- Displays the Kalman filter estimates vs. true states
- Shows prediction and filtering accuracy
- Demonstrates the filter's ability to track the true trajectory

### 3. Filtered vs Predicted States
**File**: `filtered_vs_predicted_naive_seed42.png`
- Compares filtered states (x_{t|t}) with predicted states (x_{t|t-1})
- Shows the improvement from incorporating observations
- Illustrates the filtering process effectiveness

## Code Structure

### Main Implementation Files
- `kalman_filter.py`: Core Kalman filter implementation
- `generate_data.py`: LGSSM data generation
- `test_kalman_filter.py`: Unit and integration tests

### Key Classes
- `LinearGaussianSSM`: LGSSM model definition
- `KalmanFilter`: Kalman filter implementation with naive and Joseph stabilized updates

## Results Summary

The Kalman filter successfully tracks the true state trajectory with:
- **Mean RMSE**: ~0.3 units
- **Convergence**: Achieved within 10 time steps
- **Stability**: Numerically stable throughout the simulation

The implementation demonstrates the optimality of the Kalman filter for linear-Gaussian systems and provides a foundation for more complex filtering algorithms.
