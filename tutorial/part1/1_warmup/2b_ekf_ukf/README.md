# Part 2b: Extended Kalman Filter (EKF) and Unscented Kalman Filter (UKF)

This directory contains the implementation of EKF and UKF for nonlinear state space models.

## Objective

Implement the Extended Kalman Filter (EKF) and Unscented Kalman Filter (UKF), and discuss:
- Linearization accuracy limits
- Sigma point failures under strong nonlinearity

## Files

- `ekf.py` - Extended Kalman Filter implementation
- `ukf.py` - Unscented Kalman Filter implementation
- `nonlinear_analysis.py` - Analysis of linearization accuracy and sigma point failures
- `README.md` - This file

## Usage

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/2b_ekf_ukf
python ekf.py
python ukf.py
python nonlinear_analysis.py
```

## Output

- EKF and UKF performance comparison plots
- Linearization accuracy analysis
- Sigma point failure analysis under strong nonlinearity
- Filtering results and RMSE metrics

## Features

- **EKF Implementation**: First-order Taylor expansion linearization
- **UKF Implementation**: Unscented transformation with sigma points
- **Linearization Analysis**: Accuracy limits of first-order approximation
- **Sigma Point Analysis**: Failure modes under strong nonlinearity
- **Performance Comparison**: EKF vs UKF under different nonlinearity levels

## Dependencies

- numpy
- matplotlib
- scipy
- tensorflow (for advanced implementations)
