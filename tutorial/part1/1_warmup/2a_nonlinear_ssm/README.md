# Part 2a: Nonlinear and Non-Gaussian State Space Model

This directory contains the implementation of a nonlinear and non-Gaussian State Space Model (SSM).

## Objective

Design a nonlinear and non-Gaussian SSM using either:
- Stochastic volatility model (example 4 in Doucet(09))
- Nonlinear tracking models (e.g., Range-Bearing observation model)

## Files

- `nonlinear_ssm.py` - Nonlinear SSM implementation
- `stochastic_volatility.py` - Stochastic volatility model implementation
- `range_bearing_model.py` - Range-Bearing observation model implementation
- `README.md` - This file

## Usage

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/2a_nonlinear_ssm
python nonlinear_ssm.py
```

## Output

- Nonlinear SSM visualization and analysis plots
- Model parameter estimation results
- Data generation and visualization

## Features

- **Stochastic Volatility Model**: Log-normal volatility with nonlinear dynamics
- **Range-Bearing Model**: Nonlinear tracking with polar coordinates
- **Non-Gaussian Noise**: Heavy-tailed or skewed noise distributions
- **Visualization**: Model dynamics, data generation, and parameter analysis

## Dependencies

- numpy
- matplotlib
- scipy
- tensorflow (for advanced implementations)
