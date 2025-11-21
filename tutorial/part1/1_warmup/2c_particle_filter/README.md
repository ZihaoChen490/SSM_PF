# Part 2c: Particle Filter Implementation

This directory contains the implementation of a standard particle filter for nonlinear state space models.

## Objective

Implement a standard particle filter for the nonlinear SSM (without using tfp.experimental.mcmc.particle_filter). Visualize and discuss issues such as particle degeneracy.

## Files

- `particle_filter.py` - Standard particle filter implementation
- `resampling_methods.py` - Various resampling strategies
- `degeneracy_analysis.py` - Analysis of particle degeneracy issues
- `README.md` - This file

## Usage

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/2c_particle_filter
python particle_filter.py
python degeneracy_analysis.py
```

## Output

- Particle filter performance plots
- Particle degeneracy visualization
- Effective sample size (ESS) analysis
- Resampling strategy comparison

## Features

- **Standard Particle Filter**: Sequential importance sampling
- **Resampling Methods**: Systematic, stratified, multinomial resampling
- **Degeneracy Analysis**: ESS monitoring and visualization
- **Performance Metrics**: RMSE, runtime, memory usage
- **Visualization**: Particle trajectories, weights, and degeneracy

## Key Issues Addressed

- **Particle Degeneracy**: Weight collapse and effective sample size
- **Resampling Strategies**: Different methods and their trade-offs
- **Computational Efficiency**: Runtime and memory optimization
- **Numerical Stability**: Handling of extreme weights

## Dependencies

- numpy
- matplotlib
- scipy
- tensorflow (for advanced implementations)
