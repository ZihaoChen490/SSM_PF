# Part 2d: Performance Comparison

This directory contains the comprehensive performance comparison between Particle Filter (PF) and EKF/UKF methods.

## Objective

Compare PF and EKF/UKF performance with focus on:
- How to evaluate SSMs
- What metrics to use
- Runtime and memory comparison (CPU/GPU RAM)
- Peak memory usage analysis

## Files

- `performance_comparison.py` - Main comparison script
- `metrics_analysis.py` - SSM evaluation metrics
- `runtime_memory_analysis.py` - Runtime and memory profiling
- `README.md` - This file

## Usage

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/2d_performance_comparison
python performance_comparison.py
python runtime_memory_analysis.py
```

## Output

- Comprehensive performance comparison plots
- Runtime and memory usage analysis
- SSM evaluation metrics comparison
- Performance vs accuracy trade-offs

## Features

- **SSM Evaluation Metrics**: RMSE, MAE, log-likelihood, coverage probability
- **Runtime Analysis**: CPU time comparison across methods
- **Memory Profiling**: Peak memory usage (CPU/GPU RAM)
- **Scalability Analysis**: Performance vs problem size
- **Accuracy vs Efficiency**: Trade-off analysis

## Evaluation Metrics

- **Accuracy Metrics**: RMSE, MAE, log-likelihood
- **Computational Metrics**: Runtime, memory usage, scalability
- **Robustness Metrics**: Coverage probability, confidence intervals
- **Practical Metrics**: Real-time performance, memory efficiency

## Dependencies

- numpy
- matplotlib
- scipy
- psutil (for memory profiling)
- memory_profiler (for detailed memory analysis)
- tensorflow (for GPU memory analysis)
