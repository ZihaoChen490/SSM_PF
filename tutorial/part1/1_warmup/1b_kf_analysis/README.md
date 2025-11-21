# Part 1b: Kalman Filter Analysis

This directory contains the code for generating the comprehensive 4-panel Kalman Filter analysis figure for Part 1b.

## Files

- `comprehensive_analysis.py` - Main script for generating the 4-panel KF analysis figure
- `kalman_filter.py` - Kalman filter implementation and LGSSM utilities
- `README.md` - This file

## Usage

To generate the 4-panel KF analysis figure:

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/b_kf_analysis
python comprehensive_analysis.py
```

## Output

The script generates:
- `kf_analysis_4panel_seed42.png` - 4-panel KF analysis figure
- `kf_analysis_metrics_seed42.csv` - Analysis metrics data

## Figure Description

The generated figure contains 4 panels:

1. **(a) Filtering Optimality** - KF vs suboptimal methods comparison
2. **(b) Numerical Robustness** - KF performance under noise perturbations  
3. **(c) KF vs Kalman Recursion** - Implementation validation
4. **(d) Condition Number Analysis** - Joseph vs Naive numerical stability

## Key Features

- **Large fonts** for better readability (18px axis labels, 16px tick labels, 14px legends)
- **No grid lines** for clean appearance
- **Boxoff legends** for professional look
- **Numerical annotations** showing key performance metrics
- **Consistent time steps** across related panels (c and d use T=50)

## Dependencies

- numpy
- matplotlib  
- pandas
- tensorflow (for LGSSM implementation)