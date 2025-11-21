# Part 1a: LGSSM Plot Generation

This folder contains scripts for creating Part 1a visualization plots.

## Files

- `lgssm.py`: Linear-Gaussian State Space Model implementation (Doucet(09) standard)
- `plot_generation.py`: Main script for creating Part 1a visualization plots

## Usage

```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF/tutorial/part1/1_warmup/a_data_generation
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python plot_generation.py
```

## Output

- Part 1a visualization: `/vast/projects/dyer1/lab/user/zihao/SSM_PF/docs/part1/1a/lgssm_data_and_kf_results_seed42.png`

## Features

- **LGSSM Model Visualization**: Interactive model diagram with mathematical formulation
- **Data Visualization**: True vs observed data plots
- **Filtering Results**: Kalman filter performance with RMSE metrics
- **Combined Layout**: 3x2 subplot layout with model, data, and filtering results
