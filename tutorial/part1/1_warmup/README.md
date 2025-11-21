# Part 1: Linear-Gaussian State Space Model Warmup

This section implements and analyzes Linear-Gaussian State Space Models (LGSSM) with Kalman filtering, following the Doucet(09) standard.

## Structure

```
tutorial/part1/1_warmup/
├── 1a_data_generation/       # Part 1a: LGSSM Data Generation
│   ├── lgssm.py                  # LGSSM implementation (Doucet(09) standard)
│   ├── plot_generation.py        # Main plot generation script
│   └── README.md                 # Part 1a documentation
├── 1b_kf_analysis/           # Part 1b: KF Numerical Stability Analysis
│   ├── comprehensive_analysis.py # Main 4-panel analysis script
│   ├── kalman_filter.py          # Kalman filter implementation
│   └── README.md                 # Part 1b documentation
├── 2a_nonlinear_ssm/        # Part 2a: Nonlinear and Non-Gaussian SSM
│   ├── nonlinear_ssm.py          # Nonlinear SSM implementation
│   ├── stochastic_volatility.py # Stochastic volatility model
│   ├── range_bearing_model.py   # Range-Bearing observation model
│   └── README.md                 # Part 2a documentation
├── 2b_ekf_ukf/              # Part 2b: EKF and UKF Implementation
│   ├── ekf.py                    # Extended Kalman Filter
│   ├── ukf.py                    # Unscented Kalman Filter
│   ├── nonlinear_analysis.py    # Linearization accuracy analysis
│   └── README.md                 # Part 2b documentation
├── 2c_particle_filter/      # Part 2c: Particle Filter Implementation
│   ├── particle_filter.py        # Standard particle filter
│   ├── resampling_methods.py    # Resampling strategies
│   ├── degeneracy_analysis.py   # Particle degeneracy analysis
│   └── README.md                 # Part 2c documentation
├── 2d_performance_comparison/ # Part 2d: Performance Comparison
│   ├── performance_comparison.py # Main comparison script
│   ├── metrics_analysis.py      # SSM evaluation metrics
│   ├── runtime_memory_analysis.py # Runtime and memory profiling
│   └── README.md                 # Part 2d documentation
└── README.md                 # This file
```

## Part 1a: LGSSM Data Generation

**Objective**: Implement Kalman filter for multidimensional linear-Gaussian SSM and generate synthetic data.

**Features**:
- Doucet(09) standard LGSSM implementation
- Multiple dataset configurations
- Combined visualization with model diagram, data plots, and KF results
- Both naive and Joseph stabilized covariance updates

**Output**: `/docs/part1/1a/lgssm_data_and_kf_results_seed42.png`

## Part 1b: Numerical Stability Analysis

**Objective**: Analyze filtering optimality and numerical stability of Kalman filters.

**Features**:
- Joseph vs Naive KF comparison with ultra-extreme stress test
- Condition number analysis showing Joseph's advantage
- Filtering optimality demonstration
- Numerical robustness analysis
- Combined 2x2 subplot visualization

**Output**: `/docs/part1/1b/kf_analysis_4panel_seed42.png`

## Part 2a: Nonlinear and Non-Gaussian SSM

**Objective**: Design a nonlinear and non-Gaussian State Space Model using either stochastic volatility model or nonlinear tracking models.

**Features**:
- Stochastic volatility model (example 4 in Doucet(09))
- Range-Bearing observation model for nonlinear tracking
- Non-Gaussian noise distributions
- Model visualization and parameter analysis

**Output**: `/docs/part1/1_warmup/2a_nonlinear_ssm/comprehensive_2a_models.png`

## Part 2b: EKF and UKF Implementation

**Objective**: Implement Extended Kalman Filter (EKF) and Unscented Kalman Filter (UKF) with analysis of linearization accuracy limits and sigma point failures.

**Features**:
- EKF with first-order Taylor expansion linearization
- UKF with unscented transformation and sigma points
- Linearization accuracy analysis under strong nonlinearity
- Sigma point failure analysis and visualization

**Output**: `/docs/part1/1_warmup/2b_ekf_ukf/comprehensive_2b_analysis.png`

## Part 2c: Particle Filter Implementation

**Objective**: Implement a standard particle filter (without tfp.experimental.mcmc.particle_filter) and analyze particle degeneracy issues.

**Features**:
- Standard particle filter with sequential importance sampling
- Multiple resampling strategies (systematic, stratified, multinomial)
- Particle degeneracy analysis and visualization
- Effective sample size (ESS) monitoring

**Output**: `/docs/part1/1_warmup/2c_particle_filter/comprehensive_2c_analysis.png`

## Part 2d: Performance Comparison

**Objective**: Compare PF and EKF/UKF performance with focus on evaluation metrics, runtime, and memory usage.

**Features**:
- Comprehensive performance comparison (PF vs EKF vs UKF)
- SSM evaluation metrics (RMSE, MAE, log-likelihood, coverage)
- Runtime and memory profiling (CPU/GPU RAM)
- Peak memory usage analysis
- Accuracy vs efficiency trade-offs

**Output**: `/docs/part1/1_warmup/2d_performance/comprehensive_2d_analysis.png`

## Usage

### Part 1a: Data Generation
```bash
cd tutorial/part1/1_warmup/1a_data_generation
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python plot_generation.py
```

### Part 1b: Analysis
```bash
cd tutorial/part1/1_warmup/1b_kf_analysis
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python comprehensive_analysis.py
```

### Part 2a: Nonlinear SSM
```bash
cd tutorial/part1/1_warmup/2a_nonlinear_ssm
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python nonlinear_ssm.py
```

### Part 2b: EKF and UKF
```bash
cd tutorial/part1/1_warmup/2b_ekf_ukf
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python ekf.py
python ukf.py
python nonlinear_analysis.py
```

### Part 2c: Particle Filter
```bash
cd tutorial/part1/1_warmup/2c_particle_filter
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python particle_filter.py
python degeneracy_analysis.py
```

### Part 2d: Performance Comparison
```bash
cd tutorial/part1/1_warmup/2d_performance_comparison
source /vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env/bin/activate
python performance_comparison.py
python runtime_memory_analysis.py
```

## Dependencies

- TensorFlow 2.x
- NumPy
- Matplotlib
- Pandas
- SciPy
- psutil (for memory profiling)
- memory_profiler (for detailed memory analysis)

## References

- Doucet, A., & Johansen, A. M. (2009). A tutorial on particle filtering and smoothing: Fifteen years later.


