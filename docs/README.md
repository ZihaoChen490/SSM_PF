# Documentation Directory

This repository contains the State Space Model and Particle Filter project. In this project, we are working on implementing a comprehensive pipeline from classical filtering (KF, EKF, UKF, PF) to particle flows (EDH, LEDH, KPFF, SPF) and differentiable particle filtering (DPF, OT-Sinkhorn, PF-PF).

## Environment Setup

```bash
# Activate the environment first
source tf_env/bin/activate

# Upgrade pip (recommended)
pip install --upgrade pip

# Install core packages
pip install numpy scipy matplotlib seaborn
pip install torch torchvision tensorflow tensorflow-probability
pip install jupyter tqdm ipython

# For FilterFlow (external dependency)
pip install absl-py dm-sonnet gast==0.3.3 graphs sonnet tensorflow_estimator
```

## Project Structure

- **Tutorials**: Specific implementation cases and examples are in the `tutorial/` directory
- **Results**: All experimental results, figures, and tables are saved in `docs/`
  - `docs/part1/`: Results for linear-Gaussian SSM and deterministic kernel flows
  - `docs/part2/`: Results for stochastic particle flows and differentiable particle filtering

## Quick Start

1. Activate the virtual environment: `source tf_env/bin/activate`
2. Navigate to specific tutorials in `tutorial/` for implementation details
3. Check `docs/` for experimental results and figures

