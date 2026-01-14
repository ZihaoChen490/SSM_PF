# Part 2.2: Differentiable Particle Filter (DPF)

This section documents a differentiable particle filter with soft-resampling and entropy-regularized optimal transport (OT) resampling via the Sinkhorn algorithm, following Corenflos(21) and Chen(23).

## Objectives
- Implement soft-resampling (mixture with uniform) to enable backpropagation
- Implement OT-Sinkhorn resampling and tune ε and iterations for bias-variance-speed trade-offs
- Compare OT against at least two alternative differentiable resampling methods

## How to Run
- Soft-resampling experiments:
  - `python run_dpf_soft.py`
- OT-Sinkhorn experiments and sensitivity analysis:
  - `python run_dpf_ot.py`
- Comparisons (soft / OT / Gumbel / ST-Gumbel):
  - `python ii_other_comparisons/run_dpf_compare.py`

Outputs (figures/tables) are saved under this directory's `figs/` and `tables/` subfolders.

## Alternatives to Compare
- Gumbel-Softmax resampling
- Straight-through estimator (ST) or REINFORCE-based relaxations

## Metrics and Diagnostics
- Accuracy: RMSE/MAE of state estimates
- Differentiability: gradient norms, stability through resampling
- Efficiency: runtime, iteration counts, memory
- Particle quality: ESS, weight entropy

## Notes
- OT regularization ε and iteration count control bias vs smoothness vs speed
- For soft-resampling, α controls mixture smoothness (α→0 near-discrete)
