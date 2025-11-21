# Part 2.1: Stochastic Particle Flow (SPF)

This section documents stochastic particle flows following Dai(21,22) and their use as proposals within the Li(17) PF-PF framework.

## Objectives
- Replicate main results of Dai(22) for SPF stability and performance
- Use optimized SPF as proposal inside PF-PF and compare with LEDH (Li(17))

## How to Run
- SPF baseline experiments:
  - `python run_spf.py`
- PF-PF using SPF vs LEDH comparison:
  - `python exp/run_pfpf_compare.py` or `python exp/run_pfpf.py`

Outputs (figures/tables) are saved under this directory's `figs/` and `tables/` subfolders.

## Metrics
- Accuracy: RMSE, MAE
- Particle quality: ESS, weight entropy
- Stability: flow magnitude statistics, Jacobian conditioning (when available)
- Efficiency: runtime, iterations

## Notes
- Tunable SPF hyperparameters: step size, steps, noise scale, stiffness threshold
- When used as PF-PF proposal, include Jacobian/log-correction if available for consistency
