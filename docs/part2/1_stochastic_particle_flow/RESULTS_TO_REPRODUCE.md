# Results To Reproduce (Dai 2022 + PF-PF comparison)

This file records which results must be reproduced and where they map in the
project. Use it as the checklist before running experiments.

## Dai (2022) main results to reproduce

These are the paper's core contributions that the report must demonstrate:

1) General linear log-homotopy SPF
   - Derive SPF under general linear log-homotopy and verify correct posterior
     distribution (Theorem 2.2) and stability conditions (Theorem 2.3).
   - In practice, we show this via the Example 1 figures and optional
     diagnostics (correctness + Lyapunov stability).

2) Stiffness mitigation as optimal control
   - Formulate beta(lambda) as an optimal control problem, solve the 1-D BVP
     (Theorem 3.1), and show the optimized beta reduces stiffness and improves
     estimation accuracy with modest compute overhead.

## Example 1 (2-D bearings-only) required outputs

Required by docs/part2/1_stochastic_particle_flow/README.md:

- Fig. 2(a-d): optimized homotopy vs baseline and stiffness ratio
  - Script: tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/dai2022_figs.py
  - Output: docs/part2/1_stochastic_particle_flow/a_main_results_dai22/fig2_composite.png

- Table I: RMSE and tr(P) comparison (20 Monte Carlo runs)
  - Script: tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/generate_table1.py
  - Outputs:
    - docs/part2/1_stochastic_particle_flow/a_main_results_dai22/table1_results.txt
    - docs/part2/1_stochastic_particle_flow/a_main_results_dai22/table1_data.npz

- Fig. 3: computing time comparison (baseline vs optimized)
  - Script: tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/generate_fig3.py
  - Outputs:
    - docs/part2/1_stochastic_particle_flow/a_main_results_dai22/fig3_computing_time.png
    - docs/part2/1_stochastic_particle_flow/a_main_results_dai22/fig3_computing_time_boxplot.png

Optional diagnostics (strengthen Theorem 2.2/2.3 claims):
- correctness (linear-Gaussian case) and Lyapunov stability plots
- condition number comparisons baseline vs optimized

## Example 2 (9-D CV + bearings) required outputs

- Fig. 4: scenario plot (optional but recommended)
- Fig. 5(a-d): RMSE for position/velocity/acceleration and time comparison

Planned script:
- tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/dai2022_example2.py

Expected outputs:
- docs/part2/1_stochastic_particle_flow/a_main_results_dai22/fig4_example2_scenario.png
- docs/part2/1_stochastic_particle_flow/a_main_results_dai22/fig5_example2_performance.png

## PF-PF proposal swap (Part 2.1(b))

Goal: Use Dai-optimized SPF as the proposal in Li (2017) PF-PF and compare with
LEDH PF-PF.

Required comparisons:
- RMSE vs time (position/velocity/acceleration)
- computing time
- optional diagnostics: ESS, weight entropy

Planned scripts:
- tutorial/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap/pfpf_comparison.py
- tutorial/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap/generate_comparison_figs.py

Expected outputs:
- docs/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap/rmse_comparison.png
- docs/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap/time_comparison.png

