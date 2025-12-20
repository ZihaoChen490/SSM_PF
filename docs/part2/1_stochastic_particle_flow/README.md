# Part 2.1: Stochastic Particle Flow (SPF)

This section documents stochastic particle flows following Dai(21,22) and their use as proposals within the Li(17) PF-PF framework.

## 📚 Documentation

- **[METHODOLOGY.md](METHODOLOGY.md)**: Comprehensive guide on how to structure answers for questions (a) and (b), including experimental design, figure generation, and result presentation.
- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)**: Quick reference checklist for required figures, tables, and implementation steps.

## Objectives

### Question (a): Replicate main results of Dai(22)
- Fig. 2(a-d): Optimal homotopy path β*(λ) and stiffness mitigation
- Table I: Performance comparison (RMSE, tr(P))
- Fig. 3: Computing time comparison
- Fig. 5(a-d): Example 2 performance (position/velocity/acceleration RMSE)
- Diagnostic figures: Correctness verification, Lyapunov stability

### Question (b): Use optimized SPF as proposal in PF-PF
- Compare LEDH PF-PF (Li 2017) vs Dai optimized flow PF-PF
- RMSE comparison (position/velocity/acceleration)
- Computing time comparison
- Particle quality diagnostics (ESS, weight entropy)

## How to Run

### Question (a): Replicate Dai (2022) results
```bash
cd tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22

# Generate Fig. 2(a-d) - already implemented
python dai2022_figs.py

# Generate Table I - TODO
# python generate_table1.py

# Generate Fig. 3 - TODO
# python generate_fig3.py

# Generate Example 2 figures - TODO
# python dai2022_example2.py
```

### Question (b): PF-PF comparison
```bash
cd tutorial/part2/1_stochastic_particle_flow/b_pfpf_proposal_swap

# Run comparison experiment - TODO
# python pfpf_comparison.py

# Generate comparison figures - TODO
# python generate_comparison_figs.py
```

Outputs (figures/tables) are saved under:
- `a_main_results_dai22/`: Dai (2022) replication results
- `b_pfpf_proposal_swap/`: PF-PF comparison results

## Metrics
- Accuracy: RMSE, MAE
- Particle quality: ESS, weight entropy
- Stability: flow magnitude statistics, Jacobian conditioning (when available)
- Efficiency: runtime, iterations

## Notes
- Tunable SPF hyperparameters: step size, steps, noise scale, stiffness threshold
- When used as PF-PF proposal, include Jacobian/log-correction if available for consistency
- For optimal homotopy β*(λ), solve BVP using shooting method (see `dai2022_figs.py`)
