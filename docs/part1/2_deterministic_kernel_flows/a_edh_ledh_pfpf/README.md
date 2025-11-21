# Li(2017) Fig.1 – PF-PF(LEDH) Replication

This document summarizes the replication of Li(2017) Fig.1 (multi-target acoustic tracking) using our Python translation of the PF-PF(LEDH) algorithm.

- Setup: 4 targets, 25 sensors on a 5x5 grid, T=40 steps.
- Dynamics: Constant-velocity model per target; filtering Q = kron(I_4, Qii) with Qii = [[3,0,0.1,0],[0,3,0,0.1],[0.1,0,0.03,0],[0,0.1,0,0.03]].
- Measurements: Acoustic amplitude superposition, Gaussian noise with variance 0.01.
- PF-PF(LEDH): 500 particles; 29 exponential lambda steps; LEDH flow with per-particle linearization; weights updated via Jacobian accumulation + likelihood; resampling by ESS.
- Initialization: Small-variance Gaussian around the true initial state: sigma0 = [1,1,0.005,0.005] per target (repeated across 4 targets).
- MCMC: Disabled for this figure (kept the MATLAB code for reference).

Figure: matlab_style_fig1.png

Observations:
- The PF-PF(LEDH) estimates (dotted) broadly track the true trajectories (solid) across all targets.
- Small initialization variance is critical to stable performance; large variance degrades convergence.
- Using the filtering Q (Qii) instead of simulation Q is necessary to match Li(2017).
- Exponential lambda scheduling improves stability compared to uniform spacing.
- The acoustic measurement model’s nonlinearity makes Jacobian-based linearization accuracy important; per-particle LEDH helps.

Limitations & Notes:
- Numerical results are sensitive to random seeds and sigma0; we fix sigma0 to a small value for reproducibility.
- Simplified components (e.g., no MCMC refinement for this figure) were chosen to prioritize the Fig.1 replication.

Repro steps:
1) Activate env and run: python tutorial/part1/2_deterministic_kernel_flows/a_edh_ledh_pfpf/create_matlab_fig1.py
2) Output saved to: docs/part1/2/a/matlab_style_fig1.png
