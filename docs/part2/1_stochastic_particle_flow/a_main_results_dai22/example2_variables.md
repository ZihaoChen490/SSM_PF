# Example 2 Variables (Script Reference)

This table lists the key variables used in
`tutorial/part2/1_stochastic_particle_flow/a_main_results_dai22/dai2022_example2.py`.

| Category | Variable | Description |
| --- | --- | --- |
| Dynamics | `EPS` | Damping/decay constant ε in A matrix |
| Dynamics | `A` | 9×9 dynamics matrix (CV with decay) |
| Dynamics | `DT` | Time step size |
| Dynamics | `T_STEPS` | Number of time steps |
| Dynamics | `S0_TRUE` | True initial state `[x,y,z,vx,vy,vz,ax,ay,az]` |
| Prior | `S0_MEAN` | Prior mean of initial state |
| Prior | `P0` | Prior covariance of initial state |
| Measurement | `R` | Measurement noise covariance (azimuth/elevation) |
| Measurement | `meas_function` | Nonlinear measurement model |
| Measurement | `meas_jacobian` | Jacobian of measurement model |
| Particle Flow | `N_PARTICLES` | Number of particles (PF) |
| Particle Flow | `N_STEPS_FLOW` | Number of homotopy steps per update |
| Particle Flow | `MU` | Homotopy optimal control weight μ |
| Homotopy | `solve_beta_star` | BVP solver for β*(λ) |
| Homotopy | `beta_func` | β(λ) function (baseline/optimal) |
| Homotopy | `beta_dot_func` | β′(λ) function (baseline/optimal) |
| Statistics | `rmse_pos` | Position RMSE trajectory |
| Statistics | `rmse_vel` | Velocity RMSE trajectory |
| Statistics | `rmse_acc` | Acceleration RMSE trajectory |
| Statistics | `times_b` | Baseline timing per MC run |
| Statistics | `times_o` | Optimal timing per MC run |
| Diagnostics | `M0` | Inverse sample covariance (prior Hessian) |
| Diagnostics | `Mh` | Gauss–Newton Hessian of log-likelihood |
| Diagnostics | `S` | ∇∇log p (used in K1/K2) |
| Diagnostics | `S_inv` | Inverse of S |
| Diagnostics | `Q_flow` | Diffusion matrix in flow update |
