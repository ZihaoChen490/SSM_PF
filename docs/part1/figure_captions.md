# Figure Captions - Comprehensive Nonlinear Filtering Analysis

## Part 2a: Comprehensive Model Visualizations
**File:** `comprehensive_2a_models.png`

**Caption:** Comprehensive visualization of nonlinear/non-Gaussian state space models showing (a) SV model true log-volatility h_t following AR(1) process with φ=0.91, (b) SV non-Gaussian observations y_t = β*exp(h_t/2)*ε_t with β=0.5, (c) SV time-varying volatility exp(h_t/2), (d) Range-Bearing 2D target trajectory with sensor at origin, (e) RB range observations (distance to sensor), and (f) RB bearing observations (angle to sensor). Demonstrates both Doucet(09) Example 4 SV model and Range-Bearing tracking model for comprehensive nonlinear filtering analysis.

## Part 2b: Comprehensive EKF vs UKF Analysis
**File:** `comprehensive_2b_analysis.png`

**Caption:** Comprehensive EKF vs UKF performance analysis showing (a) SV state estimation comparison with true log-volatility, (b) SV estimation errors demonstrating EKF bias due to linearization, (c) linearization accuracy limits for exp(x/2) function showing true nonlinear curve vs EKF's linear approximation (red dashed) and UKF sigma points (blue dots) - demonstrates how EKF's first-order Taylor expansion fails away from linearization point, (d) RB 2D trajectory comparison with true target path, (e) RB position error analysis demonstrating tracking accuracy, and (f) linearization limits in 2D Range-Bearing space showing true nonlinear contours (gray) vs EKF linearization region (red dashed lines) and UKF sigma points (blue dots) - illustrates why EKF fails with strong nonlinearity while UKF samples the true nonlinear function. Demonstrates linearization accuracy limits and sigma point methodology for both 1D and 2D nonlinear systems.

## Part 2c: Comprehensive Particle Filter Analysis  
**File:** `comprehensive_2c_analysis.png`

**Caption:** Comprehensive particle filter implementation and degeneracy demonstration showing (a) SV state estimation with 1000 particles demonstrating PF's ability to track non-Gaussian log-volatility, (b) SV effective sample size (ESS) evolution with resampling events (red dots) triggered when ESS < 500 - 20 resampling events occurred showing degeneracy correction mechanism, (c) SV weight distribution at key time points (t=0,20,60,89) using log10 scale demonstrating particle degeneracy as weights become concentrated over time, (d) SV likelihood function at different observations showing why certain particles receive higher weights, (e) RB 2D trajectory comparison with true target path showing PF tracking performance, (f) RB effective sample size evolution with resampling events - 47 resampling events occurred due to higher nonlinearity, (g) SV degeneracy vs state error relationship showing correlation between ESS and estimation accuracy (correlation: 0.010), and (h) RB degeneracy vs position error relationship showing correlation between ESS and tracking accuracy (correlation: -0.087). Demonstrates particle filter's ability to handle non-Gaussian observations, particle degeneracy issues, and the systematic resampling mechanism for both SV and Range-Bearing models.

## Part 2d: Performance Comparison Analysis
**File:** `comprehensive_2d_analysis.png`

**Caption:** Comprehensive performance comparison analysis showing (a) SV model runtime comparison across EKF, UKF, and PF filters, (b) RB model runtime comparison demonstrating computational efficiency differences, (c) SV model memory usage comparison showing peak memory consumption, (d) SV model accuracy comparison using RMSE metrics, (e) SV model R² score comparison showing correlation quality, and (f) complete performance summary table with RMSE, MAE, R², runtime, and memory metrics. Demonstrates practical considerations for filter selection based on runtime, memory, and accuracy trade-offs with multiple evaluation metrics including RMSE, MAE, MAPE, R², correlation, bias, and standard error.