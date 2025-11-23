# -*- coding: utf-8 -*-
"""
Dai (2022) Example 1: composite plot (Fig 2 a–d) per prompt rules.

Output (single file saved under tutorial/part2/1_stochastic_particle_flow/figs):
  - fig2_composite.png : (a) β*(λ) vs β(λ)=λ; (b) e(λ)=β*(λ)−λ; (c) u*(λ)=β'(λ);
                         (d) R_stiff(λ) (log scale)

Style:
  - No grid, legend box off, larger fonts
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------
# Example 1: geometry & statistics
# ------------------------------
# Sensors at [3.5, 0]^T and [-3.5, 0]^T
sensors = np.array([[3.5, 0.0],
                    [-3.5, 0.0]])  # (x_i, y_i)

# Prior mean and covariance (x_prior=[3,5]^T, P_prior=diag(1000, 2))
x_prior = np.array([3.0, 5.0])
P_prior = np.diag([1000.0, 2.0])
M0 = np.linalg.inv(P_prior)  # SPD

# Measurement noise R = 0.04 I
R = 0.04 * np.eye(2)
Rinv = np.linalg.inv(R)


def bearing_gradients(x, sensor_xy):
    m = sensor_xy.shape[0]
    J = np.zeros((m, 2))
    for i in range(m):
        xi, yi = sensor_xy[i, 0], sensor_xy[i, 1]
        dx = x[0] - xi
        dy = x[1] - yi
        rho2 = dx*dx + dy*dy
        J[i, 0] = -dy / rho2
        J[i, 1] =  dx / rho2
    return J

# Gauss–Newton Hessian approximation for likelihood (constant at x̂)
xhat = x_prior.copy()
J = bearing_gradients(xhat, sensors)     # 2x2
Mh = J.T @ Rinv @ J                      # SPD/PSD

# Nuclear-norm condition number κ*(M)=tr(M)·tr(M^{-1})
def kappa_star(M):
    Minv = np.linalg.inv(M)
    return np.trace(M) * np.trace(Minv)

# dκ*/dβ for M(β)=M0 + β·ΔM
DeltaM = Mh - M0

def dkappa_d_beta(beta):
    M = M0 + beta * DeltaM
    Minv = np.linalg.inv(M)
    term1 = np.trace(DeltaM) * np.trace(Minv)
    term2 = np.trace(M) * (-np.trace(Minv @ DeltaM @ Minv))
    return term1 + term2

# β'' = μ * dκ*/dβ  (BVP with β(0)=0, β(1)=1). Shooting on β'(0).
mu = 0.2


def integrate_beta(beta0, beta0dot, N=800):
    h = 1.0 / N
    lam = np.linspace(0.0, 1.0, N+1)
    beta = np.zeros(N+1)
    betad = np.zeros(N+1)
    beta[0] = beta0
    betad[0] = beta0dot
    for k in range(N):
        b = beta[k]; v = betad[k]
        def g(b_curr): return mu * dkappa_d_beta(b_curr)
        # RK4 for the 2D system: b' = v, v' = g(b)
        k1_b = v;     k1_v = g(b)
        b2 = b + 0.5*h*k1_b; v2 = v + 0.5*h*k1_v
        k2_b = v2;    k2_v = g(b2)
        b3 = b + 0.5*h*k2_b; v3 = v + 0.5*h*k2_v
        k3_b = v3;    k3_v = g(b3)
        b4 = b + h*k3_b; v4 = v + h*k3_v
        k4_b = v4;    k4_v = g(b4)
        beta[k+1]  = b + (h/6.0)*(k1_b + 2*k2_b + 2*k3_b + k4_b)
        betad[k+1] = v + (h/6.0)*(k1_v + 2*k2_v + 2*k3_v + k4_v)
    return lam, beta, betad


def shoot_for_beta1(target=1.0, tol=1e-6, s_lo=1e-3, s_hi=20.0, maxit=60):
    lam, b_lo, _ = integrate_beta(0.0, s_lo)
    lam, b_hi, _ = integrate_beta(0.0, s_hi)
    for _ in range(20):
        if (b_lo[-1] - target) * (b_hi[-1] - target) < 0:
            break
        s_hi *= 2.0
        lam, b_hi, _ = integrate_beta(0.0, s_hi)
    sL, sH = s_lo, s_hi
    bL_end = b_lo[-1]; bH_end = b_hi[-1]
    for _ in range(maxit):
        sM = 0.5*(sL + sH)
        lam, bM, dM = integrate_beta(0.0, sM)
        err = bM[-1] - target
        if abs(err) < tol:
            return lam, bM, dM, sM
        if (bL_end - target) * err < 0:
            sH, bH_end = sM, err + target
        else:
            sL, bL_end = sM, err + target
    lam, bM, dM = integrate_beta(0.0, sM)
    return lam, bM, dM, sM

# Solve BVP to get β*(λ)
lam, beta_star, beta_dot, s0_opt = shoot_for_beta1()

# Baseline straight-line β(λ)=λ, error curve, control u*
beta_lin = lam.copy()
e_curve  = beta_star - beta_lin
u_star   = beta_dot

# Stiffness ratio: R_stiff(λ) = κ2(M(β(λ))) using eigenvalues of M
def rstiff_from_beta(beta_arr):
    rs = np.zeros_like(beta_arr)
    for i, b in enumerate(beta_arr):
        M = M0 + b * DeltaM   # SPD
        w = np.linalg.eigvalsh(M)
        rs[i] = (w.max() / w.min())
    return rs

rstiff     = rstiff_from_beta(beta_star)
rstiff_lin = rstiff_from_beta(beta_lin)

# Output directory (docs, flatten results here)
project_root = Path(__file__).resolve().parents[6]  # Navigate to SSM_PF root
FIG_DIR = project_root / "docs" / "part2" / "1_stochastic_particle_flow" / "a_main_results_dai22"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Composite figure (2×2)
plt.rcParams.update({"font.size": 16})
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) β*(λ) vs β(λ)=λ
ax = axes[0, 0]
ax.plot(lam, beta_star, label="β*(λ) (optimized)")
ax.plot(lam, beta_lin,  label="β(λ)=λ (baseline)", linestyle="--")
ax.set_xlabel("λ"); ax.set_ylabel("β(λ)")
ax.set_title("(a) β*(λ) vs β(λ)=λ")
ax.legend(frameon=False)
ax.grid(False)

# (b) e(λ) = β*(λ) − λ
ax = axes[0, 1]
ax.plot(lam, e_curve)
ax.set_xlabel("λ"); ax.set_ylabel("e(λ)=β*(λ)−λ")
ax.set_title("(b) e(λ) = β*(λ) − λ")
ax.grid(False)

# (c) u*(λ) = β'(λ)
ax = axes[1, 0]
ax.plot(lam, u_star)
ax.set_xlabel("λ"); ax.set_ylabel("u*(λ)=β'(λ)")
ax.set_title("(c) u*(λ)")
ax.grid(False)

# (d) R_stiff(λ) (log scale)
ax = axes[1, 1]
ax.semilogy(lam, rstiff, label="optimized β*")
ax.semilogy(lam, rstiff_lin, linestyle="--", label="baseline β=λ")
ax.set_xlabel("λ"); ax.set_ylabel("R_stiff(λ)")
ax.set_title("(d) Stiffness ratio")
ax.legend(frameon=False)
ax.grid(False)

plt.tight_layout()
out_path = FIG_DIR / "fig2_composite.png"
plt.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()

print("Saved composite figure to:", out_path)
