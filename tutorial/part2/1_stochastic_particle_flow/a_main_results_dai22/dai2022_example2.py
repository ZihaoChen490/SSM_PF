# -*- coding: utf-8 -*-
"""
Dai (2022) Example 2: 9-D CV model with azimuth/elevation measurements.

Outputs:
  - Fig. 4 scenario plot
  - Fig. 5(a-d) RMSE (pos/vel/acc) and computing time
"""

import numpy as np
import time
from pathlib import Path
import matplotlib.pyplot as plt

try:
    from scipy.linalg import expm
except Exception:
    expm = None


# ------------------------------
# Parameters (from Dai 2022)
# ------------------------------
EPS = 1e-2
MU = 1e-5
R = 1e-6 * np.eye(2)

S0_TRUE = np.array([40.0, 40.0, 40.0, 8.0, 0.0, -3.0, 0.0, 0.0, 0.0])
S0_MEAN = np.array([50.0, 50.0, 10.0, 10.0, 40.0, 0.0, 0.0, 0.0, 0.0])
P0 = np.block([
    [10.0 * np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))],
    [np.zeros((3, 3)), 1e4 * np.eye(3), np.zeros((3, 3))],
    [np.zeros((3, 3)), np.zeros((3, 3)), 10.0 * np.eye(3)],
])

N_PARTICLES = 100
N_MC = 20
N_STEPS_FLOW = 20
T_STEPS = 40
DT = 1.0


# ------------------------------
# Dynamics and measurement
# ------------------------------
def dynamics_matrix(eps):
    I = np.eye(3)
    Z = np.zeros((3, 3))
    A = np.block([
        [-eps * I, I, Z],
        [Z, -eps * I, I],
        [Z, Z, -eps * I],
    ])
    return A


def step_dynamics(x, A, dt):
    if expm is not None:
        F = expm(A * dt)
        return F @ x
    return x + dt * (A @ x)


def meas_function(x):
    # Azimuth: atan(x / y), Elevation: atan(z / r)
    xt, yt, zt = x[0], x[1], x[2]
    r = np.sqrt(xt * xt + yt * yt)
    az = np.arctan2(xt, yt)
    el = np.arctan2(zt, r)
    return np.array([az, el])


def meas_jacobian(x):
    xt, yt, zt = x[0], x[1], x[2]
    r2 = xt * xt + yt * yt
    r = np.sqrt(r2)
    u = zt / max(r, 1e-12)
    c = 1.0 / (1.0 + u * u)

    # az = atan(x/y)
    daz_dx = yt / max(r2, 1e-12)
    daz_dy = -xt / max(r2, 1e-12)

    # el = atan(z/r)
    del_dx = c * (-zt * xt) / max(r ** 3, 1e-12)
    del_dy = c * (-zt * yt) / max(r ** 3, 1e-12)
    del_dz = c * (1.0 / max(r, 1e-12))

    J = np.zeros((2, 9))
    J[0, 0] = daz_dx
    J[0, 1] = daz_dy
    J[1, 0] = del_dx
    J[1, 1] = del_dy
    J[1, 2] = del_dz
    return J


# ------------------------------
# Optimal homotopy (Eq. 26/28)
# ------------------------------
def dkappa_d_beta(M0, Mh, beta):
    M = M0 + beta * Mh
    M = _safe_sym_pd(M, eps=1e-6)
    try:
        Minv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        Minv = np.linalg.pinv(M)
    H_h = -Mh  # ∇∇ log h
    term1 = np.trace(H_h) * np.trace(Minv)
    term2 = np.trace(M) * np.trace(Minv @ Minv @ H_h)
    return term1 + term2


def solve_beta_star(M0, Mh, mu, n_grid=400):
    def integrate(beta0, beta0dot):
        h = 1.0 / n_grid
        lam = np.linspace(0.0, 1.0, n_grid + 1)
        beta = np.zeros(n_grid + 1)
        betad = np.zeros(n_grid + 1)
        beta[0] = beta0
        betad[0] = beta0dot
        for k in range(n_grid):
            b = beta[k]
            v = betad[k]
            def g(bc):
                return -mu * dkappa_d_beta(M0, Mh, bc)
            k1_b = v
            k1_v = g(b)
            b2 = b + 0.5 * h * k1_b
            v2 = v + 0.5 * h * k1_v
            k2_b = v2
            k2_v = g(b2)
            b3 = b + 0.5 * h * k2_b
            v3 = v + 0.5 * h * k2_v
            k3_b = v3
            k3_v = g(b3)
            b4 = b + h * k3_b
            v4 = v + h * k3_v
            k4_b = v4
            k4_v = g(b4)
            beta[k + 1] = b + (h / 6.0) * (k1_b + 2 * k2_b + 2 * k3_b + k4_b)
            betad[k + 1] = v + (h / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        return lam, beta, betad

    # Shooting with symmetric bracket
    s_lo, s_hi = -20.0, 20.0
    lam, b_lo, _ = integrate(0.0, s_lo)
    lam, b_hi, _ = integrate(0.0, s_hi)
    for _ in range(20):
        if (b_lo[-1] - 1.0) * (b_hi[-1] - 1.0) < 0:
            break
        s_lo *= 2.0
        s_hi *= 2.0
        lam, b_lo, _ = integrate(0.0, s_lo)
        lam, b_hi, _ = integrate(0.0, s_hi)
    sL, sH = s_lo, s_hi
    bL_end = b_lo[-1]
    bH_end = b_hi[-1]
    for _ in range(60):
        sM = 0.5 * (sL + sH)
        lam, bM, dM = integrate(0.0, sM)
        err = bM[-1] - 1.0
        if abs(err) < 1e-6:
            return lam, bM, dM
        if (bL_end - 1.0) * err < 0:
            sH, bH_end = sM, err + 1.0
        else:
            sL, bL_end = sM, err + 1.0
    lam, bM, dM = integrate(0.0, sM)
    return lam, bM, dM


# ------------------------------
# Particle flow update
# ------------------------------
def _safe_sym_pd(M, eps=1e-9):
    M = 0.5 * (M + M.T)
    if not np.all(np.isfinite(M)):
        return np.eye(M.shape[0]) * eps
    M = M + np.eye(M.shape[0]) * eps
    w, v = np.linalg.eigh(M)
    w = np.maximum(w, eps)
    return v @ np.diag(w) @ v.T


def flow_update(
    particles,
    z,
    n_steps,
    beta_func,
    beta_dot_func,
    M0,
    x_hat,
    J_hat,
    h_hat,
    Q_func,
):
    lam_vals = np.linspace(0.0, 1.0, n_steps + 1)
    Mh = J_hat.T @ np.linalg.inv(R) @ J_hat
    z_lin = z - h_hat + J_hat @ x_hat
    JT_Rinv_zlin = J_hat.T @ np.linalg.inv(R) @ z_lin
    for i in range(n_steps):
        lam = lam_vals[i]
        beta = float(beta_func(lam))
        beta_dot = float(beta_dot_func(lam))
        if not np.isfinite(beta) or not np.isfinite(beta_dot):
            beta = lam
            beta_dot = 1.0

        M = _safe_sym_pd(M0 + beta * Mh, eps=1e-9)
        P = np.linalg.solve(M, np.eye(M.shape[0]))

        b = M0 @ x_hat + beta * JT_Rinv_zlin
        bdot = beta_dot * JT_Rinv_zlin
        m = P @ b
        mdot = -P @ (beta_dot * Mh) @ m + P @ bdot

        Q_flow = _safe_sym_pd(Q_func(M0, Mh, beta), eps=1e-9)
        F = -0.5 * (Q_flow @ M + beta_dot * (P @ Mh))
        c = mdot - F @ m
        F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)

        dl = lam_vals[i + 1] - lam_vals[i]
        drift = dl * ((F @ particles.T) + c[:, None]).T
        drift = np.clip(drift, -1e6, 1e6)
        noise = np.random.multivariate_normal(
            np.zeros(9), dl * Q_flow, size=particles.shape[0]
        )
        particles = particles + drift + noise
    return particles


def run_mc(use_optimal=True):
    A = dynamics_matrix(EPS)
    xs = np.zeros((T_STEPS, 9))
    ys = np.zeros((T_STEPS, 2))
    xs[0] = S0_TRUE.copy()
    ys[0] = meas_function(xs[0]) + np.random.multivariate_normal(np.zeros(2), R)
    for t in range(1, T_STEPS):
        xs[t] = step_dynamics(xs[t - 1], A, DT)
        ys[t] = meas_function(xs[t]) + np.random.multivariate_normal(np.zeros(2), R)

    particles = np.random.multivariate_normal(S0_MEAN, P0, N_PARTICLES)

    rmse_pos = []
    rmse_vel = []
    rmse_acc = []
    start = time.time()
    for t in range(T_STEPS):
        # propagate
        particles = np.array([step_dynamics(p, A, DT) for p in particles])

        # build homotopy
        x_mean = particles.mean(axis=0)
        P = np.cov((particles - x_mean).T) + 1e-6 * np.eye(9)
        M0 = np.linalg.inv(P)
        J = meas_jacobian(x_mean)
        hhat = meas_function(x_mean)
        Mh = J.T @ np.linalg.inv(R) @ J

        if use_optimal:
            lam, beta_star, beta_dot = solve_beta_star(M0, Mh, MU)
            beta_func = lambda l: np.interp(l, lam, beta_star)
            beta_dot_func = lambda l: np.interp(l, lam, beta_dot)
        else:
            beta_func = lambda l: l
            beta_dot_func = lambda l: 1.0

        Q_func = lambda _M0, _Mh, _b: np.linalg.inv(_M0 + _b * _Mh)

        particles = flow_update(
            particles,
            ys[t],
            N_STEPS_FLOW,
            beta_func,
            beta_dot_func,
            M0,
            x_mean,
            J,
            hhat,
            Q_func,
        )

        est = particles.mean(axis=0)
        rmse_pos.append(np.linalg.norm(est[0:3] - xs[t, 0:3]))
        rmse_vel.append(np.linalg.norm(est[3:6] - xs[t, 3:6]))
        rmse_acc.append(np.linalg.norm(est[6:9] - xs[t, 6:9]))

    elapsed = time.time() - start
    return np.array(rmse_pos), np.array(rmse_vel), np.array(rmse_acc), elapsed


def main():
    rmse_pos_b = []
    rmse_vel_b = []
    rmse_acc_b = []
    rmse_pos_o = []
    rmse_vel_o = []
    rmse_acc_o = []
    times_b = []
    times_o = []

    for _ in range(N_MC):
        rp, rv, ra, tb = run_mc(use_optimal=False)
        rp2, rv2, ra2, to = run_mc(use_optimal=True)
        rmse_pos_b.append(rp)
        rmse_vel_b.append(rv)
        rmse_acc_b.append(ra)
        rmse_pos_o.append(rp2)
        rmse_vel_o.append(rv2)
        rmse_acc_o.append(ra2)
        times_b.append(tb)
        times_o.append(to)

    rmse_pos_b = np.mean(rmse_pos_b, axis=0)
    rmse_vel_b = np.mean(rmse_vel_b, axis=0)
    rmse_acc_b = np.mean(rmse_acc_b, axis=0)
    rmse_pos_o = np.mean(rmse_pos_o, axis=0)
    rmse_vel_o = np.mean(rmse_vel_o, axis=0)
    rmse_acc_o = np.mean(rmse_acc_o, axis=0)

    # Fig. 4 scenario plot
    A = dynamics_matrix(EPS)
    xs = np.zeros((T_STEPS, 9))
    xs[0] = S0_TRUE.copy()
    for t in range(1, T_STEPS):
        xs[t] = step_dynamics(xs[t - 1], A, DT)

    project_root = Path(__file__).resolve().parents[4]
    out_dir = project_root / "docs" / "part2" / "1_stochastic_particle_flow" / "a_main_results_dai22"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(xs[:, 0], xs[:, 1], xs[:, 2], lw=2)
    ax.scatter([0], [0], [0], marker='s', s=60)
    ax.set_title("Fig. 4: Example 2 scenario")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_example2_scenario.png", dpi=200, bbox_inches='tight')
    plt.close()

    # Fig. 5 plots
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    t = np.arange(T_STEPS)
    axes[0, 0].plot(t, rmse_pos_b, label="baseline", lw=2)
    axes[0, 0].plot(t, rmse_pos_o, label="optimized", lw=2)
    axes[0, 0].set_title("Position RMSE")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(False)

    axes[0, 1].plot(t, rmse_vel_b, label="baseline", lw=2)
    axes[0, 1].plot(t, rmse_vel_o, label="optimized", lw=2)
    axes[0, 1].set_title("Velocity RMSE")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(False)

    axes[1, 0].plot(t, rmse_acc_b, label="baseline", lw=2)
    axes[1, 0].plot(t, rmse_acc_o, label="optimized", lw=2)
    axes[1, 0].set_title("Acceleration RMSE")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(False)

    axes[1, 1].bar(["baseline", "optimized"], [np.mean(times_b), np.mean(times_o)])
    axes[1, 1].set_title("Computing time (MC avg)")
    axes[1, 1].grid(False)

    plt.tight_layout()
    plt.savefig(out_dir / "fig5_example2_performance.png", dpi=200, bbox_inches='tight')
    plt.close()

    print("Saved Fig. 4 and Fig. 5 outputs to:", out_dir)


if __name__ == "__main__":
    main()
