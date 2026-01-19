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
# Initial prior mean: use original values but ensure consistent initialization
# All methods will use the same prior, so initial RMSE should be the same
S0_MEAN = np.array([50.0, 50.0, 10.0, 10.0, 40.0, 0.0, 0.0, 0.0, 0.0])
P0 = np.block([
    [10.0 * np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))],
    [np.zeros((3, 3)), 1e4 * np.eye(3), np.zeros((3, 3))],
    [np.zeros((3, 3)), np.zeros((3, 3)), 10.0 * np.eye(3)],
])

N_PARTICLES_PFF = 100  # Particle flow filter uses 100 particles
N_PARTICLES_SIR = 10_000  # PF-SIR uses 10,000 particles (as in Dai 2022)
N_MC = 20
N_STEPS_FLOW = 20
K = 20  # Number of measurement updates (Fig.5 uses this on x-axis)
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


def step_dynamics(x, F):
    """Propagate state using precomputed transition matrix F"""
    return F @ x


def meas_function(x):
    # Azimuth: atan(x / y), Elevation: atan(z / r)
    xt, yt, zt = x[0], x[1], x[2]
    r = np.sqrt(xt * xt + yt * yt)
    az = np.arctan(xt / yt)
    el = np.arctan(zt / r)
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
    """Compute d(kappa*)/d(beta) using nuclear norm proxy: kappa* = tr(M) * tr(M^{-1})"""
    M = M0 + beta * Mh
    # Make symmetric
    M = 0.5 * (M + M.T)
    # Add small regularization for numerical stability
    M = M + 1e-8 * np.eye(M.shape[0])
    
    try:
        Minv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        Minv = np.linalg.pinv(M)
    
    # Nuclear norm proxy: kappa* = tr(M) * tr(M^{-1})
    # d(kappa*)/d(beta) = tr(Mh) * tr(M^{-1}) - tr(M) * tr(M^{-1} @ Mh @ M^{-1})
    term1 = np.trace(Mh) * np.trace(Minv)
    term2 = -np.trace(M) * np.trace(Minv @ Mh @ Minv)
    return term1 + term2


def solve_beta_star(M0, Mh, mu, n_grid=200):  # Reduced from 400 to 200 for speed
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
    for expand_iter in range(20):
        if (b_lo[-1] - 1.0) * (b_hi[-1] - 1.0) < 0:
            break
        s_lo *= 2.0
        s_hi *= 2.0
        lam, b_lo, _ = integrate(0.0, s_lo)
        lam, b_hi, _ = integrate(0.0, s_hi)
    sL, sH = s_lo, s_hi
    bL_end = b_lo[-1]
    bH_end = b_hi[-1]
    for bisect_iter in range(40):  # Reduced from 60 to 40
        sM = 0.5 * (sL + sH)
        lam, bM, dM = integrate(0.0, sM)
        err = bM[-1] - 1.0
        if abs(err) < 1e-5:  # Relaxed from 1e-6 to 1e-5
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
    """Make matrix symmetric and positive definite (used in flow_update, not in dkappa_d_beta)"""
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
        # Temporarily disable diffusion noise to align with paper Fig.5
        noise = np.random.multivariate_normal(
            np.zeros(9), dl * Q_flow, size=particles.shape[0]
        )
        # noise = 0.0  # Deterministic flow for now
        particles = particles + drift + noise
    return particles


def multinomial_resample(weights):
    """Multinomial (sample-importance-resampling) algorithm."""
    N = len(weights)
    return np.random.choice(N, size=N, replace=True, p=weights)


def run_pf_sir(xs, ys, F, n_particles=10_000):
    """PF-SIR: Standard bootstrap particle filter with multinomial resampling
    
    Args:
        xs: true states [K, 9]
        ys: measurements [K, 2]
        F: precomputed transition matrix (expm(A*DT))
        n_particles: number of particles (default 10,000 as in Dai 2022)
    """
    # Process noise for PF-SIR (small but non-zero to maintain diversity)
    Q_proc = 1e-4 * np.eye(9)
    
    # Initialize particles from prior (same as PFF methods)
    particles = np.random.multivariate_normal(S0_MEAN, P0, n_particles)
    weights = np.ones(n_particles) / n_particles
    
    rmse_pos = []
    rmse_vel = []
    rmse_acc = []
    start = time.time()
    
    # Compute initial RMSE (t=0, before any update)
    # PF-SIR uses particle mean (since it has many particles, distribution is more spread out)
    # This should give higher initial RMSE than PFF methods
    est_init = particles.mean(axis=0)
    rmse_pos.append(np.linalg.norm(est_init[0:3] - xs[0, 0:3]))
    rmse_vel.append(np.linalg.norm(est_init[3:6] - xs[0, 3:6]))
    rmse_acc.append(np.linalg.norm(est_init[6:9] - xs[0, 6:9]))
    
    for t in range(1, K):
        # Prediction: propagate particles through dynamics with process noise
        # Vectorized: particles = (F @ particles.T).T + noise
        particles = (F @ particles.T).T
        # Add process noise
        process_noise = np.random.multivariate_normal(
            np.zeros(9), Q_proc, size=n_particles
        )
        particles = particles + process_noise
        
        # Update: compute importance weights from likelihood
        # Vectorized likelihood computation
        z_preds = np.array([meas_function(p) for p in particles])
        innovs = ys[t] - z_preds
        # Handle angle wrapping for azimuth
        innovs[:, 0] = np.arctan2(np.sin(innovs[:, 0]), np.cos(innovs[:, 0]))
        log_weights = -0.5 * np.sum(innovs @ np.linalg.inv(R) * innovs, axis=1)
        
        # Normalize weights
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= (np.sum(weights) + 1e-12)
        
        # Compute estimate using weighted average (before resampling)
        est = np.average(particles, weights=weights, axis=0)
        rmse_pos.append(np.linalg.norm(est[0:3] - xs[t, 0:3]))
        rmse_vel.append(np.linalg.norm(est[3:6] - xs[t, 3:6]))
        rmse_acc.append(np.linalg.norm(est[6:9] - xs[t, 6:9]))
        
        # Resample
        indices = multinomial_resample(weights)
        particles = particles[indices]
        weights = np.ones(n_particles) / n_particles
    
    elapsed = time.time() - start
    return np.array(rmse_pos), np.array(rmse_vel), np.array(rmse_acc), elapsed


def run_mc(xs, ys, F, use_optimal=True):
    """Run particle flow filter (baseline or optimal) on given trajectory
    
    Args:
        xs: true states [K, 9]
        ys: measurements [K, 2]
        F: precomputed transition matrix (expm(A*DT))
        use_optimal: whether to use optimal beta* or baseline beta(lambda)=lambda
    """
    # Initialize particles from prior (same as PF-SIR)
    particles = np.random.multivariate_normal(S0_MEAN, P0, N_PARTICLES_PFF)

    rmse_pos = []
    rmse_vel = []
    rmse_acc = []
    start = time.time()
    t_beta_total = 0.0
    
    # Compute initial RMSE (t=0, before any update)
    # PFF methods use particle mean (baseline and optimal should have same initial RMSE)
    est_init = particles.mean(axis=0)
    rmse_pos.append(np.linalg.norm(est_init[0:3] - xs[0, 0:3]))
    rmse_vel.append(np.linalg.norm(est_init[3:6] - xs[0, 3:6]))
    rmse_acc.append(np.linalg.norm(est_init[6:9] - xs[0, 6:9]))
    
    for t in range(1, K):
        t_step_start = time.time()
        # propagate: vectorized using precomputed F
        particles = (F @ particles.T).T

        # build homotopy
        x_mean = particles.mean(axis=0)
        P = np.cov((particles - x_mean).T) + 1e-6 * np.eye(9)
        M0 = np.linalg.inv(P)
        J = meas_jacobian(x_mean)
        hhat = meas_function(x_mean)
        Mh = J.T @ np.linalg.inv(R) @ J

        if use_optimal:
            t_beta_start = time.time()
            lam, beta_star, beta_dot = solve_beta_star(M0, Mh, MU)
            t_beta_end = time.time()
            t_beta_total += (t_beta_end - t_beta_start)
            if t == 0:
                print(f"  [t={t}] solve_beta_star took {t_beta_end - t_beta_start:.3f}s")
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
        
        t_step_elapsed = time.time() - t_step_start
        if t == 0 and use_optimal:
            print(f"  [t={t}] total step time: {t_step_elapsed:.3f}s (beta: {t_beta_total:.3f}s)")

    elapsed = time.time() - start
    if use_optimal:
        print(f"  Total time: {elapsed:.3f}s, beta_star time: {t_beta_total:.3f}s ({100*t_beta_total/elapsed:.1f}%)")
    return np.array(rmse_pos), np.array(rmse_vel), np.array(rmse_acc), elapsed


def main():
    rmse_pos_b = []
    rmse_vel_b = []
    rmse_acc_b = []
    rmse_pos_o = []
    rmse_vel_o = []
    rmse_acc_o = []
    rmse_pos_sir = []
    rmse_vel_sir = []
    rmse_acc_sir = []
    times_b = []
    times_o = []
    times_sir = []

    # Precompute transition matrix F once (for all methods)
    A = dynamics_matrix(EPS)
    if expm is not None:
        F = expm(A * DT)
    else:
        # Fallback: use Euler approximation
        F = np.eye(9) + A * DT
    
    print(f"Running {N_MC} Monte Carlo runs...")
    for mc_idx in range(N_MC):
        print(f"\nMC run {mc_idx+1}/{N_MC}")
        
        # Generate same trajectory for all methods
        xs = np.zeros((K, 9))
        ys = np.zeros((K, 2))
        xs[0] = S0_TRUE.copy()
        np.random.seed(mc_idx * 1000)  # Ensure same measurements across methods
        ys[0] = meas_function(xs[0]) + np.random.multivariate_normal(np.zeros(2), R)
        for t in range(1, K):
            xs[t] = step_dynamics(xs[t - 1], F)
            ys[t] = meas_function(xs[t]) + np.random.multivariate_normal(np.zeros(2), R)
        
        np.random.seed(mc_idx * 1000 + 1)  # Different seed for PF-SIR particles
        t0 = time.time()
        rp_sir, rv_sir, ra_sir, ts = run_pf_sir(xs, ys, F, n_particles=N_PARTICLES_SIR)

        np.random.seed(mc_idx * 1000 + 2)  # Same seed for baseline and optimal (so initial RMSE is same)
        t0 = time.time()
        rp, rv, ra, tb = run_mc(xs, ys, F, use_optimal=False)
        np.random.seed(mc_idx * 1000 + 2)  # Same seed as baseline (so initial RMSE is same)
        t0 = time.time()
        rp2, rv2, ra2, to = run_mc(xs, ys, F, use_optimal=True)

        
        rmse_pos_sir.append(rp_sir)
        rmse_vel_sir.append(rv_sir)
        rmse_acc_sir.append(ra_sir)
        rmse_pos_b.append(rp)
        rmse_vel_b.append(rv)
        rmse_acc_b.append(ra)
        rmse_pos_o.append(rp2)
        rmse_vel_o.append(rv2)
        rmse_acc_o.append(ra2)
        times_sir.append(ts)
        times_b.append(tb)
        times_o.append(to)

    rmse_pos_sir = np.mean(rmse_pos_sir, axis=0)
    rmse_vel_sir = np.mean(rmse_vel_sir, axis=0)
    rmse_acc_sir = np.mean(rmse_acc_sir, axis=0)
    rmse_pos_b = np.mean(rmse_pos_b, axis=0)
    rmse_vel_b = np.mean(rmse_vel_b, axis=0)
    rmse_acc_b = np.mean(rmse_acc_b, axis=0)
    rmse_pos_o = np.mean(rmse_pos_o, axis=0)
    rmse_vel_o = np.mean(rmse_vel_o, axis=0)
    rmse_acc_o = np.mean(rmse_acc_o, axis=0)

    # Generate trajectory for Fig4 (use same F as in MC runs)
    xs = np.zeros((K, 9))
    xs[0] = S0_TRUE.copy()
    for t in range(1, K):
        xs[t] = step_dynamics(xs[t - 1], F)

    project_root = Path(__file__).resolve().parents[4]
    out_dir = project_root / "docs" / "part2" / "1_stochastic_particle_flow" / "a_main_results_dai22"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Combined Fig4 and Fig5
    from matplotlib.gridspec import GridSpec
    
    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1, 1], hspace=0.35, wspace=0.4, left=0.06, right=0.98, top=0.95, bottom=0.1)
    
    # Fig4: 3D scenario plot (left side, spans both rows)
    ax4 = fig.add_subplot(gs[:, 0], projection='3d')
    # Plot trajectory (from initial location 40,40,40)
    ax4.plot(xs[:, 0], xs[:, 1], xs[:, 2], lw=2, label="Trajectory", color="blue")
    # Sensor at (0, 0, 0)
    ax4.scatter([0], [0], [0], marker='s', s=150, color='red', label="Sensor (0,0,0)", zorder=10)
    # Initial location at (40, 40, 40)
    ax4.scatter([xs[0, 0]], [xs[0, 1]], [xs[0, 2]], marker='o', s=150, color='green', 
                label=f"Initial ({xs[0,0]:.0f},{xs[0,1]:.0f},{xs[0,2]:.0f})", zorder=10)
    ax4.set_title("(a) Example 2 Scenario", fontsize=13)
    ax4.set_xlabel("x", fontsize=11)
    ax4.set_ylabel("y", fontsize=11)
    ax4.set_zlabel("z", fontsize=11)
    ax4.legend(loc="best", fontsize=9, framealpha=0.9)
    
    # Fig5: Performance plots (right side, 2x2)
    ax5a = fig.add_subplot(gs[0, 1])
    ax5b = fig.add_subplot(gs[0, 2])
    ax5c = fig.add_subplot(gs[1, 1])
    ax5d = fig.add_subplot(gs[1, 2])
    
    t = np.arange(K)
    mc_idx = np.arange(1, N_MC + 1)
    
    # Helper function to plot RMSE with semilogy and correct styling
    def plot_rmse(ax, y_baseline, y_opt, y_sir, title):
        ax.semilogy(t, y_baseline, "--", label=r"PFF ($\beta(\lambda)=\lambda$)", 
                    linewidth=2, color="0.5")  # Gray dashed
        ax.semilogy(t, y_opt, "-", label=r"PFF (optimal $\beta^*$)", 
                    linewidth=2, color="r")  # Red solid
        ax.semilogy(t, y_sir, "-", label="PF-SIR", 
                    linewidth=2, color="b")  # Blue solid
        ax.set_xlim(0, K - 1)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("time", fontsize=11)
        ax.set_ylabel("RMSE", fontsize=11)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(False)
    
    # Position RMSE
    plot_rmse(ax5a, rmse_pos_b, rmse_pos_o, rmse_pos_sir, "(b) Position RMSE")
    
    # Velocity RMSE
    plot_rmse(ax5b, rmse_vel_b, rmse_vel_o, rmse_vel_sir, "(c) Velocity RMSE")
    
    # Acceleration RMSE
    plot_rmse(ax5c, rmse_acc_b, rmse_acc_o, rmse_acc_sir, "(d) Acceleration RMSE")
    
    # Computing time (line plot, not bar chart)
    # Convert times to numpy arrays to ensure proper plotting
    times_b_arr = np.array(times_b)
    times_o_arr = np.array(times_o)
    times_sir_arr = np.array(times_sir)
    
    # Computing time (line plot, not bar chart)
    # Convert times to numpy arrays to ensure proper plotting
    times_b_arr = np.array(times_b)
    times_o_arr = np.array(times_o)
    times_sir_arr = np.array(times_sir)
    
    # Check if arrays are not empty and have correct length
    if len(times_b_arr) > 0 and len(times_o_arr) > 0 and len(times_sir_arr) > 0:
        # Ensure arrays have same length as mc_idx
        if len(times_b_arr) == len(mc_idx) and len(times_o_arr) == len(mc_idx) and len(times_sir_arr) == len(mc_idx):
            ax5d.plot(mc_idx, times_b_arr, "--", label="PFF baseline", linewidth=2, color="0.5")  # Gray dashed
            ax5d.plot(mc_idx, times_o_arr, "-", label="PFF optimal", linewidth=2, color="r")  # Red solid
            ax5d.plot(mc_idx, times_sir_arr, "-", label="PF-SIR", linewidth=2, color="b")  # Blue solid
            ax5d.set_xlabel("MC run index", fontsize=11)
            ax5d.set_ylabel("Time (s)", fontsize=11)
            ax5d.set_title("(e) Computing time", fontsize=13)
            # Set y-axis limits to 8-20 as specified, but allow some flexibility if data is outside
            time_min = min(np.min(times_b_arr), np.min(times_o_arr), np.min(times_sir_arr))
            time_max = max(np.max(times_b_arr), np.max(times_o_arr), np.max(times_sir_arr))
            if time_max > 20:
                ax5d.set_ylim(max(0, time_min * 0.9), time_max * 1.1)
            else:
                ax5d.set_ylim(0, 10)
            ax5d.legend(frameon=False, fontsize=9)
            ax5d.grid(False)

    plt.savefig(out_dir / "fig4and5.png", dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Combined figure saved to: {out_dir / 'fig4and5.png'}")


if __name__ == "__main__":
    main()
