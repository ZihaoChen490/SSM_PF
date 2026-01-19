import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp, solve_bvp

# -----------------------------
# Problem setup (matches Section 4 example)
# -----------------------------
S = np.array([[3.5, 0.0], [-3.5, 0.0]])
x_prior = np.array([3.0, 5.0])
P_prior = np.diag([1000.0, 2.0])
M0 = np.linalg.inv(P_prior)

R = 0.04 * np.eye(2)
Rinv = np.linalg.inv(R)
mu = 0.2

z = np.array([0.4754, 1.1868])
x_true = np.array([4.0, 4.0])

Q = np.diag([4.0, 0.4])

# -----------------------------
# Measurement model: bearing sensors
# -----------------------------

def h(x, S):
    return np.array([np.arctan2(x[1] - si[1], x[0] - si[0]) for si in S])


def H_jacobian(x, S):
    H = np.zeros((S.shape[0], 2))
    for i, (sx, sy) in enumerate(S):
        dx = x[0] - sx
        dy = x[1] - sy
        rho2 = dx * dx + dy * dy
        H[i, 0] = -dy / rho2
        H[i, 1] = dx / rho2
    return H


x_hat = x_prior.copy()
H_hat = H_jacobian(x_hat, S)
h_hat = h(x_hat, S)

Mh = H_hat.T @ Rinv @ H_hat

# -----------------------------
# Condition number kappa*(M) = tr(M) tr(M^{-1})
# -----------------------------

def kappa_star(M):
    Minv = np.linalg.inv(M)
    return float(np.trace(M) * np.trace(Minv))


def dkappa_star_dbeta(beta):
    beta = float(beta)
    M = M0 + beta * Mh
    Minv = np.linalg.inv(M)
    return float(
        np.trace(Mh) * np.trace(Minv) - np.trace(M) * np.trace(Minv @ Mh @ Minv)
    )


# -----------------------------
# Solve beta*(lambda) by BVP
# -----------------------------

def integrate_beta_star(beta0=0.0, beta_dot0=1.0, N=400, rtol=1e-6, atol=1e-9):
    def rhs(lam, y):
        beta, beta_dot = y
        beta_ddot = mu * dkappa_star_dbeta(beta)
        return [beta_dot, beta_ddot]

    t_eval = np.linspace(0.0, 1.0, N + 1)
    sol = solve_ivp(rhs, (0.0, 1.0), [beta0, beta_dot0], t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError("solve_ivp failed in integrate_beta_star")
    lam = sol.t
    beta = sol.y[0]
    beta_dot = sol.y[1]
    return lam, beta, beta_dot


def solve_beta_star_via_shooting(N=400, tol=1e-6):
    def ode(lam, y):
        beta = y[0]
        beta_dot = y[1]
        dd = np.array([dkappa_star_dbeta(b) for b in beta])
        return np.vstack([beta_dot, mu * dd])

    def bc(ya, yb):
        return np.array([ya[0] - 0.0, yb[0] - 1.0])

    lam = np.linspace(0.0, 1.0, N + 1)
    y_guess = np.vstack([lam, np.ones_like(lam)])
    sol = solve_bvp(ode, bc, lam, y_guess, tol=tol, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed: {sol.message}")
    beta = sol.y[0]
    beta_dot = sol.y[1]
    if beta.min() < 0.0:
        print(f"[beta*] Warning: beta has negatives (min={beta.min():.6f}); projecting to beta>=0.")
        beta = np.maximum(beta, 0.0)
        if beta[-1] <= 0:
            raise RuntimeError("[beta*] beta collapsed after projection.")
        beta = beta / beta[-1]
        spline = CubicSpline(sol.x, beta, bc_type="clamped")
        beta_dot = spline(sol.x, 1)
    return sol.x, beta, beta_dot, float(beta_dot[0])


# -----------------------------
# Stochastic particle flow filter (Euler–Maruyama)
# -----------------------------

def particle_flow_step(particles, dlam, beta, beta_dot, z, Q, Q_diffusion, diffusion_noise=None):
    M = M0 + beta * Mh
    P = np.linalg.inv(M)

    z_lin = z - h_hat + H_hat @ x_hat

    b = M0 @ x_prior + beta * (H_hat.T @ Rinv @ z_lin)
    bdot = beta_dot * (H_hat.T @ Rinv @ z_lin)

    m = P @ b
    mdot = -P @ (beta_dot * Mh) @ m + P @ bdot

    F = -0.5 * (Q @ M + beta_dot * (P @ Mh))
    c = mdot - F @ m

    drift = dlam * ((F @ particles.T) + c[:, None]).T

    if diffusion_noise is None:
        noise = np.random.multivariate_normal(
            np.zeros(particles.shape[1]), dlam * Q_diffusion, size=particles.shape[0]
        )
    else:
        noise = diffusion_noise

    return particles + drift + noise


def stochastic_particle_flow_filter(
    particles0,
    z,
    n_steps=20,
    beta_of_lambda=None,
    betadot_of_lambda=None,
    Q=Q,
    Q_diffusion=None,
    diffusion_noise_seq=None,
):
    if Q_diffusion is None:
        Q_diffusion = Q

    particles = particles0.copy()
    t0 = time.time()
    lambda_grid = np.linspace(0.0, 1.0, n_steps + 1)

    for k in range(n_steps):
        lam = lambda_grid[k]
        dlam = lambda_grid[k + 1] - lam

        if beta_of_lambda is None or betadot_of_lambda is None:
            beta = lam
            beta_dot = 1.0
        else:
            beta = float(beta_of_lambda(lam))
            beta_dot = float(betadot_of_lambda(lam))

        noise_k = diffusion_noise_seq[k] if diffusion_noise_seq is not None else None
        particles = particle_flow_step(
            particles=particles,
            dlam=dlam,
            beta=beta,
            beta_dot=beta_dot,
            z=z,
            Q=Q,
            Q_diffusion=Q_diffusion,
            diffusion_noise=noise_k,
        )

    elapsed = time.time() - t0
    x_mean = particles.mean(axis=0)
    P_emp = np.cov((particles - x_mean).T)
    return particles, P_emp, elapsed


# -----------------------------
# Table 1 reproduction (MSE and tr(P); CRN noise)
# -----------------------------

def run_table1(
    output_dir,
    n_mc=20,
    n_particles=50,
    n_steps=20,
    Q=Q,
    Q_diffusion=None,
    beta_star_lam=None,
    beta_star=None,
    seed0=0,
):
    if Q_diffusion is None:
        Q_diffusion = Q

    beta_star_spline = None
    if beta_star_lam is not None:
        beta_star_spline = CubicSpline(beta_star_lam, beta_star, bc_type="clamped")
        beta_of_lambda = lambda lam: float(beta_star_spline(lam))
        betadot_of_lambda = lambda lam: float(beta_star_spline(lam, 1))
    else:
        beta_of_lambda = None
        betadot_of_lambda = None

    results_b = {"rmse": [], "tr_P": [], "time": []}
    results_o = {"rmse": [], "tr_P": [], "time": []}

    for mc_run in range(n_mc):
        np.random.seed(seed0 + mc_run)
        particles_init = np.random.multivariate_normal(x_prior, P_prior, n_particles)
        delta_lambda = 1.0 / n_steps
        diffusion_noise_seq = np.random.multivariate_normal(
            np.zeros(2), delta_lambda * Q_diffusion, size=(n_steps, n_particles)
        )

        particles_b, P_b, time_b = stochastic_particle_flow_filter(
            particles0=particles_init,
            z=z,
            n_steps=n_steps,
            Q=Q,
            Q_diffusion=Q_diffusion,
            diffusion_noise_seq=diffusion_noise_seq,
        )
        x_est_b = particles_b.mean(axis=0)
        rmse_b = np.linalg.norm(x_est_b - x_true)
        tr_P_b = np.trace(P_b)

        particles_o, P_o, time_o = stochastic_particle_flow_filter(
            particles0=particles_init,
            z=z,
            n_steps=n_steps,
            beta_of_lambda=beta_of_lambda,
            betadot_of_lambda=betadot_of_lambda,
            Q=Q,
            Q_diffusion=Q_diffusion,
            diffusion_noise_seq=diffusion_noise_seq,
        )
        x_est_o = particles_o.mean(axis=0)
        rmse_o = np.linalg.norm(x_est_o - x_true)
        tr_P_o = np.trace(P_o)

        results_b["rmse"].append(rmse_b)
        results_b["tr_P"].append(tr_P_b)
        results_b["time"].append(time_b)
        results_o["rmse"].append(rmse_o)
        results_o["tr_P"].append(tr_P_o)
        results_o["time"].append(time_o)

    rmse_b_mean, tr_P_b_mean = np.mean(results_b["rmse"]), np.mean(results_b["tr_P"])
    rmse_o_mean, tr_P_o_mean = np.mean(results_o["rmse"]), np.mean(results_o["tr_P"])

    print("Table I: Performance Comparison (Example 1)")
    print("mc_index,rmse_beta_l,rmse_beta_star,trP_beta_l,trP_beta_star")
    for i in range(n_mc):
        print(
            f"{i+1},{results_b['rmse'][i]:.6f},{results_o['rmse'][i]:.6f},{results_b['tr_P'][i]:.6f},{results_o['tr_P'][i]:.6f}"
        )
    print(
        f"average,{rmse_b_mean:.6f},{rmse_o_mean:.6f},{tr_P_b_mean:.6f},{tr_P_o_mean:.6f}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "table1_results.csv", "w") as f:
        f.write("mc_index,rmse_beta_l,rmse_beta_star,trP_beta_l,trP_beta_star\n")
        for i in range(n_mc):
            f.write(
                f"{i+1},{results_b['rmse'][i]:.6f},{results_o['rmse'][i]:.6f},{results_b['tr_P'][i]:.6f},{results_o['tr_P'][i]:.6f}\n"
            )
        f.write(
            f"average,{rmse_b_mean:.6f},{rmse_o_mean:.6f},{tr_P_b_mean:.6f},{tr_P_o_mean:.6f}\n"
        )
    
    # Return time data for Fig3
    return results_b["time"], results_o["time"]


def rstiff_from_beta(beta_arr):
    rs = np.zeros_like(beta_arr)
    for i, b in enumerate(beta_arr):
        M = M0 + b * Mh
        rs[i] = np.linalg.cond(M)
    return rs


def make_fig2(output_dir, lam, beta_star, beta_dot):
    Q_flow = Q
    beta_lin = lam.copy()
    e_curve = beta_star - beta_lin
    u_star = beta_dot
    rstiff = rstiff_from_beta(beta_star)
    rstiff_lin = rstiff_from_beta(beta_lin)
    plt.rcParams.update({"font.size": 16})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    ax.plot(lam, beta_star)
    ax.plot(lam, beta_lin, linestyle="--")
    ax.set_xlabel("λ")
    ax.set_ylabel("β(λ)")
    ax.set_title("(a)")
    ax.grid(False)
    ax = axes[0, 1]
    ax.plot(lam, e_curve)
    ax.set_xlabel("λ")
    ax.set_ylabel("e(λ)")
    ax.set_title("(b)")
    ax.grid(False)
    ax = axes[1, 0]
    ax.plot(lam, u_star)
    ax.set_xlabel("λ")
    ax.set_ylabel("u*(λ)")
    ax.set_title("(c)")
    ax.grid(False)
    ax = axes[1, 1]
    ax.semilogy(lam, rstiff)
    ax.semilogy(lam, rstiff_lin, linestyle="--")
    ax.set_xlabel("λ")
    ax.set_ylabel("R_stiff(λ)")
    ax.set_title("(d)")
    ax.grid(False)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "fig2_composite.png", dpi=200, bbox_inches="tight")
    plt.close()


def make_fig3(output_dir):
    data = np.load(output_dir / "table1_data.npz")
    baseline_time = data["baseline_time"]
    optimal_time = data["optimal_time"]
    time_b_mean = np.mean(baseline_time)
    time_o_mean = np.mean(optimal_time)
    plt.rcParams.update({"font.size": 16})
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    mc_idx = np.arange(1, len(baseline_time) + 1)
    ax.plot(mc_idx, optimal_time, color="red", linewidth=2.0)
    ax.plot(mc_idx, baseline_time, color="black", linewidth=2.0)
    ax.hlines(
        time_o_mean, mc_idx[0], mc_idx[-1], colors="red", linestyles="--", linewidth=2.0
    )
    ax.hlines(
        time_b_mean,
        mc_idx[0],
        mc_idx[-1],
        colors="black",
        linestyles="--",
        linewidth=2.0,
    )
    ax.set_xlabel("Monte Carlo run index")
    ax.set_ylabel("Computing time (seconds)")
    ax.set_title("Fig. 3")
    ax.set_xlim([mc_idx[0], mc_idx[-1]])
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_dir / "fig3_computing_time.png", dpi=200, bbox_inches="tight")
    plt.close()


def make_fig2_and_fig3_combined(output_dir, lam, beta_star, beta_dot, baseline_time, optimal_time):
    """
    Combine Fig2 (left, 2x2 subplots) and Fig3 (right, 1x1 subplot) into one figure.
    Fig2 shows optimal homotopy analysis, Fig3 shows computing time comparison.
    """
    from matplotlib.gridspec import GridSpec
    
    # Prepare Fig2 data
    beta_lin = lam.copy()
    e_curve = beta_star - beta_lin
    u_star = beta_dot
    rstiff = rstiff_from_beta(beta_star)
    rstiff_lin = rstiff_from_beta(beta_lin)
    
    # Prepare Fig3 data
    baseline_time = np.array(baseline_time)
    optimal_time = np.array(optimal_time)
    time_b_mean = np.mean(baseline_time)
    time_o_mean = np.mean(optimal_time)
    mc_idx = np.arange(1, len(baseline_time) + 1)
    
    plt.rcParams.update({"font.size": 13})
    
    # Create figure: left side 2x2 for Fig2, right side 1x1 for Fig3
    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1, 1.2], hspace=0.35, wspace=0.4, left=0.06, right=0.98, top=0.95, bottom=0.1)
    
    # Fig2 subplots (left side, 2x2)
    ax2a = fig.add_subplot(gs[0, 0])
    ax2b = fig.add_subplot(gs[0, 1])
    ax2c = fig.add_subplot(gs[1, 0])
    ax2d = fig.add_subplot(gs[1, 1])
    
    # Fig3 subplot (right side, spans both rows)
    ax3 = fig.add_subplot(gs[:, 2])
    
    # Plot Fig2 (a): beta(λ) with legend - use default colors (same as original)
    ax2a.plot(lam, beta_star, linewidth=2.0, label="β*(λ)")
    ax2a.plot(lam, beta_lin, linestyle="--", linewidth=2.0, label="β(λ) = λ")
    ax2a.set_xlabel("λ", fontsize=12)
    ax2a.set_ylabel("β(λ)", fontsize=12)
    ax2a.set_title("(a)", fontsize=13)
    ax2a.grid(False)
    ax2a.legend(loc="best", fontsize=10, framealpha=0.9)
    
    # Plot Fig2 (b): e(λ) - use default color (same as original)
    ax2b.plot(lam, e_curve, linewidth=2.0)
    ax2b.set_xlabel("λ", fontsize=12)
    ax2b.set_ylabel("e(λ)", fontsize=12)
    ax2b.set_title("(b)", fontsize=13)
    ax2b.grid(False)
    
    # Plot Fig2 (c): u*(λ) - use default color (same as original)
    ax2c.plot(lam, u_star, linewidth=2.0)
    ax2c.set_xlabel("λ", fontsize=12)
    ax2c.set_ylabel("u*(λ)", fontsize=12)
    ax2c.set_title("(c)", fontsize=13)
    ax2c.grid(False)
    
    # Plot Fig2 (d): R_stiff(λ) with legend - use default colors (same as original)
    ax2d.semilogy(lam, rstiff, linewidth=2.0, label="R_stiff(β*)")
    ax2d.semilogy(lam, rstiff_lin, linestyle="--", linewidth=2.0, label="R_stiff(β=λ)")
    ax2d.set_xlabel("λ", fontsize=12)
    ax2d.set_ylabel("R_stiff(λ)", fontsize=12)
    ax2d.set_title("(d)", fontsize=13)
    ax2d.grid(False)
    ax2d.legend(loc="best", fontsize=10, framealpha=0.9)
    
    # Plot Fig3: Computing time with legend - use red and black (same as original)
    ax3.plot(mc_idx, optimal_time, color="red", linewidth=2.0, label="Optimal β*")
    ax3.plot(mc_idx, baseline_time, color="black", linewidth=2.0, label="Baseline β=λ")
    ax3.hlines(
        time_o_mean, mc_idx[0], mc_idx[-1], colors="red", linestyles="--", 
        linewidth=2.0, label=f"Mean (β*): {time_o_mean:.4f}s"
    )
    ax3.hlines(
        time_b_mean, mc_idx[0], mc_idx[-1], colors="black", linestyles="--", 
        linewidth=2.0, label=f"Mean (β=λ): {time_b_mean:.4f}s"
    )
    ax3.set_xlabel("Monte Carlo run index", fontsize=12)
    ax3.set_ylabel("Computing time (seconds)", fontsize=12)
    ax3.set_title("(e)", fontsize=13)
    ax3.set_xlim([mc_idx[0], mc_idx[-1]])
    ax3.grid(False)
    ax3.legend(loc="best", fontsize=10, framealpha=0.9)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "fig2and3.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Combined figure saved to: {output_dir / 'fig2and3.png'}")


def main():
    output_dir = (
        Path(__file__).resolve().parents[4]
        / "docs"
        / "part2"
        / "1_stochastic_particle_flow"
        / "a_main_results_dai22"
    )

    # Solve for optimal beta*
    lam, beta_star, beta_dot, s_star = solve_beta_star_via_shooting()

    # Generate table1 data (required for Fig3 and CSV output)
    print("Generating table1 data...")
    baseline_time, optimal_time = run_table1(
        output_dir,
        n_mc=20,
        n_particles=50,
        n_steps=20,
        Q=Q,
        Q_diffusion=Q,
        beta_star_lam=lam,
        beta_star=beta_star,
    )
    
    # Generate combined figure
    make_fig2_and_fig3_combined(output_dir, lam, beta_star, beta_dot, baseline_time, optimal_time)


if __name__ == "__main__":
    main()
