#!/usr/bin/env python3
"""
Redo PF-PF comparison figures: LEDH (Li'17) vs Dai'22 optimized proposal.

Outputs:
  - fig1_ledh_vs_dai.png: Li'17 Fig.1 style (true/LEDH/Dai trajectories + sensors)
  - pfpf_performance_comparison.png: multi-metric comparison (LEDH vs Dai)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PART1_DIR = PROJECT_ROOT / "tutorial" / "part1" / "2_deterministic_kernel_flows" / "a_edh_ledh_pfpf"
DOCS_DIR = PROJECT_ROOT / "docs" / "part2" / "1_stochastic_particle_flow" / "b_pfpf_proposal_swap"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PART1_DIR))
import create_matlab_fig1 as fig1  # noqa: E402
import pfpf_ledh_complete as ledh  # noqa: E402
from acoustic_model import AcousticMeasurementModel  # noqa: E402


def generate_measurements(states, measurement_model, meas_noise_std, rng):
    n_sensors = measurement_model.n_sensor
    T = states.shape[1]
    measurements = np.zeros((n_sensors, T))
    for t in range(T):
        h = measurement_model.h_func(states[:, t:t+1]).flatten()
        measurements[:, t] = h + rng.normal(0.0, meas_noise_std, n_sensors)
    return measurements


def dkappa_d_beta(M0, Mh, beta):
    M = M0 + beta * Mh
    Minv = np.linalg.inv(M)
    return np.trace(Mh) * np.trace(Minv) - np.trace(M) * np.trace(Minv @ Mh @ Minv)


def integrate_beta(beta0dot, M0, Mh, mu, N=400, rtol=1e-6, atol=1e-9):
    def rhs(lam, y):
        b, v = y
        return [v, mu * dkappa_d_beta(M0, Mh, b)]

    t_eval = np.linspace(0.0, 1.0, N + 1)
    sol = solve_ivp(
        rhs, (0.0, 1.0), [0.0, beta0dot], t_eval=t_eval, rtol=rtol, atol=atol
    )
    if not sol.success:
        raise RuntimeError("solve_ivp failed in integrate_beta")
    return sol.t, sol.y[0], sol.y[1]


def solve_beta_star(M0, Mh, mu, N=400, tol=1e-6):
    def endpoint_error(s):
        _, beta, _ = integrate_beta(float(s), M0, Mh, mu, N=N)
        return float(beta[-1] - 1.0)

    s_grid = np.concatenate([-np.logspace(-6, 3, 200)[::-1], np.logspace(-6, 3, 200)])
    vals = []
    for s in s_grid:
        try:
            e = endpoint_error(s)
            if np.isfinite(e):
                vals.append((s, e))
        except Exception:
            continue

    s_lo = s_hi = None
    for (s1, e1), (s2, e2) in zip(vals[:-1], vals[1:]):
        if e1 * e2 <= 0:
            s_lo, s_hi = s1, s2
            break

    if s_lo is None:
        return None, None, None, None

    s_star = brentq(endpoint_error, s_lo, s_hi, xtol=tol, rtol=tol, maxiter=200)
    lam, beta, beta_dot = integrate_beta(float(s_star), M0, Mh, mu, N=N)
    return lam, beta, beta_dot, float(s_star)


def build_dai_lambda_range(states, measurement_model, n_lambda, mu):
    sigma0 = np.tile([1.0, 1.0, 0.005, 0.005], 4)
    P0 = np.diag(sigma0 ** 2)
    M0 = np.linalg.inv(P0)

    x0 = states[:, 0:1]
    J = measurement_model.dh_dx_func(x0)[:, :, 0]
    R = 0.01 * np.eye(measurement_model.n_sensor)
    Rinv = np.linalg.inv(R)
    Mh = J.T @ Rinv @ J

    lam, beta, beta_dot, s_star = solve_beta_star(M0, Mh, mu, N=400, tol=1e-6)
    if lam is None:
        return ledh.generate_exponential_lambda(n_lambda), None

    lam_eval = np.linspace(0.0, 1.0, n_lambda)
    beta_eval = np.interp(lam_eval, lam, beta)
    if beta_eval[-1] != 0:
        beta_eval = beta_eval / beta_eval[-1]
    beta_eval = np.clip(beta_eval, 0.0, 1.0)
    return beta_eval, s_star


def run_pfpf(states, measurements, measurement_model, F_full, Q_full, R, n_particles, n_lambda, lambda_override=None):
    if lambda_override is None:
        return ledh.pfpf_ledh_filter(states, measurements, measurement_model, F_full, Q_full, R, n_particles=n_particles, n_lambda=n_lambda)

    old_lambda_fn = ledh.generate_exponential_lambda
    ledh.generate_exponential_lambda = lambda n: lambda_override
    try:
        return ledh.pfpf_ledh_filter(states, measurements, measurement_model, F_full, Q_full, R, n_particles=n_particles, n_lambda=n_lambda)
    finally:
        ledh.generate_exponential_lambda = old_lambda_fn


def compute_metrics(states, estimates):
    T = states.shape[1]
    pos_true = states[0::4, :], states[1::4, :]
    pos_est = estimates[0::4, :], estimates[1::4, :]
    pos_true = np.vstack(pos_true)
    pos_est = np.vstack(pos_est)

    vel_true = states[2::4, :], states[3::4, :]
    vel_est = estimates[2::4, :], estimates[3::4, :]
    vel_true = np.vstack(vel_true)
    vel_est = np.vstack(vel_est)

    def metric_block(true, est):
        err = est - true
        mse = np.mean(err ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(err))
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((true - true.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return rmse, mae, mse, r2

    pos_metrics = metric_block(pos_true, pos_est)
    vel_metrics = metric_block(vel_true, vel_est)
    return pos_metrics, vel_metrics, T


def plot_fig1(states, estimates_ledh, estimates_dai):
    sensors_pos = fig1.make_sensor_positions()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.scatter(sensors_pos[:, 0], sensors_pos[:, 1], c="blue", marker="o", s=80, label="Sensors", alpha=0.7, zorder=3)

    for i in range(4):
        color = colors[i % len(colors)]
        idx = i * 4
        x_true = states[idx, :]
        y_true = states[idx + 1, :]
        ax.plot(x_true, y_true, "-", color=color, linewidth=3.0, alpha=0.2, zorder=1)
        ax.plot(x_true, y_true, "-s", color=color, linewidth=3.0, markersize=4, alpha=0.25, label=f"True {i+1}", zorder=3)

        x_ledh = estimates_ledh[idx, :]
        y_ledh = estimates_ledh[idx + 1, :]
        ax.plot(x_ledh, y_ledh, ":", color=color, linewidth=3.0, marker="o", markersize=2, markevery=1, label=f"LEDH {i+1}", zorder=2)

        x_dai = estimates_dai[idx, :]
        y_dai = estimates_dai[idx + 1, :]
        ax.plot(x_dai, y_dai, "--", color=color, linewidth=3.0, label=f"Dai {i+1}", zorder=2)

        ax.plot(x_true[0], y_true[0], "x", color=color, markersize=15, markeredgewidth=2, zorder=4)

    ax.set_xlim(0, 40)
    ax.set_ylim(0, 40)
    ax.set_xlabel("X (m)", fontsize=24)
    ax.set_ylabel("Y (m)", fontsize=24)
    ax.set_title("Li(17) Fig.1 Style: True vs LEDH vs Dai", fontsize=24, pad=20)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 41, 10))
    ax.set_yticks(range(0, 41, 10))
    ax.tick_params(labelsize=24)

    ax.legend(fontsize=12, loc="upper right", ncol=2)
    fig.tight_layout()
    out_path = DOCS_DIR / "fig1_ledh_vs_dai.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metrics(metrics_ledh, metrics_dai, time_ledh, time_dai):
    pos_ledh, vel_ledh, _ = metrics_ledh
    pos_dai, vel_dai, _ = metrics_dai

    titles = [
        "Position RMSE", "Position MAE", "Position MSE", "Position R²",
        "Velocity RMSE", "Velocity MAE", "Velocity MSE", "Velocity R²",
    ]
    values_ledh = [pos_ledh[0], pos_ledh[1], pos_ledh[2], pos_ledh[3],
                   vel_ledh[0], vel_ledh[1], vel_ledh[2], vel_ledh[3]]
    values_dai = [pos_dai[0], pos_dai[1], pos_dai[2], pos_dai[3],
                  vel_dai[0], vel_dai[1], vel_dai[2], vel_dai[3]]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        ax.bar([0, 1], [values_ledh[i], values_dai[i]], color=["black", "red"], alpha=0.8)
        ax.set_title(titles[i], fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["LEDH", "Dai"], fontsize=10)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if "R²" in titles[i]:
            ax.set_ylim([-0.1, 1.05])

    fig.suptitle("PF-PF Performance Metrics (LEDH vs Dai)", fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_path = DOCS_DIR / "pfpf_performance_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_composite(fig1_path, metrics_path):
    from matplotlib.gridspec import GridSpec
    
    fig1_img = plt.imread(fig1_path)
    metrics_img = plt.imread(metrics_path)
    
    # Get aspect ratios to determine width ratios
    h1, w1 = fig1_img.shape[:2]
    h2, w2 = metrics_img.shape[:2]
    aspect1 = w1 / h1
    aspect2 = w2 / h2

    
    # Simpler approach: use GridSpec with width_ratios to make right side larger
    # Since metrics plot is 2x4 (taller), we can make it wider to compensate
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.2], wspace=0.1)
    
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    
    ax0.imshow(fig1_img)
    ax0.axis("off")
    ax1.imshow(metrics_img)
    ax1.axis("off")
    
    out_path = DOCS_DIR / "fig1_and_metrics_composite.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    rng = np.random.default_rng(0)

    states = fig1.generate_matlab_trajectories()
    sensors_pos = fig1.make_sensor_positions()
    measurement_model = AcousticMeasurementModel(sensors_pos)

    meas_noise_std = np.sqrt(0.01)
    measurements = generate_measurements(states, measurement_model, meas_noise_std, rng)

    F_full, _, Q_full = fig1.get_model_config()
    R = 0.01 * np.eye(measurement_model.n_sensor)

    n_particles = 500
    n_lambda = 29

    t0 = time.time()
    estimates_ledh = run_pfpf(
        states, measurements, measurement_model, F_full, Q_full, R,
        n_particles=n_particles, n_lambda=n_lambda
    )
    time_ledh = time.time() - t0

    dai_lambda_range, s_star = build_dai_lambda_range(
        states, measurement_model, n_lambda=n_lambda, mu=0.2
    )

    t0 = time.time()
    estimates_dai = run_pfpf(
        states, measurements, measurement_model, F_full, Q_full, R,
        n_particles=n_particles, n_lambda=n_lambda, lambda_override=dai_lambda_range
    )
    time_dai = time.time() - t0

    metrics_ledh = compute_metrics(states, estimates_ledh)
    metrics_dai = compute_metrics(states, estimates_dai)

    fig1_path = plot_fig1(states, estimates_ledh, estimates_dai)
    metrics_path = plot_metrics(metrics_ledh, metrics_dai, time_ledh, time_dai)

    composite_path = save_composite(fig1_path, metrics_path)
    print(f"Saved: {fig1_path}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {composite_path}")
    if s_star is not None:
        print(f"[Dai beta*] shooting s*={s_star:.6e}")
    else:
        print("[Dai beta*] fallback to LEDH lambda_range")


if __name__ == "__main__":
    main()
