#!/usr/bin/env python3
"""
Part 2.1: Stochastic Particle Flow (TensorFlow)
- Replicates Dai(2022) key stability phenomena (step-size/stiffness proxy)
- Compares optimized-homotopy SPF vs baseline on a linear-Gaussian example
- Saves a single composite figure to tutorial/part2/1_stochastic_particle_flow/figs
Requirements from prompt:
- No PyTorch, only TensorFlow/NumPy
- Single figure; no grid background; legend box off; larger fonts
"""
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from stochastic_flows import (
    set_seed,
    StochasticParticleFlow,
    OptimalHomotopyFlow,
)

# Simple linear-Gaussian SSM for demo
class LGSSM_Demo:
    def __init__(self, n_x=2, n_y=1):
        self.n_x = n_x
        self.n_y = n_y
        self.F = np.eye(n_x)
        self.Q = 0.05 * np.eye(n_x)
        self.H = np.random.randn(n_y, n_x) * 0.5
        self.R = 0.2 * np.eye(n_y)

    def transition(self, x, t):
        return self.F @ x + np.random.multivariate_normal(np.zeros(self.n_x), self.Q)

    def observation(self, x, t):
        return self.H @ x + np.random.multivariate_normal(np.zeros(self.n_y), self.R)

    def observation_likelihood(self, x, y, t):
        innov = y - (self.H @ x)
        return -0.5 * (innov.T @ np.linalg.inv(self.R) @ innov + np.log(np.linalg.det(2 * np.pi * self.R)))


def simulate_lgssm(ssm, T=40, x0=None):
    if x0 is None:
        x0 = np.zeros(ssm.n_x)
    xs = np.zeros((T, ssm.n_x))
    ys = np.zeros((T, ssm.n_y))
    xs[0] = x0
    ys[0] = ssm.observation(xs[0], 0)
    for t in range(1, T):
        xs[t] = ssm.transition(xs[t-1], t-1)
        ys[t] = ssm.observation(xs[t], t)
    return xs, ys


def run_experiment(seed=0, T=40, N=512, n_steps=20):
    set_seed(seed)
    ssm = LGSSM_Demo(n_x=2, n_y=1)
    xs, ys = simulate_lgssm(ssm, T=T, x0=np.array([0.5, -0.5]))

    # Initialize particles
    mu0 = np.zeros(ssm.n_x)
    P0 = np.eye(ssm.n_x)
    particles0 = np.random.multivariate_normal(mu0, P0, N)

    # Baseline stochastic flow
    spf = StochasticParticleFlow(n_steps=n_steps, diffusion_strength=0.05, stiffness_threshold=1e3, adaptive_step=True)

    # Optimized homotopy flow (deterministic variant here as a proxy)
    opt = OptimalHomotopyFlow(n_steps=n_steps, regularization=1e-6)

    # Evaluate over the sequence (one-step flow per time for demo)
    rmse_spf = []
    rmse_opt = []
    stiff_spf = []
    step_sizes = []

    particles_spf = particles0.copy()
    particles_opt = particles0.copy()

    for t in range(T):
        # Move to prior via dynamics (unweighted demo)
        particles_spf = np.array([ssm.transition(p, t) for p in particles_spf])
        particles_opt = np.array([ssm.transition(p, t) for p in particles_opt])

        # Apply measurement flow (single homotopy block)
        y_t = ys[t].reshape(-1)
        H = ssm.H
        R = ssm.R

        # SPF
        particles_spf, logJ_spf = spf.flow(particles_spf, y_t, H, R)
        # stiffness proxy (reuse internal velocity formula)
        vel, _A = spf.compute_flow_velocity(particles_spf, y_t, H, R)
        stiff_spf.append(spf.compute_stiffness_metric(particles_spf, vel))

        # OPT
        particles_opt, logJ_opt = opt.flow(particles_opt, y_t, H, R)

        # RMSE to true state mean
        x_mean_spf = particles_spf.mean(axis=0)
        x_mean_opt = particles_opt.mean(axis=0)
        rmse_spf.append(np.linalg.norm(x_mean_spf - xs[t]))
        rmse_opt.append(np.linalg.norm(x_mean_opt - xs[t]))

        step_sizes.append(1.0 / n_steps)

    return {
        'xs': xs,
        'ys': ys,
        'rmse_spf': np.array(rmse_spf),
        'rmse_opt': np.array(rmse_opt),
        'stiff_spf': np.array(stiff_spf),
        'step_sizes': np.array(step_sizes),
    }


def make_figure(res, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 16})

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Top-left: RMSE over time (SPF vs OPT)
    axes[0, 0].plot(res['rmse_spf'], label='SPF (baseline)', lw=2)
    axes[0, 0].plot(res['rmse_opt'], label='SPF (optimized homotopy)', lw=2)
    axes[0, 0].set_title('RMSE vs time')
    axes[0, 0].set_xlabel('t')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(False)

    # Top-right: Stiffness proxy vs time (SPF)
    axes[0, 1].plot(res['stiff_spf'], label='stiffness (proxy)', lw=2)
    axes[0, 1].set_title('Stiffness proxy (baseline SPF)')
    axes[0, 1].set_xlabel('t')
    axes[0, 1].set_ylabel('cond-like')
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(False)

    # Bottom panels: simple state trace (dim 0)
    axes[1, 0].plot(res['xs'][:, 0], lw=2, label='true x[0]')
    axes[1, 0].set_title('True state (dim 0)')
    axes[1, 0].set_xlabel('t')
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(False)

    axes[1, 1].plot(res['step_sizes'], lw=2)
    axes[1, 1].set_title('Homotopy step size (constant here)')
    axes[1, 1].set_xlabel('t')
    axes[1, 1].grid(False)

    plt.tight_layout()
    out_path = out_dir / 'spf_tf_results.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    res = run_experiment(seed=0, T=40, N=512, n_steps=20)
    make_figure(res, Path('tutorial/part2/1_stochastic_particle_flow/figs'))
