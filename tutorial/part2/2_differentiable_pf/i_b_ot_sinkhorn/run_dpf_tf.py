#!/usr/bin/env python3
"""
Part 2.2: Differentiable Particle Filter (TensorFlow)
- Runs DPF with soft-resampling and OT-Sinkhorn (entropy-regularized OT)
- Produces one composite figure (no grid, legend box off, large font)
- Saves to tutorial/part2/2_differentiable_pf/figs
"""
import os
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project_root / "tutorial" / "part2" / "2_differentiable_pf"))
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from differentiable_pf import (
    soft_resample_tf,
    sinkhorn_resample_tf,
)


def set_seed(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def demo_data(T=60):
    # Simple 1D random walk with noisy observations
    x = np.zeros((T, 1), dtype=np.float32)
    y = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        x[t] = x[t-1] + np.random.normal(0, 1.0)
    y = x + np.random.normal(0, 0.7, size=(T, 1))
    return x, y


def run_dpf_soft(T=60, N=256, alpha=0.2):
    x_true, y = demo_data(T)
    # init particles/weights
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

    traj = []
    for t in range(T):
        # predict
        particles = particles + tf.random.normal((N, 1), dtype=tf.float32)
        # update weights (Gaussian)
        innov = y[t] - particles
        log_lik = -0.5 * (innov[:, 0] ** 2) / (0.7 ** 2)
        log_weights = log_weights + log_lik
        # normalize
        log_weights = log_weights - tf.reduce_logsumexp(log_weights)
        # soft resample
        particles, log_weights = soft_resample_tf(particles, log_weights, alpha)
        traj.append(tf.reduce_mean(particles).numpy())

    est = np.array(traj)
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    return {'rmse': rmse, 'est': est, 'x_true': x_true[:, 0]}


def run_dpf_sinkhorn(T=60, N=256, eps=0.05, iters=50):
    x_true, y = demo_data(T)
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

    traj = []
    for t in range(T):
        particles = particles + tf.random.normal((N, 1), dtype=tf.float32)
        innov = y[t] - particles
        log_lik = -0.5 * (innov[:, 0] ** 2) / (0.7 ** 2)
        log_weights = log_weights + log_lik
        log_weights = log_weights - tf.reduce_logsumexp(log_weights)
        # sinkhorn resample
        particles, log_weights = sinkhorn_resample_tf(particles, log_weights, eps, iters)
        traj.append(tf.reduce_mean(particles).numpy())

    est = np.array(traj)
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    return {'rmse': rmse, 'est': est, 'x_true': x_true[:, 0]}


def make_figure(res_soft, res_ot, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 16})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: trajectories
    axes[0].plot(res_soft['x_true'], lw=2, label='true')
    axes[0].plot(res_soft['est'], lw=2, label=f'soft (RMSE={res_soft["rmse"]:.3f})')
    axes[0].plot(res_ot['est'], lw=2, label=f'OT (RMSE={res_ot["rmse"]:.3f})')
    axes[0].set_title('DPF trajectories')
    axes[0].set_xlabel('t')
    axes[0].legend(frameon=False)
    axes[0].grid(False)

    # Right: bar RMSE
    axes[1].bar(['soft', 'OT'], [res_soft['rmse'], res_ot['rmse']], color=['tab:orange', 'tab:blue'])
    axes[1].set_title('RMSE comparison')
    axes[1].grid(False)

    plt.tight_layout()
    project_root = Path(__file__).resolve().parents[6]  # Navigate to SSM_PF root
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf" / "i_b_ot_sinkhorn"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'dpf_tf_results.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    set_seed(0)
    res_soft = run_dpf_soft(T=60, N=256, alpha=0.2)
    res_ot = run_dpf_sinkhorn(T=60, N=256, eps=0.05, iters=50)
    project_root = Path(__file__).resolve().parents[6]  # Navigate to SSM_PF root
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf" / "i_b_ot_sinkhorn"
    make_figure(res_soft, res_ot, out_dir)
