#!/usr/bin/env python3
"""
Part 2.2: Soft-resampling DPF (Corenflos21).
"""
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from differentiable_pf import soft_resample_tf


def set_seed(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def demo_data(T=60):
    x = np.zeros((T, 1), dtype=np.float32)
    y = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        x[t] = x[t - 1] + np.random.normal(0, 1.0)
    y = x + np.random.normal(0, 0.7, size=(T, 1))
    return x, y


def run_dpf_soft(T=60, N=256, alpha=0.2, temperature=0.5):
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
        particles, log_weights = soft_resample_tf(
            particles, log_weights, alpha, temperature=temperature
        )
        traj.append(tf.reduce_mean(particles).numpy())

    est = np.array(traj)
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    return {"rmse": rmse, "est": est, "x_true": x_true[:, 0]}


def main():
    set_seed(0)
    res_soft = run_dpf_soft(T=60, N=256, alpha=0.2, temperature=0.5)

    plt.rcParams.update({"font.size": 16})
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    ax.plot(res_soft["x_true"], lw=2, label="true")
    ax.plot(res_soft["est"], lw=2, label=f'soft (RMSE={res_soft["rmse"]:.3f})')
    ax.set_title("Soft-resampling DPF")
    ax.set_xlabel("t")
    ax.legend(frameon=False)
    ax.grid(False)
    plt.tight_layout()

    project_root = Path(__file__).resolve().parents[4]
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf" / "i_a_soft_resampling"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dpf_soft_results.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
