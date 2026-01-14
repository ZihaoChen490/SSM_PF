#!/usr/bin/env python3
"""
Part 2.2: Differentiable PF comparisons (soft, OT-Sinkhorn, Gumbel, ST-Gumbel).
Saves a CSV of metrics and a summary plot.
"""
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from differentiable_pf import (
    soft_resample_tf,
    sinkhorn_resample_tf,
    gumbel_softmax_resample_tf,
)


def set_seed(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def demo_data(T=60, sigma_proc=1.0, sigma_obs=0.7):
    x = np.zeros((T, 1), dtype=np.float32)
    y = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        x[t] = x[t - 1] + np.random.normal(0, sigma_proc)
    y = x + np.random.normal(0, sigma_obs, size=(T, 1))
    return x, y


def ess_from_logw(logw):
    w = tf.exp(logw - tf.reduce_logsumexp(logw))
    return 1.0 / tf.reduce_sum(tf.square(w))


def entropy_from_logw(logw):
    w = tf.exp(logw - tf.reduce_logsumexp(logw))
    return -tf.reduce_sum(w * tf.math.log(w + 1e-12))


def run_dpf(method: str,
            T=60,
            N=256,
            alpha=0.2,
            epsilon=0.05,
            iters=50,
            temperature=0.5,
            sigma_proc=1.0,
            sigma_obs=0.7):
    x_true, y = demo_data(T, sigma_proc=sigma_proc, sigma_obs=sigma_obs)
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

    ess_list = []
    ent_list = []
    est_list = []

    log_sigma = tf.Variable(np.log(sigma_obs), dtype=tf.float32)

    start = time.time()
    with tf.GradientTape() as tape:
        for t in range(T):
            particles = particles + tf.random.normal((N, 1), dtype=tf.float32) * sigma_proc
            innov = y[t] - particles
            sigma = tf.exp(log_sigma)
            log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma ** 2) - tf.math.log(sigma)
            log_weights = log_weights + log_lik
            log_weights = log_weights - tf.reduce_logsumexp(log_weights)

            ess_list.append(float(ess_from_logw(log_weights)))
            ent_list.append(float(entropy_from_logw(log_weights)))

            if method == "soft":
                particles, log_weights = soft_resample_tf(
                    particles, log_weights, alpha, temperature=temperature, straight_through=False
                )
            elif method == "ot":
                particles, log_weights = sinkhorn_resample_tf(
                    particles, log_weights, epsilon=epsilon, n_iterations=iters
                )
            elif method == "gumbel":
                particles, log_weights = gumbel_softmax_resample_tf(
                    particles, log_weights, temperature=temperature, straight_through=False
                )
            elif method == "st_gumbel":
                particles, log_weights = gumbel_softmax_resample_tf(
                    particles, log_weights, temperature=temperature, straight_through=True
                )
            else:
                raise ValueError(f"Unknown method: {method}")

            est_list.append(tf.reduce_mean(particles).numpy())

        est = np.array(est_list)
        loss = tf.reduce_mean((est - x_true[:, 0]) ** 2)

    grad = tape.gradient(loss, [log_sigma])[0]
    grad_norm = float(tf.norm(grad).numpy()) if grad is not None else float("nan")
    runtime = time.time() - start
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    mae = float(np.mean(np.abs(est - x_true[:, 0])))
    return {
        "method": method,
        "rmse": rmse,
        "mae": mae,
        "ess_mean": float(np.mean(ess_list)),
        "entropy_mean": float(np.mean(ent_list)),
        "grad_norm": grad_norm,
        "runtime_s": runtime,
    }


def main():
    set_seed(0)
    methods = ["soft", "ot", "gumbel", "st_gumbel"]
    results = []
    for m in methods:
        results.append(run_dpf(m))

    project_root = Path(__file__).resolve().parents[5]
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf" / "ii_other_comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "dpf_compare_metrics.csv"
    with open(csv_path, "w") as f:
        f.write("method,rmse,mae,ess_mean,entropy_mean,grad_norm,runtime_s\n")
        for r in results:
            f.write(
                f"{r['method']},{r['rmse']:.6f},{r['mae']:.6f},"
                f"{r['ess_mean']:.6f},{r['entropy_mean']:.6f},"
                f"{r['grad_norm']:.6f},{r['runtime_s']:.6f}\n"
            )

    latex_path = out_dir / "dpf_compare_metrics.tex"
    with open(latex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("    \\centering\n")
        f.write("    \\caption{DPF Resampling Comparison}\n")
        f.write("    \\label{tab:dpf_compare}\n")
        f.write("    \\begin{tabular}{lcccccc}\n")
        f.write("        \\hline\\hline\n")
        f.write("        Method & RMSE & MAE & ESS & Entropy & Grad-norm & Runtime (s) \\\\\n")
        f.write("        \\hline\n")
        for r in results:
            f.write(
                f"        {r['method']} & {r['rmse']:.4f} & {r['mae']:.4f} & "
                f"{r['ess_mean']:.2f} & {r['entropy_mean']:.2f} & "
                f"{r['grad_norm']:.4f} & {r['runtime_s']:.4f} \\\\\n"
            )
        f.write("        \\hline\\hline\n")
        f.write("    \\end{tabular}\n")
        f.write("\\end{table}\n")

    print("\nDPF comparison metrics:")
    for r in results:
        print(
            f"  {r['method']}: RMSE={r['rmse']:.4f}, MAE={r['mae']:.4f}, "
            f"ESS={r['ess_mean']:.2f}, Entropy={r['entropy_mean']:.2f}, "
            f"Grad-norm={r['grad_norm']:.4f}, Runtime={r['runtime_s']:.4f}s"
        )

    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    ax.bar([r["method"] for r in results], [r["rmse"] for r in results])
    ax.set_ylabel("RMSE")
    ax.set_title("DPF resampling comparison")
    ax.grid(False)
    plt.tight_layout()
    fig_path = out_dir / "dpf_compare_rmse.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {csv_path}")
    print(f"Saved: {latex_path}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
