#!/usr/bin/env python3
"""
Comprehensive Differentiable Particle Filter Analysis

This script provides:
1. Soft-resampling DPF implementation and analysis
2. OT-Sinkhorn resampling with parameter sensitivity
3. Comparison of multiple resampling methods (soft, OT, ST-Gumbel, transformer)
4. Diagnostic metrics: accuracy, differentiability, efficiency
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Tuple
import time

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from differentiable_pf import (
    soft_resample_tf,
    sinkhorn_resample_tf,
    gumbel_softmax_resample_tf,
    transformer_resample_tf,
    ParticleTransformerResampler,
)


def set_seed(seed: int = 0):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def demo_data(T=60, sigma_proc=1.0, sigma_obs=0.7):
    """Generate 1D random walk with noisy observations."""
    x = np.zeros((T, 1), dtype=np.float32)
    y = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        x[t] = x[t-1] + np.random.normal(0, sigma_proc)
    y = x + np.random.normal(0, sigma_obs, size=(T, 1))
    return x, y


def ess_from_logw(logw: tf.Tensor) -> tf.Tensor:
    """Compute effective sample size from log weights."""
    w = tf.exp(logw - tf.reduce_logsumexp(logw))
    return 1.0 / tf.reduce_sum(tf.square(w))


def entropy_from_logw(logw: tf.Tensor) -> tf.Tensor:
    """Compute weight entropy from log weights."""
    w = tf.exp(logw - tf.reduce_logsumexp(logw))
    return -tf.reduce_sum(w * tf.math.log(w + 1e-12))


def train_transformer_one_step(model: ParticleTransformerResampler,
                               steps: int = 200,
                               N: int = 256,
                               sigma_obs: float = 0.7,
                               lr: float = 1e-3) -> None:
    """Single-step end-to-end training for the transformer resampler."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    for step in range(1, steps + 1):
        x_true, y = demo_data(T=1, sigma_obs=sigma_obs)
        particles = tf.random.normal((N, 1), dtype=tf.float32)
        log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

        with tf.GradientTape() as tape:
            innov = y[0] - particles
            log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma_obs ** 2) - np.log(sigma_obs)
            log_weights_t = log_weights + log_lik
            log_weights_t = log_weights_t - tf.reduce_logsumexp(log_weights_t)

            resampled, _ = transformer_resample_tf(
                particles, log_weights_t, model=model
            )
            est = tf.reduce_mean(resampled)
            loss = tf.reduce_mean((est - x_true[0, 0]) ** 2)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        if step % 50 == 0 or step == 1:
            print(f"    [transformer train] step {step:4d} | loss={loss.numpy():.4f}")


def run_dpf_with_gradients(method: str,
                           T=60,
                           N=256,
                           alpha=0.2,
                           epsilon=0.05,
                           iters=50,
                           temperature=0.5,
                           sigma_proc=1.0,
                           sigma_obs=0.7,
                           compute_gradients=True,
                           transformer_model: ParticleTransformerResampler = None) -> Dict:
    """
    Run DPF with gradient computation.
    
    Returns:
        Dictionary with metrics including gradients
    """
    x_true, y = demo_data(T, sigma_proc=sigma_proc, sigma_obs=sigma_obs)
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

    ess_list = []
    ent_list = []
    est_list = []
    resample_flags = []

    # Parameter to differentiate with respect to
    log_sigma = tf.Variable(np.log(sigma_obs), dtype=tf.float32)
    x_true_tf = tf.constant(x_true[:, 0], dtype=tf.float32)

    start = time.time()
    
    if transformer_model is None and method == "transformer":
        transformer_model = ParticleTransformerResampler(d_in=int(particles.shape[1]), max_particles=N)

    if compute_gradients:
        with tf.GradientTape(persistent=True) as tape:
            for t in range(T):
                # Prediction
                particles = particles + tf.random.normal((N, 1), dtype=tf.float32) * sigma_proc
                
                # Update
                innov = y[t] - particles
                sigma = tf.exp(log_sigma)
                log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma ** 2) - tf.math.log(sigma)
                log_weights = log_weights + log_lik
                log_weights = log_weights - tf.reduce_logsumexp(log_weights)

                # Diagnostics
                ess_list.append(float(ess_from_logw(log_weights)))
                ent_list.append(float(entropy_from_logw(log_weights)))
                resample_flags.append(True)  # Always resample in this demo

                # Resampling
                if method == "soft":
                    particles, log_weights = soft_resample_tf(
                        particles, log_weights, alpha, temperature=temperature, straight_through=False
                    )
                elif method == "ot":
                    particles, log_weights = sinkhorn_resample_tf(
                        particles, log_weights, epsilon=epsilon, n_iterations=iters
                    )
                elif method == "st_gumbel":
                    particles, log_weights = gumbel_softmax_resample_tf(
                        particles, log_weights, temperature=temperature, straight_through=True
                    )
                elif method == "transformer":
                    particles, log_weights = transformer_resample_tf(
                        particles, log_weights, model=transformer_model
                    )
                else:
                    raise ValueError(f"Unknown method: {method}")

                est_list.append(tf.reduce_mean(particles))

            # Compute loss and gradient
            est_tf = tf.stack(est_list)
            loss = tf.reduce_mean((est_tf - x_true_tf) ** 2)

        # Compute gradient
        try:
            grad = tape.gradient(loss, [log_sigma])[0]
            grad_norm = float(tf.norm(grad).numpy()) if grad is not None else float("nan")
        except Exception as e:
            print(f"Warning: Gradient computation failed for {method}: {e}")
            grad_norm = float("nan")
        finally:
            del tape
    else:
        # Run without gradients (faster)
        for t in range(T):
            particles = particles + tf.random.normal((N, 1), dtype=tf.float32) * sigma_proc
            innov = y[t] - particles
            sigma = sigma_obs
            log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma ** 2) - np.log(sigma)
            log_weights = log_weights + log_lik
            log_weights = log_weights - tf.reduce_logsumexp(log_weights)

            ess_list.append(float(ess_from_logw(log_weights)))
            ent_list.append(float(entropy_from_logw(log_weights)))
            resample_flags.append(True)

            if method == "soft":
                particles, log_weights = soft_resample_tf(
                    particles, log_weights, alpha, temperature=temperature, straight_through=False
                )
            elif method == "ot":
                particles, log_weights = sinkhorn_resample_tf(
                    particles, log_weights, epsilon=epsilon, n_iterations=iters
                )
            elif method == "st_gumbel":
                particles, log_weights = gumbel_softmax_resample_tf(
                    particles, log_weights, temperature=temperature, straight_through=True
                )
            elif method == "transformer":
                particles, log_weights = transformer_resample_tf(
                    particles, log_weights, model=transformer_model
                )
            else:
                raise ValueError(f"Unknown method: {method}")

            est_list.append(float(tf.reduce_mean(particles).numpy()))
        
        grad_norm = float("nan")

    runtime = time.time() - start
    
    # Convert estimates to numpy
    if compute_gradients:
        est = np.array([e.numpy() if hasattr(e, 'numpy') else float(e) for e in est_list])
    else:
        est = np.array(est_list)
    
    # Compute metrics
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    mae = float(np.mean(np.abs(est - x_true[:, 0])))
    
    return {
        "method": method,
        "rmse": rmse,
        "mae": mae,
        "ess_mean": float(np.mean(ess_list)),
        "ess_std": float(np.std(ess_list)),
        "entropy_mean": float(np.mean(ent_list)),
        "entropy_std": float(np.std(ent_list)),
        "grad_norm": grad_norm,
        "runtime_s": runtime,
        "estimates": est,
        "true_states": x_true[:, 0],
        "ess_values": ess_list,
        "entropy_values": ent_list,
    }


def analyze_ot_parameters():
    """Analyze OT-Sinkhorn parameter sensitivity (epsilon, iterations)."""
    print("Analyzing OT-Sinkhorn parameter sensitivity...")
    
    epsilons = [0.01, 0.05, 0.1, 0.2, 0.5]
    iterations = [10, 20, 50, 100]
    
    results = []
    for eps in epsilons:
        for iters in iterations:
            res = run_dpf_with_gradients(
                "ot", T=60, N=256, epsilon=eps, iters=iters, compute_gradients=False
            )
            results.append({
                "epsilon": eps,
                "iterations": iters,
                "rmse": res["rmse"],
                "runtime": res["runtime_s"],
                "ess_mean": res["ess_mean"],
            })
            print(f"  eps={eps:.2f}, iters={iters}: RMSE={res['rmse']:.4f}, "
                  f"Runtime={res['runtime_s']:.3f}s, ESS={res['ess_mean']:.2f}")
    
    return pd.DataFrame(results)


def compare_all_methods():
    """Compare all DPF resampling methods."""
    print("Comparing all DPF methods...")
    
    methods = ["soft", "ot", "st_gumbel", "transformer"]
    transformer_model = ParticleTransformerResampler(d_in=1, max_particles=256)
    print("  Training transformer (single-step end-to-end)...")
    train_transformer_one_step(transformer_model, steps=200, N=256, sigma_obs=0.7, lr=1e-3)
    results = {}
    
    for method in methods:
        print(f"  Running {method}...")
        res = run_dpf_with_gradients(
            method,
            compute_gradients=True,
            transformer_model=transformer_model,
        )
        results[method] = res
    
    return results


def create_comprehensive_figure(results: Dict, out_dir: Path):
    """Create comprehensive comparison figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 14})
    
    methods = list(results.keys())
    n_methods = len(methods)
    
    # Create figure with appropriate grid for n_methods
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, n_methods, hspace=0.3, wspace=0.3)
    
    # Row 1: Trajectories
    for i, method in enumerate(methods):
        ax = fig.add_subplot(gs[0, i])
        res = results[method]
        ax.plot(res["true_states"], 'k-', lw=2, label='True', alpha=0.7)
        ax.plot(res["estimates"], lw=2, label=f'{method} (RMSE={res["rmse"]:.3f})')
        ax.set_title(f'{method.upper()} DPF')
        ax.set_xlabel('Time')
        ax.legend(frameon=False, fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Row 2: ESS over time
    for i, method in enumerate(methods):
        ax = fig.add_subplot(gs[1, i])
        res = results[method]
        ax.plot(res["ess_values"], lw=2)
        ax.axhline(y=256*0.5, color='r', linestyle='--', alpha=0.5, label='Threshold')
        ax.set_title(f'ESS over time')
        ax.set_xlabel('Time')
        ax.set_ylabel('ESS')
        ax.legend(frameon=False, fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Row 3: Metrics comparison (span all columns)
    ax1 = fig.add_subplot(gs[2, :])
    x_pos = np.arange(len(methods))
    width = 0.25
    
    ax1.bar(x_pos - 1.5*width, [results[m]["rmse"] for m in methods], 
            width, label='RMSE', alpha=0.8)
    grad_norms = [results[m]["grad_norm"] if not np.isnan(results[m]["grad_norm"]) else 0 
                  for m in methods]
    ax1.bar(x_pos - 0.5*width, grad_norms, width, label='Grad-norm', alpha=0.8)
    ax1.bar(x_pos + 0.5*width, [results[m]["runtime_s"] for m in methods], 
            width, label='Runtime (s)', alpha=0.8)
    ax1.bar(x_pos + 1.5*width, [results[m]["ess_mean"]/256 for m in methods], 
            width, label='ESS/N', alpha=0.8)
    
    ax1.set_ylabel('Normalized Values')
    ax1.set_title('Metrics Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(methods)
    ax1.legend(frameon=False, fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Differentiable Particle Filter: Comprehensive Comparison', 
                 fontsize=16, y=0.995)
    
    # out_path = out_dir / "dpf_comprehensive_comparison.png"
    # plt.savefig(out_path, dpi=200, bbox_inches='tight')
    # plt.close()
    # print(f"Saved: {out_path}")


def main():
    """Main analysis function."""
    set_seed(0)
    
    project_root = Path(__file__).resolve().parents[4]
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Compare all methods
    print("=" * 60)
    print("Step 1: Comparing all DPF methods")
    print("=" * 60)
    results = compare_all_methods()
    
    # Print summary
    print("\nSummary:")
    for method, res in results.items():
        print(f"  {method:12s}: RMSE={res['rmse']:.4f}, "
              f"Grad-norm={res['grad_norm']:.4f}, "
              f"Runtime={res['runtime_s']:.3f}s, "
              f"ESS={res['ess_mean']:.2f}")
    
    # 2. Analyze OT parameters
    print("\n" + "=" * 60)
    print("Step 2: OT-Sinkhorn parameter sensitivity")
    print("=" * 60)
    ot_df = analyze_ot_parameters()
    ot_csv_path = out_dir / "ot_parameter_sensitivity.csv"
    ot_df.to_csv(ot_csv_path, index=False)
    print(f"Saved: {ot_csv_path}")
    
    # 3. Create comprehensive figure
    print("\n" + "=" * 60)
    print("Step 3: Creating comprehensive comparison figure")
    print("=" * 60)
    create_comprehensive_figure(results, out_dir)
    
    # 4. Save metrics table
    metrics_df = pd.DataFrame([{
        "method": m,
        "rmse": r["rmse"],
        "mae": r["mae"],
        "ess_mean": r["ess_mean"],
        "entropy_mean": r["entropy_mean"],
        "grad_norm": r["grad_norm"],
        "runtime_s": r["runtime_s"],
    } for m, r in results.items()])
    
    metrics_csv_path = out_dir / "dpf_comprehensive_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"Saved: {metrics_csv_path}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
