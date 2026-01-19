#!/usr/bin/env python3
"""
Evaluation script: Compare Neural-Accelerated OT vs Full Sinkhorn.

Compares:
- Accuracy (RMSE of resampled particles)
- Speed (runtime comparison)
- Gradient quality (if applicable)
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import time
import sys

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "2_differentiable_pf"))

from neural_ot_resampler import (
    AmortizedOTResampler,
    teacher_sinkhorn_resample_tf,
    make_ot_problem_tf,
)
from differentiable_pf import sinkhorn_resample_tf


def set_seed(seed: int = 0):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def evaluate_comparison(
    model: AmortizedOTResampler,
    n_trials: int = 100,
    N: int = 64,
    D: int = 2,
    epsilon: float = 0.05,
    K_student: int = 5,
    K_teacher: int = 80,
    save_dir: Path = None,
):
    """Compare neural-accelerated OT vs full Sinkhorn."""
    
    set_seed(0)
    
    print("=" * 70)
    print("Evaluating Neural-Accelerated OT vs Full Sinkhorn")
    print("=" * 70)
    print(f"Trials: {n_trials}")
    print(f"Particles: {N}, State dim: {D}")
    print(f"Student iterations: {K_student}, Teacher iterations: {K_teacher}")
    print()
    
    errors = []
    runtime_student_list = []
    runtime_teacher_list = []
    runtime_baseline_list = []
    
    for trial in range(n_trials):
        # Generate random particles and weights
        X = tf.random.normal((1, N, D), dtype=tf.float32)
        logw = tf.random.normal((1, N), dtype=tf.float32) * 2.0
        
        # Teacher (full Sinkhorn, many iterations)
        t0 = time.time()
        X_teacher, P_teacher = teacher_sinkhorn_resample_tf(
            X, logw, epsilon=epsilon, sinkhorn_iters_teacher=K_teacher
        )
        runtime_teacher = time.time() - t0
        
        # Student (neural warm-start + few iterations)
        t0 = time.time()
        out_student = model(X, logw, training=False)
        runtime_student = time.time() - t0
        
        # Baseline (full Sinkhorn, same iterations as student)
        t0 = time.time()
        X_baseline, _ = teacher_sinkhorn_resample_tf(
            X, logw, epsilon=epsilon, sinkhorn_iters_teacher=K_student
        )
        runtime_baseline = time.time() - t0
        
        # Compute error (MSE between student and teacher)
        error = tf.reduce_mean((out_student["X_new"] - X_teacher) ** 2).numpy()
        errors.append(error)
        
        runtime_student_list.append(runtime_student)
        runtime_teacher_list.append(runtime_teacher)
        runtime_baseline_list.append(runtime_baseline)
        
        if (trial + 1) % 20 == 0:
            avg_error = np.mean(errors)
            avg_speedup = np.mean(runtime_teacher_list) / (np.mean(runtime_student_list) + 1e-8)
            print(f"Trial {trial+1:03d} | Avg Error: {avg_error:.6f} | Speedup: {avg_speedup:.2f}x")
    
    # Summary statistics
    errors = np.array(errors)
    runtime_student_avg = np.mean(runtime_student_list)
    runtime_teacher_avg = np.mean(runtime_teacher_list)
    runtime_baseline_avg = np.mean(runtime_baseline_list)
    
    speedup_vs_teacher = runtime_teacher_avg / (runtime_student_avg + 1e-8)
    speedup_vs_baseline = runtime_baseline_avg / (runtime_student_avg + 1e-8)
    
    print("\n" + "=" * 70)
    print("Evaluation Results")
    print("=" * 70)
    print(f"Mean Error (MSE): {np.mean(errors):.6f} ± {np.std(errors):.6f}")
    print(f"Median Error: {np.median(errors):.6f}")
    print(f"\nRuntime Comparison:")
    print(f"  Student (neural): {runtime_student_avg*1000:.2f} ms")
    print(f"  Baseline ({K_student} iters): {runtime_baseline_avg*1000:.2f} ms")
    print(f"  Teacher ({K_teacher} iters): {runtime_teacher_avg*1000:.2f} ms")
    print(f"\nSpeedup:")
    print(f"  vs Teacher: {speedup_vs_teacher:.2f}x")
    print(f"  vs Baseline: {speedup_vs_baseline:.2f}x")
    print("=" * 70)
    
    # Create comparison figure
    if save_dir is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Error distribution
        axes[0].hist(errors, bins=30, alpha=0.7, edgecolor='black')
        axes[0].axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.6f}')
        axes[0].axvline(np.median(errors), color='green', linestyle='--', label=f'Median: {np.median(errors):.6f}')
        axes[0].set_xlabel('MSE Error (Student vs Teacher)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Error Distribution')
        axes[0].legend()
        axes[0].grid(False)
        
        # Runtime comparison
        methods = ['Student\n(Neural)', f'Baseline\n({K_student} iters)', f'Teacher\n({K_teacher} iters)']
        runtimes = [runtime_student_avg*1000, runtime_baseline_avg*1000, runtime_teacher_avg*1000]
        colors = ['tab:blue', 'tab:orange', 'tab:red']
        bars = axes[1].bar(methods, runtimes, color=colors, alpha=0.7, edgecolor='black')
        axes[1].set_ylabel('Runtime (ms)')
        axes[1].set_title('Runtime Comparison')
        axes[1].grid(False, axis='y')
        
        # Add value labels
        for bar, val in zip(bars, runtimes):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.2f} ms',
                        ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        fig_path = save_dir / "neural_ot_comparison.png"
        plt.savefig(fig_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"\nComparison figure saved to: {fig_path}")
    
    return {
        "mean_error": float(np.mean(errors)),
        "std_error": float(np.std(errors)),
        "median_error": float(np.median(errors)),
        "runtime_student": float(runtime_student_avg),
        "runtime_teacher": float(runtime_teacher_avg),
        "runtime_baseline": float(runtime_baseline_avg),
        "speedup_vs_teacher": float(speedup_vs_teacher),
        "speedup_vs_baseline": float(speedup_vs_baseline),
    }


# ----------------------------
# HMC-model evaluation (bonus1 SSM)
# ----------------------------
def f_transition(x_prev: tf.Tensor, t: tf.Tensor) -> tf.Tensor:
    t_float = tf.cast(t, x_prev.dtype)
    return (0.5 * x_prev
            + 25.0 * x_prev / (1.0 + tf.square(x_prev))
            + 8.0 * tf.cos(1.2 * t_float))


def h_observation(x: tf.Tensor) -> tf.Tensor:
    return tf.square(x) / 20.0


def log_normal_pdf(x, mu, sigma):
    return -0.5 * tf.square((x - mu) / sigma) - tf.math.log(sigma + 1e-12)


def generate_data(T=60, sigma_v=10.0, sigma_w=1.0, seed=0):
    rng = np.random.RandomState(seed)
    x_true = np.zeros(T, dtype=np.float32)
    y = np.zeros(T, dtype=np.float32)
    x_true[0] = np.sqrt(5.0) * rng.randn()
    y[0] = (x_true[0] ** 2) / 20.0 + sigma_w * rng.randn()
    for t in range(1, T):
        mu = 0.5 * x_true[t - 1] + 25.0 * x_true[t - 1] / (1.0 + x_true[t - 1] ** 2) + 8.0 * np.cos(1.2 * (t + 1))
        x_true[t] = mu + sigma_v * rng.randn()
        y[t] = (x_true[t] ** 2) / 20.0 + sigma_w * rng.randn()
    return x_true, y


def run_pf_ot_resampling(
    model: AmortizedOTResampler,
    x_true: np.ndarray,
    y: np.ndarray,
    N: int = 128,
    sigma_v: float = 10.0,
    sigma_w: float = 1.0,
    epsilon: float = 0.05,
    iters_teacher: int = 50,
    ess_ratio: float = 0.5,
    use_student: bool = True,
):
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    logw = tf.math.log(tf.fill((N,), 1.0 / N))
    est = []
    start = time.time()

    ess_min = N * ess_ratio

    for t in range(len(y)):
        # Propagate
        mu = f_transition(particles, tf.constant(t + 1))
        particles = mu + sigma_v * tf.random.normal((N, 1), dtype=tf.float32)

        # Weight update
        y_t = tf.constant(y[t], dtype=tf.float32)
        logw = logw + log_normal_pdf(y_t, h_observation(particles), sigma_w)[:, 0]
        logw = logw - tf.reduce_logsumexp(logw)

        # Estimate
        est.append(float(tf.reduce_mean(particles).numpy()))

        # ESS check and resample
        w = tf.exp(logw)
        ess = 1.0 / tf.reduce_sum(tf.square(w))
        if ess < ess_min:
            if use_student:
                out = model(tf.expand_dims(particles, 0), tf.expand_dims(logw, 0), training=False)
                particles = tf.squeeze(out["X_new"], axis=0)
            else:
                x_rs, _ = sinkhorn_resample_tf(
                    particles, logw, epsilon=epsilon, n_iterations=iters_teacher
                )
                particles = x_rs
            logw = tf.math.log(tf.fill((N,), 1.0 / N))

    runtime = time.time() - start
    est = np.array(est)
    rmse = float(np.sqrt(np.mean((est - x_true) ** 2)))
    mae = float(np.mean(np.abs(est - x_true)))
    mse = float(np.mean((est - x_true) ** 2))
    return rmse, mae, mse, runtime


def evaluate_hmc_model(
    model: AmortizedOTResampler,
    n_trials: int = 10,
    T: int = 60,
    N: int = 128,
    sigma_v: float = 10.0,
    sigma_w: float = 1.0,
    epsilon: float = 0.05,
    iters_teacher: int = 50,
    save_dir: Path = None,
):
    rmse_s, mae_s, mse_s, rt_s = [], [], [], []
    rmse_t, mae_t, mse_t, rt_t = [], [], [], []

    for trial in range(n_trials):
        x_true, y = generate_data(T=T, sigma_v=sigma_v, sigma_w=sigma_w, seed=trial)
        r, m, ms, rt = run_pf_ot_resampling(
            model, x_true, y, N=N, sigma_v=sigma_v, sigma_w=sigma_w,
            epsilon=epsilon, iters_teacher=iters_teacher, use_student=True
        )
        rmse_s.append(r); mae_s.append(m); mse_s.append(ms); rt_s.append(rt)

        r, m, ms, rt = run_pf_ot_resampling(
            model, x_true, y, N=N, sigma_v=sigma_v, sigma_w=sigma_w,
            epsilon=epsilon, iters_teacher=iters_teacher, use_student=False
        )
        rmse_t.append(r); mae_t.append(m); mse_t.append(ms); rt_t.append(rt)

    metrics = {
        "student": {
            "rmse": float(np.mean(rmse_s)),
            "mae": float(np.mean(mae_s)),
            "mse": float(np.mean(mse_s)),
            "runtime_s": float(np.mean(rt_s)),
        },
        "teacher": {
            "rmse": float(np.mean(rmse_t)),
            "mae": float(np.mean(mae_t)),
            "mse": float(np.mean(mse_t)),
            "runtime_s": float(np.mean(rt_t)),
        },
    }

    speedup = metrics["teacher"]["runtime_s"] / (metrics["student"]["runtime_s"] + 1e-8)

    if save_dir is not None:
        fig, axes = plt.subplots(1, 4, figsize=(8.0, 3.0))
        labels = ["RMSE", "MAE", "MSE", "Runtime"]
        keys = ["rmse", "mae", "mse", "runtime_s"]
        for i, k in enumerate(keys):
            ax = axes[i]
            vals = [metrics["student"][k], metrics["teacher"][k]]
            ax.bar([0.0, 0.6], vals, width=0.32, color=["#4C78A8", "#F58518"], edgecolor="#2F2F2F", linewidth=0.8)
            ax.set_title(labels[i], fontsize=9, fontweight="bold")
            ax.set_xticks([0.0, 0.6])
            ax.set_xticklabels(["Student", "Teacher"], fontsize=7, fontweight="bold")
            ax.set_xlim(-0.35, 0.95)
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            ax.text(0.0, vals[0], f"{vals[0]:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
            ax.text(0.6, vals[1], f"{vals[1]:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

        fig_path = save_dir / "neural_ot_hmc_metrics.png"
        plt.tight_layout(pad=0.2, w_pad=0.15)
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()

        fig2, ax2 = plt.subplots(figsize=(3.0, 2.8))
        ax2.bar([0], [speedup], width=0.4, color="#54A24B", edgecolor="#2F2F2F", linewidth=0.8)
        ax2.set_xticks([0])
        ax2.set_xticklabels(["Speedup"], fontsize=8, fontweight="bold")
        ax2.set_ylabel("Teacher / Student")
        ax2.text(0, speedup, f"{speedup:.2f}x", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.25)
        fig2_path = save_dir / "neural_ot_hmc_speedup.png"
        plt.tight_layout(pad=0.2)
        plt.savefig(fig2_path, dpi=200, bbox_inches="tight")
        plt.close()

        print(f"Saved metrics plot: {fig_path}")
        print(f"Saved speedup plot: {fig2_path}")

    return metrics, speedup


if __name__ == "__main__":
    # Load model
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[4]
    model_path = project_root / "docs" / "part2" / "bonus2" / "neural_ot_model.weights.h5"
    save_dir = project_root / "docs" / "part2" / "bonus2"
    
    # Create model
    model = AmortizedOTResampler(
        D=2,
        ctx_dim=0,
        hidden=128,
        sinkhorn_iters_student=5,
        epsilon=0.05,
        max_cost=50.0,
    )
    
    # Try to load weights
    if model_path.exists():
        try:
            model.load_weights(str(model_path))
            print(f"Loaded model from: {model_path}")
        except Exception as e:
            print(f"Warning: Could not load model weights: {e}")
            print("Running evaluation with untrained model (for demonstration)")
    else:
        print("Warning: Model weights not found. Running with untrained model.")
    
    # Evaluate
    results = evaluate_comparison(
        model=model,
        n_trials=100,
        N=64,
        D=2,
        epsilon=0.05,
        K_student=5,
        K_teacher=80,
        save_dir=save_dir,
    )

    # Evaluate on bonus1 model (HMC setup)
    _metrics, _speedup = evaluate_hmc_model(
        model=model,
        n_trials=10,
        T=60,
        N=128,
        sigma_v=10.0,
        sigma_w=1.0,
        epsilon=0.05,
        iters_teacher=50,
        save_dir=save_dir,
    )
