#!/usr/bin/env python3
"""
Main script: Run all Differentiable Particle Filter experiments

Generate all figures to: docs/part2/2_differentiable_pf/
"""

from pathlib import Path
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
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
                           x_true=None,
                           y=None,
                           transformer_model: ParticleTransformerResampler = None) -> dict:
    """Run DPF with gradient computation.
    
    Args:
        method: Resampling method name
        x_true: Pre-generated true states (optional, for fair comparison)
        y: Pre-generated observations (optional, for fair comparison)
    """
    # Use provided data or generate new
    if x_true is None or y is None:
        x_true, y = demo_data(T, sigma_proc=sigma_proc, sigma_obs=sigma_obs)
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))

    ess_list = []
    ent_list = []
    est_list = []

    log_sigma = tf.Variable(np.log(sigma_obs), dtype=tf.float32)
    x_true_tf = tf.constant(x_true[:, 0], dtype=tf.float32)

    start = time.time()
    
    if transformer_model is None and method == "transformer":
        transformer_model = ParticleTransformerResampler(d_in=int(particles.shape[1]), max_particles=N)

    if compute_gradients:
        with tf.GradientTape(persistent=True) as tape:
            for t in range(T):
                # Prediction step: add process noise
                particles = particles + tf.random.normal((N, 1), dtype=tf.float32) * sigma_proc
                
                # Update step: compute likelihood
                innov = y[t] - particles
                sigma = tf.exp(log_sigma)
                log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma ** 2) - tf.math.log(sigma)
                log_weights = log_weights + log_lik
                log_weights = log_weights - tf.reduce_logsumexp(log_weights)

                ess_list.append(float(ess_from_logw(log_weights)))
                ent_list.append(float(entropy_from_logw(log_weights)))

                # Resampling step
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
                elif method == "transformer":
                    particles, log_weights = transformer_resample_tf(
                        particles, log_weights, model=transformer_model
                    )
                else:
                    raise ValueError(f"Unknown method: {method}")

                # Store estimate (weighted mean)
                est_list.append(tf.reduce_mean(particles))

            est_tf = tf.stack(est_list)
            loss = tf.reduce_mean((est_tf - x_true_tf) ** 2)

        try:
            grad = tape.gradient(loss, [log_sigma])[0]
            if grad is not None:
                # Compute gradient norm
                try:
                    grad_norm_val = tf.norm(grad).numpy()
                    # Check for inf or nan
                    if np.isnan(grad_norm_val) or np.isinf(grad_norm_val):
                        grad_norm = float("nan")
                    else:
                        # Gradient is valid (even if very large)
                        grad_norm = float(grad_norm_val)
                except Exception:
                    grad_norm = float("nan")
            else:
                grad_norm = float("nan")
        except Exception as e:
            # Silently handle gradient computation failures
            grad_norm = float("nan")
        finally:
            del tape
    else:
        for t in range(T):
            particles = particles + tf.random.normal((N, 1), dtype=tf.float32) * sigma_proc
            innov = y[t] - particles
            sigma = sigma_obs
            log_lik = -0.5 * (innov[:, 0] ** 2) / (sigma ** 2) - np.log(sigma)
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
            elif method == "transformer":
                particles, log_weights = transformer_resample_tf(
                    particles, log_weights, model=transformer_model
                )
            else:
                raise ValueError(f"Unknown method: {method}")

            est_list.append(float(tf.reduce_mean(particles).numpy()))
        
        grad_norm = float("nan")

    runtime = time.time() - start
    
    if compute_gradients:
        est = np.array([e.numpy() if hasattr(e, 'numpy') else float(e) for e in est_list])
    else:
        est = np.array(est_list)
    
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


def create_comparison_figures(results: dict, out_dir: Path):
    """Create comprehensive comparison figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.size': 14,
        'font.weight': 'bold',
        'axes.titleweight': 'bold',
        'axes.labelweight': 'bold',
    })
    
    methods = list(results.keys())
    n_methods = len(methods)
    
    # Get shared true states (should be same for all methods)
    true_states = results[methods[0]]["true_states"]
    
    # Combined Figure: First row = all trajectories (RMSE), Second row = all ESS over time
    from matplotlib.gridspec import GridSpec
    
    fig_combined = plt.figure(figsize=(3.8 * n_methods, 7))
    # Create 2x4 grid: first row for trajectories, second row for ESS
    gs = GridSpec(2, n_methods, figure=fig_combined, width_ratios=[1] * n_methods, 
                  hspace=0.3, wspace=0.4, left=0.05, right=0.98, top=0.95, bottom=0.08)
    
    # First row: Trajectories comparison (all 4 methods)
    for i, method in enumerate(methods):
        ax = fig_combined.add_subplot(gs[0, i])
        res = results[method]
        # Use shared true states for all methods
        ax.plot(true_states, 'k-', lw=2, alpha=0.7)
        ax.plot(res["estimates"], lw=2)
        panel_label = f"({chr(97 + i)})"
        ax.set_title(f'{panel_label} {method.upper()} Trajectory', fontsize=13, fontweight='bold', pad=6)
        ax.set_xlabel('Time', fontsize=13, fontweight='bold')
        ax.set_ylabel('State', fontsize=13, fontweight='bold')
        ax.grid(False)
    
    # Second row: ESS over time (all 4 methods, same order)
    for i, method in enumerate(methods):
        ax = fig_combined.add_subplot(gs[1, i])
        res = results[method]
        ax.plot(res["ess_values"], lw=2)
        ax.axhline(y=256*0.5, color='r', linestyle='--', alpha=0.5)
        panel_label = f"({chr(97 + i)})"
        ax.set_title(f'{panel_label} {method.upper()} ESS', fontsize=13, fontweight='bold', pad=6)
        ax.set_xlabel('Time', fontsize=13, fontweight='bold')
        ax.set_ylabel('ESS', fontsize=13, fontweight='bold')
        ax.grid(False)
    
    combined_path = out_dir / "dpf_trajectories_and_ess.png"
    plt.savefig(combined_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {combined_path}")
    
    # Skip individual figures; keep only the combined comparison image
    
    # Figure 3: Metrics comparison
    fig3, axes3 = plt.subplots(1, 6, figsize=(16, 3.4))
    
    metrics = ['rmse', 'mae', 'ess_mean', 'entropy_mean', 'grad_norm', 'runtime_s']
    metric_labels = ['RMSE', 'MAE', 'ESS', 'Entropy', 'Grad-norm', 'Runtime (s)']
    method_labels = {
        "soft": "Soft",
        "ot": "OT",
        "gumbel": "Gumbel",
        "st_gumbel": "STG",
        "transformer": "Trans",
    }
    cmap = plt.get_cmap('tab10')
    method_colors = [cmap(i) for i in range(len(methods))]
    
    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes3[idx]
        values = [results[m][metric] if not np.isnan(results[m][metric]) else 0 for m in methods]
        label_names = [method_labels.get(m, m) for m in methods]
        bars = ax.bar(label_names, values, color=method_colors, edgecolor='#2F2F2F', linewidth=0.6)
        
        ax.set_title(label, fontsize=13, fontweight='bold', pad=6)
        ax.set_ylabel(label, fontsize=12, fontweight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y', linestyle='--', alpha=0.25)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='x', labelsize=10, rotation=20)
        ax.tick_params(axis='y', labelsize=10)
        
        # Add value labels on bars
        max_val = max(values) if values else 0
        y_offset = 0.02 * max_val if max_val > 0 else 0.02
        for bar, val in zip(bars, values):
            label_text = f'{val:.2f}'
            ax.text(bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + y_offset,
                    label_text,
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout(pad=0.6, w_pad=0.4)
    fig3_path = out_dir / "dpf_metrics_comparison.png"
    plt.savefig(fig3_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig3_path}")


def main():
    """Main function to run all experiments."""
    set_seed(0)
    
    # Output directory: docs/part2/2_differentiable_pf/
    # Calculate project root: from run_all_dpf_experiments.py to SSM_PF root
    script_path = Path(__file__).resolve()
    # script_path: .../SSM_PF/tutorial/part2/2_differentiable_pf/run_all_dpf_experiments.py
    # parents[0]: .../2_differentiable_pf/ (directory containing script)
    # parents[1]: .../part2/
    # parents[2]: .../tutorial/
    # parents[3]: .../SSM_PF/ (project root)
    project_root = script_path.parents[3]  # Go up to SSM_PF root
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Verify path is correct
    if not str(project_root).endswith('SSM_PF'):
        # Fallback: try to find SSM_PF in path
        parts = script_path.parts
        if 'SSM_PF' in parts:
            idx = parts.index('SSM_PF')
            project_root = Path('/').joinpath(*parts[:idx+1])
            out_dir = project_root / "docs" / "part2" / "2_differentiable_pf"
            out_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("Differentiable Particle Filter - Complete Experiments")
    print("=" * 70)
    print(f"Output directory: {out_dir}")
    print()
    
    # 1. Generate shared data for fair comparison
    print("Step 1: Generating shared trajectory data...")
    x_true_shared, y_shared = demo_data(T=60, sigma_proc=1.0, sigma_obs=0.7)
    print(f"  Generated trajectory: T={len(x_true_shared)}, true state range: [{x_true_shared.min():.2f}, {x_true_shared.max():.2f}]")
    print()
    
    # 2. Compare all methods with same data
    print("Step 2: Comparing all DPF methods (using same trajectory)...")
    methods = ["soft", "ot", "gumbel", "st_gumbel", "transformer"]
    transformer_model = ParticleTransformerResampler(d_in=1, max_particles=256)
    print("  Training transformer (single-step end-to-end)...")
    train_transformer_one_step(transformer_model, steps=200, N=256, sigma_obs=0.7, lr=1e-3)
    results = {}
    
    for method in methods:
        print(f"  Running {method}...")
        # For OT method, gradient computation can be unstable due to large computation graph
        # We compute gradients for all methods, but OT might have issues
        if method == "ot":
            # Try with gradient computation first
            try:
                res = run_dpf_with_gradients(
                    method, 
                    compute_gradients=True,
                    x_true=x_true_shared,
                    y=y_shared,
                    epsilon=0.1,  # Larger epsilon for stability
                    iters=30,     # Fewer iterations to reduce computation graph size
                    transformer_model=transformer_model,
                )
            except Exception as e:
                print(f"    Warning: Gradient computation failed for {method}, running without gradients")
                # Fallback: run without gradients for OT
                res = run_dpf_with_gradients(
                    method, 
                    compute_gradients=False,
                    x_true=x_true_shared,
                    y=y_shared,
                    epsilon=0.1,
                    iters=30,
                    transformer_model=transformer_model,
                )
                res["grad_norm"] = float("nan")  # Mark as nan since we couldn't compute
        else:
            res = run_dpf_with_gradients(
                method, 
                compute_gradients=True,
                x_true=x_true_shared,
                y=y_shared,
                transformer_model=transformer_model,
            )
        results[method] = res
    
    # Print summary
    print("\nPerformance Summary:")
    print("-" * 70)
    print(f"{'Method':<12} {'RMSE':<8} {'MAE':<8} {'ESS':<8} {'Grad-norm':<10} {'Runtime':<10}")
    print("-" * 70)
    for method, res in results.items():
        print(f"{method:<12} {res['rmse']:<8.4f} {res['mae']:<8.4f} "
              f"{res['ess_mean']:<8.2f} {res['grad_norm']:<10.4f} {res['runtime_s']:<10.3f}")
    print("-" * 70)
    
    # 3. Create figures
    print("\nStep 3: Generating figures...")
    create_comparison_figures(results, out_dir)
    
    # 4. Save metrics table
    print("\nStep 4: Saving metrics table...")
    metrics_df = pd.DataFrame([{
        "method": m,
        "rmse": r["rmse"],
        "mae": r["mae"],
        "ess_mean": r["ess_mean"],
        "entropy_mean": r["entropy_mean"],
        "grad_norm": r["grad_norm"],
        "runtime_s": r["runtime_s"],
    } for m, r in results.items()])
    
    metrics_csv_path = out_dir / "dpf_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"Saved: {metrics_csv_path}")
    
    # LaTeX table
    latex_path = out_dir / "dpf_metrics.tex"
    with open(latex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("    \\centering\n")
        f.write("    \\caption{DPF Resampling Methods Comparison}\n")
        f.write("    \\label{tab:dpf_comparison}\n")
        f.write("    \\begin{tabular}{lcccccc}\n")
        f.write("        \\hline\\hline\n")
        f.write("        Method & RMSE & MAE & ESS & Entropy & Grad-norm & Runtime (s) \\\\\n")
        f.write("        \\hline\n")
        for _, row in metrics_df.iterrows():
            f.write(
                f"        {row['method']} & {row['rmse']:.4f} & {row['mae']:.4f} & "
                f"{row['ess_mean']:.2f} & {row['entropy_mean']:.2f} & "
                f"{row['grad_norm']:.4f} & {row['runtime_s']:.4f} \\\\\n"
            )
        f.write("        \\hline\\hline\n")
        f.write("    \\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"Saved: {latex_path}")
    
    print("\n" + "=" * 70)
    print("All experiments completed!")
    print(f"Figures saved to: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
