#!/usr/bin/env python3
"""
Tune OT-Sinkhorn regularization parameter (epsilon) and iterations
for bias-variance-speed trade-off analysis.

Generate parameter sensitivity table and figures.
"""

from pathlib import Path
import argparse
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import time
from itertools import product

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from differentiable_pf import sinkhorn_resample_tf
from run_all_dpf_experiments import demo_data, set_seed
from differentiable_pf import _normalize_log_weights


def run_ot_with_params(epsilon: float, n_iterations: int, 
                       x_true: np.ndarray, y: np.ndarray,
                       N: int = 256, T: int = 60) -> dict:
    """
    Run OT-Sinkhorn DPF with given parameters.
    
    Returns:
        Dictionary with metrics: rmse, mae, ess_mean, grad_norm, runtime_s
    """
    tf.random.set_seed(0)
    np.random.seed(0)
    
    # Initialize particles
    particles = tf.random.normal((N, 1), dtype=tf.float32)
    log_weights = tf.math.log(tf.fill((N,), 1.0 / N))
    
    # Process noise parameter (for gradient computation)
    log_sigma = tf.Variable(tf.math.log(1.0), dtype=tf.float32)
    sigma = tf.exp(log_sigma)
    
    est_list = []
    ess_list = []
    x_true_tf = tf.constant(x_true[:, 0], dtype=tf.float32)
    
    start_time = time.time()
    
    # Use GradientTape to compute gradients
    with tf.GradientTape(persistent=True) as tape:
        particles_t = particles
        log_weights_t = log_weights
        
        for t in range(T):
            # Propagate: x_t = x_{t-1} + noise (reparameterized)
            noise = sigma * tf.random.normal((N, 1), dtype=tf.float32)
            particles_t = particles_t + noise
            
            # Weight update: log p(y_t | x_t)
            innov = y[t] - particles_t[:, 0]
            log_lik = -0.5 * (innov ** 2) / (0.7 ** 2) - tf.math.log(0.7)
            log_weights_t = log_weights_t + log_lik
            log_weights_t = _normalize_log_weights(log_weights_t)
            
            # Compute ESS
            weights_norm = tf.exp(log_weights_t)
            ess = 1.0 / (tf.reduce_sum(weights_norm ** 2) + 1e-12)
            ess_list.append(float(ess.numpy()))
            
            # OT-Sinkhorn resampling
            particles_t, log_weights_t = sinkhorn_resample_tf(
                particles_t, log_weights_t, 
                epsilon=epsilon, 
                n_iterations=n_iterations
            )
            
            # Store estimate (weighted mean)
            est_list.append(tf.reduce_mean(particles_t))
        
        est_tf = tf.stack(est_list)
        loss = tf.reduce_mean((est_tf - x_true_tf) ** 2)
    
    # Compute gradient
    try:
        grad = tape.gradient(loss, [log_sigma])[0]
        if grad is not None:
            try:
                grad_norm_val = tf.norm(grad).numpy()
                if np.isnan(grad_norm_val) or np.isinf(grad_norm_val):
                    grad_norm = float("nan")
                else:
                    grad_norm = float(grad_norm_val)
            except Exception:
                grad_norm = float("nan")
        else:
            grad_norm = float("nan")
    except Exception:
        grad_norm = float("nan")
    finally:
        del tape
    
    runtime = time.time() - start_time
    
    # Compute metrics
    est = np.array([e.numpy() for e in est_list])
    rmse = float(np.sqrt(np.mean((est - x_true[:, 0]) ** 2)))
    mae = float(np.mean(np.abs(est - x_true[:, 0])))
    ess_mean = float(np.mean(ess_list))
    
    return {
        "epsilon": epsilon,
        "iterations": n_iterations,
        "rmse": rmse,
        "mae": mae,
        "ess_mean": ess_mean,
        "grad_norm": grad_norm,
        "runtime_s": runtime,
    }


def plot_ot_parameter_sensitivity(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot RMSE sensitivity heatmap from a parameter sweep DataFrame."""
    epsilon_values = sorted(df['epsilon'].unique())
    iteration_values = sorted(df['iterations'].unique())

    # Create single heatmap for RMSE only
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.8))

    # Create pivot table for RMSE
    pivot = df.pivot(index='epsilon', columns='iterations', values='rmse')
    pivot = pivot.reindex(index=epsilon_values, columns=iteration_values)

    # Create heatmap with gradient colormap
    im = ax.imshow(
        pivot.values,
        aspect='auto',
        cmap='viridis',
        origin='lower',
        interpolation='nearest',
        vmin=pivot.values.min(),
        vmax=pivot.values.max(),
    )

    ax.set_title('OT-Sinkhorn Parameter Sensitivity: RMSE', fontsize=15, fontweight='bold', pad=12)
    ax.set_xlabel('Iterations', fontsize=13, fontweight='bold')
    ax.set_ylabel('Epsilon (ε)', fontsize=13, fontweight='bold')

    # Set ticks
    ax.set_xticks(range(len(iteration_values)))
    ax.set_xticklabels(iteration_values, fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(epsilon_values)))
    ax.set_yticklabels([f'{e:.2f}' for e in epsilon_values], fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(-0.5, len(iteration_values), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(epsilon_values), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)

    # Add colorbar with label
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('RMSE', fontsize=13, fontweight='bold', rotation=270, labelpad=14)
    cbar.ax.tick_params(labelsize=11)

    # Add text annotations
    for i in range(len(epsilon_values)):
        for j in range(len(iteration_values)):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                # Choose text color based on background brightness
                mean_val = pivot.values.mean()
                text_color = "white" if val > mean_val else "black"
                ax.text(
                    j,
                    i,
                    f'{val:.3f}',
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=11,
                    fontweight='bold',
                )

    plt.tight_layout(pad=0.6)

    fig_path = out_dir / "ot_parameter_sensitivity.png"
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig_path}")


def tune_ot_parameters(out_dir: Path):
    """Tune OT-Sinkhorn parameters and generate results table."""
    set_seed(0)
    
    # Generate shared data
    x_true_shared, y_shared = demo_data(T=60)
    
    # Parameter ranges
    epsilon_values = [0.01, 0.05, 0.1, 0.2, 0.5]
    iteration_values = [10, 20, 30, 50, 100]
    
    print("=" * 70)
    print("OT-Sinkhorn Parameter Tuning")
    print("=" * 70)
    print(f"Testing {len(epsilon_values)} epsilon values × {len(iteration_values)} iteration values")
    print(f"Total combinations: {len(epsilon_values) * len(iteration_values)}")
    print()
    
    results = []
    
    for eps, iters in product(epsilon_values, iteration_values):
        print(f"  Testing: epsilon={eps:.2f}, iterations={iters}...", end=" ", flush=True)
        try:
            res = run_ot_with_params(eps, iters, x_true_shared, y_shared)
            results.append(res)
            print(f"RMSE={res['rmse']:.3f}, Runtime={res['runtime_s']:.2f}s")
        except Exception as e:
            print(f"FAILED: {e}")
            results.append({
                "epsilon": eps,
                "iterations": iters,
                "rmse": float("nan"),
                "mae": float("nan"),
                "ess_mean": float("nan"),
                "grad_norm": float("nan"),
                "runtime_s": float("nan"),
            })
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save CSV
    csv_path = out_dir / "ot_parameter_tuning.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")
    
    plot_ot_parameter_sensitivity(df, out_dir)
    
    # Create LaTeX table
    latex_path = out_dir / "ot_parameter_tuning.tex"
    with open(latex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("    \\centering\n")
        f.write("    \\caption{OT-Sinkhorn Parameter Tuning Results}\n")
        f.write("    \\label{tab:ot_tuning}\n")
        f.write("    \\resizebox{\\textwidth}{!}{\n")
        f.write("    \\begin{tabular}{ccccccc}\n")
        f.write("        \\hline\\hline\n")
        f.write("        $\\varepsilon$ & Iterations & RMSE & MAE & ESS & Grad-norm & Runtime (s) \\\\\n")
        f.write("        \\hline\n")
        
        for _, row in df.iterrows():
            eps = row['epsilon']
            iters = int(row['iterations'])
            rmse = row['rmse']
            mae = row['mae']
            ess = row['ess_mean']
            grad = row['grad_norm']
            runtime = row['runtime_s']
            
            # Format values, handling NaN
            rmse_str = f"{rmse:.4f}" if not np.isnan(rmse) else "--"
            mae_str = f"{mae:.4f}" if not np.isnan(mae) else "--"
            ess_str = f"{ess:.2f}" if not np.isnan(ess) else "--"
            grad_str = f"{grad:.4f}" if not np.isnan(grad) else "--"
            runtime_str = f"{runtime:.3f}" if not np.isnan(runtime) else "--"
            
            f.write(
                f"        {eps:.2f} & {iters} & {rmse_str} & {mae_str} & "
                f"{ess_str} & {grad_str} & {runtime_str} \\\\\n"
            )
        
        f.write("        \\hline\\hline\n")
        f.write("    \\end{tabular}\n")
        f.write("    }\n")
        f.write("\\end{table}\n")
    
    print(f"Saved: {latex_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("Parameter Tuning Summary")
    print("=" * 70)
    
    # Find best parameters for each metric
    for metric, label in zip(metrics, metric_labels):
        # Filter out NaN values
        valid_df = df[df[metric].notna()]
        if len(valid_df) == 0:
            print(f"\nBest {label}: No valid results")
            continue
        
        if metric == 'runtime_s':
            # For runtime, find minimum
            best_idx = valid_df[metric].idxmin()
        else:
            # For others, find minimum (lower is better)
            best_idx = valid_df[metric].idxmin()
        
        if pd.isna(best_idx):
            print(f"\nBest {label}: No valid results")
            continue
        
        best_row = df.loc[best_idx]
        print(f"\nBest {label}:")
        print(f"  Epsilon: {best_row['epsilon']:.2f}")
        print(f"  Iterations: {int(best_row['iterations'])}")
        print(f"  Value: {best_row[metric]:.4f}")
    
    print("\n" + "=" * 70)
    print("All results saved to:", out_dir)
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OT-Sinkhorn parameter tuning")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Use existing CSV to regenerate the heatmap only.",
    )
    args = parser.parse_args()

    # Output directory
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[3]
    out_dir = project_root / "docs" / "part2" / "2_differentiable_pf"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        csv_path = out_dir / "ot_parameter_tuning.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        plot_ot_parameter_sensitivity(df, out_dir)
    else:
        tune_ot_parameters(out_dir)
