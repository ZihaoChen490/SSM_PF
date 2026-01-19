#!/usr/bin/env python3
"""
Training script for Neural-Accelerated OT Resampling.

Trains an amortized OT resampler using teacher-student distillation.
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import time
import sys
import tensorflow_probability as tfp

sys.path.insert(0, str(Path(__file__).parent))

from neural_ot_resampler import (
    AmortizedOTResampler,
    teacher_sinkhorn_resample_tf,
    marginal_errors_tf,
    coupling_entropy_tf,
    make_ot_problem_tf,
    GradNetOTResampler,
    compute_monge_ampere_loss,
)

tfd = tfp.distributions
def set_seed(seed: int = 0):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def generate_synthetic_batch(B: int, N: int, D: int, seed: int = None):
    """Generate synthetic particle batch with diverse weight distributions."""
    if seed is not None:
        np.random.seed(seed)
        tf.random.set_seed(seed)
    
    # Random particle positions
    X = tf.random.normal((B, N, D), dtype=tf.float32)
    
    # Create diverse weight distributions (simulating PF degeneracy)
    # Some batches have concentrated weights, others are more uniform
    logits = tf.random.normal((B, N), dtype=tf.float32) * 2.0
    # Add some batches with very concentrated weights
    mask = tf.random.uniform((B, 1)) < 0.3
    logits = tf.where(mask, logits * 3.0, logits)  # Make some more concentrated
    
    return X, logits


def train_amortized_ot(
    steps: int = 1000,
    B: int = 16,
    N: int = 64,
    D: int = 2,
    epsilon: float = 0.05,
    K_student: int = 5,
    K_teacher: int = 80,
    lr: float = 2e-4,
    save_dir: Path = None,
):
    """Train amortized OT resampler via teacher-student distillation."""
    
    set_seed(0)
    
    # Create model
    model = AmortizedOTResampler(
        D=D,
        ctx_dim=0,  # Can add context later (model params, observations, etc.)
        hidden=128,
        sinkhorn_iters_student=K_student,
        epsilon=epsilon,
        max_cost=50.0,
    )
    
    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    
    # Training metrics
    losses = []
    loss_proj_list = []
    loss_P_list = []
    loss_marg_list = []
    entropy_list = []
    runtime_student_list = []
    runtime_teacher_list = []
    
    print("=" * 70)
    print("Training Neural-Accelerated OT Resampler")
    print("=" * 70)
    print(f"Student iterations: {K_student}")
    print(f"Teacher iterations: {K_teacher}")
    print(f"Epsilon: {epsilon}")
    print(f"Batch size: {B}, Particles: {N}, State dim: {D}")
    print()
    
    for step in range(steps):
        # Generate synthetic batch
        X, logw = generate_synthetic_batch(B, N, D, seed=step)
        
        # Teacher (full Sinkhorn) - no gradients needed
        t0 = time.time()
        X_t, P_t = teacher_sinkhorn_resample_tf(
            X, logw, epsilon=epsilon, sinkhorn_iters_teacher=K_teacher
        )
        # Stop gradients from teacher
        X_t = tf.stop_gradient(X_t)
        P_t = tf.stop_gradient(P_t)
        runtime_teacher = time.time() - t0
        
        # Student (warm-start + few iterations) - measure inference time separately
        # First measure pure inference time (without GradientTape overhead)
        t0 = time.time()
        out_inference = model(X, logw, training=False)
        runtime_student_inference = time.time() - t0
        
        # Then compute gradients for training
        with tf.GradientTape() as tape:
            out = model(X, logw, training=True)
            
            # Build OT problem for marginal penalties
            prob = make_ot_problem_tf(X, logw, epsilon=epsilon, max_cost=50.0)
            a, b = prob["a"], prob["b"]
            
            # Losses
            # 1) Match barycentric projection (primary loss)
            loss_proj = tf.reduce_mean((out["X_new"] - X_t) ** 2)
            
            # 2) Match coupling (optional, heavier)
            loss_P = tf.reduce_mean((out["P"] - P_t) ** 2)
            
            # 3) Marginal constraints (stability)
            row_err, col_err = marginal_errors_tf(out["P"], a, b)
            loss_marg = tf.reduce_mean(row_err + col_err)
            
            # Total loss
            loss = loss_proj + 0.2 * loss_P + 0.1 * loss_marg
        
        # Use inference time for speedup calculation (more accurate)
        runtime_student = runtime_student_inference
        
        # Backward pass
        grads = tape.gradient(loss, model.trainable_variables)
        # Filter out None gradients
        grads = [g for g in grads if g is not None]
        vars_with_grads = [v for v, g in zip(model.trainable_variables, grads) if g is not None]
        grads = [g for g in grads if g is not None]
        
        if len(grads) > 0:
            optimizer.apply_gradients(zip(grads, vars_with_grads))
        
        # Metrics
        entropy = tf.reduce_mean(coupling_entropy_tf(out["P"]))
        
        losses.append(float(loss.numpy()))
        loss_proj_list.append(float(loss_proj.numpy()))
        loss_P_list.append(float(loss_P.numpy()))
        loss_marg_list.append(float(loss_marg.numpy()))
        entropy_list.append(float(entropy.numpy()))
        runtime_student_list.append(runtime_student)
        runtime_teacher_list.append(runtime_teacher)
        
        if step % 100 == 0 or step == steps - 1:
            avg_speedup = np.mean(runtime_teacher_list[-100:]) / (np.mean(runtime_student_list[-100:]) + 1e-8)
            print(
                f"Step {step:04d} | Loss: {loss:.4f} | "
                f"Proj: {loss_proj:.4f} | P: {loss_P:.4f} | Marg: {loss_marg:.4f} | "
                f"Entropy: {entropy:.2f} | Speedup: {avg_speedup:.2f}x"
            )
    
    # Save model
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Ensure filename ends with .weights.h5 as required by Keras
        # Build path explicitly to avoid any path manipulation issues
        model_name = "neural_ot_model.weights.h5"
        model_path = save_dir / model_name
        # Model is already built from training, can save directly
        try:
            # Convert Path to string explicitly
            model_path_str = str(model_path.resolve())
            # Double-check the extension (should already be correct, but be safe)
            if not model_path_str.endswith('.weights.h5'):
                # If somehow the extension is missing, add it
                if model_path_str.endswith('.h5'):
                    model_path_str = model_path_str.replace('.h5', '.weights.h5')
                else:
                    model_path_str = model_path_str + '.weights.h5'
            model.save_weights(model_path_str)
            print(f"\nModel saved to: {model_path_str}")
        except Exception as e:
            print(f"\nWarning: Could not save model weights: {e}")
            print(f"  Attempted path: {model_path_str if 'model_path_str' in locals() else 'N/A'}")
            import traceback
            traceback.print_exc()
            print("Model weights not saved, but training completed successfully.")
    
    # Plot training curves
    if save_dir is not None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss curves
        axes[0, 0].plot(losses, label='Total', alpha=0.7)
        axes[0, 0].plot(loss_proj_list, label='Projection', alpha=0.7)
        axes[0, 0].plot(loss_P_list, label='Coupling', alpha=0.7)
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Losses')
        axes[0, 0].legend()
        axes[0, 0].grid(False)
        
        # Marginal error
        axes[0, 1].plot(loss_marg_list, color='orange', alpha=0.7)
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Marginal Error')
        axes[0, 1].set_title('Marginal Constraint Violation')
        axes[0, 1].grid(False)
        
        # Entropy
        axes[1, 0].plot(entropy_list, color='green', alpha=0.7)
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Coupling Entropy')
        axes[1, 0].set_title('Transport Entropy')
        axes[1, 0].grid(False)
        
        # Runtime comparison
        window = 50
        student_avg = np.convolve(runtime_student_list, np.ones(window)/window, mode='valid')
        teacher_avg = np.convolve(runtime_teacher_list, np.ones(window)/window, mode='valid')
        axes[1, 1].plot(student_avg, label=f'Student ({K_student} iters)', alpha=0.7)
        axes[1, 1].plot(teacher_avg, label=f'Teacher ({K_teacher} iters)', alpha=0.7)
        axes[1, 1].set_xlabel('Step (smoothed)')
        axes[1, 1].set_ylabel('Runtime (s)')
        axes[1, 1].set_title('Runtime Comparison')
        axes[1, 1].legend()
        axes[1, 1].grid(False)
        
        plt.tight_layout()
        fig_path = save_dir / "training_curves.png"
        plt.savefig(fig_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Training curves saved to: {fig_path}")
    
    return model, {
        "losses": losses,
        "loss_proj": loss_proj_list,
        "loss_P": loss_P_list,
        "loss_marg": loss_marg_list,
        "entropy": entropy_list,
        "runtime_student": runtime_student_list,
        "runtime_teacher": runtime_teacher_list,
    }


def train_gradnet_ot(
    steps: int = 500,
    B: int = 256,
    D: int = 2,
    lr: float = 1e-3,
    target_shift: float = 2.0,
    save_dir: Path = None,
):
    """Train GradNet OT with Monge-Ampere loss on a simple Gaussian shift."""
    set_seed(0)
    model = GradNetOTResampler(D=D, hidden=128)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    losses = []

    def log_q_func(y: tf.Tensor) -> tf.Tensor:
        mu = tf.ones([D], dtype=y.dtype) * target_shift
        return tf.reduce_sum(tfd.Normal(loc=mu, scale=1.0).log_prob(y), axis=-1)

    for step in range(1, steps + 1):
        x = tf.random.normal((B, D), dtype=tf.float32)
        log_p_x = tfd.Normal(loc=0.0, scale=1.0).log_prob(x)
        log_p_x = tf.reduce_sum(log_p_x, axis=-1)

        with tf.GradientTape() as tape:
            loss = compute_monge_ampere_loss(model, x, log_p_x, log_q_func)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        losses.append(float(loss.numpy()))

        if step % 100 == 0 or step == 1:
            print(f"GradNetOT step {step:04d} | loss={loss:.4f}")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_weights(str(save_dir / "gradnet_ot_model.weights.h5"))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(losses, color="#4C78A8")
        ax.set_xlabel("Step")
        ax.set_ylabel("Monge-Ampere Loss")
        ax.set_title("GradNetOT Training")
        ax.grid(False)
        plt.tight_layout()
        fig_path = save_dir / "gradnet_ot_training.png"
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"GradNetOT curves saved to: {fig_path}")

    return model, {"losses": losses}


if __name__ == "__main__":
    # Output directory
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[3]  # Go up to SSM_PF (bonus2 -> part2 -> tutorial -> SSM_PF)
    save_dir = project_root / "docs" / "part2" / "bonus2"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Train
    model, metrics = train_amortized_ot(
        steps=1000,
        B=16,
        N=64,
        D=2,
        epsilon=0.05,
        K_student=5,
        K_teacher=80,
        lr=2e-4,
        save_dir=save_dir,
    )

    # Train GradNet OT (Monge-Ampere)
    gradnet_model, gradnet_metrics = train_gradnet_ot(
        steps=500,
        B=256,
        D=2,
        lr=1e-3,
        target_shift=2.0,
        save_dir=save_dir,
    )

    
    print("\n" + "=" * 70)
    print("Training completed!")
    print("=" * 70)
