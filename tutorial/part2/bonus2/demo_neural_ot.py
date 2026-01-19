#!/usr/bin/env python3
"""
Quick demo of Neural-Accelerated OT Resampling.

This script demonstrates the basic usage without full training.
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from neural_ot_resampler import AmortizedOTResampler, teacher_sinkhorn_resample_tf
import time


def demo():
    """Quick demonstration of neural-accelerated OT."""
    print("=" * 70)
    print("Neural-Accelerated OT Resampling Demo")
    print("=" * 70)
    
    # Parameters
    B, N, D = 4, 32, 2
    epsilon = 0.05
    K_student = 5
    K_teacher = 80
    
    # Create model
    model = AmortizedOTResampler(
        D=D,
        ctx_dim=0,
        hidden=64,  # Smaller for demo
        sinkhorn_iters_student=K_student,
        epsilon=epsilon,
    )
    
    # Generate random particles and weights
    tf.random.set_seed(0)
    X = tf.random.normal((B, N, D), dtype=tf.float32)
    logw = tf.random.normal((B, N), dtype=tf.float32) * 2.0
    
    print(f"\nInput: {B} batches, {N} particles, {D}D state space")
    print(f"Student iterations: {K_student}, Teacher iterations: {K_teacher}")
    print()
    
    # Teacher (full Sinkhorn)
    print("Running Teacher (full Sinkhorn)...")
    t0 = time.time()
    X_teacher, P_teacher = teacher_sinkhorn_resample_tf(
        X, logw, epsilon=epsilon, sinkhorn_iters_teacher=K_teacher
    )
    runtime_teacher = time.time() - t0
    print(f"  Runtime: {runtime_teacher*1000:.2f} ms")
    
    # Student (neural warm-start + few iterations)
    print("Running Student (neural warm-start)...")
    t0 = time.time()
    out = model(X, logw, training=False)
    runtime_student = time.time() - t0
    print(f"  Runtime: {runtime_student*1000:.2f} ms")
    
    # Compute error
    error = tf.reduce_mean((out["X_new"] - X_teacher) ** 2).numpy()
    speedup = runtime_teacher / (runtime_student + 1e-8)
    
    print()
    print("=" * 70)
    print("Results")
    print("=" * 70)
    print(f"MSE Error (Student vs Teacher): {error:.6f}")
    print(f"Speedup: {speedup:.2f}x")
    print("=" * 70)
    
    print("\nNote: This is an untrained model (random initialization).")
    print("For better results, train the model first using train_neural_ot.py")


if __name__ == "__main__":
    demo()
