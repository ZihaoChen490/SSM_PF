#!/usr/bin/env python3
"""
Quick test script for Bonus 1 (reduced iterations for fast testing).
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

SCRIPT_DIR = Path(__file__).resolve().parent
PART2_DPF_DIR = SCRIPT_DIR.parent / "2_differentiable_pf"
sys.path.insert(0, str(PART2_DPF_DIR))

from bonus1_main import (
    generate_data, pfpf_edh_loglik, pmmh_run,
    run_nuts_ot_dpf, compare_methods
)

def quick_test():
    """Quick test with minimal iterations."""
    print("=" * 70)
    print("Quick Test: Bonus Question 1")
    print("=" * 70)
    
    # Generate data
    T = 50  # Shorter for testing
    true_sigma_v = 10.0
    true_sigma_w = 1.0
    
    print(f"Generating data: T={T}, sigma_v={true_sigma_v}, sigma_w={true_sigma_w}")
    x_true, y = generate_data(T, sigma_v=true_sigma_v, sigma_w=true_sigma_w, seed=0)
    y_tf = tf.constant(y, dtype=tf.float32)
    
    # Test PF-PF(EDH) loglik
    print("\nTesting PF-PF(EDH) loglik...")
    sigma_v = tf.constant(10.0, dtype=tf.float32)
    sigma_w = tf.constant(1.0, dtype=tf.float32)
    loglik = pfpf_edh_loglik(y_tf, sigma_v, sigma_w, N=500, seed=0)
    print(f"  Log-likelihood: {loglik.numpy():.2f}")
    
    # Test PMMH (very short chain)
    print("\nTesting PMMH (short chain)...")
    samples, acc, runtime = pmmh_run(y_tf, n_iters=50, N_particles=500, seed=0)
    print(f"  Acceptance: {acc:.3f}")
    print(f"  Runtime: {runtime:.2f} s")
    print(f"  Mean (sigma_v, sigma_w): ({np.mean(samples[:, 0]):.2f}, {np.mean(samples[:, 1]):.2f})")
    
    # Test HMC/NUTS (very short chain)
    print("\nTesting HMC/NUTS (short chain)...")
    sigmas, acc, ess, runtime = run_nuts_ot_dpf(
        y_tf, num_results=50, num_burnin=25, N_particles=128, 
        epsilon_ot=0.5, sinkhorn_iters=20, seed=1
    )
    print(f"  Acceptance: {acc:.3f}")
    print(f"  Runtime: {runtime:.2f} s")
    print(f"  Mean (sigma_v, sigma_w): ({np.mean(sigmas[:, 0]):.2f}, {np.mean(sigmas[:, 1]):.2f})")
    
    print("\n" + "=" * 70)
    print("Quick test completed!")
    print("=" * 70)


if __name__ == "__main__":
    quick_test()
