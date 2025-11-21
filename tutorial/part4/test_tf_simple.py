#!/usr/bin/env python3
"""
Simple test for TensorFlow DPF implementation
"""

import numpy as np
import tensorflow as tf
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from part4_tf_core import DifferentiableParticleFilter, create_sv_model

def test_simple():
    """Simple test with minimal parameters."""
    print("Testing TensorFlow DPF with minimal parameters...")
    
    # Set seed
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # Create model
    transition_fn, observation_fn = create_sv_model()
    
    # Create DPF
    dpf = DifferentiableParticleFilter(resample_method="soft", alpha=0.1)
    
    # Initialize particles
    N = 8
    particles = tf.random.normal([N, 1], dtype=tf.float32)
    log_weights = tf.fill([N], -tf.math.log(tf.cast(N, tf.float32)))
    
    print(f"Initial particles shape: {particles.shape}")
    print(f"Initial log_weights shape: {log_weights.shape}")
    
    # Single observation
    observation = tf.constant(0.5, dtype=tf.float32)
    print(f"Observation shape: {observation.shape}")
    
    try:
        # Single filter step
        print("Running single filter step...")
        new_particles, new_log_weights = dpf.filter_step(
            particles, log_weights, observation, transition_fn, observation_fn
        )
        
        print(f"New particles shape: {new_particles.shape}")
        print(f"New log_weights shape: {new_log_weights.shape}")
        print("Test passed!")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simple()
