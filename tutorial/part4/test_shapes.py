#!/usr/bin/env python3
"""
Test tensor shapes in TensorFlow
"""

import tensorflow as tf
import numpy as np

def test_shapes():
    """Test tensor shapes."""
    print("Testing tensor shapes...")
    
    # Create test data
    N = 8
    d = 1
    particles = tf.random.normal([N, d], dtype=tf.float32)
    soft_weights = tf.ones([N], dtype=tf.float32) / N
    
    print(f"particles shape: {particles.shape}")
    print(f"soft_weights shape: {soft_weights.shape}")
    
    # Test matmul
    weighted_mean = tf.matmul(tf.expand_dims(soft_weights, 0), particles)
    print(f"weighted_mean shape: {weighted_mean.shape}")
    
    # Test tile
    resampled = tf.tile(weighted_mean, [N, 1])
    print(f"resampled shape: {resampled.shape}")
    
    # Test repeat
    resampled2 = tf.repeat(weighted_mean, N, axis=0)
    print(f"resampled2 shape: {resampled2.shape}")

if __name__ == "__main__":
    test_shapes()
