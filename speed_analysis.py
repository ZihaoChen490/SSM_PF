#!/usr/bin/env python3
"""
Comprehensive speed analysis to identify bottlenecks between D-PAD implementations
"""

import torch
import torch.nn as nn
import time
import numpy as np
from tqdm import tqdm
import argparse
import os

# Enable cuDNN optimizations
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.D_PAD_SEBlock import DPAD_SE

def create_etth1_data(batch_size=8, seq_len=336, pred_len=96, num_features=7):
    """Create realistic ETTh1-like data"""
    # Create realistic time series data
    t = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    
    # Add seasonality and trends
    seasonal = torch.sin(2 * np.pi * t / 24) + torch.sin(2 * np.pi * t / 168)
    trend = 0.01 * t
    noise = torch.randn(1, seq_len, 1) * 0.1
    
    base_signal = seasonal + trend + noise
    x = base_signal.expand(batch_size, seq_len, num_features)
    
    # Add feature-specific variations
    for i in range(num_features):
        x = x.clone()
        x[:, :, i] += torch.randn(batch_size, seq_len) * 0.05 * (i + 1)
    
    return x

def benchmark_module(module, x, num_runs=50, warmup_runs=10, name="Module"):
    """Benchmark a specific module with detailed timing"""
    module.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = module(x)
    
    torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = module(x)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / num_runs
    throughput = num_runs / total_time
    
    print(f"{name}: {avg_time*1000:.2f} ms avg, {throughput:.1f} samples/sec")
    
    return avg_time, throughput

def analyze_model_components(model, x, model_name="Model"):
    """Analyze individual components of a model"""
    print(f"\n=== {model_name} Component Analysis ===")
    
    # Get model device
    device = next(model.parameters()).device
    
    # Move input to device
    x = x.to(device)
    
    # Test full forward pass
    print(f"Full {model_name} forward pass:")
    full_time, full_throughput = benchmark_module(model, x, num_runs=20, name=f"Full {model_name}")
    
    # Memory usage
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        _ = model(x)
    
    memory_usage = torch.cuda.max_memory_allocated() / 1024**2  # MB
    print(f"Peak memory usage: {memory_usage:.1f} MB")
    
    return full_time, full_throughput, memory_usage

def compare_implementations():
    """Compare our implementation with the original D-PAD"""
    
    # ETTh1 parameters
    B, N, T, P = 8, 7, 336, 96
    hidden, levels, K = 512, 3, 6
    
    print("D-PAD Speed Analysis")
    print("="*60)
    print(f"Parameters: B={B}, N={N}, T={T}, P={P}")
    print(f"Hidden={hidden}, Levels={levels}, K_IMF={K}")
    print("-"*60)
    
    # Create test data
    x = create_etth1_data(B, T, P, N)
    print(f"Input shape: {x.shape}")
    
    # Our implementation
    print("\n1. Our D-PAD Implementation:")
    try:
        our_model = DPADIMFTree(
            output_len=P, 
            input_len=T, 
            input_dim=N, 
            enc_hidden=hidden, 
            dec_hidden=hidden, 
            num_levels=levels, 
            dropout=0.1, 
            K_IMP=K, 
            RIN=0
        ).cuda()
        
        # Test forward pass
        with torch.no_grad():
            test_output = our_model(x.cuda())
            print(f"Output shape: {test_output.shape}")
        
        our_time, our_throughput, our_memory = analyze_model_components(our_model, x.cuda(), "Our D-PAD")
        
    except Exception as e:
        print(f"Error with our implementation: {e}")
        our_time = our_throughput = our_memory = None
    
    # Original D-PAD implementation
    print("\n2. Original D-PAD Implementation:")
    try:
        their_model = DPAD_SE(
            output_len=P, 
            input_len=T, 
            input_dim=N, 
            enc_hidden=hidden, 
            dec_hidden=hidden, 
            num_levels=levels, 
            dropout=0.1, 
            K_IMP=K, 
            RIN=0
        ).cuda()
        
        # Test forward pass
        with torch.no_grad():
            test_output = their_model(x.cuda())
            print(f"Output shape: {test_output.shape}")
        
        their_time, their_throughput, their_memory = analyze_model_components(their_model, x.cuda(), "Original D-PAD")
        
    except Exception as e:
        print(f"Error with original implementation: {e}")
        their_time = their_throughput = their_memory = None
    
    # Comparison
    if our_time and their_time:
        print("\n3. Performance Comparison:")
        speedup = their_time / our_time
        print(f"Our implementation is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than original")
        
        if speedup > 1.2:
            print("✅ Our optimizations are working well!")
        elif speedup < 0.8:
            print("❌ Our implementation is slower - need more optimizations")
        else:
            print("✅ Performance is comparable")
        
        # Memory comparison
        if our_memory and their_memory:
            memory_ratio = their_memory / our_memory
            print(f"Memory usage ratio: {memory_ratio:.2f}x")
    
    return our_time, their_time, our_memory, their_memory

def profile_training_speed():
    """Profile training speed for both implementations"""
    print("\n" + "="*60)
    print("Training Speed Profile")
    print("="*60)
    
    # ETTh1 parameters
    B, N, T, P = 8, 7, 336, 96
    hidden, levels, K = 512, 3, 6
    
    # Create test data
    x = create_etth1_data(B, T, P, N).cuda()
    y = torch.randn(B, P, N).cuda()  # Target
    
    # Loss function
    criterion = nn.MSELoss()
    
    # Our implementation training profile
    print("\n1. Our D-PAD Training Profile:")
    try:
        our_model = DPADIMFTree(
            output_len=P, input_len=T, input_dim=N, 
            enc_hidden=hidden, dec_hidden=hidden, 
            num_levels=levels, dropout=0.1, K_IMP=K, RIN=0
        ).cuda()
        
        optimizer = torch.optim.Adam(our_model.parameters(), lr=1e-4)
        
        # Warmup
        for _ in range(5):
            optimizer.zero_grad()
            pred = our_model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        
        # Benchmark training
        start_time = time.time()
        for epoch in range(10):
            optimizer.zero_grad()
            pred = our_model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        our_training_time = end_time - start_time
        print(f"Our training time (10 epochs): {our_training_time:.2f}s")
        print(f"Average per epoch: {our_training_time/10:.3f}s")
        
    except Exception as e:
        print(f"Error with our training: {e}")
        our_training_time = None
    
    # Original implementation training profile
    print("\n2. Original D-PAD Training Profile:")
    try:
        their_model = DPAD_SE(
            output_len=P, input_len=T, input_dim=N, 
            enc_hidden=hidden, dec_hidden=hidden, 
            num_levels=levels, dropout=0.1, K_IMP=K, RIN=0
        ).cuda()
        
        optimizer = torch.optim.Adam(their_model.parameters(), lr=1e-4)
        
        # Warmup
        for _ in range(5):
            optimizer.zero_grad()
            pred = their_model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        
        # Benchmark training
        start_time = time.time()
        for epoch in range(10):
            optimizer.zero_grad()
            pred = their_model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        their_training_time = end_time - start_time
        print(f"Original training time (10 epochs): {their_training_time:.2f}s")
        print(f"Average per epoch: {their_training_time/10:.3f}s")
        
    except Exception as e:
        print(f"Error with original training: {e}")
        their_training_time = None
    
    # Training speed comparison
    if our_training_time and their_training_time:
        training_speedup = their_training_time / our_training_time
        print(f"\nTraining speed ratio: {training_speedup:.2f}x")
        
        if training_speedup > 1.2:
            print("✅ Our training is faster!")
        elif training_speedup < 0.8:
            print("❌ Our training is slower")
        else:
            print("✅ Training speed is comparable")

def main():
    parser = argparse.ArgumentParser(description='D-PAD Speed Analysis')
    parser.add_argument('--training', action='store_true', help='Profile training speed')
    args = parser.parse_args()
    
    # Inference speed comparison
    our_time, their_time, our_memory, their_memory = compare_implementations()
    
    # Training speed comparison if requested
    if args.training:
        profile_training_speed()
    
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    if our_time and their_time:
        speedup = their_time / our_time
        print(f"Inference speedup: {speedup:.2f}x")
    
    if our_memory and their_memory:
        memory_ratio = their_memory / our_memory
        print(f"Memory ratio: {memory_ratio:.2f}x")

if __name__ == '__main__':
    main()
