#!/usr/bin/env python3
"""
Benchmark script to compare our optimized D-PAD implementation with the original D-PAD
"""

import torch
import torch.nn as nn
import time
import numpy as np
from tqdm import tqdm
import argparse

# Enable cuDNN optimizations
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

from src.arch.dpad_imf_tree import DPADIMFTree

def benchmark_model(model, x, num_runs=50, warmup_runs=10):
    """Benchmark a model with proper warmup and timing"""
    model.eval()
    
    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(x)
    
    # Synchronize before timing
    torch.cuda.synchronize()
    
    # Actual benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(x)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / num_runs
    throughput = num_runs / total_time
    
    return {
        'total_time': total_time,
        'avg_time': avg_time,
        'throughput': throughput,
        'num_runs': num_runs
    }

def create_etth1_like_data(batch_size=8, seq_len=336, pred_len=96, num_features=7):
    """Create synthetic data similar to ETTh1"""
    # Create realistic time series data
    t = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
    
    # Add some seasonality and trends
    seasonal = torch.sin(2 * np.pi * t / 24) + torch.sin(2 * np.pi * t / 168)  # Daily + weekly
    trend = 0.01 * t
    noise = torch.randn(1, seq_len, 1) * 0.1
    
    base_signal = seasonal + trend + noise
    
    # Expand to multiple features and batches
    x = base_signal.expand(batch_size, seq_len, num_features)
    
    # Add some feature-specific variations
    for i in range(num_features):
        x[:, :, i] += torch.randn(batch_size, seq_len) * 0.05 * (i + 1)
    
    return x

def benchmark_dpad_implementations():
    """Compare our D-PAD implementation with original D-PAD"""
    
    # ETTh1-like parameters
    B, N, T, P = 8, 7, 336, 96
    hidden, levels, K = 512, 3, 6
    
    print(f"Benchmarking D-PAD implementations:")
    print(f"Batch size: {B}, Features: {N}, Context: {T}, Prediction: {P}")
    print(f"Hidden: {hidden}, Levels: {levels}, K_IMF: {K}")
    print("-" * 60)
    
    # Create test data
    x = create_etth1_like_data(B, T, P, N).cuda()
    print(f"Input shape: {x.shape}")
    
    # Our optimized D-PAD implementation
    print("\n1. Our Optimized D-PAD Implementation:")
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
        ).cuda().eval()
        
        # Test forward pass works
        with torch.no_grad():
            test_output = our_model(x)
            print(f"Output shape: {test_output.shape}")
        
        # Benchmark
        our_results = benchmark_model(our_model, x, num_runs=100)
        print(f"Average time: {our_results['avg_time']*1000:.2f} ms")
        print(f"Throughput: {our_results['throughput']:.1f} samples/sec")
        
    except Exception as e:
        print(f"Error with our implementation: {e}")
        our_results = None
    
    # Original D-PAD implementation (if available)
    print("\n2. Original D-PAD Implementation:")
    try:
        # Try to import original D-PAD
        from src.arch.layers.D_PAD import DPAD_SE  # Adjust import path as needed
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
        ).cuda().eval()
        
        # Test forward pass works
        with torch.no_grad():
            test_output = their_model(x)
            print(f"Output shape: {test_output.shape}")
        
        # Benchmark
        their_results = benchmark_model(their_model, x, num_runs=100)
        print(f"Average time: {their_results['avg_time']*1000:.2f} ms")
        print(f"Throughput: {their_results['throughput']:.1f} samples/sec")
        
    except ImportError:
        print("Original D-PAD implementation not found")
        their_results = None
    except Exception as e:
        print(f"Error with original implementation: {e}")
        their_results = None
    
    # Comparison
    if our_results and their_results:
        print("\n3. Performance Comparison:")
        speedup = their_results['avg_time'] / our_results['avg_time']
        print(f"Our implementation is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than original")
        
        if speedup > 1.2:
            print("✅ Our optimizations are working well!")
        elif speedup < 0.8:
            print("❌ Our implementation is slower - need more optimizations")
        else:
            print("✅ Performance is comparable")
    
    # Memory usage comparison
    print("\n4. Memory Usage:")
    if our_results:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        with torch.no_grad():
            _ = our_model(x)
        
        our_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
        print(f"Our implementation: {our_memory:.1f} MB peak memory")
    
    if their_results:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        with torch.no_grad():
            _ = their_model(x)
        
        their_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
        print(f"Original implementation: {their_memory:.1f} MB peak memory")

def benchmark_different_configs():
    """Benchmark different configurations"""
    print("\n" + "="*60)
    print("Benchmarking Different Configurations")
    print("="*60)
    
    configs = [
        {"name": "Small", "B": 4, "N": 7, "T": 336, "P": 96, "hidden": 256, "levels": 2, "K": 4},
        {"name": "Medium", "B": 8, "N": 7, "T": 336, "P": 96, "hidden": 512, "levels": 3, "K": 6},
        {"name": "Large", "B": 16, "N": 7, "T": 336, "P": 96, "hidden": 1024, "levels": 4, "K": 8},
    ]
    
    for config in configs:
        print(f"\n{config['name']} Configuration:")
        print(f"B={config['B']}, N={config['N']}, T={config['T']}, P={config['P']}")
        print(f"Hidden={config['hidden']}, Levels={config['levels']}, K={config['K']}")
        
        # Create data and model
        x = create_etth1_like_data(config['B'], config['T'], config['P'], config['N']).cuda()
        
        model = DPADIMFTree(
            output_len=config['P'],
            input_len=config['T'],
            input_dim=config['N'],
            enc_hidden=config['hidden'],
            dec_hidden=config['hidden'],
            num_levels=config['levels'],
            dropout=0.1,
            K_IMP=config['K'],
            RIN=0
        ).cuda().eval()
        
        # Benchmark
        results = benchmark_model(model, x, num_runs=50)
        print(f"Average time: {results['avg_time']*1000:.2f} ms")
        print(f"Throughput: {results['throughput']:.1f} samples/sec")

def main():
    parser = argparse.ArgumentParser(description='Benchmark D-PAD implementations')
    parser.add_argument('--configs', action='store_true', help='Benchmark different configurations')
    args = parser.parse_args()
    
    print("D-PAD Performance Benchmark")
    print("="*60)
    
    # Main benchmark
    benchmark_dpad_implementations()
    
    # Additional configs if requested
    if args.configs:
        benchmark_different_configs()

if __name__ == '__main__':
    main()


