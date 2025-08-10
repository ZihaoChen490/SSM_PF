#!/usr/bin/env python3
"""
Proper speed comparison test between FastBackbone and S4 BackboneModel
Handles dimension differences correctly
"""
import torch
import torch.nn as nn
import time
import numpy as np
from src.arch.fast_backbone import FastBackbone
from src.arch.StateSpaceModel import BackboneModel

def benchmark_backbone(backbone, input_data, t_data, features_data, num_runs=50, warmup_runs=10):
    """Benchmark a backbone model"""
    device = next(backbone.parameters()).device
    
    # Warmup runs
    print(f"Warming up with {warmup_runs} runs...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = backbone(input_data, t_data, features_data)
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark runs
    print(f"Benchmarking with {num_runs} runs...")
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = backbone(input_data, t_data, features_data)
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_runs
    
    return avg_time, total_time

def test_speed_comparison():
    """Compare speed between FastBackbone and BackboneModel"""
    print("🚀 Speed Comparison Test: FastBackbone vs S4 BackboneModel")
    print("=" * 60)
    
    # Test parameters - using realistic dimensions that work for both models
    batch_size = 32
    seq_length = 96
    input_dim = 5
    hidden_dim = 128
    output_dim = 5  # Match input_dim for S4 compatibility
    step_emb = 64
    num_residual_blocks = 4
    num_features = 5
    num_runs = 50
    warmup_runs = 10
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test data
    input_data = torch.randn(batch_size, seq_length, input_dim, device=device)
    t_data = torch.randint(0, 100, (batch_size,), device=device)
    features_data = torch.randn(batch_size, seq_length, num_features, device=device)
    
    print(f"Input shape: {input_data.shape}")
    print(f"Time shape: {t_data.shape}")
    print(f"Features shape: {features_data.shape}")
    print()
    
    results = {}
    
    # Test 1: FastBackbone with DWConvGLU
    print("📊 Testing FastBackbone (DWConvGLU)...")
    fast_backbone = FastBackbone(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_residual_blocks,
        num_features=num_features,
        residual_block="dwglu",
        dropout=0.1,
        init_skip=True,
        kernel_size=5,
        causal=False
    ).to(device)
    
    # Count parameters
    fast_params = sum(p.numel() for p in fast_backbone.parameters())
    print(f"FastBackbone parameters: {fast_params:,}")
    
    fast_avg_time, fast_total_time = benchmark_backbone(
        fast_backbone, input_data, t_data, features_data, num_runs, warmup_runs
    )
    
    results['fast_dwglu'] = {
        'avg_time': fast_avg_time,
        'total_time': fast_total_time,
        'params': fast_params
    }
    
    print(f"FastBackbone average time: {fast_avg_time*1000:.2f} ms")
    print(f"FastBackbone total time: {fast_total_time:.2f} s")
    print()
    
    # Test 2: FastBackbone with TCN
    print("📊 Testing FastBackbone (TCN)...")
    fast_tcn_backbone = FastBackbone(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_residual_blocks,
        num_features=num_features,
        residual_block="tcn",
        dropout=0.1,
        init_skip=True,
        kernel_size=5,
        causal=False
    ).to(device)
    
    tcn_avg_time, tcn_total_time = benchmark_backbone(
        fast_tcn_backbone, input_data, t_data, features_data, num_runs, warmup_runs
    )
    
    results['fast_tcn'] = {
        'avg_time': tcn_avg_time,
        'total_time': tcn_total_time,
        'params': fast_params  # Same architecture, different blocks
    }
    
    print(f"FastBackbone (TCN) average time: {tcn_avg_time*1000:.2f} ms")
    print(f"FastBackbone (TCN) total time: {tcn_total_time:.2f} s")
    print()
    
    # Test 3: Original S4 BackboneModel
    print("📊 Testing Original S4 BackboneModel...")
    try:
        # Create S4 backbone with same parameters
        s4_backbone = BackboneModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            step_emb=step_emb,
            num_residual_blocks=num_residual_blocks,
            num_features=num_features,
            residual_block="s4",
            dropout=0.1,
            init_skip=True
        ).to(device)
        
        # Count parameters
        s4_params = sum(p.numel() for p in s4_backbone.parameters())
        print(f"S4 BackboneModel parameters: {s4_params:,}")
        
        s4_avg_time, s4_total_time = benchmark_backbone(
            s4_backbone, input_data, t_data, features_data, num_runs, warmup_runs
        )
        
        results['s4'] = {
            'avg_time': s4_avg_time,
            'total_time': s4_total_time,
            'params': s4_params
        }
        
        print(f"S4 BackboneModel average time: {s4_avg_time*1000:.2f} ms")
        print(f"S4 BackboneModel total time: {s4_total_time:.2f} s")
        print()
        
        # Speed comparison table
        print("🏁 SPEED COMPARISON RESULTS:")
        print("=" * 60)
        print(f"{'Model':<25} {'Time (ms)':<12} {'Speedup':<10} {'Params':<12} {'Throughput':<12}")
        print("-" * 60)
        
        # Calculate speedups relative to S4
        s4_time = s4_avg_time
        fast_dwglu_speedup = s4_time / fast_avg_time
        fast_tcn_speedup = s4_time / tcn_avg_time
        
        print(f"{'S4 BackboneModel':<25} {s4_avg_time*1000:<12.2f} {'1.00x':<10} {s4_params:<12,} {1/s4_avg_time:<12.1f}")
        print(f"{'FastBackbone (DWConvGLU)':<25} {fast_avg_time*1000:<12.2f} {fast_dwglu_speedup:<10.2f} {fast_params:<12,} {1/fast_avg_time:<12.1f}")
        print(f"{'FastBackbone (TCN)':<25} {tcn_avg_time*1000:<12.2f} {fast_tcn_speedup:<10.2f} {fast_params:<12,} {1/tcn_avg_time:<12.1f}")
        print()
        
        # Memory comparison
        print("💾 MEMORY COMPARISON:")
        print(f"FastBackbone parameters: {fast_params:,}")
        print(f"S4 BackboneModel parameters: {s4_params:,}")
        param_ratio = s4_params / fast_params
        print(f"Parameter ratio: {param_ratio:.2f}x")
        
        # Summary
        print("\n📊 SUMMARY:")
        print(f"🚀 FastBackbone (DWConvGLU) is {fast_dwglu_speedup:.2f}x faster than S4")
        print(f"🚀 FastBackbone (TCN) is {fast_tcn_speedup:.2f}x faster than S4")
        print(f"💾 FastBackbone uses {param_ratio:.2f}x fewer parameters")
        
        return results
        
    except Exception as e:
        print(f"❌ S4 BackboneModel test failed: {e}")
        print("This might be due to missing dependencies or implementation issues")
        print()
        print("🏁 SPEED COMPARISON RESULTS (FastBackbone variants only):")
        print("=" * 50)
        print(f"FastBackbone (DWConvGLU): {fast_avg_time*1000:.2f} ms")
        print(f"FastBackbone (TCN):       {tcn_avg_time*1000:.2f} ms")
        print()
        speedup = tcn_avg_time / fast_avg_time
        print(f"🚀 DWConvGLU vs TCN: {speedup:.2f}x faster")
        
        # Throughput comparison
        print("\n📈 THROUGHPUT COMPARISON:")
        print(f"FastBackbone (DWConvGLU): {1/fast_avg_time:.1f} samples/sec")
        print(f"FastBackbone (TCN):       {1/tcn_avg_time:.1f} samples/sec")
        
        return results

if __name__ == "__main__":
    test_speed_comparison()




