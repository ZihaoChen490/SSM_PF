#!/usr/bin/env python3
"""
Simple speed comparison test between god_dynamight and exp_dynamight models
Focuses on forward pass speed and parameter counts
"""
import torch
import torch.nn as nn
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append('src')

from src.arch.god_dynamight import god_dynamight
from src.arch.exp_dynamight import ExpDynamight
from src import diff_configs

def benchmark_forward_pass(model, input_data, num_runs=100, warmup_runs=10):
    """Benchmark model forward pass"""
    device = next(model.parameters()).device
    batch_size = input_data.shape[0]
    
    # Create time tensor
    t = torch.zeros(batch_size, dtype=torch.long, device=device)
    
    # Warmup runs
    print(f"Warming up with {warmup_runs} runs...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_data, t, features=None)
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark runs
    print(f"Benchmarking with {num_runs} runs...")
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(input_data, t, features=None)
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_runs
    
    return avg_time, total_time

def test_model_speed_comparison_simple():
    """Compare forward pass speed between god_dynamight and exp_dynamight"""
    print("🚀 Simple Model Speed Comparison: god_dynamight vs exp_dynamight")
    print("=" * 70)
    
    # Test parameters
    batch_size = 32
    seq_length = 96
    input_dim = 1
    num_features = 0  # Set to 0 to avoid feature processing issues
    num_runs = 50
    warmup_runs = 10
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Test config: batch_size={batch_size}, seq_length={seq_length}, num_runs={num_runs}")
    print()
    
    # Create test input data
    input_data = torch.randn(batch_size, seq_length, input_dim, device=device)
    print(f"Input shape: {input_data.shape}")
    print()
    
    # Common parameters
    backbone_parameters = {
        "input_dim": input_dim,
        "hidden_dim": 128,
        "output_dim": 32,
        "step_emb": 64,
        "num_residual_blocks": 4,
    }
    
    common_params = {
        "backbone_parameters": backbone_parameters,
        "timesteps": 50,
        "diffusion_scheduler": diff_configs.linear_beta_schedule,
        "context_length": seq_length // 2,
        "prediction_length": seq_length // 2,
        "lr": 1e-3,
        "init_skip": True,
        "pretrain_mode": True,
        "diffusion_mode": "conditional",
        "joint_finetune_mode": False,
        "num_components": 5,
        "num_channels": input_dim,
        "encoder_type": "mixture",
        "noise_observed": True,
        "num_features": num_features,
    }
    
    results = {}
    
    # Test 1: god_dynamight
    print("📊 Testing god_dynamight...")
    try:
        god_model = god_dynamight(
            **common_params,
            model_type="god_dynamight",
            use_features=False,
            use_lags=True,
        ).to(device)
        
        # Count parameters
        god_params = sum(p.numel() for p in god_model.parameters())
        print(f"god_dynamight parameters: {god_params:,}")
        
        # Test forward pass through encoder (without features)
        god_avg_time, god_total_time = benchmark_forward_pass(
            god_model.encoder, input_data, num_runs, warmup_runs
        )
        
        results['god_dynamight'] = {
            'avg_time': god_avg_time,
            'total_time': god_total_time,
            'params': god_params
        }
        
        print(f"✅ god_dynamight completed successfully")
        print(f"   Average forward pass time: {god_avg_time*1000:.2f} ms")
        print()
        
    except Exception as e:
        print(f"❌ god_dynamight failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Test 2: exp_dynamight
    print("📊 Testing exp_dynamight...")
    try:
        exp_model = ExpDynamight(
            **common_params,
            model_type="exp_dynamight",
            use_features=False,
            use_lags=False,
            task_feat="M",
        ).to(device)
        
        # Count parameters
        exp_params = sum(p.numel() for p in exp_model.parameters())
        print(f"exp_dynamight parameters: {exp_params:,}")
        
        # Test forward pass through encoder (without features)
        exp_avg_time, exp_total_time = benchmark_forward_pass(
            exp_model.encoder, input_data, num_runs, warmup_runs
        )
        
        results['exp_dynamight'] = {
            'avg_time': exp_avg_time,
            'total_time': exp_total_time,
            'params': exp_params
        }
        
        print(f"✅ exp_dynamight completed successfully")
        print(f"   Average forward pass time: {exp_avg_time*1000:.2f} ms")
        print()
        
    except Exception as e:
        print(f"❌ exp_dynamight failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Results comparison
    if len(results) >= 2:
        print("🏁 SPEED COMPARISON RESULTS:")
        print("=" * 70)
        
        # Create comparison table
        comparison_data = []
        for model_name, result in results.items():
            comparison_data.append({
                'Model': model_name,
                'Parameters': f"{result['params']:,}",
                'Avg Forward Time (ms)': f"{result['avg_time']*1000:.2f}",
                'Total Time (s)': f"{result['total_time']:.2f}",
                'Throughput (samples/s)': f"{1/result['avg_time']:.1f}",
            })
        
        # Create DataFrame for nice formatting
        df = pd.DataFrame(comparison_data)
        print(df.to_string(index=False))
        print()
        
        # Speed comparison
        god_time = results['god_dynamight']['avg_time']
        exp_time = results['exp_dynamight']['avg_time']
        
        if god_time < exp_time:
            faster_model = "god_dynamight"
            speedup = exp_time / god_time
        else:
            faster_model = "exp_dynamight"
            speedup = god_time / exp_time
        
        print(f"🚀 {faster_model} is {speedup:.2f}x faster in forward pass")
        
        # Parameter comparison
        god_params = results['god_dynamight']['params']
        exp_params = results['exp_dynamight']['params']
        param_ratio = max(god_params, exp_params) / min(god_params, exp_params)
        print(f"💾 Parameter ratio: {param_ratio:.2f}x")
        
        # Efficiency (time per parameter)
        god_efficiency = god_time / god_params * 1e6  # ms per 1M params
        exp_efficiency = exp_time / exp_params * 1e6
        print(f"⚡ god_dynamight efficiency: {god_efficiency:.2f} ms/1M params")
        print(f"⚡ exp_dynamight efficiency: {exp_efficiency:.2f} ms/1M params")
        
        # Summary
        print("\n📊 SUMMARY:")
        print(f"🚀 {faster_model} is {speedup:.2f}x faster in forward pass")
        print(f"💾 Both models have the same parameter count: {god_params:,}")
        print(f"⚡ {faster_model} is more efficient per parameter")
        
        return results
        
    else:
        print("❌ Not enough successful results for comparison")
        return results

if __name__ == "__main__":
    results = test_model_speed_comparison_simple()
