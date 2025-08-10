#!/usr/bin/env python3
"""
Speed comparison test between original S4 BackboneModel and accelerated FastBackbone
This is the actual comparison the user requested - backbone acceleration performance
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

from src.arch.StateSpaceModel import BackboneModel
from src.arch.fast_backbone import FastBackbone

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

def test_backbone_speed_comparison():
    """Compare speed between original S4 BackboneModel and accelerated FastBackbone"""
    print("🚀 Backbone Speed Comparison: Original S4 vs Accelerated FastBackbone")
    print("=" * 70)
    
    # Test parameters
    batch_size = 32
    seq_length = 96
    input_dim = 1
    num_features = 0  # No features to avoid complexity
    num_runs = 50
    warmup_runs = 10
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Test config: batch_size={batch_size}, seq_length={seq_length}, num_runs={num_runs}")
    print()
    
    # Create test data
    input_data = torch.randn(batch_size, seq_length, input_dim, device=device)
    t_data = torch.randint(0, 100, (batch_size,), device=device)
    features_data = None  # No features for simplicity
    
    print(f"Input shape: {input_data.shape}")
    print(f"Time shape: {t_data.shape}")
    print()
    
    # Common parameters
    backbone_parameters = {
        "input_dim": input_dim,
        "hidden_dim": 128,
        "output_dim": 32,
        "step_emb": 64,
        "num_residual_blocks": 4,
        "num_features": num_features,
    }
    
    results = {}
    
    # Test 1: Original S4 BackboneModel
    print("📊 Testing Original S4 BackboneModel...")
    try:
        s4_backbone = BackboneModel(
            **backbone_parameters,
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
        
        results['s4_backbone'] = {
            'avg_time': s4_avg_time,
            'total_time': s4_total_time,
            'params': s4_params
        }
        
        print(f"✅ S4 BackboneModel completed successfully")
        print(f"   Average forward pass time: {s4_avg_time*1000:.2f} ms")
        print()
        
    except Exception as e:
        print(f"❌ S4 BackboneModel failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Test 2: Accelerated FastBackbone (DWConvGLU)
    print("📊 Testing Accelerated FastBackbone (DWConvGLU)...")
    try:
        fast_backbone = FastBackbone(
            **backbone_parameters,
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
        
        results['fast_backbone'] = {
            'avg_time': fast_avg_time,
            'total_time': fast_total_time,
            'params': fast_params
        }
        
        print(f"✅ FastBackbone completed successfully")
        print(f"   Average forward pass time: {fast_avg_time*1000:.2f} ms")
        print()
        
    except Exception as e:
        print(f"❌ FastBackbone failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Test 3: FastBackbone with TCN (alternative acceleration)
    print("📊 Testing FastBackbone (TCN)...")
    try:
        tcn_backbone = FastBackbone(
            **backbone_parameters,
            residual_block="tcn",
            dropout=0.1,
            init_skip=True,
            kernel_size=5,
            causal=False
        ).to(device)
        
        # Count parameters (should be same as DWConvGLU)
        tcn_params = sum(p.numel() for p in tcn_backbone.parameters())
        print(f"FastBackbone (TCN) parameters: {tcn_params:,}")
        
        tcn_avg_time, tcn_total_time = benchmark_backbone(
            tcn_backbone, input_data, t_data, features_data, num_runs, warmup_runs
        )
        
        results['fast_backbone_tcn'] = {
            'avg_time': tcn_avg_time,
            'total_time': tcn_total_time,
            'params': tcn_params
        }
        
        print(f"✅ FastBackbone (TCN) completed successfully")
        print(f"   Average forward pass time: {tcn_avg_time*1000:.2f} ms")
        print()
        
    except Exception as e:
        print(f"❌ FastBackbone (TCN) failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Results comparison
    if len(results) >= 2:
        print("🏁 BACKBONE SPEED COMPARISON RESULTS:")
        print("=" * 70)
        
        # Create comparison table
        comparison_data = []
        for backbone_name, result in results.items():
            comparison_data.append({
                'Backbone': backbone_name.replace('_', ' ').title(),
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
        if 's4_backbone' in results and 'fast_backbone' in results:
            s4_time = results['s4_backbone']['avg_time']
            fast_time = results['fast_backbone']['avg_time']
            
            if fast_time < s4_time:
                faster_backbone = "FastBackbone"
                speedup = s4_time / fast_time
            else:
                faster_backbone = "S4 BackboneModel"
                speedup = fast_time / s4_time
            
            print(f"🚀 {faster_backbone} is {speedup:.2f}x faster")
            
            # Parameter comparison
            s4_params = results['s4_backbone']['params']
            fast_params = results['fast_backbone']['params']
            param_ratio = max(s4_params, fast_params) / min(s4_params, fast_params)
            print(f"💾 Parameter ratio: {param_ratio:.2f}x")
            
            # Efficiency (time per parameter)
            s4_efficiency = s4_time / s4_params * 1e6  # ms per 1M params
            fast_efficiency = fast_time / fast_params * 1e6
            print(f"⚡ S4 BackboneModel efficiency: {s4_efficiency:.2f} ms/1M params")
            print(f"⚡ FastBackbone efficiency: {fast_efficiency:.2f} ms/1M params")
        
        # TCN vs DWConvGLU comparison
        if 'fast_backbone' in results and 'fast_backbone_tcn' in results:
            dwglu_time = results['fast_backbone']['avg_time']
            tcn_time = results['fast_backbone_tcn']['avg_time']
            
            if dwglu_time < tcn_time:
                faster_variant = "DWConvGLU"
                speedup = tcn_time / dwglu_time
            else:
                faster_variant = "TCN"
                speedup = dwglu_time / tcn_time
            
            print(f"\n📊 FastBackbone Variants:")
            print(f"🚀 {faster_variant} is {speedup:.2f}x faster")
        
        # Summary
        print("\n📊 SUMMARY:")
        print("This test compares the original S4-based BackboneModel with the")
        print("accelerated FastBackbone implementations (DWConvGLU and TCN).")
        print("The FastBackbone should show significant speed improvements due to")
        print("the use of efficient convolutional blocks instead of S4 layers.")
        
        return results
        
    else:
        print("❌ Not enough successful results for comparison")
        return results

if __name__ == "__main__":
    results = test_backbone_speed_comparison()

