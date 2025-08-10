#!/usr/bin/env python3
"""
Speed comparison test between god_dynamight and exp_dynamight models
Measures training speed for 1-2 epochs with detailed timing breakdowns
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

def create_test_data(batch_size=32, seq_length=96, input_dim=1, num_features=5, num_batches=10):
    """Create synthetic test data"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create synthetic time series data
    data = []
    for _ in range(num_batches):
        # Random time series with some structure
        x = torch.randn(batch_size, seq_length, input_dim, device=device)
        # Add some temporal structure
        t = torch.arange(seq_length, device=device).float().unsqueeze(0).unsqueeze(-1)
        x = x + 0.1 * torch.sin(2 * np.pi * t / 24)  # Daily pattern
        
        # Features
        features = torch.randn(batch_size, seq_length, num_features, device=device)
        
        data.append((x, x, features))  # (x, y, features) format
    
    return data

def create_test_data_god_dynamight(batch_size=32, seq_length=96, input_dim=1, num_features=5, num_batches=10):
    """Create test data in dictionary format for god_dynamight"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data = []
    for _ in range(num_batches):
        # Random time series with some structure
        x = torch.randn(batch_size, seq_length, input_dim, device=device)
        # Add some temporal structure
        t = torch.arange(seq_length, device=device).float().unsqueeze(0).unsqueeze(-1)
        x = x + 0.1 * torch.sin(2 * np.pi * t / 24)  # Daily pattern
        
        # Features
        features = torch.randn(batch_size, seq_length, num_features, device=device)
        
        # Dictionary format for god_dynamight
        batch_dict = {
            'past_target': x,
            'future_target': x,
            'past_feat_dynamic_real': features,
            'future_feat_dynamic_real': features,
        }
        
        data.append(batch_dict)
    
    return data

def create_test_data_exp_dynamight(batch_size=32, seq_length=96, input_dim=1, num_features=5, num_batches=10):
    """Create test data in tuple format for exp_dynamight"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data = []
    context_length = seq_length // 2
    prediction_length = seq_length // 2
    
    for _ in range(num_batches):
        # Random time series with some structure
        x = torch.randn(batch_size, seq_length, input_dim, device=device)
        # Add some temporal structure
        t = torch.arange(seq_length, device=device).float().unsqueeze(0).unsqueeze(-1)
        x = x + 0.1 * torch.sin(2 * np.pi * t / 24)  # Daily pattern
        
        # Split into context and future
        bx = x[:, :context_length, :]  # context
        by = x[:, context_length:, :]  # future
        
        # Features for context and future
        features = torch.randn(batch_size, seq_length, num_features, device=device)
        bxm = features[:, :context_length, :]  # context features
        bym = features[:, context_length:, :]  # future features
        
        # Tuple format for exp_dynamight: (bx, by, bxm, bym)
        data.append((bx, by, bxm, bym))
    
    return data

def benchmark_model_training(model, data, num_epochs=2, warmup_epochs=0, data_format="tuple"):
    """Benchmark model training for specified number of epochs"""
    device = next(model.parameters()).device
    
    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Warmup epochs
    if warmup_epochs > 0:
        print(f"Warming up with {warmup_epochs} epochs...")
        model.train()
        for epoch in range(warmup_epochs):
            for batch_idx, batch in enumerate(data):
                loss = model.training_step(batch, batch_idx)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark epochs
    print(f"Benchmarking {num_epochs} epochs...")
    model.train()
    
    epoch_times = []
    batch_times = []
    losses = []
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        epoch_losses = []
        
        for batch_idx, batch in enumerate(data):
            batch_start = time.time()
            
            loss = model.training_step(batch, batch_idx)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            batch_end = time.time()
            batch_time = batch_end - batch_start
            batch_times.append(batch_time)
            epoch_losses.append(loss.item())
            
            # Print progress
            if batch_idx % 5 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(data)}, Loss: {loss.item():.4f}, Time: {batch_time:.3f}s")
        
        epoch_end = time.time()
        epoch_time = epoch_end - epoch_start
        epoch_times.append(epoch_time)
        losses.extend(epoch_losses)
        
        avg_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch+1} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.4f}")
    
    # Synchronize GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    return {
        'epoch_times': epoch_times,
        'batch_times': batch_times,
        'losses': losses,
        'avg_epoch_time': np.mean(epoch_times),
        'avg_batch_time': np.mean(batch_times),
        'total_time': sum(epoch_times),
        'avg_loss': np.mean(losses)
    }

def test_model_speed_comparison():
    """Compare training speed between god_dynamight and exp_dynamight"""
    print("🚀 Model Speed Comparison: god_dynamight vs exp_dynamight")
    print("=" * 70)
    
    # Test parameters
    batch_size = 32
    seq_length = 96
    input_dim = 1
    num_features = 5
    num_batches = 20  # More batches for better timing
    num_epochs = 2
    warmup_epochs = 1
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Test config: batch_size={batch_size}, seq_length={seq_length}, num_batches={num_batches}")
    print()
    
    # Create test data
    print("📊 Creating test data...")
    god_test_data = create_test_data_god_dynamight(batch_size, seq_length, input_dim, num_features, num_batches)
    exp_test_data = create_test_data_exp_dynamight(batch_size, seq_length, input_dim, num_features, num_batches)
    print(f"Created {len(god_test_data)} batches of data for god_dynamight")
    print(f"Created {len(exp_test_data)} batches of data for exp_dynamight")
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
        
        god_results = benchmark_model_training(god_model, god_test_data, num_epochs, warmup_epochs)
        results['god_dynamight'] = {
            **god_results,
            'params': god_params
        }
        
        print(f"✅ god_dynamight completed successfully")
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
        
        exp_results = benchmark_model_training(exp_model, exp_test_data, num_epochs, warmup_epochs)
        results['exp_dynamight'] = {
            **exp_results,
            'params': exp_params
        }
        
        print(f"✅ exp_dynamight completed successfully")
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
                'Avg Epoch Time (s)': f"{result['avg_epoch_time']:.2f}",
                'Avg Batch Time (s)': f"{result['avg_batch_time']:.3f}",
                'Total Time (s)': f"{result['total_time']:.2f}",
                'Throughput (batches/s)': f"{1/result['avg_batch_time']:.1f}",
                'Avg Loss': f"{result['avg_loss']:.4f}",
            })
        
        # Create DataFrame for nice formatting
        df = pd.DataFrame(comparison_data)
        print(df.to_string(index=False))
        print()
        
        # Speed comparison
        god_time = results['god_dynamight']['avg_epoch_time']
        exp_time = results['exp_dynamight']['avg_epoch_time']
        
        if god_time < exp_time:
            faster_model = "god_dynamight"
            speedup = exp_time / god_time
        else:
            faster_model = "exp_dynamight"
            speedup = god_time / exp_time
        
        print(f"🚀 {faster_model} is {speedup:.2f}x faster per epoch")
        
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
        
        # Detailed timing breakdown
        print("\n📊 DETAILED TIMING BREAKDOWN:")
        print("=" * 50)
        for model_name, result in results.items():
            print(f"\n{model_name.upper()}:")
            print(f"  Epoch times: {[f'{t:.2f}s' for t in result['epoch_times']]}")
            print(f"  Batch time stats: min={min(result['batch_times']):.3f}s, max={max(result['batch_times']):.3f}s")
            print(f"  Loss progression: {result['avg_loss']:.4f} (final avg)")
        
        return results
        
    else:
        print("❌ Not enough successful results for comparison")
        return results

if __name__ == "__main__":
    results = test_model_speed_comparison()
