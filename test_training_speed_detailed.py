#!/usr/bin/env python3
"""
Detailed training speed test to identify bottlenecks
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
from src.arch.D_PAD_SEBlock import DPAD_SE

def create_realistic_batch(batch_size=512, seq_len=336, pred_len=96, num_features=7):
    """Create realistic batch data similar to ETTh1 training"""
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
    
    # Create target
    y = torch.randn(batch_size, pred_len, num_features)
    
    return x, y

def test_training_speed_detailed():
    """Test training speed with realistic ETTh1 parameters"""
    
    # ETTh1-like parameters (from the shell script)
    B, N, T, P = 512, 7, 336, 96  # Large batch size like in script
    hidden, levels, K = 336, 2, 6  # Parameters from script
    
    print("Detailed Training Speed Test")
    print("="*60)
    print(f"Parameters: B={B}, N={N}, T={T}, P={P}")
    print(f"Hidden={hidden}, Levels={levels}, K_IMF={K}")
    print("-"*60)
    
    # Create realistic data
    x, y = create_realistic_batch(B, T, P, N)
    print(f"Input shape: {x.shape}, Target shape: {y.shape}")
    
    # Loss function
    criterion = nn.MSELoss()
    
    # Test our implementation
    print("\n1. Our D-PAD Implementation:")
    try:
        our_model = DPADIMFTree(
            output_len=P, 
            input_len=T, 
            input_dim=N, 
            enc_hidden=hidden, 
            dec_hidden=hidden, 
            num_levels=levels, 
            dropout=0.5, 
            K_IMP=K, 
            RIN=0
        ).cuda()
        
        optimizer = torch.optim.Adam(our_model.parameters(), lr=1e-4)
        
        # Warmup
        print("Warming up our model...")
        for _ in range(3):
            optimizer.zero_grad()
            pred = our_model(x.cuda())
            loss = criterion(pred, y.cuda())
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        
        # Benchmark training
        print("Benchmarking our model training...")
        start_time = time.time()
        for epoch in range(5):
            optimizer.zero_grad()
            pred = our_model(x.cuda())
            loss = criterion(pred, y.cuda())
            loss.backward()
            optimizer.step()
            
            if epoch % 2 == 0:
                print(f"  Epoch {epoch+1}: Loss = {loss.item():.6f}")
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        our_training_time = end_time - start_time
        print(f"Our training time (5 epochs): {our_training_time:.2f}s")
        print(f"Average per epoch: {our_training_time/5:.3f}s")
        
        # Memory usage
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        with torch.no_grad():
            _ = our_model(x.cuda())
        
        our_memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Our peak memory: {our_memory:.1f} MB")
        
    except Exception as e:
        print(f"Error with our implementation: {e}")
        import traceback
        traceback.print_exc()
        our_training_time = our_memory = None
    
    # Test original implementation
    print("\n2. Original D-PAD Implementation:")
    try:
        their_model = DPAD_SE(
            output_len=P, 
            input_len=T, 
            input_dim=N, 
            enc_hidden=hidden, 
            dec_hidden=hidden, 
            num_levels=levels, 
            dropout=0.5, 
            K_IMP=K, 
            RIN=0
        ).cuda()
        
        optimizer = torch.optim.Adam(their_model.parameters(), lr=1e-4)
        
        # Warmup
        print("Warming up original model...")
        for _ in range(3):
            optimizer.zero_grad()
            pred = their_model(x.cuda())
            loss = criterion(pred, y.cuda())
            loss.backward()
            optimizer.step()
        
        torch.cuda.synchronize()
        
        # Benchmark training
        print("Benchmarking original model training...")
        start_time = time.time()
        for epoch in range(5):
            optimizer.zero_grad()
            pred = their_model(x.cuda())
            loss = criterion(pred, y.cuda())
            loss.backward()
            optimizer.step()
            
            if epoch % 2 == 0:
                print(f"  Epoch {epoch+1}: Loss = {loss.item():.6f}")
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        their_training_time = end_time - start_time
        print(f"Original training time (5 epochs): {their_training_time:.2f}s")
        print(f"Average per epoch: {their_training_time/5:.3f}s")
        
        # Memory usage
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        with torch.no_grad():
            _ = their_model(x.cuda())
        
        their_memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Original peak memory: {their_memory:.1f} MB")
        
    except Exception as e:
        print(f"Error with original implementation: {e}")
        import traceback
        traceback.print_exc()
        their_training_time = their_memory = None
    
    # Comparison
    print("\n3. Performance Comparison:")
    if our_training_time and their_training_time:
        speedup = their_training_time / our_training_time
        print(f"Training speed ratio: {speedup:.2f}x")
        
        if speedup > 1.2:
            print("✅ Our training is faster!")
        elif speedup < 0.8:
            print("❌ Our training is slower")
        else:
            print("✅ Training speed is comparable")
        
        # Memory comparison
        if our_memory and their_memory:
            memory_ratio = their_memory / our_memory
            print(f"Memory usage ratio: {memory_ratio:.2f}x")
    
    # Model parameter count comparison
    print("\n4. Model Complexity:")
    if 'our_model' in locals():
        our_params = sum(p.numel() for p in our_model.parameters())
        print(f"Our model parameters: {our_params:,}")
    
    if 'their_model' in locals():
        their_params = sum(p.numel() for p in their_model.parameters())
        print(f"Original model parameters: {their_params:,}")
        
        if 'our_params' in locals():
            param_ratio = their_params / our_params
            print(f"Parameter ratio: {param_ratio:.2f}x")

def test_with_smaller_batch():
    """Test with smaller batch size to isolate the issue"""
    print("\n" + "="*60)
    print("Testing with Smaller Batch Size (B=32)")
    print("="*60)
    
    # Smaller batch size
    B, N, T, P = 32, 7, 336, 96
    hidden, levels, K = 336, 2, 6
    
    x, y = create_realistic_batch(B, T, P, N)
    
    # Test both implementations with smaller batch
    for model_name, model_class in [("Our D-PAD", DPADIMFTree), ("Original D-PAD", DPAD_SE)]:
        print(f"\n{model_name} with B={B}:")
        try:
            model = model_class(
                output_len=P, input_len=T, input_dim=N, 
                enc_hidden=hidden, dec_hidden=hidden, 
                num_levels=levels, dropout=0.5, K_IMP=K, RIN=0
            ).cuda()
            
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            criterion = nn.MSELoss()
            
            # Warmup
            for _ in range(2):
                optimizer.zero_grad()
                pred = model(x.cuda())
                loss = criterion(pred, y.cuda())
                loss.backward()
                optimizer.step()
            
            torch.cuda.synchronize()
            
            # Benchmark
            start_time = time.time()
            for epoch in range(3):
                optimizer.zero_grad()
                pred = model(x.cuda())
                loss = criterion(pred, y.cuda())
                loss.backward()
                optimizer.step()
            
            torch.cuda.synchronize()
            end_time = time.time()
            
            training_time = end_time - start_time
            print(f"  Training time (3 epochs): {training_time:.2f}s")
            print(f"  Average per epoch: {training_time/3:.3f}s")
            
        except Exception as e:
            print(f"  Error: {e}")

def main():
    # Test with realistic parameters
    test_training_speed_detailed()
    
    # Test with smaller batch size
    test_with_smaller_batch()

if __name__ == '__main__':
    main()


