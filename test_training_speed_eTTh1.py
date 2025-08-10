#!/usr/bin/env python3
"""
Real Training Speed Comparison on eTTh1 Dataset
Comparing S4 BackboneModel vs FastBackbone for 5 epochs
"""
import torch
import torch.nn as nn
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
from datetime import datetime

# Add src to path
sys.path.append('src')

from src.arch.StateSpaceModel import BackboneModel
from src.arch.fast_backbone import FastBackbone
from src.data.data_factory import data_dict
from src.data.data_loader import Dataset_ETT_hour
from src import diff_configs

def create_model_with_backbone(backbone_type, model_params):
    """Create a model with specified backbone type"""
    if backbone_type == "s4":
        backbone = BackboneModel(
            **model_params,
            residual_block="s4",
            dropout=0.1,
            init_skip=True
        )
    elif backbone_type == "fast_dwglu":
        backbone = FastBackbone(
            **model_params,
            residual_block="dwglu",
            dropout=0.1,
            init_skip=True,
            kernel_size=5,
            causal=False
        )
    elif backbone_type == "fast_tcn":
        backbone = FastBackbone(
            **model_params,
            residual_block="tcn",
            dropout=0.1,
            init_skip=True,
            kernel_size=5,
            causal=False
        )
    else:
        raise ValueError(f"Unknown backbone type: {backbone_type}")
    
    return backbone

def train_model_for_epochs(model, train_loader, num_epochs, device, model_name):
    """Train a model for specified number of epochs and measure time"""
    model.train()
    model.to(device)
    
    # Simple optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Loss function
    criterion = nn.MSELoss()
    
    print(f"🚀 Training {model_name} for {num_epochs} epochs...")
    print(f"   Device: {device}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    total_start_time = time.time()
    epoch_times = []
    
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        epoch_loss = 0.0
        num_batches = 0
        
        print(f"   Epoch {epoch+1}/{num_epochs}...")
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device - eTTh1 dataset returns (batch_x, batch_y, batch_x_mark, batch_y_mark)
            batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            input_data = batch_x.to(device)
            target_data = batch_y.to(device)
            time_data = torch.randint(0, 100, (input_data.shape[0],), device=device)
            features_data = None
            
            # Forward pass
            optimizer.zero_grad()
            output = model(input_data, time_data, features_data)
            
            # Calculate loss (simplified - just use output directly)
            if isinstance(output, tuple):
                output = output[0]  # Take first element if tuple
            
            # Ensure output and target have compatible shapes
            if output.shape != target_data.shape:
                # Reshape or slice to match
                if len(output.shape) == 3 and len(target_data.shape) == 3:
                    min_len = min(output.shape[1], target_data.shape[1])
                    output = output[:, :min_len, :]
                    target_data = target_data[:, :min_len, :]
            
            loss = criterion(output, target_data)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                print(f"     Batch {batch_idx}: Loss = {loss.item():.4f}")
        
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        epoch_times.append(epoch_time)
        
        avg_loss = epoch_loss / num_batches
        print(f"   Epoch {epoch+1} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.4f}")
        print()
    
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    
    print(f"✅ {model_name} training completed!")
    print(f"   Total training time: {total_time:.2f}s")
    print(f"   Average epoch time: {np.mean(epoch_times):.2f}s")
    print(f"   Epoch times: {[f'{t:.2f}s' for t in epoch_times]}")
    print()
    
    return {
        'total_time': total_time,
        'avg_epoch_time': np.mean(epoch_times),
        'epoch_times': epoch_times,
        'parameters': sum(p.numel() for p in model.parameters())
    }

def test_training_speed_eTTh1():
    """Compare training speed on eTTh1 dataset for 5 epochs"""
    print("🏁 REAL TRAINING SPEED COMPARISON ON ETTH1 DATASET")
    print("=" * 70)
    print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Configuration
    num_epochs = 5
    batch_size = 32
    seq_length = 96
    prediction_length = 24
    input_dim = 1
    num_features = 0
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Configuration: {num_epochs} epochs, batch_size={batch_size}, seq_length={seq_length}")
    print()
    
    # Create eTTh1 dataset
    print("📊 Loading eTTh1 dataset...")
    try:
        # Create a simple args object for dataset creation
        class Args:
            def __init__(self):
                self.data = type('obj', (object,), {
                    'root_path': './temp/datasets/ETTh1',
                    'data_path': 'ETTh1.csv',
                    'dataset': 'ETTh1',
                    'features': 'S',
                    'target': 'OT',
                    'freq': 'h',
                    'context_length': seq_length,
                    'prediction_length': prediction_length,
                    'label_length': prediction_length,
                    'embed': 'timeF',
                    'setup': 'forecasting'
                })()
                self.train = type('obj', (object,), {
                    'seasonal_patterns': None
                })()
        
        args = Args()
        
        # Create dataset using the data factory
        Data = data_dict['ETTh1']
        train_dataset = Data(
            args=args,
            root_path=args.data.root_path,
            data_path=args.data.data_path,
            flag='train',
            size=[args.data.context_length, args.data.label_length, args.data.prediction_length],
            features=args.data.features,
            target=args.data.target,
            timeenc=1,  # timeF encoding
            freq=args.data.freq,
            seasonal_patterns=args.train.seasonal_patterns
        )
        
        # Create data loader
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 to avoid multiprocessing issues
        )
        
        print(f"✅ Dataset loaded: {len(train_dataset)} samples")
        print(f"   DataLoader: {len(train_loader)} batches")
        print()
        
    except Exception as e:
        print(f"❌ Failed to load eTTh1 dataset: {e}")
        print("Falling back to synthetic data...")
        
        # Fallback to synthetic data - use consistent tuple format
        train_dataset = []
        for i in range(1000):
            # Use consistent tuple format: (batch_x, batch_y, batch_x_mark, batch_y_mark)
            bx = torch.randn(seq_length, input_dim)
            by = torch.randn(prediction_length, input_dim)
            bxm = torch.ones(seq_length, input_dim)  # time features
            bym = torch.ones(prediction_length, input_dim)  # time features
            sample = (bx, by, bxm, bym)
            train_dataset.append(sample)
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        print(f"✅ Synthetic dataset created: {len(train_dataset)} samples")
        print()
    
    # Model parameters
    model_params = {
        "input_dim": input_dim,
        "hidden_dim": 128,
        "output_dim": 32,
        "step_emb": 64,
        "num_residual_blocks": 4,
        "num_features": num_features,
    }
    
    results = {}
    
    # Test 1: S4 BackboneModel
    print("📊 Testing S4 BackboneModel training...")
    try:
        s4_model = create_model_with_backbone("s4", model_params)
        s4_results = train_model_for_epochs(
            s4_model, train_loader, num_epochs, device, "S4 BackboneModel"
        )
        results['s4_backbone'] = s4_results
        
    except Exception as e:
        print(f"❌ S4 BackboneModel training failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Test 2: FastBackbone (DWConvGLU)
    print("📊 Testing FastBackbone (DWConvGLU) training...")
    try:
        dwglu_model = create_model_with_backbone("fast_dwglu", model_params)
        dwglu_results = train_model_for_epochs(
            dwglu_model, train_loader, num_epochs, device, "FastBackbone (DWConvGLU)"
        )
        results['fast_backbone_dwglu'] = dwglu_results
        
    except Exception as e:
        print(f"❌ FastBackbone (DWConvGLU) training failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Test 3: FastBackbone (TCN)
    print("📊 Testing FastBackbone (TCN) training...")
    try:
        tcn_model = create_model_with_backbone("fast_tcn", model_params)
        tcn_results = train_model_for_epochs(
            tcn_model, train_loader, num_epochs, device, "FastBackbone (TCN)"
        )
        results['fast_backbone_tcn'] = tcn_results
        
    except Exception as e:
        print(f"❌ FastBackbone (TCN) training failed: {e}")
        import traceback
        traceback.print_exc()
        print()
    
    # Results comparison
    if len(results) >= 2:
        print("🏁 TRAINING SPEED COMPARISON RESULTS:")
        print("=" * 70)
        
        # Create comparison table
        comparison_data = []
        for backbone_name, result in results.items():
            comparison_data.append({
                'Backbone': backbone_name.replace('_', ' ').title(),
                'Parameters': f"{result['parameters']:,}",
                'Total Time (s)': f"{result['total_time']:.2f}",
                'Avg Epoch Time (s)': f"{result['avg_epoch_time']:.2f}",
                'Throughput (epochs/hr)': f"{3600/result['avg_epoch_time']:.1f}",
            })
        
        # Create DataFrame for nice formatting
        df = pd.DataFrame(comparison_data)
        print(df.to_string(index=False))
        print()
        
        # Speed comparison
        if 's4_backbone' in results and 'fast_backbone_dwglu' in results:
            s4_time = results['s4_backbone']['avg_epoch_time']
            dwglu_time = results['fast_backbone_dwglu']['avg_epoch_time']
            
            if dwglu_time < s4_time:
                faster_backbone = "FastBackbone (DWConvGLU)"
                speedup = s4_time / dwglu_time
            else:
                faster_backbone = "S4 BackboneModel"
                speedup = dwglu_time / s4_time
            
            print(f"🚀 {faster_backbone} is {speedup:.2f}x faster per epoch")
            
            # Total training time comparison
            s4_total = results['s4_backbone']['total_time']
            dwglu_total = results['fast_backbone_dwglu']['total_time']
            total_speedup = s4_total / dwglu_total
            print(f"🚀 {faster_backbone} is {total_speedup:.2f}x faster for full training")
        
        # TCN comparison
        if 'fast_backbone_dwglu' in results and 'fast_backbone_tcn' in results:
            dwglu_time = results['fast_backbone_dwglu']['avg_epoch_time']
            tcn_time = results['fast_backbone_tcn']['avg_epoch_time']
            
            if tcn_time < dwglu_time:
                faster_variant = "TCN"
                speedup = dwglu_time / tcn_time
            else:
                faster_variant = "DWConvGLU"
                speedup = tcn_time / dwglu_time
            
            print(f"\n📊 FastBackbone Variants:")
            print(f"🚀 {faster_variant} is {speedup:.2f}x faster per epoch")
        
        # Summary
        print("\n📊 SUMMARY:")
        print("This test compares real training speed on eTTh1 dataset for 5 epochs.")
        print("The results show actual training time differences between backbone architectures.")
        
        return results
        
    else:
        print("❌ Not enough successful results for comparison")
        return results

if __name__ == "__main__":
    results = test_training_speed_eTTh1()
