#!/usr/bin/env python3
"""
Test script that mimics the exact training setup to debug the dimension issue
"""
import torch
import torch.nn as nn
from src.arch.fast_backbone import FastBackbone
from src.arch.encoder import DPVAEEncoder

def test_training_setup():
    print("🔍 Testing exact training setup...")
    
    # Use the same parameters as in training
    input_dim = 1
    hidden_dim = 128  # This is what's used in training
    output_dim = 1
    step_emb = 64
    num_residual_blocks = 4
    num_features = 5
    
    print(f"Parameters: input_dim={input_dim}, hidden_dim={hidden_dim}, output_dim={output_dim}")
    print(f"step_emb={step_emb}, num_residual_blocks={num_residual_blocks}, num_features={num_features}")
    
    # Test 1: Direct FastBackbone
    print("\n1. Testing direct FastBackbone:")
    try:
        backbone = FastBackbone(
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
        )
        print(f"✅ FastBackbone created successfully")
        print(f"First block FiLM input dim: {backbone.blocks[0].film.net[0].in_features}")
        
        # Test forward pass
        x = torch.randn(2, 96, input_dim)
        t = torch.randint(0, 100, (2,))
        features = torch.randn(2, 96, num_features)
        
        output = backbone(x, t, features)
        print(f"✅ FastBackbone forward pass successful! Output shape: {output.shape}")
        
    except Exception as e:
        print(f"❌ FastBackbone failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 2: DPVAEEncoder (which is used in training)
    print("\n2. Testing DPVAEEncoder:")
    try:
        encoder = DPVAEEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            step_emb=step_emb,
            num_residual_blocks=num_residual_blocks,
            num_features=num_features,
            residual_block="dwglu",
            dropout=0.1,
            init_skip=True,
            num_components=5
        )
        print(f"✅ DPVAEEncoder created successfully")
        print(f"Encoder backbone FiLM input dim: {encoder.main_backbone.blocks[0].film.net[0].in_features}")
        
        # Test forward pass
        x = torch.randn(2, 96, input_dim)
        t = torch.randint(0, 100, (2,))
        features = torch.randn(2, 96, num_features)
        
        z, mu, log_var = encoder(x, t, features)
        print(f"✅ DPVAEEncoder forward pass successful!")
        print(f"z shape: {z.shape}, mu shape: {mu.shape}, log_var shape: {log_var.shape}")
        
    except Exception as e:
        print(f"❌ DPVAEEncoder failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_training_setup()




