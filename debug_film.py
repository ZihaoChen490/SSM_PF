#!/usr/bin/env python3
"""
Debug script to test FiLM dimensions
"""
import torch
import torch.nn as nn
from src.arch.fast_backbone import FastBackbone, FiLM

def test_film_dimensions():
    print("🔍 Debugging FiLM dimensions...")
    
    # Test 1: Direct FiLM creation
    print("\n1. Testing direct FiLM creation:")
    film = FiLM(hidden_dim=256, time_dim=256, feat_dim=256)
    print(f"FiLM input dim: {film.net[0].in_features}")
    print(f"Expected: 256 + 256 = 512")
    
    # Test 2: FastBackbone with hidden_dim=256
    print("\n2. Testing FastBackbone with hidden_dim=256:")
    model = FastBackbone(
        input_dim=1, 
        hidden_dim=256, 
        output_dim=1, 
        step_emb=64, 
        num_residual_blocks=4, 
        num_features=5
    )
    print(f"Model hidden_dim: {model.hidden_dim}")
    print(f"First block FiLM input dim: {model.blocks[0].film.net[0].in_features}")
    
    # Test 3: FastBackbone with hidden_dim=128 (like in training)
    print("\n3. Testing FastBackbone with hidden_dim=128:")
    model2 = FastBackbone(
        input_dim=1, 
        hidden_dim=128, 
        output_dim=1, 
        step_emb=64, 
        num_residual_blocks=4, 
        num_features=5
    )
    print(f"Model hidden_dim: {model2.hidden_dim}")
    print(f"First block FiLM input dim: {model2.blocks[0].film.net[0].in_features}")
    
    # Test 4: Forward pass test
    print("\n4. Testing forward pass:")
    try:
        x = torch.randn(2, 96, 1)  # [B, L, C]
        t = torch.randint(0, 100, (2,))  # [B]
        features = torch.randn(2, 96, 5)  # [B, L, F]
        
        output = model2(x, t, features)
        print(f"✅ Forward pass successful! Output shape: {output.shape}")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_film_dimensions()




