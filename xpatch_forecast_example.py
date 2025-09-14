#!/usr/bin/env python3
"""
Example showing how to use xPatch-based forecast heads in TimeTree.
"""

import torch
import torch.nn as nn
from src.arch.fast_backbone_TD import TimeTree

def create_model_with_xpatch_forecast(C=8, total_depth=3, seq_len=336, pred_len=96):
    """
    Create a TimeTree model with xPatch-based forecast heads.
    """
    
    # Create a simple leaf factory
    def conv_leaf_factory(ch):
        from src.arch.fast_backbone_TD import TreeConvLeaf
        return TreeConvLeaf(ch, kernel_size=5, dropout=0.1)
    
    # Create the model with xPatch forecast head
    model = TimeTree(
        C=C,
        total_depth=total_depth,
        depth=total_depth,
        leaf_factory=conv_leaf_factory,
        seq_len=seq_len,
        pred_len=pred_len,
        use_xpatch_forecast=True,        # Enable xPatch forecast head
        xpatch_patch_size=8,             # Patch size for xPatch
        xpatch_num_heads=4,              # Number of attention heads
        xpatch_hidden_dim=128,           # Hidden dimension
        xpatch_num_layers=2,             # Number of transformer layers
        dropout=0.1,
        causal=False
    )
    
    return model

def create_model_with_linear_forecast(C=8, total_depth=3, seq_len=336, pred_len=96):
    """
    Create a TimeTree model with traditional linear forecast heads.
    """
    
    def conv_leaf_factory(ch):
        from src.arch.fast_backbone_TD import TreeConvLeaf
        return TreeConvLeaf(ch, kernel_size=5, dropout=0.1)
    
    model = TimeTree(
        C=C,
        total_depth=total_depth,
        depth=total_depth,
        leaf_factory=conv_leaf_factory,
        seq_len=seq_len,
        pred_len=pred_len,
        use_xpatch_forecast=False,       # Use linear forecast head
        dropout=0.1,
        causal=False
    )
    
    return model

def compare_forecast_heads():
    """
    Compare xPatch forecast head vs linear forecast head.
    """
    print("Creating models...")
    
    # Create both models
    xpatch_model = create_model_with_xpatch_forecast()
    linear_model = create_model_with_linear_forecast()
    
    # Create sample input
    batch_size = 4
    C = 8
    seq_len = 336
    x = torch.randn(batch_size, C, seq_len)
    
    print(f"Input shape: {x.shape}")
    
    # Test xPatch forecast model
    print("\nTesting xPatch forecast model...")
    try:
        with torch.no_grad():
            xpatch_output = xpatch_model(x, mode="forecast")
        print(f"xPatch forecast output shape: {xpatch_output.shape}")
        print("✅ xPatch forecast model works!")
    except Exception as e:
        print(f"❌ xPatch forecast model failed: {e}")
    
    # Test linear forecast model
    print("\nTesting linear forecast model...")
    try:
        with torch.no_grad():
            linear_output = linear_model(x, mode="forecast")
        print(f"Linear forecast output shape: {linear_output.shape}")
        print("✅ Linear forecast model works!")
    except Exception as e:
        print(f"❌ Linear forecast model failed: {e}")
    
    # Count parameters
    xpatch_params = sum(p.numel() for p in xpatch_model.parameters())
    linear_params = sum(p.numel() for p in linear_model.parameters())
    
    print(f"\nParameter counts:")
    print(f"xPatch forecast model: {xpatch_params:,} parameters")
    print(f"Linear forecast model: {linear_params:,} parameters")
    print(f"Difference: {xpatch_params - linear_params:,} parameters")
    
    # Test reconstruction mode
    print("\nTesting reconstruction mode...")
    try:
        with torch.no_grad():
            recon_output = xpatch_model(x, mode="reconstruct")
        print(f"Reconstruction output shape: {recon_output.shape}")
        print("✅ Reconstruction works!")
    except Exception as e:
        print(f"❌ Reconstruction failed: {e}")

if __name__ == "__main__":
    compare_forecast_heads()

