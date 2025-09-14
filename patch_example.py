#!/usr/bin/env python3
"""
Example showing how to use patch-based leaves instead of convolutional leaves
in the TimeTree architecture.
"""

import torch
import torch.nn as nn
from src.arch.fast_backbone_TD import TimeTree, create_leaf_factory

def create_patch_based_model(C=8, total_depth=3, seq_len=336, pred_len=96):
    """
    Create a TimeTree model with patch-based leaves instead of convolutional leaves.
    
    Args:
        C: Number of channels
        total_depth: Depth of the tree
        seq_len: Input sequence length
        pred_len: Prediction length
    
    Returns:
        TimeTree model with patch-based leaves
    """
    
    # Create a simple leaf factory (not used when leaf_type="patch")
    def dummy_leaf_factory(ch):
        return nn.Identity()
    
    # Create the model with patch-based leaves
    model = TimeTree(
        C=C,
        total_depth=total_depth,
        depth=total_depth,
        leaf_factory=dummy_leaf_factory,
        seq_len=seq_len,
        pred_len=pred_len,
        leaf_type="patch",  # Use patch-based leaves
        patch_size=8,       # Size of each patch
        num_heads=4,        # Number of attention heads
        hidden_dim=64,      # Hidden dimension for patches
        dropout=0.1,
        causal=False
    )
    
    return model

def create_conv_based_model(C=8, total_depth=3, seq_len=336, pred_len=96):
    """
    Create a TimeTree model with traditional convolutional leaves.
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
        leaf_type="conv",   # Use convolutional leaves
        kernel_size=5,
        dropout=0.1,
        causal=False
    )
    
    return model

def compare_models():
    """
    Compare patch-based vs convolutional models.
    """
    print("Creating models...")
    
    # Create both models
    patch_model = create_patch_based_model()
    conv_model = create_conv_based_model()
    
    # Create sample input
    batch_size = 4
    C = 8
    seq_len = 336
    x = torch.randn(batch_size, C, seq_len)
    
    print(f"Input shape: {x.shape}")
    
    # Test patch-based model
    print("\nTesting patch-based model...")
    try:
        with torch.no_grad():
            patch_output = patch_model(x, mode="forecast")
        print(f"Patch-based output shape: {patch_output.shape}")
        print("✅ Patch-based model works!")
    except Exception as e:
        print(f"❌ Patch-based model failed: {e}")
    
    # Test convolutional model
    print("\nTesting convolutional model...")
    try:
        with torch.no_grad():
            conv_output = conv_model(x, mode="forecast")
        print(f"Convolutional output shape: {conv_output.shape}")
        print("✅ Convolutional model works!")
    except Exception as e:
        print(f"❌ Convolutional model failed: {e}")
    
    # Count parameters
    patch_params = sum(p.numel() for p in patch_model.parameters())
    conv_params = sum(p.numel() for p in conv_model.parameters())
    
    print(f"\nParameter counts:")
    print(f"Patch-based model: {patch_params:,} parameters")
    print(f"Convolutional model: {conv_params:,} parameters")
    print(f"Difference: {patch_params - conv_params:,} parameters")

if __name__ == "__main__":
    compare_models()

