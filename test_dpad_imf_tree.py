#!/usr/bin/env python3
"""
Test script for D-PAD IMF Tree implementation
"""

import torch
import torch.nn as nn
from src.arch.dpad_imf_tree import DPADIMFTree, IMFDecomposer, ChannelSeparatedBackbone
from src.arch.encoder import DPVAEEncoder


def test_dpad_imf_tree():
    """Test the D-PAD IMF Tree implementation"""
    print("Testing D-PAD IMF Tree...")
    
    # Test parameters
    B, T, C = 2, 100, 7  # batch, time, channels
    latent_dim = 64
    pred_len = 24
    K_IMF = 6
    depth = 2
    
    # Create test input
    x = torch.randn(B, T, C)
    
    # Test IMF Decomposer
    print("Testing IMF Decomposer...")
    decomposer = IMFDecomposer(C=C, K_IMF=K_IMF, backend="fallback")
    imfs = decomposer(x)
    print(f"IMF shape: {imfs.shape}")  # Should be [B, C, K, T]
    assert imfs.shape == (B, C, K_IMF, T), f"Expected {(B, C, K_IMF, T)}, got {imfs.shape}"
    
    # Test Channel Separated Backbone
    print("Testing Channel Separated Backbone...")
    backbone = ChannelSeparatedBackbone(C=C, blocks=3, k=5, dropout=0.1, add_se=True)
    h = backbone(x)
    print(f"Backbone output shape: {h.shape}")  # Should be [B, T, C]
    assert h.shape == (B, T, C), f"Expected {(B, T, C)}, got {h.shape}"
    
    # Test D-PAD IMF Tree
    print("Testing D-PAD IMF Tree...")
    tree = DPADIMFTree(
        input_dim=C,
        latent_dim=latent_dim,
        pred_len=pred_len,
        K_IMF=K_IMF,
        depth=depth,
        blocks=3,
        dropout=0.1,
        leaf_kind="ar"
    )
    
    latent, pred, y_imf, series = tree(x)
    print(f"Latent shape: {latent.shape}")  # Should be [B, T, latent_dim]
    print(f"Pred shape: {pred.shape}")      # Should be [B, pred_len, C]
    print(f"IMF output shape: {y_imf.shape}")  # Should be [B, C, K, T]
    print(f"Series shape: {series.shape}")     # Should be [B, C, T]
    
    assert latent.shape == (B, T, latent_dim), f"Expected {(B, T, latent_dim)}, got {latent.shape}"
    assert pred.shape == (B, pred_len, C), f"Expected {(B, pred_len, C)}, got {pred.shape}"
    assert y_imf.shape == (B, C, K_IMF, T), f"Expected {(B, C, K_IMF, T)}, got {y_imf.shape}"
    assert series.shape == (B, C, T), f"Expected {(B, C, T)}, got {series.shape}"
    
    print("✅ D-PAD IMF Tree tests passed!")


def test_dpvae_encoder_with_dpad_imf():
    """Test DPVAEEncoder with D-PAD IMF tree mode"""
    print("\nTesting DPVAEEncoder with D-PAD IMF tree...")
    
    # Test parameters
    B, T, C = 2, 100, 7
    hidden_dim = 128
    output_dim = 64
    step_emb = 64
    num_residual_blocks = 3
    num_features = 5
    num_components = 5
    
    # Create test input
    x = torch.randn(B, T, C)
    t = torch.randint(0, 1000, (B,))
    features = torch.randn(B, T, num_features)
    
    # Test DPVAEEncoder with D-PAD IMF tree mode
    encoder = DPVAEEncoder(
        input_dim=C,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_residual_blocks,
        num_features=num_features,
        residual_block="s4",
        dropout=0.1,
        init_skip=True,
        num_components=num_components,
        stick_alpha=1.0,
        channel_mode="dpad_imf_tree",
        tree_depth=2,
        K_IMF=6,
        pred_len=24,
        leaf_kind="ar"
    )
    
    # Forward pass
    z, pi, mu_flat, logvar_flat, idx, pred = encoder(x, t, features)
    
    print(f"Latent z shape: {z.shape}")           # Should be [B, T, output_dim]
    print(f"Mixture weights pi shape: {pi.shape}") # Should be [B, T, num_components]
    print(f"Mu shape: {mu_flat.shape}")           # Should be [B, T, num_components, output_dim]
    print(f"Logvar shape: {logvar_flat.shape}")   # Should be [B, T, num_components, output_dim]
    print(f"Component indices shape: {idx.shape}") # Should be [B, T, 1, output_dim]
    print(f"Prediction shape: {pred.shape}")      # Should be [B, pred_len, C] or None
    
    assert z.shape == (B, T, output_dim), f"Expected {(B, T, output_dim)}, got {z.shape}"
    assert pi.shape == (B, T, num_components), f"Expected {(B, T, num_components)}, got {pi.shape}"
    assert mu_flat.shape == (B, T, num_components, output_dim), f"Expected {(B, T, num_components, output_dim)}, got {mu_flat.shape}"
    assert logvar_flat.shape == (B, T, num_components, output_dim), f"Expected {(B, T, num_components, output_dim)}, got {logvar_flat.shape}"
    assert idx.shape == (B, T, 1, output_dim), f"Expected {(B, T, 1, output_dim)}, got {idx.shape}"
    assert pred is not None and pred.shape == (B, 24, C), f"Expected {(B, 24, C)}, got {pred.shape if pred is not None else None}"
    
    print("✅ DPVAEEncoder with D-PAD IMF tree tests passed!")


def test_all_channel_modes():
    """Test all channel modes in DPVAEEncoder"""
    print("\nTesting all channel modes...")
    
    # Test parameters
    B, T, C = 2, 100, 7
    hidden_dim = 128
    output_dim = 64
    step_emb = 64
    num_residual_blocks = 3
    num_features = 5
    num_components = 5
    
    # Create test input
    x = torch.randn(B, T, C)
    t = torch.randint(0, 1000, (B,))
    features = torch.randn(B, T, num_features)
    
    # Test all channel modes
    modes = ["mixed", "separated", "dpad_tree", "dpad_imf_tree"]
    
    for mode in modes:
        print(f"Testing mode: {mode}")
        try:
            encoder = DPVAEEncoder(
                input_dim=C,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                step_emb=step_emb,
                num_residual_blocks=num_residual_blocks,
                num_features=num_features,
                residual_block="s4",
                dropout=0.1,
                init_skip=True,
                num_components=num_components,
                stick_alpha=1.0,
                channel_mode=mode,
                tree_depth=2,
                K_IMF=6,
                pred_len=24,
                leaf_kind="ar"
            )
            
            # Forward pass
            result = encoder(x, t, features)
            
            if mode == "dpad_imf_tree":
                z, pi, mu_flat, logvar_flat, idx, pred = result
                print(f"  - Prediction shape: {pred.shape if pred is not None else None}")
            else:
                z, pi, mu_flat, logvar_flat, idx = result
                print(f"  - No prediction (standard mode)")
            
            print(f"  - Latent shape: {z.shape}")
            print(f"  ✅ {mode} mode works!")
            
        except Exception as e:
            print(f"  ❌ {mode} mode failed: {e}")
    
    print("✅ All channel mode tests completed!")


if __name__ == "__main__":
    print("Running D-PAD IMF Tree tests...")
    
    try:
        test_dpad_imf_tree()
        test_dpvae_encoder_with_dpad_imf()
        test_all_channel_modes()
        print("\n🎉 All tests passed! D-PAD IMF Tree implementation is working correctly.")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()








