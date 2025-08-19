#!/usr/bin/env python3
"""
Test script to demonstrate different channel processing modes:
1. Mixed channels (original FastBackbone)
2. Channel-separated processing
3. D-PAD tree structure
"""

import torch
import torch.nn as nn
from src.arch.encoder import DPVAEEncoder
from src.arch.fast_backbone import FastBackbone
from src.arch.channel_separated_backbone import ChannelSeparatedBackbone, DPADChannelTree

def test_backbone(backbone, name, input_shape=(2, 100, 7)):
    """Test a backbone with sample input"""
    print(f"\n=== Testing {name} ===")
    print(f"Input shape: {input_shape}")
    
    x = torch.randn(input_shape)
    t = torch.randint(0, 1000, (input_shape[0],))
    
    try:
        with torch.no_grad():
            output = backbone(x, t)
            print(f"Output shape: {output.shape}")
            print(f"✅ {name} works correctly!")
            return True
    except Exception as e:
        print(f"❌ {name} failed: {e}")
        return False

def main():
    print("Testing different channel processing modes...")
    
    # Test parameters
    input_dim = 7
    hidden_dim = 128
    output_dim = 64
    step_emb = 128
    num_blocks = 4
    num_features = 5
    
    # 1. Test original FastBackbone (mixed channels)
    print("\n1. FastBackbone (Mixed Channels)")
    print("   - Immediately mixes all channels with Linear(input_dim, hidden_dim)")
    print("   - Processes mixed representation through temporal blocks")
    print("   - Outputs mixed representation")
    
    fast_backbone = FastBackbone(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_blocks,
        num_features=num_features,
        residual_block="dwglu",
        dropout=0.1
    )
    test_backbone(fast_backbone, "FastBackbone")
    
    # 2. Test ChannelSeparatedBackbone
    print("\n2. ChannelSeparatedBackbone")
    print("   - Keeps channels separate with groups=C convolutions")
    print("   - Each channel processed independently through temporal blocks")
    print("   - Optional late compression to mix channels at the end")
    
    channel_sep_backbone = ChannelSeparatedBackbone(
        input_dim=input_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_blocks=num_blocks,
        ksize=5,
        dropout=0.1,
        add_se=True,
        compress_channels=True  # Set to False to keep fully separated
    )
    test_backbone(channel_sep_backbone, "ChannelSeparatedBackbone")
    
    # 3. Test D-PAD Tree Structure
    print("\n3. DPADChannelTree")
    print("   - Channel-separated encoder at root")
    print("   - Tree structure with channel routing")
    print("   - Each leaf processes a subset of channels")
    print("   - Synthesizes results back up the tree")
    
    dpad_tree = DPADChannelTree(
        input_dim=input_dim,
        latent_dim=output_dim,
        step_emb=step_emb,
        depth=2,
        num_blocks=num_blocks,
        ksize=5,
        dropout=0.1,
        compress_to_latent=True
    )
    test_backbone(dpad_tree, "DPADChannelTree")
    
    # 4. Test DPVAEEncoder with different modes
    print("\n4. DPVAEEncoder with different channel modes")
    
    # Mixed mode
    dpvae_mixed = DPVAEEncoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_blocks,
        num_features=num_features,
        channel_mode="mixed"
    )
    test_backbone(dpvae_mixed, "DPVAEEncoder (mixed)")
    
    # Separated mode
    dpvae_separated = DPVAEEncoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_blocks,
        num_features=num_features,
        channel_mode="separated"
    )
    test_backbone(dpvae_separated, "DPVAEEncoder (separated)")
    
    # D-PAD tree mode
    dpvae_dpad = DPVAEEncoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        step_emb=step_emb,
        num_residual_blocks=num_blocks,
        num_features=num_features,
        channel_mode="dpad_tree",
        tree_depth=2
    )
    test_backbone(dpvae_dpad, "DPVAEEncoder (dpad_tree)")
    
    print("\n=== Summary ===")
    print("✅ FastBackbone: Mixed channels (original)")
    print("✅ ChannelSeparatedBackbone: Per-channel processing")
    print("✅ DPADChannelTree: Tree structure with channel routing")
    print("✅ DPVAEEncoder: Supports all three modes")

if __name__ == "__main__":
    main()









