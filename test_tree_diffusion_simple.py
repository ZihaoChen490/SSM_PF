#!/usr/bin/env python3
"""
Simple test script for TreeDiffusion functionality
"""

import torch
import torch.nn.functional as F
from src.arch.tree_diffusion import TreeDiffusionMixin, TreeEdit, TreeEditDenoiser
from src.arch.dpad_imf_tree import DPADIMFTree

def test_simple():
    """Simple test of TreeDiffusion functionality"""
    print("🧪 Simple TreeDiffusion Test")
    
    # Create model
    model = DPADIMFTree(
        input_dim=7,
        input_len=96,
        output_len=24,
        enc_hidden=64,
        dec_hidden=64,
        num_levels=2,
        dropout=0.1,
        K_IMP=6
    )
    
    print(f"✅ Model created: {type(model)}")
    print(f"   Has TreeDiffusionMixin: {isinstance(model, TreeDiffusionMixin)}")
    
    # Test basic forward pass
    x = torch.randn(2, 96, 7)
    with torch.no_grad():
        output = model(x)
    print(f"✅ Forward pass: {output.shape}")
    
    # Test serialization
    try:
        tree_state = model.serialize()
        print(f"✅ Serialization: {len(tree_state['nodes'])} nodes")
    except Exception as e:
        print(f"❌ Serialization failed: {e}")
        return False
    
    # Test edit application
    try:
        edit = TreeEdit("tau_jitter", "root", {"delta_tau": 0.1})
        success = model.apply_edit(edit)
        print(f"✅ Edit application: {success}")
    except Exception as e:
        print(f"❌ Edit application failed: {e}")
        return False
    
    # Test denoiser
    try:
        denoiser = TreeEditDenoiser(vocab_size=100, max_nodes=32, hidden_dim=128)
        ast_tokens = torch.randint(0, 100, (4, 16))
        residual_feats = torch.randn(4, 50)
        fft_feats = torch.randn(4, 64)
        
        with torch.no_grad():
            outputs = denoiser(ast_tokens, residual_feats, fft_feats)
        print(f"✅ Denoiser: {outputs['edit_type'].shape}")
    except Exception as e:
        print(f"❌ Denoiser failed: {e}")
        return False
    
    print("🎉 All simple tests passed!")
    return True

if __name__ == "__main__":
    test_simple()
