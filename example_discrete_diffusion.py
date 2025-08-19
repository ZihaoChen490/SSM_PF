#!/usr/bin/env python3
"""
Example script demonstrating discrete syntax-tree diffusion on D-PAD models
"""

import torch
import numpy as np
from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.tree_diffusion import TreeEditDenoiser, TreeEdit, anytime_search
from src.data.data_factory import data_provider

def create_sample_data(batch_size=4, seq_len=336, pred_len=96, num_features=7):
    """Create sample data for demonstration"""
    # Create random time series data
    x = torch.randn(batch_size, seq_len, num_features)
    y = torch.randn(batch_size, pred_len, num_features)
    return (x, y)

def demonstrate_tree_serialization():
    """Demonstrate tree serialization"""
    print("=== Tree Serialization Demo ===")
    
    # Create a D-PAD model
    model = DPADIMFTree(
        output_len=96,
        input_len=336,
        input_dim=7,
        enc_hidden=512,
        dec_hidden=512,
        num_levels=3,
        dropout=0.1,
        K_IMP=6
    )
    
    # Serialize the tree structure
    tree_state = model.serialize()
    
    print(f"Tree has {len(tree_state['nodes'])} nodes")
    print(f"Total levels: {tree_state['total_level']}")
    
    for node_id, node_info in tree_state['nodes'].items():
        print(f"Node {node_id}: level={node_info['level']}, K_IMP={node_info['K_IMP']}")
    
    return model, tree_state

def demonstrate_tree_edits():
    """Demonstrate applying tree edits"""
    print("\n=== Tree Edits Demo ===")
    
    model, tree_state = demonstrate_tree_serialization()
    
    # Create some example edits
    edits = [
        TreeEdit("tau_jitter", "root", {"delta_tau": 0.1}),
        TreeEdit("se_reweight", "root", {"imf_id": 0, "delta": 0.05}),
        TreeEdit("ar_order_jitter", "root", {"delta": 1})
    ]
    
    print("Applying edits...")
    for i, edit in enumerate(edits):
        success = model.apply_edit(edit)
        print(f"Edit {i+1} ({edit.op}): {'Success' if success else 'Failed'}")
    
    # Check the score before and after edits
    sample_data = create_sample_data()
    original_score = model.cheap_score(sample_data)
    print(f"Model score after edits: {original_score:.6f}")

def demonstrate_denoiser():
    """Demonstrate the tree edit denoiser"""
    print("\n=== Denoiser Demo ===")
    
    # Create denoiser
    denoiser = TreeEditDenoiser(
        vocab_size=100,
        max_nodes=32,
        hidden_dim=384
    )
    
    # Create sample inputs
    batch_size = 4
    ast_tokens = torch.randint(0, 100, (batch_size, 32))
    residual_feats = torch.randn(batch_size, 1)
    fft_feats = torch.randn(batch_size, 64)
    
    # Forward pass
    with torch.no_grad():
        outputs = denoiser(ast_tokens, residual_feats, fft_feats)
    
    print(f"Edit type logits shape: {outputs['edit_type'].shape}")
    print(f"Node ID logits shape: {outputs['node_id'].shape}")
    print(f"Value shape: {outputs['value'].shape}")
    
    # Sample edit types
    edit_type_probs = torch.softmax(outputs['edit_type'], dim=-1)
    sampled_edits = torch.multinomial(edit_type_probs, 1)
    
    edit_types = ["route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"]
    for i, edit_idx in enumerate(sampled_edits):
        edit_type = edit_types[edit_idx.item()]
        value = outputs['value'][i].item()
        print(f"Sample {i+1}: {edit_type} (value: {value:.4f})")

def demonstrate_anytime_search():
    """Demonstrate the anytime search loop"""
    print("\n=== Anytime Search Demo ===")
    
    # Create model and denoiser
    model = DPADIMFTree(
        output_len=96,
        input_len=336,
        input_dim=7,
        enc_hidden=512,
        dec_hidden=512,
        num_levels=3,
        dropout=0.1,
        K_IMP=6
    )
    
    denoiser = TreeEditDenoiser(
        vocab_size=100,
        max_nodes=32,
        hidden_dim=384
    )
    
    # Create sample data
    sample_data = create_sample_data()
    
    print("Running anytime search...")
    print("Note: This is a simplified demo - the actual edit application is not fully implemented")
    
    # Run anytime search (simplified)
    best_model, best_score = anytime_search(
        model=model,
        denoiser=denoiser,
        batch=sample_data,
        max_iterations=3,  # Small number for demo
        discrete_steps=2,
        continuous_steps=3
    )
    
    print(f"Search completed. Best score: {best_score:.6f}")

def main():
    """Main demonstration function"""
    print("Discrete Syntax-Tree Diffusion Demo for D-PAD Models")
    print("=" * 60)
    
    # Run demonstrations
    demonstrate_tree_serialization()
    demonstrate_tree_edits()
    demonstrate_denoiser()
    demonstrate_anytime_search()
    
    print("\n" + "=" * 60)
    print("Demo completed!")
    print("\nKey Features Demonstrated:")
    print("1. Tree Serialization: Convert D-PAD tree to AST-like representation")
    print("2. Tree Edits: Apply discrete mutations (tau_jitter, se_reweight, etc.)")
    print("3. Denoiser: Learn to reverse edits using execution features")
    print("4. Anytime Search: Alternate discrete edits with continuous diffusion")
    
    print("\nNext Steps:")
    print("1. Train the denoiser: python train_tree_denoiser.py --mode train")
    print("2. Test anytime search: python train_tree_denoiser.py --mode test")
    print("3. Integrate with your existing training pipeline")

if __name__ == '__main__':
    main()
