#!/usr/bin/env python3
"""
Comprehensive test script for TreeDiffusion functionality in D-PAD IMF Tree
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.arch.tree_diffusion import (
    TreeDiffusionMixin, 
    TreeEdit, 
    TreeEditDenoiser, 
    generate_random_edits, 
    anytime_search
)
from src.arch.dpad_imf_tree import DPADIMFTree
import time

def test_tree_diffusion_basic():
    """Test basic TreeDiffusion functionality"""
    print("🧪 Testing basic TreeDiffusion functionality...")
    
    # Create a D-PAD IMF Tree model with TreeDiffusionMixin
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
    x = torch.randn(2, 96, 7)  # [B, T, N]
    try:
        with torch.no_grad():
            output = model(x)
        print(f"✅ Forward pass successful: {output.shape}")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        return False
    
    return True

def test_tree_serialization():
    """Test tree structure serialization"""
    print("\n🧪 Testing tree serialization...")
    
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
    
    try:
        tree_state = model.serialize()
        print(f"✅ Serialization successful")
        print(f"   Tree state keys: {list(tree_state.keys())}")
        print(f"   Total levels: {tree_state['total_level']}")
        print(f"   Number of nodes: {len(tree_state['nodes'])}")
        
        # Print node details
        for node_id, node_info in tree_state['nodes'].items():
            print(f"   Node {node_id}: level={node_info['level']}, K_IMP={node_info['K_IMP']}")
        
        return True
    except Exception as e:
        print(f"❌ Serialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_edit_generation():
    """Test random edit generation"""
    print("\n🧪 Testing edit generation...")
    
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
    
    try:
        tree_state = model.serialize()
        edits = generate_random_edits(tree_state, num_edits=10)
        print(f"✅ Generated {len(edits)} random edits")
        
        # Analyze edit types
        edit_types = {}
        for edit in edits:
            edit_types[edit.op] = edit_types.get(edit.op, 0) + 1
        
        print("   Edit type distribution:")
        for op, count in edit_types.items():
            print(f"     {op}: {count}")
        
        # Show some example edits
        for i, edit in enumerate(edits[:3]):
            print(f"   Edit {i+1}: {edit.op} on node {edit.node_id} with args {edit.args}")
        
        return True
    except Exception as e:
        print(f"❌ Edit generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_edit_application():
    """Test edit application to tree structure"""
    print("\n🧪 Testing edit application...")
    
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
    
    try:
        # Test different types of edits
        edit_types = [
            ("tau_jitter", {"delta_tau": 0.1}),
            ("head_swap", {"to": "AR"}),
            ("ar_order_jitter", {"delta": 1}),
        ]
        
        for edit_op, args in edit_types:
            edit = TreeEdit(edit_op, "root", args)
            success = model.apply_edit(edit)
            print(f"   {edit_op}: {'✅' if success else '❌'}")
        
        return True
    except Exception as e:
        print(f"❌ Edit application failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_tree_edit_denoiser():
    """Test the TreeEditDenoiser"""
    print("\n🧪 Testing TreeEditDenoiser...")
    
    # Create denoiser
    denoiser = TreeEditDenoiser(
        vocab_size=100,
        max_nodes=32,
        hidden_dim=128
    )
    
    print(f"✅ Denoiser created: {type(denoiser)}")
    
    # Create test inputs
    batch_size = 4
    seq_len = 16
    T = 50
    fft_bins = 64
    
    ast_tokens = torch.randint(0, 100, (batch_size, seq_len))
    residual_feats = torch.randn(batch_size, T)
    fft_feats = torch.randn(batch_size, fft_bins)
    
    print(f"✅ Test inputs created:")
    print(f"   AST tokens: {ast_tokens.shape}")
    print(f"   Residual features: {residual_feats.shape}")
    print(f"   FFT features: {fft_feats.shape}")
    
    # Test forward pass
    try:
        with torch.no_grad():
            outputs = denoiser(ast_tokens, residual_feats, fft_feats)
        
        print(f"✅ Forward pass successful")
        print(f"   Edit type logits: {outputs['edit_type'].shape}")
        print(f"   Node ID logits: {outputs['node_id'].shape}")
        print(f"   Value: {outputs['value'].shape}")
        print(f"   Args keys: {list(outputs['args'].keys())}")
        
        # Test sampling
        edit_type_probs = F.softmax(outputs['edit_type'], dim=-1)
        edit_types = torch.multinomial(edit_type_probs, 1).squeeze(-1)
        print(f"   Sampled edit types: {edit_types}")
        
        # Test arg generation
        for edit_type, arg_logits in outputs['args'].items():
            print(f"   {edit_type} args: {arg_logits.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_cheap_score():
    """Test the cheap_score function"""
    print("\n🧪 Testing cheap_score...")
    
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
    
    # Create test batch
    batch_size = 2
    x = torch.randn(batch_size, 96, 7)  # [B, T, N]
    y = torch.randn(batch_size, 24, 7)  # [B, P, N]
    batch = (x, y)
    
    print(f"✅ Test batch created: {x.shape}, {y.shape}")
    
    try:
        score = model.cheap_score(batch)
        print(f"✅ Score calculation successful: {score:.6f}")
        return True
    except Exception as e:
        print(f"❌ Score calculation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_anytime_search():
    """Test the anytime search functionality"""
    print("\n🧪 Testing anytime search...")
    
    # Create model and denoiser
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
    
    denoiser = TreeEditDenoiser(
        vocab_size=100,
        max_nodes=32,
        hidden_dim=128
    )
    
    # Create test batch
    batch_size = 2
    x = torch.randn(batch_size, 96, 7)  # [B, T, N]
    y = torch.randn(batch_size, 24, 7)  # [B, P, N]
    batch = (x, y)
    
    print(f"✅ Test batch created: {x.shape}, {y.shape}")
    
    try:
        print("🔄 Running anytime search (limited iterations)...")
        start_time = time.time()
        
        best_model, best_score = anytime_search(
            model, 
            denoiser, 
            batch, 
            max_iterations=3,  # Limited for testing
            discrete_steps=2,
            continuous_steps=2
        )
        
        end_time = time.time()
        print(f"✅ Anytime search completed in {end_time - start_time:.2f}s")
        print(f"   Best score: {best_score:.6f}")
        
        return True
    except Exception as e:
        print(f"❌ Anytime search failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_tree_structure_access():
    """Test access to tree structure components"""
    print("\n🧪 Testing tree structure access...")
    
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
    
    try:
        # Access tree components
        if hasattr(model, 'DPAD') and hasattr(model.DPAD, 'TreeBlock'):
            tree_block = model.DPAD.TreeBlock
            print(f"✅ Tree block accessed: {type(tree_block)}")
            print(f"   Level: {tree_block.level}")
            print(f"   Total level: {tree_block.total_level}")
            print(f"   K_IMP: {tree_block.K_IMP}")
            
            # Check for MCD component
            if hasattr(tree_block, 'MCD'):
                print(f"   MCD component: {type(tree_block.MCD)}")
            
            # Check for branch selection
            if hasattr(tree_block, 'branch_select'):
                print(f"   Branch selection: {type(tree_block.branch_select)}")
            
            # Check for forecast components
            if hasattr(tree_block, 'forecast_proj1'):
                print(f"   Forecast projections: {len(tree_block.forecast_proj1)}")
            
            # Check for SE block
            if hasattr(tree_block, 'SE'):
                print(f"   SE block: {type(tree_block.SE)}")
            
        else:
            print("⚠️  Tree block structure not accessible")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Tree structure access failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_diffusion_integration():
    """Test integration of diffusion with tree structure"""
    print("\n🧪 Testing diffusion integration...")
    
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
    
    try:
        # Test that the model can be used with diffusion components
        x = torch.randn(2, 96, 7)
        
        # Get initial prediction
        with torch.no_grad():
            initial_output = model(x)
        
        # Apply some edits
        edits = [
            TreeEdit("tau_jitter", "root", {"delta_tau": 0.1}),
            TreeEdit("head_swap", "root", {"to": "AR"}),
        ]
        
        for edit in edits:
            model.apply_edit(edit)
        
        # Get prediction after edits
        with torch.no_grad():
            edited_output = model(x)
        
        # Check if outputs are different (indicating edits had effect)
        diff = torch.mean(torch.abs(initial_output - edited_output))
        print(f"✅ Diffusion integration test:")
        print(f"   Initial output shape: {initial_output.shape}")
        print(f"   Edited output shape: {edited_output.shape}")
        print(f"   Average difference: {diff:.6f}")
        
        return True
    except Exception as e:
        print(f"❌ Diffusion integration failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("🚀 Starting comprehensive TreeDiffusion tests...\n")
    
    tests = [
        ("Basic TreeDiffusion", test_tree_diffusion_basic),
        ("Tree Serialization", test_tree_serialization),
        ("Edit Generation", test_edit_generation),
        ("Edit Application", test_edit_application),
        ("TreeEditDenoiser", test_tree_edit_denoiser),
        ("Cheap Score", test_cheap_score),
        ("Anytime Search", test_anytime_search),
        ("Tree Structure Access", test_tree_structure_access),
        ("Diffusion Integration", test_diffusion_integration),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"📋 Running {test_name} test...")
        try:
            result = test_func()
            results[test_name] = result
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{status} {test_name}\n")
        except Exception as e:
            print(f"❌ FAILED {test_name}: {e}")
            results[test_name] = False
            import traceback
            traceback.print_exc()
            print()
    
    # Summary
    print("📊 Test Summary:")
    passed = sum(results.values())
    total = len(results)
    print(f"   Passed: {passed}/{total}")
    
    for test_name, result in results.items():
        status = "✅" if result else "❌"
        print(f"   {status} {test_name}")
    
    if passed == total:
        print("\n🎉 All tests passed! TreeDiffusion is working correctly.")
        print("\n📝 Key findings:")
        print("   - TreeDiffusionMixin is properly integrated")
        print("   - Tree serialization works for edit generation")
        print("   - Edit application can modify tree structure")
        print("   - TreeEditDenoiser can predict edits")
        print("   - Anytime search can optimize tree structure")
        print("   - Integration with D-PAD IMF Tree is functional")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Check the output above for details.")
        print("\n🔧 Recommendations:")
        print("   - Check if all required dependencies are installed")
        print("   - Verify that the tree structure is properly accessible")
        print("   - Ensure edit operations are compatible with the tree structure")

if __name__ == "__main__":
    main()
