#!/usr/bin/env python3
"""
Simple test script to verify trace mode works with the actual model.
"""

import torch
import sys
import os
sys.path.append('.')

from src.arch.dpvae_enhanced import god_dynamight
from src.arch.fast_backbone_TD import run_with_trace, save_trace_data

def test_trace_mode():
    """Test trace mode with the actual model."""
    print("=== Testing Trace Mode ===")
    
    # Create model
    model = god_dynamight(
        input_dim=7,
        hidden_dim=64,
        output_dim=7,
        step_emb=512,
        num_residual_blocks=2,
        num_features=4,
        num_components=5,
        seq_len=336,
        pred_len=96,
        pretrain_mode=True
    )
    
    # Create sample data
    x = torch.randn(2, 336, 7)  # [B, L, C]
    print(f"Input shape: {x.shape}")
    
    # Test route mode with trace
    print("\n--- Testing Route Mode with Trace ---")
    trace_store = []
    
    try:
        output_route = model.backbone(
            x, mode="route", 
            trace=True, trace_store=trace_store,
            trace_every=1, trace_channels=(0,), trace_downsample=4,
            keep_imfs=True, keep_waveforms=True, global_step=0
        )
        print(f"Route output shape: {output_route.shape}")
        print(f"Trace collected {len(trace_store)} node traces")
        
        # Save trace data
        if trace_store:
            trace_file = save_trace_data(trace_store, "test_run", 0, 0)
            print(f"Trace saved to: {trace_file}")
            
            # Show what we collected
            for i, node in enumerate(trace_store):
                print(f"Node {i}: depth={node.get('depth', -1)}, side={node.get('side', 'unknown')}")
                if 'band_energy' in node:
                    print(f"  Band energy shape: {node['band_energy'].shape}")
                if 'wL' in node:
                    print(f"  Left weights shape: {node['wL'].shape}")
        
    except Exception as e:
        print(f"Error in route mode: {e}")
        import traceback
        traceback.print_exc()
    
    # Test forecast mode with trace
    print("\n--- Testing Forecast Mode with Trace ---")
    trace_store_forecast = []
    
    try:
        output_forecast = model.forecast(x)
        print(f"Forecast output shape: {output_forecast.shape}")
        
        # Try to get trace from the backbone call inside forecast
        trace_store_forecast = []
        output_forecast_traced = model.backbone(
            x, mode="forecast",
            trace=True, trace_store=trace_store_forecast,
            trace_every=1, trace_channels=(0,), trace_downsample=4,
            keep_imfs=True, keep_waveforms=True, global_step=0
        )
        print(f"Forecast traced output shape: {output_forecast_traced.shape}")
        print(f"Forecast trace collected {len(trace_store_forecast)} node traces")
        
        # Save forecast trace data
        if trace_store_forecast:
            trace_file_forecast = save_trace_data(trace_store_forecast, "test_forecast", 0, 0)
            print(f"Forecast trace saved to: {trace_file_forecast}")
            
            # Show forecast-specific data
            for i, node in enumerate(trace_store_forecast):
                if 'per_band_forecast' in node:
                    print(f"Node {i}: per_band_forecast shape: {node['per_band_forecast'].shape}")
                if 'forecast_sum' in node:
                    print(f"Node {i}: forecast_sum shape: {node['forecast_sum'].shape}")
        
    except Exception as e:
        print(f"Error in forecast mode: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== Test Complete ===")

if __name__ == "__main__":
    test_trace_mode()

