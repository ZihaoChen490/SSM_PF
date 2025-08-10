#!/usr/bin/env python3
"""
Quick performance test of improved DPVAE model
"""
import torch
import torch.nn.functional as F
import time
from src.arch.fast_backbone import FastBackbone
from src.arch.encoder import DynamightEncoder
from src.arch.denoiser import DynamightDenoiser

def benchmark_improved_model():
    """Benchmark the improved model components"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")
    
    # Test parameters
    batch_size = 32
    seq_len = 96
    hidden_size = 128
    num_features = 4
    
    # Test data
    x = torch.randn(batch_size, seq_len, 1).to(device)
    t = torch.zeros(batch_size, dtype=torch.long).to(device)
    features = torch.randn(batch_size, seq_len, num_features).to(device)
    
    print(f"Input shape: {x.shape}")
    print(f"Features shape: {features.shape}")
    
    # Test FastBackbone with improved feature handling
    print("\n=== Testing Improved FastBackbone ===")
    backbone = FastBackbone(
        input_dim=1,
        hidden_dim=hidden_size,
        output_dim=hidden_size,
        step_emb=128,
        num_residual_blocks=4,
        num_features=num_features,
        residual_block="tcn",
        dropout=0.1,
        init_skip=True,
        kernel_size=5,
        causal=False
    ).to(device)
    
    # Warmup
    for _ in range(5):
        _ = backbone(x, t, features)
    
    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(100):
        output = backbone(x, t, features)
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 100
    print(f"FastBackbone (TCN) - Avg forward pass: {avg_time*1000:.2f} ms")
    print(f"Output shape: {output.shape}")
    
    # Test encoder
    print("\n=== Testing Improved Encoder ===")
    encoder = DynamightEncoder(
        input_dim=1,
        hidden_dim=hidden_size,
        output_dim=hidden_size,
        step_emb=128,
        num_residual_blocks=4,
        num_features=num_features,
        num_components=3,
        residual_block='tcn',
        dropout=0.1,
        init_skip=True
    ).to(device)
    
    # Warmup
    for _ in range(5):
        _ = encoder(x, t, features)
    
    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(100):
        z, *enc_outputs = encoder(x, t, features)
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 100
    print(f"Encoder - Avg forward pass: {avg_time*1000:.2f} ms")
    print(f"Latent shape: {z.shape}")
    
    # Test denoiser
    print("\n=== Testing Improved Denoiser ===")
    denoiser = DynamightDenoiser(
        input_dim=hidden_size,
        hidden_dim=hidden_size,
        output_dim=1,
        step_emb=128,
        num_residual_blocks=4,
        num_features=num_features,
        residual_block="tcn",
        dropout=0.1,
        init_skip=True,
        kernel_size=5,
        causal=False
    ).to(device)
    
    # Warmup
    for _ in range(5):
        _ = denoiser(z, t, features)
    
    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(100):
        output = denoiser(z, t, features)
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / 100
    print(f"Denoiser - Avg forward pass: {avg_time*1000:.2f} ms")
    print(f"Output shape: {output.shape}")
    
    # Parameter count
    total_params = sum(p.numel() for p in backbone.parameters())
    encoder_params = sum(p.numel() for p in encoder.parameters())
    denoiser_params = sum(p.numel() for p in denoiser.parameters())
    
    print(f"\n=== Parameter Counts ===")
    print(f"FastBackbone: {total_params:,}")
    print(f"Encoder: {encoder_params:,}")
    print(f"Denoiser: {denoiser_params:,}")
    print(f"Total: {total_params + encoder_params + denoiser_params:,}")
    
    return {
        'backbone_time': avg_time,
        'encoder_time': avg_time,
        'denoiser_time': avg_time,
        'total_params': total_params + encoder_params + denoiser_params
    }

if __name__ == "__main__":
    results = benchmark_improved_model()
    print(f"\n✅ Benchmark completed successfully!")
