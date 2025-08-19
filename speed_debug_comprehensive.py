#!/usr/bin/env python3
"""
Comprehensive speed debugging script - merges all previous tests
"""

import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import time
import argparse
import numpy as np

# Optimize for speed
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.D_PAD_SEBlock import DPAD_SE
from src.data.ETT_data_loader import Dataset_ETT_hour
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import Adam
import torch.nn as nn

def test_model_forward_speed():
    """Test just the model forward pass speed"""
    print("Testing Model Forward Pass Speed")
    print("="*50)
    
    # ETTh1 parameters
    B, N, T, P = 512, 7, 336, 96
    hidden, levels, K = 336, 2, 6
    
    # Test our model
    print("\n1. Our DPADIMFTree:")
    our_model = DPADIMFTree(
        output_len=P, input_len=T, input_dim=N, 
        enc_hidden=hidden, dec_hidden=hidden, 
        num_levels=levels, dropout=0.5, K_IMP=K, RIN=0
    ).cuda().eval()
    
    x = torch.randn(B, T, N).cuda()
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = our_model(x)
    
    torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = our_model(x)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    our_time = (end_time - start_time) / 100
    print(f"Our model: {our_time*1000:.2f} ms")
    
    # Test original D-PAD
    print("\n2. Original DPAD_SE:")
    their_model = DPAD_SE(
        output_len=P, input_len=T, input_dim=N, 
        enc_hidden=hidden, dec_hidden=hidden, 
        num_levels=levels, dropout=0.5, K_IMP=K, RIN=0
    ).cuda().eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = their_model(x)
    
    torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = their_model(x)
    
    torch.cuda.synchronize()
    end_time = time.time()
    
    their_time = (end_time - start_time) / 100
    print(f"Original D-PAD: {their_time*1000:.2f} ms")
    
    speedup = their_time / our_time
    print(f"\nSpeed comparison: Original D-PAD is {speedup:.2f}x faster")
    
    return our_time, their_time

def test_parallel_processing(rank, world_size, args):
    """Test parallel processing with detailed logging"""
    # Initialize distributed training
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    print(f"[Rank {rank}] Starting on GPU {rank}")
    
    # Model parameters
    input_dim = 7  # ETTh1 multivariate
    input_len = 336
    output_len = 96
    hidden_size = 336
    num_levels = 2
    dropout = 0.5
    K_IMF = 6
    
    # Create model
    model = DPADIMFTree(
        output_len=output_len,
        input_len=input_len,
        input_dim=input_dim,
        enc_hidden=hidden_size,
        dec_hidden=hidden_size,
        num_levels=num_levels,
        dropout=dropout,
        K_IMP=K_IMF,
        RIN=0
    ).cuda(rank)
    
    # Wrap with DDP
    model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    
    print(f"[Rank {rank}] Model created on GPU {rank}")
    
    # Create datasets
    train_dataset = Dataset_ETT_hour(
        root_path="./temp/datasets/ETT-small",
        data_path="ETTh1.csv",
        flag='train',
        size=[input_len, output_len, output_len],
        features='M',
        target='OT'
    )
    
    # Create distributed sampler
    train_sampler = DistributedSampler(
        train_dataset, 
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    
    # Create data loader
    batch_size_per_gpu = args.batch_size // world_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_per_gpu,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )
    
    print(f"[Rank {rank}] DataLoader created, {len(train_loader)} batches")
    
    # Optimizer and criterion
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # Training loop
    model.train()
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        
        epoch_start = time.time()
        total_loss = 0.0
        num_batches = 0
        
        print(f"[Rank {rank}] Starting epoch {epoch+1}")
        
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            batch_start = time.time()
            
            batch_x = batch_x.float().cuda(rank, non_blocking=True)
            batch_y = batch_y.float().cuda(rank, non_blocking=True)
            
            # Forward pass
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y[:, -output_len:, :])
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            batch_time = time.time() - batch_start
            total_loss += loss.item()
            num_batches += 1
            
            # Print from ALL ranks to see if they're working
            if batch_idx % 5 == 0:  # Print every 5th batch from all ranks
                print(f"[Rank {rank}] Batch {batch_idx}/{len(train_loader)}, "
                      f"Loss: {loss.item():.6f}, Time: {batch_time:.3f}s")
        
        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / num_batches
        
        print(f"[Rank {rank}] Epoch {epoch+1} completed in {epoch_time:.2f}s, "
              f"Avg Loss: {avg_loss:.6f}, Batches: {num_batches}")
    
    # Cleanup
    dist.destroy_process_group()

def test_single_gpu_performance():
    """Test single GPU performance"""
    print("\n" + "="*60)
    print("Single GPU Performance Test")
    print("="*60)
    
    # Model parameters
    input_dim = 7
    input_len = 336
    output_len = 96
    hidden_size = 336
    num_levels = 2
    dropout = 0.5
    K_IMF = 6
    
    # Create model
    model = DPADIMFTree(
        output_len=output_len,
        input_len=input_len,
        input_dim=input_dim,
        enc_hidden=hidden_size,
        dec_hidden=hidden_size,
        num_levels=num_levels,
        dropout=dropout,
        K_IMP=K_IMF,
        RIN=0
    ).cuda().train()
    
    # Create dataset
    train_dataset = Dataset_ETT_hour(
        root_path="./temp/datasets/ETT-small",
        data_path="ETTh1.csv",
        flag='train',
        size=[input_len, output_len, output_len],
        features='M',
        target='OT'
    )
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=512,  # Full batch size
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )
    
    print(f"Dataset size: {len(train_dataset)}")
    print(f"Number of batches: {len(train_loader)}")
    
    # Optimizer and criterion
    optimizer = Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    
    # Training loop
    model.train()
    for epoch in range(1):
        epoch_start = time.time()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            batch_x = batch_x.float().cuda()
            batch_y = batch_y.float().cuda()
            
            # Forward pass
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y[:, -output_len:, :])
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 5 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}")
        
        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / num_batches
        
        print(f"Single GPU epoch completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.6f}")
        print(f"Average batch time: {epoch_time/num_batches:.3f}s")
    
    return epoch_time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--gpus', type=str, default='0,1,2,3')
    parser.add_argument('--test_mode', type=str, default='all', 
                       choices=['forward', 'parallel', 'single', 'all'])
    args = parser.parse_args()
    
    print("Comprehensive Speed Debugging")
    print("="*60)
    
    if args.test_mode in ['forward', 'all']:
        # Test forward pass speeds
        our_forward, their_forward = test_model_forward_speed()
        
        if our_forward > their_forward * 1.5:
            print("🚨 Our model forward pass is significantly slower!")
        else:
            print("✅ Forward pass speeds are comparable")
    
    if args.test_mode in ['single', 'all']:
        # Test single GPU performance
        single_gpu_time = test_single_gpu_performance()
        print(f"\nSingle GPU time: {single_gpu_time:.2f}s")
        
        if single_gpu_time > 10:
            print("🚨 Single GPU performance is slow!")
        else:
            print("✅ Single GPU performance is reasonable")
    
    if args.test_mode in ['parallel', 'all']:
        # Test parallel processing
        devices = [int(x) for x in args.gpus.split(',')]
        world_size = len(devices)
        
        # Set environment variables
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
        
        print(f"\nTesting parallel processing with {world_size} GPUs: {devices}")
        print(f"Batch size per GPU: {args.batch_size // world_size}")
        
        # Spawn processes
        mp.spawn(
            test_parallel_processing,
            args=(world_size, args),
            nprocs=world_size,
            join=True
        )
    
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print("All tests completed. Check the output above for performance analysis.")

if __name__ == '__main__':
    main()


