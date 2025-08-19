#!/usr/bin/env python3
"""
Simplified training script that bypasses Hydra complexity for speed
"""

import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
import time

# Optimize for speed
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

from src.arch.dpad_imf_tree import DPADIMFTree
from src.data.ETT_data_loader import Dataset_ETT_hour
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import Adam
import torch.nn as nn

def _main_worker(rank, world_size, args):
    # Initialize distributed training
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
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
    
    # Create datasets
    train_dataset = Dataset_ETT_hour(
        root_path="./temp/datasets/ETT-small",
        data_path="ETTh1.csv",
        flag='train',
        size=[input_len, output_len, output_len],
        features='M',
        target='OT'
    )
    
    val_dataset = Dataset_ETT_hour(
        root_path="./temp/datasets/ETT-small",
        data_path="ETTh1.csv",
        flag='val',
        size=[input_len, output_len, output_len],
        features='M',
        target='OT'
    )
    
    # Create distributed samplers
    train_sampler = DistributedSampler(
        train_dataset, 
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size // world_size,  # Divide batch size across GPUs
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size // world_size,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )
    
    # Optimizer and criterion
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # Training loop
    model.train()
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)  # Important for proper shuffling
        
        epoch_start = time.time()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            batch_x = batch_x.float().cuda(rank, non_blocking=True)
            batch_y = batch_y.float().cuda(rank, non_blocking=True)
            
            # Forward pass
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y[:, -output_len:, :])  # Only predict the last output_len steps
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if rank == 0 and batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.6f}")
        
        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / num_batches
        
        if rank == 0:
            print(f"Epoch {epoch+1} completed in {epoch_time:.2f}s, Avg Loss: {avg_loss:.6f}")
    
    # Cleanup
    dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--gpus', type=str, default='0,1,2,3')
    args = parser.parse_args()
    
    # Parse GPU devices
    devices = [int(x) for x in args.gpus.split(',')]
    world_size = len(devices)
    
    # Set environment variables
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    print(f"Starting training with {world_size} GPUs: {devices}")
    print(f"Batch size per GPU: {args.batch_size // world_size}")
    
    # Spawn processes
    mp.spawn(
        _main_worker,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )

if __name__ == '__main__':
    main()
