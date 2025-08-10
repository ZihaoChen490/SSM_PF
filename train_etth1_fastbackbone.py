#!/usr/bin/env python3
"""
Training script for ETTh1 dataset using FastBackbone (TCN) for 100 epochs on 4 GPUs
"""
import os
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import argparse
from pathlib import Path
import yaml
from datetime import datetime

# Add src to path
sys.path.append('src')

from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.utils.tools import dotdict

def setup_ddp(rank, world_size):
    """Setup distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup_ddp():
    """Cleanup distributed training"""
    dist.destroy_process_group()

def create_etth1_config():
    """Create configuration for ETTh1 training with FastBackbone"""
    config = dotdict({
        # Model configuration
        'model': 'exp_dynamight',
        'model_type': 'exp_dynamight',
        'diffusion_config': 'linear_beta_schedule',
        
        # Model parameters
        'model_params': {
            'use_features': False,
            'use_lags': False,
            'normalization': 'none',
            'init_skip': True,
            'num_components': 5,
            'diffusion_mode': 'conditional',
            'use_warmup_padding': False,
            'warmup_padding_epochs': 3,
        },
        
        # Encoder configuration
        'encoder_type': 'mixture',
        'encoder_kwargs': {},
        
        # Data configuration
        'data': {
            'dataset': 'ETTh1',
            'root_path': './temp/datasets/ETTh1',
            'data_path': 'ETTh1.csv',
            'features': 'S',
            'target': 'OT',
            'freq': 'h',
            'context_length': 96,
            'prediction_length': 24,
            'label_length': 24,
            'embed': 'timeF',
            'setup': 'forecasting',
            'batch_size': 32,
            'num_workers': 4,
        },
        
        # Training configuration
        'train': {
            'epochs': 100,
            'learning_rate': 1e-3,
            'seasonal_patterns': None,
        },
        
        # Optimizer configuration
        'optimizer': {
            'lr': 1e-3,
        },
        
        # Device configuration
        'device_config': {
            'device': 'cuda',
        },
        
        # Logging configuration
        'log_dir': f'./logs/etth1_fastbackbone_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'num_channels': 1,
        'num_features': 0,
        'lr': 1e-3,
    })
    
    return config

def train_worker(rank, world_size, config):
    """Training worker for distributed training"""
    print(f"Starting training on rank {rank}/{world_size}")
    
    # Setup distributed training
    setup_ddp(rank, world_size)
    
    # Set device
    device = torch.device(f'cuda:{rank}')
    config.device_config.device = device
    
    # Create experiment
    exp = Exp_Long_Term_Forecast(config)
    
    # Set distributed training
    exp.model = DDP(exp.model, device_ids=[rank])
    
    # Get data loaders with distributed sampling
    train_dataset, train_loader = exp._get_data('train')
    val_dataset, val_loader = exp._get_data('val')
    test_dataset, test_loader = exp._get_data('test')
    
    # Create distributed samplers
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, shuffle=False)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)
    
    # Update data loaders with distributed samplers
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        sampler=val_sampler,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.data.batch_size,
        sampler=test_sampler,
        num_workers=config.data.num_workers,
        pin_memory=True
    )
    
    print(f"Rank {rank}: Starting training for {config.train.epochs} epochs")
    print(f"Rank {rank}: Train samples: {len(train_dataset)}")
    print(f"Rank {rank}: Val samples: {len(val_dataset)}")
    print(f"Rank {rank}: Test samples: {len(test_dataset)}")
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(config.train.epochs):
        # Set epoch for distributed sampler
        train_sampler.set_epoch(epoch)
        
        # Training
        exp.model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            if isinstance(batch, (list, tuple)):
                batch = [b.to(device) for b in batch]
            else:
                batch = batch.to(device)
            
            # Forward pass and loss calculation
            loss = exp.model.module.training_step(batch, batch_idx)
            train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 10 == 0 and rank == 0:
                print(f"Epoch {epoch+1}/{config.train.epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        # Validation
        exp.model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if isinstance(batch, (list, tuple)):
                    batch = [b.to(device) for b in batch]
                else:
                    batch = batch.to(device)
                
                loss = exp.model.module.validation_step(batch, batch_idx)
                val_loss += loss.item()
                val_batches += 1
        
        # Calculate average losses
        avg_train_loss = train_loss / train_batches
        avg_val_loss = val_loss / val_batches
        
        # Log results (only on rank 0)
        if rank == 0:
            print(f"Epoch {epoch+1}/{config.train.epochs}")
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss: {avg_val_loss:.4f}")
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(exp.model.module.state_dict(), 
                          f"{config.log_dir}/best_model_rank{rank}.pth")
                print(f"  New best model saved! Val Loss: {best_val_loss:.4f}")
        
        # Synchronize across processes
        dist.barrier()
    
    # Test on best model
    if rank == 0:
        print("Loading best model for testing...")
        exp.model.module.load_state_dict(
            torch.load(f"{config.log_dir}/best_model_rank{rank}.pth")
        )
    
    exp.model.eval()
    test_loss = 0.0
    test_batches = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if isinstance(batch, (list, tuple)):
                batch = [b.to(device) for b in batch]
            else:
                batch = batch.to(device)
            
            loss = exp.model.module.validation_step(batch, batch_idx)
            test_loss += loss.item()
            test_batches += 1
    
    avg_test_loss = test_loss / test_batches
    
    if rank == 0:
        print(f"Final Test Loss: {avg_test_loss:.4f}")
        print(f"Best Val Loss: {best_val_loss:.4f}")
    
    # Cleanup
    cleanup_ddp()

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train ETTh1 with FastBackbone')
    parser.add_argument('--world_size', type=int, default=4, help='Number of GPUs')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    args = parser.parse_args()
    
    # Create configuration
    config = create_etth1_config()
    config.train.epochs = args.epochs
    
    # Create log directory
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Save configuration
    with open(f"{config.log_dir}/config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration saved to {config.log_dir}/config.yaml")
    print(f"Training for {config.train.epochs} epochs on {args.world_size} GPUs")
    print(f"Using FastBackbone (TCN) for encoder, discriminator, and denoiser")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Please check your GPU setup.")
        return
    
    # Check number of available GPUs
    num_gpus = torch.cuda.device_count()
    if num_gpus < args.world_size:
        print(f"Warning: Requested {args.world_size} GPUs but only {num_gpus} available")
        args.world_size = num_gpus
    
    print(f"Using {args.world_size} GPUs: {list(range(args.world_size))}")
    
    # Start distributed training
    import torch.multiprocessing as mp
    mp.spawn(
        train_worker,
        args=(args.world_size, config),
        nprocs=args.world_size,
        join=True
    )

if __name__ == "__main__":
    main()

