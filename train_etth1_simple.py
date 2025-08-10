#!/usr/bin/env python3
"""
Simple training script for ETTh1 dataset using FastBackbone (TCN) for 100 epochs
"""
import os
import sys
import torch
import argparse
from pathlib import Path
import yaml
from datetime import datetime

# Add src to path
sys.path.append('src')

from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from src.utils.tools import dotdict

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

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train ETTh1 with FastBackbone')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    args = parser.parse_args()
    
    # Create configuration
    config = create_etth1_config()
    config.train.epochs = args.epochs
    config.data.batch_size = args.batch_size
    config.lr = args.lr
    config.optimizer.lr = args.lr
    
    # Create log directory
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Save configuration
    with open(f"{config.log_dir}/config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration saved to {config.log_dir}/config.yaml")
    print(f"Training for {config.train.epochs} epochs")
    print(f"Using FastBackbone (TCN) for encoder, discriminator, and denoiser")
    print(f"Batch size: {config.data.batch_size}")
    print(f"Learning rate: {config.lr}")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Please check your GPU setup.")
        return
    
    # Check number of available GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    
    # Create experiment
    exp = Exp_Long_Term_Forecast(config)
    
    # Use DataParallel if multiple GPUs are available
    if num_gpus > 1:
        print(f"Using DataParallel with {num_gpus} GPUs")
        exp.model = torch.nn.DataParallel(exp.model)
    
    # Start training
    print("Starting training...")
    exp.train()
    
    print("Training completed!")
    print(f"Results saved to: {config.log_dir}")

if __name__ == "__main__":
    main()

