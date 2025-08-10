#!/usr/bin/env python3
"""
Run ETTh1 training with FastBackbone (TCN) for 100 epochs using the existing framework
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

def create_etth1_fastbackbone_config():
    """Create configuration for ETTh1 training with FastBackbone"""
    config = {
        # Model configuration
        'model': {
            'type': 'exp_dynamight',
            'encoder_type': 'mixture',
            'encoder_kwargs': {
                'dropout': 0.1,
            },
            'params': {
                'hidden_size': 128,
                'num_layers': 4,
                'dropout': 0.1,
                'enc_in': 1,
                'c_out': 1,
                'diffusion_mode': 'conditional',
                'num_components': 5,
                'use_features': False,
                'use_lags': False,
                'normalization': 'none',
                'init_skip': True,
                'use_warmup_padding': False,
                'warmup_padding_epochs': 3,
            },
        },
        'diffusion_config': 'diffusion_small_config',
        

        
        # Data configuration
        'data': {
            'dataset': 'ETTh1',
            'root_path': './temp/datasets/ETT-small',
            'data_path': 'ETTh1.csv',
            'features': 'S',
            'target': 'OT',
            'freq': 'H',
            'context_length': 96,
            'prediction_length': 24,
            'label_length': 0,
            'embed': 'timeF',
            'setup': 'forecasting',
            'batch_size': 64,
            'num_workers': 4,
            'num_batches_per_epoch': 100,
            'augmentation_ratio': 0,
            'channel_group_size': 1,
        },
        
        # Training configuration
        'train': {
            'max_epochs': 100,
            'learning_rate': 1e-3,
            'gradient_clip_val': 1.0,
            'use_validation_set': True,
            'seasonal_patterns': 'hourly',
            'fast_dev_run': False,
            'patience': 50,
            'use_amp': True,
            'lradj': 'type1',
            'inverse': False,
            'use_dtw': False,
            'precision_mode': 'mixed16',
            'check_val_every_n_epoch': 2,
            'eval_every': 5,
        },
        
        # Optimizer configuration
        'optimizer': {
            'name': 'adam',
            'lr': 1e-3,
        },
        
        # Scheduler configuration
        'scheduler': {
            'name': 'OneCycleLR',
            'max_lr': 5e-4,
        },
        
        # Device configuration
        'device_config': {
            'use_gpu': True,
            'gpu': 0,
            'multi_gpu': True,
            'precision': 32,
            'device': 'cuda',
            'gpu_type': 'cuda',
            'use_multi_gpu': True,
            'devices': [0, 1, 2, 3] if torch.cuda.device_count() >= 4 else None,
        },
        
        # Logging configuration
        'log_dir': f'./temp/logs/etth1_fastbackbone_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'num_channels': 1,
        'num_features': 0,
        'lr': 1e-3,
        
        # Callbacks
        'callbacks': {
            'early_stopping': {
                'enabled': True,
                'monitor': 'val_pretrain_mse',
                'mode': 'min',
                'patience': 50,
            },
            'model_checkpoint': {
                'enabled': True,
                'monitor': 'val_pretrain_mse',
                'mode': 'min',
                'save_top_k': 1,
            },
            'rich_progress_bar': {
                'enabled': True,
            },
        },
        
        # WandB configuration
        'wandb': {
            'enable': False,
            'project': 'diffbyol',
            'entity': '956646192',
            'name': 'etth1_fastbackbone_tcn',
        },
        
        # Runtime configuration
        'run_mode': 'pretrain',
        'stage': 'pretrain',
        'task_name': 'long_term_forecast',
        'model_id': 'ETTh1_96_24_fastbackbone',
        'is_training': 1,
        'seed': 42,
    }
    
    return config

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train ETTh1 with FastBackbone')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--gpus', type=int, default=4, help='Number of GPUs to use')
    args = parser.parse_args()
    
    # Create configuration
    config = create_etth1_fastbackbone_config()
    config['train']['max_epochs'] = args.epochs
    config['data']['batch_size'] = args.batch_size
    config['lr'] = args.lr
    config['optimizer']['lr'] = args.lr
    
    # Set GPU configuration
    num_gpus = min(args.gpus, torch.cuda.device_count())
    if num_gpus > 1:
        config['device_config']['devices'] = list(range(num_gpus))
        config['device_config']['multi_gpu'] = True
        config['device_config']['use_multi_gpu'] = True
    else:
        config['device_config']['devices'] = None
        config['device_config']['multi_gpu'] = False
        config['device_config']['use_multi_gpu'] = False
    
    # Create log directory
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Save configuration
    with open(f"{config['log_dir']}/config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration saved to {config['log_dir']}/config.yaml")
    print(f"Training for {config['train']['max_epochs']} epochs")
    print(f"Using FastBackbone (TCN) for encoder, discriminator, and denoiser")
    print(f"Batch size: {config['data']['batch_size']}")
    print(f"Learning rate: {config['lr']}")
    print(f"Using {num_gpus} GPUs: {config['device_config']['devices']}")
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("CUDA is not available. Please check your GPU setup.")
        return
    
    # Convert to dotdict for the experiment (recursive conversion)
    def dict_to_dotdict(d):
        if isinstance(d, dict):
            return dotdict({k: dict_to_dotdict(v) for k, v in d.items()})
        return d
    
    config_dotdict = dict_to_dotdict(config)
    
    # Create experiment
    exp = Exp_Long_Term_Forecast(config_dotdict)
    
    # Start training
    print("Starting training...")
    exp.train()
    
    print("Training completed!")
    print(f"Results saved to: {config.log_dir}")

if __name__ == "__main__":
    main()
