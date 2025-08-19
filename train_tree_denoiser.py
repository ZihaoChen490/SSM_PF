#!/usr/bin/env python3
"""
Training script for the Tree Edit Denoiser
Learns to reverse discrete edits on D-PAD tree structures
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import List, Tuple, Dict
import argparse
import os
from tqdm import tqdm

from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.tree_diffusion import TreeEditDenoiser, TreeEdit, generate_random_edits, anytime_search
from src.data.data_factory import data_provider

class TreeEditDataset(Dataset):
    """Dataset for training the tree edit denoiser"""
    
    def __init__(self, base_model, data_loader, num_samples=1000, max_edits=5):
        self.base_model = base_model
        self.data_loader = data_loader
        self.num_samples = num_samples
        self.max_edits = max_edits
        
        # Generate training samples
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        """Generate training samples by corrupting trees and computing reverse edits"""
        samples = []
        
        print("Generating training samples...")
        for i in tqdm(range(self.num_samples)):
            # Get a random batch
            batch = next(iter(self.data_loader))
            
            # Serialize the clean tree
            clean_tree_state = self.base_model.serialize()
            
            # Generate random edits
            num_edits = np.random.randint(1, self.max_edits + 1)
            edits = generate_random_edits(clean_tree_state, num_edits)
            
            # Apply edits to create corrupted tree
            corrupted_model = self._copy_model(self.base_model)
            for edit in edits:
                corrupted_model.apply_edit(edit)
            
            # Compute execution features
            with torch.no_grad():
                pred_clean = self.base_model(batch[0])
                pred_corrupted = corrupted_model(batch[0])
                
                residual_clean = pred_clean - batch[1]
                residual_corrupted = pred_corrupted - batch[1]
                
                # FFT features
                fft_clean = torch.fft.rfft(residual_clean, dim=1).abs().mean(dim=(0, 2))
                fft_corrupted = torch.fft.rfft(residual_corrupted, dim=1).abs().mean(dim=(0, 2))
            
            # Create sample
            sample = {
                'clean_tree_state': clean_tree_state,
                'corrupted_tree_state': corrupted_model.serialize(),
                'edits': edits,
                'residual_clean': residual_clean.mean().item(),
                'residual_corrupted': residual_corrupted.mean().item(),
                'fft_clean': fft_clean[:64].cpu().numpy(),
                'fft_corrupted': fft_corrupted[:64].cpu().numpy(),
                'batch': batch
            }
            
            samples.append(sample)
        
        return samples
    
    def _copy_model(self, model):
        """Create a copy of the model for editing"""
        # This is a simplified copy - in practice you'd want deep copy
        return model
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Convert to tensors
        ast_tokens = torch.zeros(32, dtype=torch.long)  # Placeholder AST encoding
        residual_feats = torch.tensor([sample['residual_corrupted']], dtype=torch.float)
        fft_feats = torch.tensor(sample['fft_corrupted'], dtype=torch.float)
        
        # Create target for edit prediction
        edit_target = torch.zeros(6)  # 6 edit types
        if sample['edits']:
            edit_type = sample['edits'][0].op
            edit_types = ["route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"]
            if edit_type in edit_types:
                edit_target[edit_types.index(edit_type)] = 1.0
        
        return {
            'ast_tokens': ast_tokens,
            'residual_feats': residual_feats,
            'fft_feats': fft_feats,
            'edit_target': edit_target,
            'sample': sample
        }

def train_denoiser(args):
    """Train the tree edit denoiser"""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create base D-PAD model
    base_model = DPADIMFTree(
        output_len=args.pred_len,
        input_len=args.context_len,
        input_dim=args.input_dim,
        enc_hidden=args.enc_hidden,
        dec_hidden=args.dec_hidden,
        num_levels=args.num_levels,
        dropout=args.dropout,
        K_IMP=args.K_IMP,
        RIN=args.RIN
    ).to(device)
    
    # Load pretrained weights if available
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        print(f"Loading pretrained weights from {args.pretrained_path}")
        base_model.load_state_dict(torch.load(args.pretrained_path, map_location=device))
    
    # Create data loader - need to create proper args structure
    from omegaconf import DictConfig
    import argparse
    
    # Create a mock config structure that data_provider expects
    class MockConfig:
        def __init__(self, args):
            self.data = argparse.Namespace()
            self.data.dataset = 'ETTh1'
            self.data.root_path = './temp/datasets/ETT-small'
            self.data.data_path = 'ETTh1.csv'
            self.data.context_length = args.context_len
            self.data.prediction_length = args.pred_len
            self.data.label_length = args.pred_len  # Add this
            self.data.features = 'M'
            self.data.target = 'OT'
            self.data.batch_size = args.batch_size
            self.data.num_workers = args.num_workers
            self.data.freq = 'h'
            self.data.inverse = False
            self.data.embed = 'timeF'
            self.data.enc_in = args.input_dim
            self.data.dec_in = args.input_dim
            self.data.c_out = args.input_dim
            self.data.factor = 5
            self.data.dropout = args.dropout
            self.data.activation = 'gelu'
            self.data.output_attention = False
            self.data.distil = True
            self.data.mix = True
            self.data.padding = 0
            self.data.train_ratio = 0.7
            self.data.val_ratio = 0.1
            self.data.test_ratio = 0.2
            self.data.setup = 'forecasting'  # Add this
            self.train = argparse.Namespace()
            self.train.seasonal_patterns = None  # Add this
    
    mock_config = MockConfig(args)
    data_loader = data_provider(mock_config, 'train')
    
    # Create dataset
    dataset = TreeEditDataset(
        base_model=base_model,
        data_loader=data_loader,
        num_samples=args.num_samples,
        max_edits=args.max_edits
    )
    
    # Create data loader for training
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    
    # Create denoiser
    denoiser = TreeEditDenoiser(
        vocab_size=args.vocab_size,
        max_nodes=args.max_nodes,
        hidden_dim=args.hidden_dim
    ).to(device)
    
    # Create optimizer
    optimizer = optim.Adam(denoiser.parameters(), lr=args.learning_rate)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print("Starting training...")
    for epoch in range(args.epochs):
        denoiser.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            # Move to device
            ast_tokens = batch['ast_tokens'].to(device)
            residual_feats = batch['residual_feats'].to(device)
            fft_feats = batch['fft_feats'].to(device)
            edit_target = batch['edit_target'].to(device)
            
            # Forward pass
            outputs = denoiser(ast_tokens, residual_feats, fft_feats)
            
            # Compute loss
            loss = criterion(outputs['edit_type'], edit_target.argmax(dim=1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % args.log_interval == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.6f}")
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} completed. Average loss: {avg_loss:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(args.save_dir, f"denoiser_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': denoiser.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")

def test_anytime_search(args):
    """Test the anytime search with discrete diffusion"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = DPADIMFTree(
        output_len=args.pred_len,
        input_len=args.context_len,
        input_dim=args.input_dim,
        enc_hidden=args.enc_hidden,
        dec_hidden=args.dec_hidden,
        num_levels=args.num_levels,
        dropout=args.dropout,
        K_IMP=args.K_IMP,
        RIN=args.RIN
    ).to(device)
    
    # Load pretrained weights
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        model.load_state_dict(torch.load(args.pretrained_path, map_location=device))
    
    # Create denoiser
    denoiser = TreeEditDenoiser(
        vocab_size=args.vocab_size,
        max_nodes=args.max_nodes,
        hidden_dim=args.hidden_dim
    ).to(device)
    
    # Load trained denoiser
    if args.denoiser_path and os.path.exists(args.denoiser_path):
        checkpoint = torch.load(args.denoiser_path, map_location=device)
        denoiser.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded denoiser from {args.denoiser_path}")
    
    # Create test data loader - need to create proper args structure
    from omegaconf import DictConfig
    import argparse
    
    # Create a mock config structure that data_provider expects
    class MockConfig:
        def __init__(self, args):
            self.data = argparse.Namespace()
            self.data.dataset = 'ETTh1'
            self.data.root_path = './temp/datasets/ETT-small'
            self.data.data_path = 'ETTh1.csv'
            self.data.context_length = args.context_len
            self.data.prediction_length = args.pred_len
            self.data.label_length = args.pred_len  # Add this
            self.data.features = 'M'
            self.data.target = 'OT'
            self.data.batch_size = args.batch_size
            self.data.num_workers = args.num_workers
            self.data.freq = 'h'
            self.data.inverse = False
            self.data.embed = 'timeF'
            self.data.enc_in = args.input_dim
            self.data.dec_in = args.input_dim
            self.data.c_out = args.input_dim
            self.data.factor = 5
            self.data.dropout = args.dropout
            self.data.activation = 'gelu'
            self.data.output_attention = False
            self.data.distil = True
            self.data.mix = True
            self.data.padding = 0
            self.data.train_ratio = 0.7
            self.data.val_ratio = 0.1
            self.data.test_ratio = 0.2
            self.data.setup = 'forecasting'  # Add this
            self.train = argparse.Namespace()
            self.train.seasonal_patterns = None  # Add this
    
    mock_config = MockConfig(args)
    test_loader = data_provider(mock_config, 'test')
    
    # Run anytime search
    print("Running anytime search...")
    for batch_idx, batch in enumerate(test_loader):
        if batch_idx >= args.num_test_samples:
            break
        
        print(f"\n--- Test Sample {batch_idx + 1} ---")
        
        # Run anytime search
        best_model, best_score = anytime_search(
            model=model,
            denoiser=denoiser,
            batch=batch,
            max_iterations=args.max_iterations,
            discrete_steps=args.discrete_steps,
            continuous_steps=args.continuous_steps
        )
        
        print(f"Final best score: {best_score:.6f}")

def main():
    parser = argparse.ArgumentParser(description='Train Tree Edit Denoiser')
    
    # Model parameters
    parser.add_argument('--pred_len', type=int, default=96, help='Prediction length')
    parser.add_argument('--context_len', type=int, default=336, help='Context length')
    parser.add_argument('--input_dim', type=int, default=7, help='Input dimension')
    parser.add_argument('--enc_hidden', type=int, default=512, help='Encoder hidden size')
    parser.add_argument('--dec_hidden', type=int, default=512, help='Decoder hidden size')
    parser.add_argument('--num_levels', type=int, default=3, help='Number of tree levels')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--K_IMP', type=int, default=6, help='Number of IMFs')
    parser.add_argument('--RIN', type=int, default=0, help='RIN flag')
    
    # Denoiser parameters
    parser.add_argument('--vocab_size', type=int, default=100, help='Vocabulary size')
    parser.add_argument('--max_nodes', type=int, default=32, help='Maximum number of nodes')
    parser.add_argument('--hidden_dim', type=int, default=384, help='Hidden dimension')
    
    # Training parameters
    parser.add_argument('--num_samples', type=int, default=1000, help='Number of training samples')
    parser.add_argument('--max_edits', type=int, default=5, help='Maximum edits per sample')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--log_interval', type=int, default=10, help='Log interval')
    parser.add_argument('--save_interval', type=int, default=10, help='Save interval')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/denoiser', help='Save directory')
    
    # Paths
    parser.add_argument('--pretrained_path', type=str, default=None, help='Path to pretrained model')
    parser.add_argument('--denoiser_path', type=str, default=None, help='Path to trained denoiser')
    
    # Test parameters
    parser.add_argument('--num_test_samples', type=int, default=5, help='Number of test samples')
    parser.add_argument('--max_iterations', type=int, default=10, help='Maximum iterations for anytime search')
    parser.add_argument('--discrete_steps', type=int, default=3, help='Discrete steps per iteration')
    parser.add_argument('--continuous_steps', type=int, default=5, help='Continuous steps per iteration')
    
    # Mode
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'], help='Training or testing mode')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.mode == 'train':
        train_denoiser(args)
    elif args.mode == 'test':
        test_anytime_search(args)

if __name__ == '__main__':
    main()
