#!/usr/bin/env python3
"""
Simplified training script for the Tree Edit Denoiser
Uses synthetic data instead of complex data factory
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
from src.arch.tree_diffusion import TreeEditDenoiser, TreeEdit, generate_random_edits

class SimpleTreeEditDataset(Dataset):
    """Simplified dataset for training the tree edit denoiser"""
    
    def __init__(self, num_samples=1000, max_edits=5):
        self.num_samples = num_samples
        self.max_edits = max_edits
        
        # Create a base model for generating samples
        self.base_model = DPADIMFTree(
            output_len=96,
            input_len=336,
            input_dim=7,
            enc_hidden=512,
            dec_hidden=512,
            num_levels=3,
            dropout=0.1,
            K_IMP=6
        )
        
        # Generate training samples
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        """Generate training samples using synthetic data"""
        samples = []
        
        print("Generating training samples...")
        for i in tqdm(range(self.num_samples)):
            # Create synthetic batch
            batch_size = np.random.randint(2, 8)
            x = torch.randn(batch_size, 336, 7)  # [B, T, N]
            y = torch.randn(batch_size, 96, 7)   # [B, P, N]
            batch = (x, y)
            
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
                
                # Ensure we have exactly 64 FFT bins for both
                if fft_clean.size(0) > 64:
                    fft_clean = fft_clean[:64]
                elif fft_clean.size(0) < 64:
                    padding = torch.zeros(64 - fft_clean.size(0))
                    fft_clean = torch.cat([fft_clean, padding])
                
                if fft_corrupted.size(0) > 64:
                    fft_corrupted = fft_corrupted[:64]
                elif fft_corrupted.size(0) < 64:
                    padding = torch.zeros(64 - fft_corrupted.size(0))
                    fft_corrupted = torch.cat([fft_corrupted, padding])
            
            # Create sample
            sample = {
                'clean_tree_state': clean_tree_state,
                'corrupted_tree_state': corrupted_model.serialize(),
                'edits': edits,
                'residual_clean': residual_clean.mean().item(),
                'residual_corrupted': residual_corrupted.mean().item(),
                'fft_clean': fft_clean[:64].cpu().numpy(),
                'fft_corrupted': fft_corrupted.cpu().numpy(),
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
    
    # Create dataset
    dataset = SimpleTreeEditDataset(
        num_samples=args.num_samples,
        max_edits=args.max_edits
    )
    
    # Custom collate function to handle variable sizes
    def custom_collate(batch):
        # Ensure all tensors have the same size
        ast_tokens = torch.stack([item['ast_tokens'] for item in batch])
        residual_feats = torch.stack([item['residual_feats'] for item in batch])
        fft_feats = torch.stack([item['fft_feats'] for item in batch])
        edit_target = torch.stack([item['edit_target'] for item in batch])
        
        return {
            'ast_tokens': ast_tokens,
            'residual_feats': residual_feats,
            'fft_feats': fft_feats,
            'edit_target': edit_target,
        }
    
    # Create data loader for training
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
        collate_fn=custom_collate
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

def test_denoiser(args):
    """Test the trained denoiser"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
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
    
    # Create test dataset
    test_dataset = SimpleTreeEditDataset(num_samples=10, max_edits=3)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    # Test the denoiser
    denoiser.eval()
    print("Testing denoiser...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            ast_tokens = batch['ast_tokens'].to(device)
            residual_feats = batch['residual_feats'].to(device)
            fft_feats = batch['fft_feats'].to(device)
            
            outputs = denoiser(ast_tokens, residual_feats, fft_feats)
            
            # Sample predictions
            edit_type_probs = torch.softmax(outputs['edit_type'], dim=-1)
            predicted_edits = torch.argmax(edit_type_probs, dim=-1)
            
            edit_types = ["route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"]
            
            print(f"Batch {batch_idx + 1}:")
            for i, pred_idx in enumerate(predicted_edits):
                edit_type = edit_types[pred_idx.item()]
                confidence = edit_type_probs[i, pred_idx].item()
                print(f"  Sample {i+1}: {edit_type} (confidence: {confidence:.3f})")
            
            if batch_idx >= 2:  # Only test first 3 batches
                break

def main():
    parser = argparse.ArgumentParser(description='Train Tree Edit Denoiser (Simplified)')
    
    # Denoiser parameters
    parser.add_argument('--vocab_size', type=int, default=100, help='Vocabulary size')
    parser.add_argument('--max_nodes', type=int, default=32, help='Maximum number of nodes')
    parser.add_argument('--hidden_dim', type=int, default=384, help='Hidden dimension')
    
    # Training parameters
    parser.add_argument('--num_samples', type=int, default=500, help='Number of training samples')
    parser.add_argument('--max_edits', type=int, default=5, help='Maximum edits per sample')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--log_interval', type=int, default=5, help='Log interval')
    parser.add_argument('--save_interval', type=int, default=10, help='Save interval')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/denoiser', help='Save directory')
    
    # Paths
    parser.add_argument('--denoiser_path', type=str, default=None, help='Path to trained denoiser')
    
    # Mode
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'], help='Training or testing mode')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.mode == 'train':
        train_denoiser(args)
    elif args.mode == 'test':
        test_denoiser(args)

if __name__ == '__main__':
    main()
