import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
from einops import rearrange

@dataclass
class TreeEdit:
    """Represents a discrete edit operation on the D-PAD tree structure"""
    op: str  # "route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"
    node_id: int  # Which node to edit
    args: Dict  # Operation-specific arguments

class TreeDiffusionMixin:
    """Mixin class to add discrete diffusion capabilities to D-PAD tree"""
    
    def serialize(self) -> Dict:
        """Serialize the tree structure into a lightweight AST-like representation"""
        tree_state = {
            'total_level': getattr(self, 'total_level', getattr(self, 'num_levels', 3)),
            'nodes': {}
        }
        
        def serialize_node(node, node_id):
            node_state = {
                'level': getattr(node, 'level', 0),
                'K_IMP': getattr(node, 'K_IMP', 6),
                'leaf_head': getattr(node, 'leaf_head', 'AR'),  # Default to AR
                'ar_order': getattr(node, 'ar_order', 7),  # Default AR order
            }
            
            # Add SE weights if this is a root node
            if hasattr(node, 'SE') and node.SE is not None:
                node_state['se_weights'] = node.SE.weight.data.clone()
            
            # Add branch selection weights if this node has them
            if hasattr(node, 'branch_select'):
                node_state['branch_weights'] = {
                    'linear1': node.branch_select[0].weight.data.clone(),
                    'linear2': node.branch_select[3].weight.data.clone(),
                }
            
            # Add tau (Gumbel temperature) if available
            if hasattr(node, 'tau'):
                node_state['tau'] = node.tau.item()
            
            tree_state['nodes'][node_id] = node_state
            
            # Recursively serialize children
            if hasattr(node, 'left'):
                serialize_node(node.left, f"{node_id}_left")
            if hasattr(node, 'right'):
                serialize_node(node.right, f"{node_id}_right")
        
        serialize_node(self, 'root')
        return tree_state
    
    def apply_edit(self, edit: TreeEdit) -> bool:
        """Apply a discrete edit to the tree structure"""
        try:
            node = self._get_node_by_id(edit.node_id)
            if node is None:
                return False
            
            if edit.op == "route_flip":
                # Flip routing for specific IMFs
                imf_ids = edit.args.get("imf_ids", [])
                if hasattr(node, 'route_mask'):
                    for imf_id in imf_ids:
                        if imf_id < node.route_mask.size(-1):
                            node.route_mask[..., imf_id] = 1 - node.route_mask[..., imf_id]
            
            elif edit.op == "tau_jitter":
                # Jitter Gumbel temperature
                delta_tau = edit.args.get("delta_tau", 0.1)
                if hasattr(node, 'tau'):
                    new_tau = torch.clamp(node.tau + delta_tau, 0.2, 5.0)
                    node.tau.copy_(new_tau)
            
            elif edit.op == "se_permute":
                # Permute SE weights
                swap_pairs = edit.args.get("swap_pairs", [])
                if hasattr(node, 'SE') and node.SE is not None:
                    for a, b in swap_pairs:
                        if a < node.SE.weight.size(-1) and b < node.SE.weight.size(-1):
                            node.SE.weight[:, [a, b]] = node.SE.weight[:, [b, a]]
            
            elif edit.op == "se_reweight":
                # Perturb SE weights
                imf_id = edit.args.get("imf_id", 0)
                delta = edit.args.get("delta", 0.1)
                if hasattr(node, 'SE') and node.SE is not None:
                    if imf_id < node.SE.weight.size(-1):
                        node.SE.weight[:, imf_id] = (node.SE.weight[:, imf_id] + delta).clamp_min(0)
                        # Renormalize
                        node.SE.weight /= (node.SE.weight.sum(dim=-1, keepdim=True) + 1e-8)
            
            elif edit.op == "head_swap":
                # Swap leaf head type
                new_head = edit.args.get("to", "AR")
                if hasattr(node, 'leaf_head'):
                    node.leaf_head = new_head
            
            elif edit.op == "ar_order_jitter":
                # Jitter AR order
                delta = edit.args.get("delta", 1)
                if hasattr(node, 'ar_order'):
                    new_order = max(3, min(9, node.ar_order + delta))
                    node.ar_order = int(new_order)
            
            else:
                print(f"Unknown edit operation: {edit.op}")
                return False
            
            return True
            
        except Exception as e:
            print(f"Error applying edit {edit}: {e}")
            return False
    
    def _get_node_by_id(self, node_id: str):
        """Get a node by its ID string"""
        if node_id == 'root':
            return self
        
        # Navigate the tree structure
        current = self
        path = node_id.split('_')[1:]  # Skip 'root'
        
        for direction in path:
            if direction == 'left' and hasattr(current, 'left'):
                current = current.left
            elif direction == 'right' and hasattr(current, 'right'):
                current = current.right
            else:
                return None
        
        return current
    
    @torch.no_grad()
    def cheap_score(self, batch, alpha=0.1) -> float:
        """Quick objective on a tiny validation minibatch for selection"""
        self.eval()
        bx, by = batch[0].float(), batch[1].float()
        
        # Forward pass
        pred = self(bx)
        
        # Ensure pred has the right shape
        if pred.dim() == 3:  # [B, P, N]
            pred = pred[:, -by.size(1):, :]
        else:
            pred = pred.view(bx.size(0), -1, bx.size(-1))[:, -by.size(1):, :]
        
        # MSE loss
        mse = torch.mean((pred - by) ** 2)
        
        # Spectrum loss (FFT magnitude)
        fy = torch.fft.rfft(by.float(), dim=1).abs()
        fp = torch.fft.rfft(pred.float(), dim=1).abs()
        spec_loss = torch.mean((fp - fy) ** 2)
        
        total_loss = mse + alpha * spec_loss
        return total_loss.item()

class TreeEditDenoiser(nn.Module):
    """Denoiser for discrete tree edits with execution-guided features"""
    
    def __init__(self, vocab_size=100, max_nodes=32, hidden_dim=384):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_nodes = max_nodes
        self.hidden_dim = hidden_dim
        
        # AST token encoder
        self.ast_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_nodes, hidden_dim)
        
        # Residual feature encoder (small 1D conv)
        self.res_encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        # FFT feature encoder - use adaptive pooling to handle variable input sizes
        self.fft_encoder = nn.Sequential(
            nn.Linear(64, 128),  # Fixed to 64 FFT bins
            nn.ReLU(),
            nn.Linear(128, 128)
        )
        
        # Transformer decoder
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=6,
                dim_feedforward=hidden_dim * 2,
                dropout=0.1
            ),
            num_layers=6
        )
        
        # Output heads
        self.edit_type_head = nn.Linear(hidden_dim, 6)  # 6 edit types
        self.node_id_head = nn.Linear(hidden_dim, max_nodes)
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # Edit-specific argument heads
        self.arg_heads = nn.ModuleDict({
            'route_flip': nn.Linear(hidden_dim, 8),  # IMF indices
            'tau_jitter': nn.Linear(hidden_dim, 1),  # delta tau
            'se_permute': nn.Linear(hidden_dim, 4),  # swap pairs
            'se_reweight': nn.Linear(hidden_dim, 2),  # imf_id, delta
            'head_swap': nn.Linear(hidden_dim, 3),    # head types
            'ar_order_jitter': nn.Linear(hidden_dim, 1)  # delta order
        })
    
    def forward(self, ast_tokens, residual_feats, fft_feats, mask_valid=None):
        """
        Forward pass for tree edit denoising
        
        Args:
            ast_tokens: [batch_size, seq_len] - AST token sequence
            residual_feats: [batch_size, T] - Residual features
            fft_feats: [batch_size, fft_bins] - FFT magnitude features
            mask_valid: Dict of valid masks for each edit type
        """
        batch_size = ast_tokens.size(0)
        
        # Encode AST tokens
        ast_emb = self.ast_embed(ast_tokens)
        pos_ids = torch.arange(ast_tokens.size(1), device=ast_tokens.device).unsqueeze(0)
        pos_emb = self.pos_embed(pos_ids)
        ast_encoded = ast_emb + pos_emb
        
        # Encode residual features
        res_encoded = self.res_encoder(residual_feats.unsqueeze(1))  # [B, 128]
        
        # Encode FFT features
        fft_encoded = self.fft_encoder(fft_feats)  # [B, 128]
        
        # Fuse features
        exec_features = torch.cat([res_encoded, fft_encoded], dim=1)  # [B, 256]
        exec_features = exec_features.unsqueeze(1)  # [B, 1, 256]
        
        # Project to hidden dimension
        exec_proj = nn.Linear(256, self.hidden_dim, device=ast_tokens.device)
        exec_features = exec_proj(exec_features)  # [B, 1, hidden_dim]
        
        # Transformer decoding
        memory = ast_encoded.transpose(0, 1)  # [seq_len, B, hidden_dim]
        tgt = exec_features.transpose(0, 1)   # [1, B, hidden_dim]
        
        output = self.transformer(tgt, memory)  # [1, B, hidden_dim]
        output = output.squeeze(0)  # [B, hidden_dim]
        
        # Predict edit components
        edit_type_logits = self.edit_type_head(output)
        node_id_logits = self.node_id_head(output)
        value = self.value_head(output).squeeze(-1)
        
        # Apply masks if provided
        if mask_valid is not None:
            if 'edit_type' in mask_valid:
                edit_type_logits = edit_type_logits.masked_fill(~mask_valid['edit_type'], -1e9)
            if 'node_id' in mask_valid:
                node_id_logits = node_id_logits.masked_fill(~mask_valid['node_id'], -1e9)
        
        # Predict arguments for each edit type
        args_logits = {}
        for edit_type, head in self.arg_heads.items():
            args_logits[edit_type] = head(output)
            if mask_valid is not None and edit_type in mask_valid:
                args_logits[edit_type] = args_logits[edit_type].masked_fill(~mask_valid[edit_type], -1e9)
        
        return {
            'edit_type': edit_type_logits,
            'node_id': node_id_logits,
            'args': args_logits,
            'value': value
        }

def generate_random_edits(tree_state: Dict, num_edits: int) -> List[TreeEdit]:
    """Generate random valid edits for training the denoiser"""
    edits = []
    edit_types = ["route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"]
    
    for _ in range(num_edits):
        edit_type = np.random.choice(edit_types)
        node_ids = list(tree_state['nodes'].keys())
        node_id = np.random.choice(node_ids)
        
        if edit_type == "route_flip":
            # Random IMF indices to flip
            K_IMP = tree_state['nodes'][node_id]['K_IMP']
            num_flips = np.random.randint(1, min(4, K_IMP))
            imf_ids = np.random.choice(K_IMP, num_flips, replace=False).tolist()
            edits.append(TreeEdit(edit_type, node_id, {"imf_ids": imf_ids}))
        
        elif edit_type == "tau_jitter":
            # Random tau jitter
            delta_tau = np.random.uniform(-0.2, 0.2)
            edits.append(TreeEdit(edit_type, node_id, {"delta_tau": delta_tau}))
        
        elif edit_type == "se_permute":
            # Random SE weight permutation
            K_IMP = tree_state['nodes'][node_id]['K_IMP']
            if K_IMP >= 2:
                num_swaps = np.random.randint(1, min(3, K_IMP // 2))
                swap_pairs = []
                for _ in range(num_swaps):
                    a, b = np.random.choice(K_IMP, 2, replace=False)
                    swap_pairs.append([int(a), int(b)])
                edits.append(TreeEdit(edit_type, node_id, {"swap_pairs": swap_pairs}))
        
        elif edit_type == "se_reweight":
            # Random SE weight perturbation
            K_IMP = tree_state['nodes'][node_id]['K_IMP']
            imf_id = np.random.randint(0, K_IMP)
            delta = np.random.uniform(-0.1, 0.1)
            edits.append(TreeEdit(edit_type, node_id, {"imf_id": imf_id, "delta": delta}))
        
        elif edit_type == "head_swap":
            # Random head type swap
            head_types = ["AR", "FF", "DIFF"]
            new_head = np.random.choice(head_types)
            edits.append(TreeEdit(edit_type, node_id, {"to": new_head}))
        
        elif edit_type == "ar_order_jitter":
            # Random AR order jitter
            delta = np.random.choice([-1, 1])
            edits.append(TreeEdit(edit_type, node_id, {"delta": delta}))
    
    return edits

def anytime_search(model, denoiser, batch, max_iterations=10, discrete_steps=3, continuous_steps=5):
    """
    Anytime search loop that alternates discrete tree edits and continuous leaf diffusion
    
    Args:
        model: D-PAD tree model with TreeDiffusionMixin
        denoiser: TreeEditDenoiser
        batch: Input batch for evaluation
        max_iterations: Maximum outer iterations
        discrete_steps: Number of discrete edit steps per iteration
        continuous_steps: Number of continuous diffusion steps per iteration
    """
    best_model = model
    best_score = model.cheap_score(batch)
    
    print(f"Initial score: {best_score:.6f}")
    
    for iteration in range(max_iterations):
        print(f"\n--- Iteration {iteration + 1} ---")
        
        # Discrete tree edit steps
        candidates = [best_model]
        for step in range(discrete_steps):
            # Get execution features for current candidates
            feats = []
            for candidate in candidates:
                with torch.no_grad():
                    pred = candidate(batch[0])
                    residual = pred - batch[1]
                    fft_mag = torch.fft.rfft(residual, dim=1).abs().mean(dim=(0, 2))  # Average over batch and channels
                    # Ensure we have exactly 64 FFT bins
                    if fft_mag.size(0) > 64:
                        fft_mag = fft_mag[:64]
                    elif fft_mag.size(0) < 64:
                        # Pad with zeros if needed
                        padding = torch.zeros(64 - fft_mag.size(0), device=fft_mag.device)
                        fft_mag = torch.cat([fft_mag, padding])
                    feats.append((residual.mean().item(), fft_mag.cpu().numpy()))
            
            # Prepare inputs for denoiser
            ast_tokens = torch.zeros(len(candidates), 32, dtype=torch.long)  # Placeholder
            residual_feats = torch.tensor([f[0] for f in feats]).unsqueeze(1)  # [B, 1]
            fft_feats = torch.tensor([f[1] for f in feats])  # [B, 64]
            
            # Get denoiser predictions
            with torch.no_grad():
                outputs = denoiser(ast_tokens, residual_feats, fft_feats)
                
                # Sample edits
                edit_type_probs = F.softmax(outputs['edit_type'], dim=-1)
                edit_types = torch.multinomial(edit_type_probs, 1).squeeze(-1)
                
                # Apply edits to create new candidates
                new_candidates = []
                for i, candidate in enumerate(candidates):
                    edit_type_idx = edit_types[i].item()
                    edit_types_list = ["route_flip", "tau_jitter", "se_permute", "se_reweight", "head_swap", "ar_order_jitter"]
                    edit_type = edit_types_list[edit_type_idx]
                    
                    # Generate random arguments for the edit
                    if edit_type == "route_flip":
                        edit = TreeEdit(edit_type, 0, {"imf_ids": [0, 1]})
                    elif edit_type == "tau_jitter":
                        edit = TreeEdit(edit_type, 0, {"delta_tau": 0.1})
                    else:
                        edit = TreeEdit(edit_type, 0, {})
                    
                    # Apply edit (this would need to be implemented to work with your model)
                    # new_candidate = candidate.apply_edit(edit)
                    # new_candidates.append(new_candidate)
                    
                    # For now, just keep the original candidate
                    new_candidates.append(candidate)
                
                candidates = new_candidates
        
        # Evaluate candidates
        scores = []
        for candidate in candidates:
            score = candidate.cheap_score(batch)
            scores.append(score)
        
        best_idx = np.argmin(scores)
        if scores[best_idx] < best_score:
            best_model = candidates[best_idx]
            best_score = scores[best_idx]
            print(f"New best score: {best_score:.6f}")
        
        # Continuous leaf diffusion steps (placeholder)
        # This would involve running small DDPM models on selected leaf nodes
        print(f"Continuous diffusion steps: {continuous_steps}")
    
    return best_model, best_score
