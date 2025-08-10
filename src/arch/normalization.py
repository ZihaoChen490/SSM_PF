import torch
import torch.nn as nn

class ReversibleInstanceNormalization(nn.Module):
    """
    Reversible Instance Normalization (RIN) similar to DPAD
    Normalizes the input and stores statistics for denormalization
    """
    def __init__(self, input_dim, affine=True):
        super().__init__()
        self.input_dim = input_dim
        self.affine = affine
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, input_dim))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, input_dim))
    
    def forward(self, x, reverse=False):
        """
        Args:
            x: (B, T, N) - batch, time, features
            reverse: if True, denormalize; if False, normalize
        """
        if not reverse:
            # Normalize
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
            
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            
            # Store statistics for denormalization
            self.register_buffer('_means', means)
            self.register_buffer('_stdev', stdev)
            
        else:
            # Denormalize
            if self.affine:
                x = x - self.affine_bias
                x = x / (self.affine_weight + 1e-10)
            
            x = x * self._stdev
            x = x + self._means
        
        return x

class AdaptiveNormalization(nn.Module):
    """
    Adaptive normalization that can be applied before/after components
    """
    def __init__(self, input_dim, normalization_type='rin'):
        super().__init__()
        self.normalization_type = normalization_type
        
        if normalization_type == 'rin':
            self.norm = ReversibleInstanceNormalization(input_dim)
        elif normalization_type == 'layer':
            self.norm = nn.LayerNorm(input_dim)
        elif normalization_type == 'batch':
            self.norm = nn.BatchNorm1d(input_dim)
        else:
            self.norm = None
    
    def forward(self, x, reverse=False):
        if self.norm is None:
            return x
        
        if hasattr(self.norm, 'forward') and 'reverse' in self.norm.forward.__code__.co_varnames:
            return self.norm(x, reverse=reverse)
        else:
            return self.norm(x)




