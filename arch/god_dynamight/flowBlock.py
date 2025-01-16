import torch.nn as nn
import torch.nn as nn
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms import CompositeTransform

class ConditionalFlow(nn.Module):
    def __init__(self, latent_dim, num_flows=5, hidden_features=64):
        """
        Constructs a conditional flow that works on inputs of shape [B, L, latent_dim].
        The flow is applied in a time-distributed fashion by flattening the sequence dimension.
        """
        super().__init__()
        # Create a list of autoregressive transforms
        self.transforms = nn.ModuleList([
            MaskedAffineAutoregressiveTransform(
                features=latent_dim,
                hidden_features=hidden_features
            ) for _ in range(num_flows)
        ])
        # Create a composite transform from the list
        self.transform = CompositeTransform(self.transforms)
    
    def forward(self, z0, condition=None):
        """
        Args:
            z0: latent tensor of shape [B, L, C] (C = latent_dim)
            condition: optional conditioning variable. If provided as [B, condition_dim],
                       it will be repeated along L to shape [B, L, condition_dim].
        Returns:
            z: transformed latent tensor, shape [B, L, C]
            log_det_jacobian: log-determinant for each sample, shape [B]
        """
        B, L, C = z0.shape
        
        # Flatten the time dimension: [B, L, C] -> [B*L, C]
        z0_flat = z0.view(B * L, C)
        
        # If condition is provided and is per-sample (shape [B, cond_dim]),
        # repeat it for each time step.
        if condition is not None:
            # Expand condition to [B, 1, cond_dim] then repeat along the sequence dimension.
            # Finally, flatten into [B*L, cond_dim].
            if condition.dim() == 2:  # shape [B, cond_dim]
                condition = condition.unsqueeze(1).expand(B, L, -1).contiguous().view(B * L, -1)
            # Otherwise, if condition is already time-dependent (shape [B, L, cond_dim]),
            # you can flatten it similarly.
            elif condition.dim() == 3:
                condition = condition.view(B * L, -1)
        
        # Apply the flow (which expects 2D input)
        z_flat, log_det = self.transform(z0_flat, context=condition)
        
        # Reshape the output back to [B, L, C]
        z = z_flat.view(B, L, C)
        # The log determinant was computed per transformed element (flattened),
        # so we reshape it to [B, L] and then sum over the sequence dimension to get [B]
        log_det = log_det.view(B, L).sum(dim=1)
        
        return z, log_det