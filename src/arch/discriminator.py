
import torch
import torch.nn as nn
from src.arch.StateSpaceModel import BackboneModel
from src.arch.fast_backbone import FastBackbone
from torch.nn.utils import spectral_norm
from einops import rearrange, repeat
from src.arch.decoder import TimeSeriesTransformer
# from src.arch.fast_backbone_DP import FastBackbone

# Lightweight discriminator head that shares encoder backbone
class LightweightDiscriminatorHead(nn.Module):
    """Ultra-lightweight discriminator head that can be attached to encoder outputs"""
    def __init__(self, input_dim, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Very lightweight classification head
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),  # Binary classification: real vs fake
        )
        
    def forward(self, encoder_output, t=None, features=None):
        """
        Args:
            encoder_output: [B, L, D] from encoder
            t: time embedding (ignored in lightweight version)
            features: additional features (ignored in lightweight version)
        Returns:
            logits: [B, L, 2] classification logits
            probs: [B, L, 2] probabilities
        """
        B, L, D = encoder_output.shape
        
        # Simple global pooling + classification
        # Option 1: Mean pooling across time dimension
        pooled = encoder_output.mean(dim=1)  # [B, D]
        
        # Option 2: Max pooling across time dimension  
        # pooled = encoder_output.max(dim=1)[0]  # [B, D]
        
        # Option 3: Last timestep
        # pooled = encoder_output[:, -1, :]  # [B, D]
        
        # Classify
        logits = self.classifier(pooled)  # [B, 2]
        
        # Expand to match expected output shape [B, L, 2]
        logits = logits.unsqueeze(1).expand(-1, L, -1)
        probs = torch.softmax(logits, dim=-1)
        
        return logits, probs



# class DynamightDisciminator(BackboneModel):
#     def __init__(
#         self,
#         input_dim,
#         hidden_dim,
#         output_dim,
#         step_emb,
#         num_residual_blocks,
#         num_features,
#         residual_block="s4",  # Use S4 for best performance
#         dropout=0.0,
#         init_skip=True,
#         # kernel_size=5,
#         # causal=False,
#     ):
#         super().__init__(
#             input_dim,
#             hidden_dim,
#             output_dim,
#             step_emb,
#             num_residual_blocks,
#             num_features,
#             residual_block,  # Force use of TCN for best performance
#             dropout,
#             init_skip,
#             # kernel_size,
#             # causal
#         )
#         self.class_linear = nn.Linear(output_dim, 2)
#         self.class_activation = nn.Softmax(dim=-1)
        
#     def forward(self, input, t, features=None):
#         # Use FastBackbone's efficient forward pass
#         out = super().forward(input, t, features)
        
#         # Classification layers
#         class_logits = self.class_linear(out)
#         class_probs = self.class_activation(class_logits)

#         return class_logits, class_probs

class DynamightDisciminator(FastBackbone):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        step_emb,
        num_residual_blocks,
        num_features,
        residual_block="s4",
        dropout=0.0,
        init_skip=True,
    ):
        super().__init__(
            input_dim,
            hidden_dim,
            output_dim,
            step_emb,
            num_residual_blocks,
            num_features,
            residual_block,
            dropout,
            init_skip,
        )
        self.class_linear = nn.Linear(output_dim, 2)
        self.class_activation = nn.Softmax(dim=-1)

    def forward(self, inputs, t, features=None):
        """
        inputs: can be a single tensor [B, C, L] or a tuple/list of tensors
                e.g., (real, fake) → we concat along batch dimension.
        """
        # --- Handle multiple inputs ---
        if isinstance(inputs, (tuple, list)):
            sizes = [x.size(0) for x in inputs]   # track batch sizes
            x = torch.cat(inputs, dim=0)          # merge along batch
            t = torch.cat([t] * len(inputs), dim=0) if t is not None else None
        else:
            sizes = [inputs.size(0)]
            x = inputs

        # Backbone
        out = super().forward(x, t, features)

        # Classification
        logits = self.class_linear(out)
        probs = self.class_activation(logits)

        # --- Split back to match original inputs ---
        if len(sizes) > 1:
            splits = list(torch.split(logits, sizes, dim=0))
            probs_split = list(torch.split(probs, sizes, dim=0))
            return splits, probs_split   # list of logits, list of probs
        else:
            return logits, probs




# class TransformerDiscriminator(nn.Module):
#     def __init__(
#         self,
#         # match up with how you’d build your TimeSeriesTransformer:
#         input_size,
#         context_length,
#         prediction_length,
#         latent_dim,
#         depth,
#         heads,
#         mlp_dim,
#         num_time_features=0,
#         dropout=0.0,
#         emb_dropout=0.0,
#     ):
#         super().__init__()
#         # a Transformer backbone that produces one hidden vector per time‐step
#         self.backbone = TimeSeriesTransformer(
#             input_size=input_size,
#             output_size=latent_dim,       # hidden size of each position
#             context_length=context_length,
#             prediction_length=prediction_length,
#             latent_dim=latent_dim,
#             depth=depth,
#             heads=heads,
#             mlp_dim=mlp_dim,
#             num_time_features=num_time_features,
#             dropout=dropout,
#             emb_dropout=emb_dropout,
#         )
#         # classification head: from each time‐step’s latent to a single logit
#         self.classifier = nn.Linear(latent_dim, 1)

#     def forward(self, x, past_time_features=None, past_observed_mask=None):
#         """
#         x:    [B, L, C]  (we’ll assume C=1 here, or you can reshape channels into batch)
#         past_time_features: optional time‐features of shape [B, L, F]
#         returns: logits of shape [B, L, 1]
#         """
#         # if you have multiple channels C>1 you can flatten like in your old code:
#         B, L, C = x.shape
#         if C > 1:
#             x = rearrange(x, 'b l c -> (b c) l')
#             # and convert to a single feature per time step
#             x = x.unsqueeze(-1)
#             if past_time_features is not None:
#                 # no channel‐specific time features here; you might skip or tile
#                 past_time_features = None

#         # pass through transformer: gives [B', L, latent_dim]
#         h = self.backbone(
#             past_values=x,
#             past_time_features=past_time_features,
#             past_observed_mask=past_observed_mask,
#         )
#         # now classify each time step
#         logits = self.classifier(h)        # [B', L, 1]
#         return logits, None  # mimic (logits, probs) API