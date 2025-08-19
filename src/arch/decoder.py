import torch
from src.arch.StateSpaceModel import BackboneModel

from src.arch.transformer import Transformer
import torch.nn as nn
from torch import Tensor


class TimeSeriesTransformer(nn.Module):
    def __init__(self,
        input_size,  # Number of input features per time step
        output_size,  # Number of output features per time step
        context_length,  # Length of the past context
        prediction_length,  # Length of the prediction horizon
        latent_dim,  # Embedding dimension
        depth,  # Transformer depth
        heads,  # Number of attention heads
        mlp_dim,  # MLP hidden dimension
        num_time_features=0,
        dropout=0.0,  # Dropout rate
    ):
        super(TimeSeriesTransformer, self).__init__()
        self.input_size = input_size
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=num_time_features
        self.time_embedding = nn.Linear(num_time_features, latent_dim)
        self.past_values_embedding = nn.Linear(self.input_size, latent_dim)
        self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)
        # Final projection
        self.projection = nn.Linear(latent_dim, output_size)

    
    def forward(
        self,
        past_values,
        past_time_features = None,
    ):
        batch_size, sequence_length = past_values.shape[:2]
        # Handle time features
        if past_time_features is not None:
            # Ensure correct shape for time features
            if past_time_features.ndim == 2:  # Flattened shape
                num_time_features = self.num_time_features
                past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
            past_values = self.past_values_embedding(past_values)  # Map to latent space
            #print('past_values 2', past_values.shape)
            time_features = self.time_embedding(past_time_features)  # Embed time features
           #print('time_features', time_features.shape)
            x = past_values+ time_features  # Combine past values with time features
        else:
            x = past_values  # Use only past values if no time features are provided
            x = self.past_values_embedding(past_values)  # Map to latent space
        # print('x', x.shape)
        # Process with Transformer
        x = self.transformer(x)
        predictions = self.projection(x)  # Only project prediction window
        return predictions
# class TimeSeriesTransformer(nn.Module):
#     def __init__(self,
#         input_size,  # Number of input features per time step
#         output_size,  # Number of output features per time step
#         context_length,  # Length of the past context
#         prediction_length,  # Length of the prediction horizon
#         latent_dim,  # Embedding dimension
#         depth,  # Transformer depth
#         heads,  # Number of attention heads
#         mlp_dim,  # MLP hidden dimension
#         num_feat_dynamic_real: int = 0,
#         num_feat_static_cat: int = 0,
#         num_feat_static_real: int = 0,
#         num_time_features=0,
#         freq=None,
#         dropout=0.0,  # Dropout rate
#         emb_dropout=0.0,  # Embedding dropout
#         Conditional=False,  # Conditional model
#         use_lags=False,  # Use lagged values as input
#     ):
#         super(TimeSeriesTransformer, self).__init__()
#         self.input_size = input_size

#         self.num_feat_static_cat = max(num_feat_static_cat, 1)
#         self.num_feat_static_real = max(num_feat_static_real, 1)
#         self.context_length = context_length
#         self.prediction_length = prediction_length
#         self.num_time_features=num_time_features
#         # Positional embedding for time features
#         self.time_embedding = nn.Linear(num_time_features, latent_dim)

#         self.past_values_embedding = nn.Linear(self.input_size, latent_dim)

#         # Embedding for static categorical features
#         if num_feat_static_cat > 0:
#             self.static_categorical_embedding = nn.Embedding(num_feat_static_cat, latent_dim)

#         # Linear layer for static real features
#         if num_feat_static_real > 0:
#             self.static_real_projection = nn.Linear(num_feat_static_real, latent_dim)

#         # Transformer
#         self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)

#         # Final projection
#         self.projection = nn.Linear(latent_dim, output_size)

    
#     def forward(
#         self,
#         past_values,
#         past_time_features = None,
#         past_observed_mask = None,
#     ):
#         batch_size, sequence_length = past_values.shape[:2]

#         # Handle time features
#         if past_time_features is not None:
#             # Ensure correct shape for time features
#             if past_time_features.ndim == 2:  # Flattened shape
#                 num_time_features = self.num_time_features
#                 past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
#             past_values = self.past_values_embedding(past_values)  # Map to latent space
#             #print('past_values 2', past_values.shape)

#             time_features = self.time_embedding(past_time_features)  # Embed time features
#            #print('time_features', time_features.shape)
#             x = past_values+ time_features  # Combine past values with time features
            
#         else:
#             x = past_values  # Use only past values if no time features are provided
#             x = self.past_values_embedding(past_values)  # Map to latent space
#         # print('x', x.shape)
#         # Process with Transformer
#         x = self.transformer(x)
#         predictions = self.projection(x)  # Only project prediction window

#         return predictions



class DynamightDecoder(BackboneModel):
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
        init_skip)
    
    def forward(self, input, t, features=None):
        x = self.input_init(input)  # B, L ,C
        x = x.transpose(-1, -2)
        if features is not None:
            features = features.transpose(-1, -2)
        skips = []
        for layer in self.residual_blocks:
            x, skip = layer(x, t, features)
            skips.append(skip)

        skip = torch.stack(skips).sum(0)
        skip = skip.transpose(-1, -2)
        out = self.out_linear(skip)
        if self.init_skip:
            out = out + input
        return out
