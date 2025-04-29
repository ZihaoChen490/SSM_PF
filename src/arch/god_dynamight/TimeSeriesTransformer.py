from torch import nn
from src.arch.transformer import Transformer
from gluonts.time_feature import time_features_from_frequency_str
from einops import rearrange
import torch

class TimeSeriesTransformer(nn.Module):
    def __init__(self,
        input_size,  # Number of input features per time step
        context_length,  # Length of the past context
        prediction_length,  # Length of the prediction horizon
        latent_dim,  # Embedding dimension
        depth,  # Transformer depth
        heads,  # Number of attention heads
        mlp_dim,  # MLP hidden dimension
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        num_time_features=0,
        freq=None,
        dropout=0.0,  # Dropout rate
        emb_dropout=0.0,  # Embedding dropout
        Conditional=False,  # Conditional model
        use_lags=False,  # Use lagged values as input
    ):
        super(TimeSeriesTransformer, self).__init__()
        self.input_size = 1
        self.time_features = (
            time_features_from_frequency_str(freq) if freq is not None else []
        )

        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=num_time_features
        # Positional embedding for time features
        self.time_embedding = nn.Linear(num_time_features, latent_dim)

        self.past_values_embedding = nn.Linear(self.input_size, latent_dim)

        # Embedding for static categorical features
        if num_feat_static_cat > 0:
            self.static_categorical_embedding = nn.Embedding(num_feat_static_cat, latent_dim)

        # Linear layer for static real features
        if num_feat_static_real > 0:
            self.static_real_projection = nn.Linear(num_feat_static_real, latent_dim)

        # Transformer
        self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)

        # Final projection
        self.projection = nn.Linear(latent_dim, self.input_size)



    def forward(self, past_values, past_time_features=None, past_observed_mask=None):
        B, T, C = past_values.shape
        chunk_size = 1  # or any number smaller than C to limit memory usage
        outputs = []
        for i in range(0, C, chunk_size):
            # Slice a chunk of channels
            past_values_chunk = past_values[:, :, i:i+chunk_size]
            # Reshape: [B, T, chunk_size] --> [B * chunk_size, T, 1]
            chunk = rearrange(past_values_chunk, 'b t c -> (b c) t 1')
            
            # Process embedding for past values
            past_values_emb = self.past_values_embedding(chunk)
            
            # Process time features similarly if available.
            if past_time_features is not None:
                # Repeat time features for chunk_size channels.
                past_time_features_chunk = past_time_features.unsqueeze(1).repeat(1, chunk_size, 1, 1)
                past_time_features_chunk = rearrange(past_time_features_chunk, 'b c t f -> (b c) t f')
                time_features_emb = self.time_embedding(past_time_features_chunk)
                x = past_values_emb + time_features_emb
            else:
                x = past_values_emb
            # print('x', x.shape)
            # Pass through transformer and projection for this chunk.
            x = self.transformer(x)
            #print('transformer x', x.shape)
            predictions_chunk = self.projection(x)
            # Reshape back to [B, T, chunk_size]
            #print('predictions_chunk', predictions_chunk.shape)
            predictions_chunk = predictions_chunk.reshape(B, chunk_size, T, 1).permute(0, 2, 1, 3).reshape(B, T, chunk_size)
            
            outputs.append(predictions_chunk)
        
        # Concatenate along the channel dimension.
        predictions = torch.cat(outputs, dim=-1)  # shape: [B, T, C]
        return predictions
    
    
    # def forward(
    #     self,
    #     past_values,
    #     past_time_features = None,
    #     past_observed_mask = None,
    # ):
    #     batch_size, sequence_length = past_values.shape[:2]

    #     # Handle time features
    #     if past_time_features is not None:
    #         # Ensure correct shape for time features
    #         if past_time_features.ndim == 2:  # Flattened shape
    #             num_time_features = self.num_time_features
    #             past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
    #         # print('past_time_features', past_time_features.shape)
    #         # print('past_values', past_values.shape)
    #         # print('num_time_features', self.num_time_features)
    #         past_values = self.past_values_embedding(past_values)  # Map to latent space
    #         #print('past_values 2', past_values.shape)

    #         time_features = self.time_embedding(past_time_features)  # Embed time features
    #        #print('time_features', time_features.shape)
    #         x = past_values+ time_features  # Combine past values with time features
            
    #     else:
    #         x = past_values  # Use only past values if no time features are provided
    #         x = self.past_values_embedding(past_values)  # Map to latent space
    #     # print('x', x.shape)
    #     # Process with Transformer
    #     x = self.transformer(x)

    #     # Apply final projection
    #     #predictions = self.projection(x[:, -(self.prediction_length + self.context_length) :, :])  # Only project prediction window
    #     predictions = self.projection(x)  # Only project prediction window

    #     return predictions
    # def forward(
    #     self,
    #     past_values,          # Expected shape: [B, T, C]  (B=batch, T=time steps, C=channels)
    #     past_time_features=None,  # Expected shape: [B, T, num_time_features]
    #     past_observed_mask=None,
    # ):
    #     # --- Channel Separation ---
    #     # Separate channels by reshaping from [B, T, C] to [B * C, T, 1]
    #     B, T, C = past_values.shape
    #     past_values_sep = rearrange(past_values, 'b t c -> (b c) t 1')

    #     # Process the past values embedding.
    #     past_values_emb = self.past_values_embedding(past_values_sep)  # [B * C, T, latent_dim]

    #     # --- Time Features ---
    #     if past_time_features is not None:
    #         # Ensure that the time features have shape [B, T, num_time_features]
    #         # and then replicate them for each channel.
    #         past_time_features_sep = past_time_features.unsqueeze(1).repeat(1, C, 1, 1)
    #         past_time_features_sep = rearrange(past_time_features_sep, 'b c t f -> (b c) t f')
    #         time_features_emb = self.time_embedding(past_time_features_sep)  # [B * C, T, latent_dim]

    #         # Combine the past values embedding with the time features embedding.
    #         x = past_values_emb + time_features_emb
    #     else:
    #         x = past_values_emb

    #     # --- Transformer ---
    #     # Pass the combined embeddings through the transformer.
    #     x = self.transformer(x)  # Assume output shape remains [B * C, T, latent_dim]

    #     # --- Projection ---
    #     # Project the transformer output back to 1 value per time step.
    #     predictions_sep = self.projection(x)  # [B * C, T, 1]

    #     # --- Reassemble the Channels ---
    #     # Reshape the output from [B * C, T, 1] back to [B, T, C]
    #     predictions = predictions_sep.reshape(B, C, T, 1)  \
    #                       .permute(0, 2, 1, 3)  \
    #                       .reshape(B, T, C)

    #     # Optionally, if you want to output only the prediction horizon,
    #     # you could slice the time dimension accordingly.
    #     # For example:
    #     # predictions = predictions[:, -self.prediction_length:, :]

    #     return predictions



    def forward(self, past_values, past_time_features=None, past_observed_mask=None):
        B, T, C = past_values.shape
        chunk_size = 1  # or any number smaller than C to limit memory usage
        outputs = []
        for i in range(0, C, chunk_size):
            # Slice a chunk of channels
            past_values_chunk = past_values[:, :, i:i+chunk_size]
            # Reshape: [B, T, chunk_size] --> [B * chunk_size, T, 1]
            chunk = rearrange(past_values_chunk, 'b t c -> (b c) t 1')
            
            # Process embedding for past values
            past_values_emb = self.past_values_embedding(chunk)
            
            # Process time features similarly if available.
            if past_time_features is not None:
                # Repeat time features for chunk_size channels.
                past_time_features_chunk = past_time_features.unsqueeze(1).repeat(1, chunk_size, 1, 1)
                past_time_features_chunk = rearrange(past_time_features_chunk, 'b c t f -> (b c) t f')
                time_features_emb = self.time_embedding(past_time_features_chunk)
                x = past_values_emb + time_features_emb
            else:
                x = past_values_emb
            # print('x', x.shape)
            # Pass through transformer and projection for this chunk.
            x = self.transformer(x)
            #print('transformer x', x.shape)
            predictions_chunk = self.projection(x)
            # Reshape back to [B, T, chunk_size]
            #print('predictions_chunk', predictions_chunk.shape)
            predictions_chunk = predictions_chunk.reshape(B, chunk_size, T, 1).permute(0, 2, 1, 3).reshape(B, T, chunk_size)
            
            outputs.append(predictions_chunk)
        
        # Concatenate along the channel dimension.
        predictions = torch.cat(outputs, dim=-1)  # shape: [B, T, C]
        return predictions



import math
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # [max_len,1,d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor):
        """
        x: [seq_len, batch, d_model]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class TransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim:           int,
        d_model:             int,
        num_layers:          int,
        nhead:               int,
        dim_feedforward:     int,
        latent_dim:          int,
        num_components:      int = 5,     # ← how many Gaussians in the mixture
        dropout:             float = 0.1,
    ):
        super().__init__()
        self.latent_dim     = latent_dim
        self.num_components = num_components

        # 1) project raw features → model dimension
        self.input_proj = nn.Linear(input_dim, d_model)
        # 2) positional encoding + transformer stack
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

        # 3) per‐timestep Gaussian params for *each* component
        self.mu_linear     = nn.Linear(d_model, latent_dim * num_components)
        self.logvar_linear = nn.Linear(d_model, latent_dim * num_components)
        # 4) mixture‐weight head
        self.pi_linear     = nn.Linear(d_model, num_components)

    def forward(
        self,
        x: torch.Tensor,          # [B, T, input_dim]
        t: torch.Tensor,          # [B]  (ignored here)
        features: torch.Tensor = None
    ):
        B, T, _ = x.size()
        # —— embed + transformer —— 
        h = self.input_proj(x)                # [B, T, d_model]
        h = h.permute(1, 0, 2)                # [T, B, d_model]
        h = self.pos_encoder(h)
        h = self.transformer(h)               # [T, B, d_model]
        h = h.permute(1, 0, 2)                # [B, T, d_model]

        # —— mixture weights —— 
        logits_pi = self.pi_linear(h)         # [B, T, K]
        pi = F.softmax(logits_pi, dim=-1)     # [B, T, K]
        cat = Categorical(probs=pi)
        comp_idx = cat.sample().unsqueeze(-1).unsqueeze(-1)
        # comp_idx: [B, T, 1, 1] with values in [0..K-1]

        # —— all‐components μ & logvar —— 
        mu_all     = self.mu_linear(h)        # [B, T, K*latent]
        logvar_all = self.logvar_linear(h)    # same
        # reshape into [B, T, K, latent_dim]
        mu_all     = mu_all.view(B, T, self.num_components, self.latent_dim)
        logvar_all = logvar_all.view(B, T, self.num_components, self.latent_dim)

        # —— pick the chosen component’s stats & reparam —— 
        # expand comp_idx to pick out the correct slice
        idx_expand = comp_idx.expand(-1, -1, 1, self.latent_dim)  
        mu_sel     = mu_all.gather(2, idx_expand).squeeze(2)       # [B, T, latent]
        logvar_sel = logvar_all.gather(2, idx_expand).squeeze(2)   # [B, T, latent]
        std_sel    = torch.exp(0.5 * logvar_sel)
        eps        = torch.randn_like(std_sel)
        z          = mu_sel + std_sel * eps                        # [B, T, latent]

        return z, pi, mu_all, logvar_all, comp_idx
