from torch import nn
from arch.transformer import Transformer
from gluonts.time_feature import time_features_from_frequency_str




class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        *,
        input_size,  # Number of input features per time step
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        context_length,  # Length of the past context
        prediction_length,  # Length of the prediction horizon
        latent_dim,  # Embedding dimension
        depth,  # Transformer depth
        heads,  # Number of attention heads
        mlp_dim,  # MLP hidden dimension
        freq=None,

        dropout=0.0,  # Dropout rate
        emb_dropout=0.0,  # Embedding dropout
    ):
        super().__init__()
        self.input_size = input_size
        self.time_features = (
            time_features_from_frequency_str(freq) if freq is not None else []
        )

        self.num_feat_dynamic_real = (
            1 + num_feat_dynamic_real + len(self.time_features)
        )
        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            )
        # Positional embedding for time features
        self.time_embedding = nn.Linear(self.num_time_features, latent_dim)
        self.past_values_embedding = nn.Linear(11, 64)

        # Embedding for static categorical features
        if num_feat_static_cat > 0:
            self.static_categorical_embedding = nn.Embedding(num_feat_static_cat, latent_dim)

        # Linear layer for static real features
        if num_feat_static_real > 0:
            self.static_real_projection = nn.Linear(num_feat_static_real, latent_dim)

        # Transformer
        self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)

        # Final projection
        self.projection = nn.Linear(latent_dim, input_size)

    def forward(
        self,
        past_values,
        past_time_features,
        past_observed_mask,
        static_categorical_features=None,
        static_real_features=None,
        future_values=None,
        future_time_features=None,
    ):
        batch_size, sequence_length = past_values.shape[:2]

        # Handle time features
        if past_time_features is not None:
            # Ensure correct shape for time features
            if past_time_features.ndim == 2:  # Flattened shape
                num_time_features = self.num_time_features
                past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
            #print('past_time_features', past_time_features.shape)
            #print('past_values', past_values.shape)
            #print('num_time_features', self.num_time_features)
            past_values = self.past_values_embedding(past_values)  # Map to latent space
            time_features = self.time_embedding(past_time_features)  # Embed time features
            #print('time_features', time_features.shape)
            x = past_values+ time_features  # Combine past values with time features
        else:
            x = past_values  # Use only past values if no time features are provided


        # Add static features if provided
        if static_categorical_features is not None:
            static_cat_emb = self.static_categorical_embedding(static_categorical_features)
            x += static_cat_emb
        if static_real_features is not None:
            static_real_emb = self.static_real_projection(static_real_features)
            x += static_real_emb

        # Process with Transformer
        x = self.transformer(x)

        # Apply final projection
        predictions = self.projection(x[:, -self.prediction_length :, :])  # Only project prediction window

        return predictions
