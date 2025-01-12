from torch import nn
from arch.transformer import Transformer
from gluonts.time_feature import time_features_from_frequency_str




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
        freq=None,
        dropout=0.0,  # Dropout rate
        emb_dropout=0.0,  # Embedding dropout
    ):
        super(TimeSeriesTransformer, self).__init__()
        self.input_size = input_size
        self.time_features = (
            time_features_from_frequency_str(freq) if freq is not None else []
        )

        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + num_feat_dynamic_real
                + 1  # log_scale
            )
        # Positional embedding for time features
        self.time_embedding = nn.Linear(self.num_time_features, latent_dim)
        self.past_values_embedding = nn.Linear(input_size, latent_dim)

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
        past_time_features = None,
        future_time_features=None,  # 3
        static_features=None,       # 4
        forecast_start=None,        # 5
        prediction_length=None,     # 6
        num_samples=None,           # 7
    ):
        batch_size, sequence_length = past_values.shape[:2]

        # Handle time features
        if past_time_features is not None:
            # Ensure correct shape for time features
            if past_time_features.ndim == 2:  # Flattened shape
                num_time_features = self.num_time_features
                past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
            # print('past_time_features', past_time_features.shape)
            # print('past_values', past_values.shape)
            # print('num_time_features', self.num_time_features)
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

        # Apply final projection
        #predictions = self.projection(x[:, -(self.prediction_length + self.context_length) :, :])  # Only project prediction window
        predictions = self.projection(x)  # Only project prediction window

        return predictions
