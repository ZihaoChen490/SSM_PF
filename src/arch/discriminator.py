
import torch
import torch.nn as nn
from src.arch.StateSpaceModel import BackboneModel
from torch.nn.utils import spectral_norm
from einops import rearrange, repeat
from src.arch.decoder import TimeSeriesTransformer
# class DynamightDisciminator(BackboneModel):
#     def __init__(
#         self,
#         input_dim,
#         hidden_dim,
#         output_dim,
#         step_emb,
#         num_residual_blocks,
#         num_features,
#         residual_block="s4",
#         dropout=0.0,
#         init_skip=True,
#     ):
#         super().__init__(
#             input_dim,
#             hidden_dim,
#             output_dim,
#             step_emb,
#             num_residual_blocks,
#             num_features,
#             residual_block,
#             dropout,
#             init_skip,
#         )
#         self.class_linear    = nn.Linear(output_dim, 2)
#         self.class_activation = nn.Softmax(dim=-1)

#     def _stats(self, name, x):
#         # helper to print basic stats
#         num_nan = torch.isnan(x).sum().item()
#         num_inf = torch.isinf(x).sum().item()
#         print(f"[Discriminator] {name}: shape={tuple(x.shape)}, "
#               f"nan={num_nan}, inf={num_inf}, "
#               f"min={x.min().item():.4e}, mean={x.mean().item():.4e}, max={x.max().item():.4e}")
#         return

#     def forward(self, input, t, features=None):
#         # 1) optional random mask
#         if self.training:
#             p_keep = 0.9
#             mask = (torch.zeros_like(input) < p_keep).float()
#             input = input * mask
#             self._stats("after random mask", input)

#         # 2) initial mapping
#         x = self.input_init(input)  # B, L, C
#         self._stats("after input_init", x)

#         # 3) time embedding
#         t_emb = self.step_embedding(t)
#         t_init = self.time_init(t_emb)
#         self._stats("after time_init", t_init)

#         # 4) permute for residual blocks
#         x = x.transpose(-1, -2)      # B, C, L
#         if features is not None:
#             features = features.transpose(-1, -2)
#             self._stats("features after transpose", features)

#         # 5) each residual block
#         skips = []
#         for i, layer in enumerate(self.residual_blocks):
#             x, skip = layer(x, t_init, features)
#             self._stats(f"after residual block {i}", x)
#             self._stats(f" skip {i}", skip)
#             skips.append(skip)

#         # 6) combine skips
#         skip = torch.stack(skips).sum(0)
#         self._stats("after stacking/skipping", skip)
#         skip = skip.transpose(-1, -2)  # B, L, C
#         self._stats("skip after transpose back", skip)

#         # 7) final linear + skip connection
#         out = self.out_linear(skip)
#         self._stats("after out_linear", out)
#         if self.init_skip:
#             out = out + input
#             self._stats("after init_skip add", out)

#         # 8) classification head
#         class_logits = self.class_linear(out)
#         self._stats("class_logits", class_logits)
#         # class_probs  = self.class_activation(class_logits)
#         # self._stats("class_probs", class_probs)

#         return class_logits, None



class DynamightDisciminator(BackboneModel):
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
        #self.class_linear = nn.Linear(output_dim, 2)
        self.class_linear    = nn.Linear(output_dim, 2)
        self.class_activation = nn.Softmax(dim=-1)  # Optional: Use if you need probabilities
        
    def forward(self, input, t, features=None):
        # if self.training:
        #     # Create a mask of the same shape as input, with probability p for keeping elements.
        #     p_keep = 0.9  # for example, keep 90% of the values
        #     mask = (torch.zeros_like(input) < p_keep).float()
        #     input = input * mask
        x = self.input_init(input)  # B, L ,C
        t = self.time_init(self.step_embedding(t))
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
                # Classification layers
        class_logits = self.class_linear(out)
        #class_probs = self.class_activation(class_logits)  # Optional

        return class_logits, None#class_probs
    
    # def forward(self, input, t, features=None):
    #     """
    #     Args:
    #         input: Tensor of shape [B, L, C] (B=batch, L=sequence length, C=channels)
    #         t: Tensor of shape [B] (or similar time indices)
    #         features: Optional auxiliary features.
        
    #     We will separate channels so that the effective input to the backbone becomes:
    #         [B * C, L, 1]
    #     """
    #     B, L, C = input.shape
        
    #     if self.training:
    #         # Create a mask of the same shape as input, with probability p for keeping elements.
    #         p_keep = 0.9  # for example, keep 90% of the values
    #         mask = (torch.rand_like(input) < p_keep).float()
    #         input = input * mask
        
    #     # --- Channel Separation ---
    #     # Reshape input from [B, L, C] to [B * C, L, 1]
    #     input_sep = rearrange(input, 'b l c -> (b c) l 1')
        
    #     # Time embeddings: if t is [B] (or [B, ...]), replicate for each channel.
    #     t_sep = t.unsqueeze(1).repeat(1, C).reshape(B * C)
        
    #     # Process auxiliary features if provided.
    #     if features is not None:
    #         # Assume features come in shape [B, L, F]. If these are per-sample features,
    #         # replicate them for each channel.
    #         features_sep = rearrange(features, 'b l f -> (b) l f')
    #         features_sep = features_sep.unsqueeze(1).repeat(1, C, 1, 1).reshape(B * C, L, -1)
    #     else:
    #         features_sep = None
        
    #     # --- Processing through the Backbone ---
    #     # Note: self.input_init is defined in BackboneModel.
    #     x = self.input_init(input_sep)  # Expected shape: [B * C, L, hidden_dim]
        
    #     # Process time embedding.
    #     t_emb = self.time_init(self.step_embedding(t_sep))
    #     # t_emb should be of shape [B * C, hidden_dim] (or broadcastable later).
        
    #     # BackboneModel expects the feature dimension in a specific position.
    #     # Here we transpose x from [B * C, L, hidden_dim] to [B * C, hidden_dim, L].
    #     x = x.transpose(-1, -2)
    #     if features_sep is not None:
    #         features_sep = features_sep.transpose(-1, -2)
        
    #     # Pass through the residual blocks.
    #     skips = []
    #     for layer in self.residual_blocks:
    #         x, skip = layer(x, t_emb, features_sep)
    #         skips.append(skip)
        
    #     # Aggregate skip connections.
    #     skip = torch.stack(skips).sum(0)
    #     skip = skip.transpose(-1, -2)  # now [B * C, L, hidden_dim]
    #     out = self.out_linear(skip)
        
    #     # Optionally add the residual connection.
    #     if self.init_skip:
    #         out = out + input_sep  # Shapes must match: both [B * C, L, 1]
        
    #     # --- Classification ---
    #     # Apply the classification layers.
    #     class_logits = self.class_linear(out)  # Shape: [B * C, L, 2]
    #     #class_probs = self.class_activation(class_logits)  # [B * C, L, 2]
        
    #     # Optionally, if you wish to reassemble the channel outputs back to the original batch,
    #     # you can reshape from [B * C, L, 2] to [B, C, L, 2] or combine channels in another way.
    #     # For example:
    #     # class_logits = class_logits.reshape(B, C, L, 2)
    #     # class_probs = class_probs.reshape(B, C, L, 2)
        
    #     return class_logits, None #class_probs




class TransformerDiscriminator(nn.Module):
    def __init__(
        self,
        # match up with how you’d build your TimeSeriesTransformer:
        input_size,
        context_length,
        prediction_length,
        latent_dim,
        depth,
        heads,
        mlp_dim,
        num_time_features=0,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        # a Transformer backbone that produces one hidden vector per time‐step
        self.backbone = TimeSeriesTransformer(
            input_size=input_size,
            output_size=latent_dim,       # hidden size of each position
            context_length=context_length,
            prediction_length=prediction_length,
            latent_dim=latent_dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            num_time_features=num_time_features,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )
        # classification head: from each time‐step’s latent to a single logit
        self.classifier = nn.Linear(latent_dim, 1)

    def forward(self, x, past_time_features=None, past_observed_mask=None):
        """
        x:    [B, L, C]  (we’ll assume C=1 here, or you can reshape channels into batch)
        past_time_features: optional time‐features of shape [B, L, F]
        returns: logits of shape [B, L, 1]
        """
        # if you have multiple channels C>1 you can flatten like in your old code:
        B, L, C = x.shape
        if C > 1:
            x = rearrange(x, 'b l c -> (b c) l')
            # and convert to a single feature per time step
            x = x.unsqueeze(-1)
            if past_time_features is not None:
                # no channel‐specific time features here; you might skip or tile
                past_time_features = None

        # pass through transformer: gives [B', L, latent_dim]
        h = self.backbone(
            past_values=x,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
        )
        # now classify each time step
        logits = self.classifier(h)        # [B', L, 1]
        return logits, None  # mimic (logits, probs) API