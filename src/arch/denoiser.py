
import torch
from src.arch.StateSpaceModel import BackboneModel
# from src.arch.fast_backbone import FastBackbone





class DynamightDenoiser(BackboneModel):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        step_emb,
        num_residual_blocks,
        num_features,
        residual_block="s4",  # Use s4 by default
        dropout=0.0,
        init_skip=True,
        kernel_size=5,
        causal=False,
    ):
        # Store additional parameters for this class
        self.kernel_size = kernel_size
        self.causal = causal
        
        # Call parent constructor with only the parameters it accepts
        super().__init__(
            input_dim,
            hidden_dim,
            output_dim,
            step_emb,
            num_residual_blocks,
            num_features,
            residual_block,
            dropout,
            init_skip
        )


    def forward(self, input, t, features=None):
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
        return out
    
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
        
    #     return out.reshape(B, -1, C )
    
    