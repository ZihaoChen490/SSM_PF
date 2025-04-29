import math
import torch
import torch.nn as nn
from src.arch.s4 import S4

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
#from mamba_ssm import Mamba
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(
            torch.arange(half_dim, device=device) * -embeddings
        )
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings



class S6Layer(nn.Module):
    def __init__(self, d_model, kernel_size=3, dropout=0.0):
        """
        d_model: dimension of the S4 layer output.
        kernel_size: for the causal conv.
        dropout: dropout rate.
        """
        super().__init__()
        # S4 layer to get a time-dependent representation.
        self.s4 = S4Layer(d_model, dropout=dropout)
        # 1D convolution parameters (using causal conv if available)
        self.kernel_size = kernel_size
        self.conv1d_weight = nn.Parameter(torch.randn(d_model, 1, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.zeros(d_model))
        # Projection to obtain a “doubled” representation.
        self.x_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        # For delta, we use a projection that produces a vector of the same size as d_model.
        self.delta_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        # Output projection after selective scan.
        self.out_proj_weight = nn.Parameter(torch.randn(d_model, d_model))
        self.out_proj_bias = nn.Parameter(torch.zeros(d_model))
        # For the selection mechanism, we assume a single learned A matrix.
        # In Mamba’s code, A is of shape (d_model, N); here we set N = d_model for simplicity.
        self.A = nn.Parameter(torch.randn(d_model, d_model))
        # For simplicity, we use None for B, C, D and delta_bias.
        self.delta_softplus = True
        self.checkpoint_lvl = 1
        # (Optional: you can add RMS normalization parameters as in Mamba.)
    
    def forward(self, x):
        """
        x: [B, L, d_model] – a time series input.
        We assume x is in the time domain.
        """
        B, L, d = x.shape
        # First, rearrange x to [B, d_model, L] as expected by the S4 layer.
        x = x.transpose(-1, -2)
        # Get the S4 output (with residual connection)
        s4_out, _ = self.s4(x)  # shape: [B, d_model, L]
        
        # Apply a causal convolution to s4_out.
        # Use causal_conv1d_fn if available; otherwise, use a standard conv1d.
        if causal_conv1d_fn is not None:
            conv_out = causal_conv1d_fn(s4_out, rearrange(self.conv1d_weight, "d 1 w -> d w"), self.conv1d_bias, activation="silu")
        else:
            # For same padding, pad manually
            pad = self.kernel_size // 2
            conv_out = F.conv1d(s4_out, self.conv1d_weight, self.conv1d_bias, padding=pad)
        
        # Now, flatten conv_out over batch and length to prepare for projection.
        # conv_out: [B, d_model, L] -> [B*L, d_model]
        x_dbl = rearrange(conv_out, "b d l -> (b l) d")
        # Project x_dbl with x_proj_weight
        x_dbl = F.linear(x_dbl, self.x_proj_weight)  # shape: [B*L, d_model]
        
        # Compute delta: project a portion of x_dbl with delta_proj_weight.
        # Here we use all d_model dimensions; you can choose a lower rank if desired.
        delta = self.delta_proj_weight @ x_dbl.t()  # shape: [d_model, B*L]
        # Rearrange delta to [B, d_model, L]
        delta = rearrange(delta, "d (b l) -> b d l", l=L)
        
        # Prepare a dummy z (for example, zeros) of the same shape as conv_out.
        z = torch.zeros_like(conv_out)
        
        # Now, call the selective scan function (Mamba's selection mechanism).
        # In Mamba, selective_scan_fn expects:
        # u: [B, d_model, L] (we use conv_out)
        # delta: computed above
        # A: learned parameter, B, C, D can be None for now.
        out = selective_scan_fn(
            u=conv_out,
            delta=delta,
            A=self.A,
            B=None,
            C=None,
            D=None,
            z=z,
            delta_bias=None,
            delta_softplus=self.delta_softplus,
            return_last_state=False,
        )
        # Now, out is expected to be [B, d_model, L] (or similar).
        # Apply an output projection: first rearrange to [B, L, d_model]
        out = rearrange(out, "b d l -> b l d")
        out = F.linear(out, self.out_proj_weight, self.out_proj_bias)  # [B, L, d_model]
        return out


def Conv1dKaiming(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer




class S4Layer(nn.Module):
    def __init__(
        self,
        d_model,
        dropout=0.0,
    ):
        super().__init__()
        self.layer = S4( d_model=d_model,
            d_state=128,
            bidirectional=True,
            dropout=dropout,
            transposed=True,
            postact=None,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = (
            nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()
        )

    def forward(self, x):
        """
        Input x is shape (B, d_input, L)
        """
        z = x
        # Prenorm
        z = self.norm(z.transpose(-1, -2)).transpose(-1, -2)
        # Apply layer: we ignore the state input and output for training
        z, _ = self.layer(z)
        # Dropout on the output of the layer
        z = self.dropout(z)
        # Residual connection
        x = z + x
        return x, None

    def default_state(self, *args, **kwargs):
        return self.layer.default_state(*args, **kwargs)

    def step(self, x, state, **kwargs):
        z = x
        # Prenorm
        z = self.norm(z.transpose(-1, -2)).transpose(-1, -2)
        # Apply layer
        z, state = self.layer.step(z, state, **kwargs)
        # Residual connection
        x = z + x
        return x, state

class S4Block(nn.Module):
    def __init__(self, d_model, dropout=0.0, expand=2, num_features=0):
        super().__init__()
        self.s4block = S4Layer(d_model, dropout=dropout)

        self.time_linear = nn.Linear(d_model, d_model)
        self.tanh = nn.Tanh()
        self.sigm = nn.Sigmoid()
        self.out_linear1 = nn.Conv1d(
            in_channels=d_model, out_channels=d_model, kernel_size=1
        )
        self.out_linear2 = nn.Conv1d(
            in_channels=d_model, out_channels=d_model, kernel_size=1
        )
        self.feature_encoder = nn.Conv1d(num_features, d_model, kernel_size=1)

    def forward(self, x, t, features=None):
        t = self.time_linear(t)[:, None, :].repeat(1, x.shape[2], 1)
        t = t.transpose(-1, -2)
        out, _ = self.s4block(x + t)
        if features is not None:
            out = out + self.feature_encoder(features)
        out = self.tanh(out) * self.sigm(out)
        out1 = self.out_linear1(out)
        out2 = self.out_linear2(out)
        return out1 + x, out2




class BackboneModel(nn.Module):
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
        super().__init__()
        # output_dim=1
        # input_dim=1
        if residual_block == "s4":
            residual_block = S4Block
        else:
            raise ValueError(f"Unknown residual block {residual_block}")
        self.input_init = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.time_init = nn.Sequential(
            nn.Linear(step_emb, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out_linear = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        residual_blocks = []
        for i in range(num_residual_blocks):
            residual_blocks.append(
                residual_block(
                    hidden_dim, num_features=num_features, dropout=dropout
                )
            )
        self.residual_blocks = nn.ModuleList(residual_blocks)
        self.step_embedding = SinusoidalPositionEmbeddings(step_emb)
        self.init_skip = init_skip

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
        self.class_linear = nn.Linear(output_dim, 2)
        self.class_activation = nn.Softmax(dim=-1)  # Optional: Use if you need probabilities
        
    def forward(self, input, t, features=None):
        if self.training:
            # Create a mask of the same shape as input, with probability p for keeping elements.
            p_keep = 0.9  # for example, keep 90% of the values
            mask = (torch.rand_like(input) < p_keep).float()
            input = input * mask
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
        class_probs = self.class_activation(class_logits)  # Optional

        return class_logits, class_probs
    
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
    #     class_probs = self.class_activation(class_logits)  # [B * C, L, 2]
        
    #     # Optionally, if you wish to reassemble the channel outputs back to the original batch,
    #     # you can reshape from [B * C, L, 2] to [B, C, L, 2] or combine channels in another way.
    #     # For example:
    #     # class_logits = class_logits.reshape(B, C, L, 2)
    #     # class_probs = class_probs.reshape(B, C, L, 2)
        
    #     return class_logits, class_probs
    
    

class DynamightDenoiser(BackboneModel):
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
    
    def forward(self, input, features=None):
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


# self.main_backbone = Mamba(
        #     # This module uses roughly 3 * expand * d_model^2 parameters
        #     d_model= input_dim, # Model dimension d_model
        #     d_state=32,  # SSM state expansion factor
        #     d_conv=20,    # Local convolution width
        #     expand=4,    # Block expansion factor
        # ).to("cuda")

# class DynamightEncoder(nn.Module):
#     def __init__(
#         self,
#         input_dim,         # Raw time series feature dimension
#         hidden_dim,        # Hidden dimension for SSM backbone
#         output_dim,        # Latent dimension (for mu, log_var)
#         step_emb,          # Time embedding dimension (for diffusion, not necessarily Fourier)
#         num_residual_blocks,
#         num_features,
#         residual_block="s4",
#         dropout=0.0,
#         init_skip=False,
#         fourier_hidden_dim=32,   # New hyperparameter for Fourier branch
#         fourier_output_dim=32    # New hyperparameter for Fourier branch output
#     ):
#         super().__init__()
#         # Standard backbone using SSM or similar
#         self.main_backbone = BackboneModel(
#             input_dim, hidden_dim, output_dim,  # output_dim replaced by hidden_dim for encoder
#             step_emb, num_residual_blocks, num_features,
#             residual_block, dropout, init_skip=init_skip, )
#         self.fourier_branch = FourierBranch(output_dim, fourier_hidden_dim, fourier_output_dim)
#         self.fusion_fc = nn.Linear(output_dim + fourier_output_dim, hidden_dim)
        
#         # Finally, linear layers to produce mu and log_var:
#         self.mu_linear = nn.Linear(output_dim, output_dim)
#         self.log_var_linear = nn.Linear(output_dim, output_dim)
    
#     def forward(self, x, t, features=None):
#         """
#         x: [B, T, input_dim]
#         t: [B] or similar.
#         """
#         # Get features from the SSM-based backbone.
#         ssm_features = self.main_backbone(x ,t ,features)  # [B, T, hidden_dim]
#         # print('ssm_features',ssm_features)
#         # print('ssm_features',ssm_features.shape)
#         # Use average pooling over the sequence dimension to get a global vector:
        
#         # Get Fourier branch features directly from the input x.
#         #fourier_features = self.fourier_branch(x)  # [B, fourier_output_dim]
#         #safety = torch.isnan(fourier_features).sum()
#         # print('safety',safety)
#         # Concatenate along the last dimension and fuse:
#         #fused_features = torch.cat([ssm_features, fourier_features], dim=-1)
#         #fused = self.fusion_fc(fused_features)  # [B, hidden_dim]
        
#         # Then produce mu and log_var:
#         mu = self.mu_linear(ssm_features)              
#         raw_log_var = self.log_var_linear(ssm_features)
#         log_var = torch.clamp(raw_log_var, min=-8, max=8)
        
#         # Use a softplus-based trick for stability:
#         #std = torch.sqrt(log_var)
#         std = torch.exp(0.5 * log_var) 
#         eps = torch.randn_like(std)
#         z = mu + eps * std
#         return z, mu, log_var

    # def forward(self, x, t, features=None):
    #     """
    #     x: [B, T, C]  where C is the number of channels.
    #     t: [B] or similar.
    #     features: (optional) additional features.
    #     """
    #     # Separate the channels: make each channel its own sample.
    #     # New shape will be: [B * C, T, 1]
    #     B, T, C = x.shape
    #     # Using einops (or you can use standard PyTorch reshaping):
    #     x_channel_sep = rearrange(x, 'b t c -> (b c) t 1')
        
    #     # If your time embedding 't' is not channel-specific,
    #     # you need to repeat it for each channel.
    #     t_channel_sep = t.unsqueeze(1).repeat(1, C).reshape(B * C)
        
    #     # Similarly, if features are provided and are per-sample, you should repeat them.
    #     if features is not None:
    #         # Assuming features originally have shape [B, T, F]
    #         _, T_feat, F_feat = features.shape
    #         features = rearrange(features, 'b t f -> (b f) t 1')  # This is only an example!
    #         # Alternatively, if features should be repeated along the channel dimension:
    #         features = features.unsqueeze(1).repeat(1, C, 1, 1).reshape(B * C, T_feat, -1)
    #         # Adjust the above depending on the actual shape and meaning of your features.
        
    #     # Now feed the channel-separated input to the SSM backbone.
    #     ssm_features = self.main_backbone(x_channel_sep, t_channel_sep, features)
    #     # ssm_features is expected to be [B * C, T, hidden_dim]
        
    #     # Process the original channel-separated input through the Fourier branch.
    #     fourier_features = self.fourier_branch(x_channel_sep)
    #     # fourier_features is expected to be [B * C, fourier_output_dim]
        
    #     # Before fusion, you may need to pool the SSM features over time (if not done internally).
    #     # For example, average pool over the time dimension:
    #     # print('ssm_features',ssm_features.shape)
    #     # print('fourier_features',fourier_features.shape)        
    #     # Concatenate the pooled SSM features and Fourier features:
    #     fused_features = torch.cat([ssm_features, fourier_features], dim=-1)
    #     fused = self.fusion_fc(fused_features)  # [B * C, hidden_dim]
        
    #     # Then produce mu and log_var:
    #     mu = self.mu_linear(fused)              
    #     raw_log_var = self.log_var_linear(fused)
    #     log_var = torch.clamp(raw_log_var, min=-10, max=20)
        
    #     # Use a softplus-based trick for stability:
    #     std = torch.exp(0.5 * log_var) 
    #     eps = torch.randn_like(std)
    #     z = mu + eps * std
        
    #     # If needed, you might want to reassemble the per-channel latent codes back to the original batch shape.
    #     # For example, you could reshape z from [B * C, output_dim] back to [B, C, output_dim]:
    #     z = z.reshape(B, -1, C)
    #     mu = mu.reshape(B, -1, C  )
    #     log_var = log_var.reshape(B, -1, C)
        
    #     return z, mu, log_var

class DynamightEncoder(nn.Module):
    def __init__(
        self,
        input_dim,         # Raw time series feature dimension
        hidden_dim,        # Hidden dimension for SSM backbone
        output_dim,        # Latent dimension for each Gaussian component
        step_emb,          # Time embedding dimension
        num_residual_blocks,
        num_features,
        num_components=5,  # 混合组件数量
        residual_block="s4",
        dropout=0.0,
        init_skip=False,
        fourier_hidden_dim=32,
        fourier_output_dim=32
    ):
        super().__init__()
        self.num_components = num_components
        # SSM 分支（保持不变）
        self.main_backbone = BackboneModel(
            input_dim, hidden_dim, output_dim,  # 注意：这里 latent_dim 用作中间特征维度
            step_emb, num_residual_blocks, num_features,
            residual_block, dropout, init_skip=init_skip,
        )
        # # 可选的 Fourier 分支（如需要，可拼接使用）
        # self.fourier_branch = FourierBranch(output_dim, fourier_hidden_dim, fourier_output_dim)
        # # 融合层（可选）
        # self.fusion_fc = nn.Linear(output_dim + fourier_output_dim, hidden_dim)
        
        # 下面三个线性层分别用于输出混合模型参数：
        # 输出混合权重的 logits，shape: [B, num_components]
        self.pi_linear = nn.Linear(output_dim, num_components)
        # 输出均值，输出维度为 num_components * latent_dim
        self.mu_linear = nn.Linear(output_dim, num_components * output_dim)
        # 输出对数方差，输出维度为 num_components * latent_dim
        self.log_var_linear = nn.Linear(output_dim, num_components * output_dim)
    
    def forward(self, x, t, features=None):
        """
        x: [B, T, input_dim]
        Outputs:
        z: [B, T, latent_dim] — sampled latent variables at each timestep.
        pi: [B, T, num_components] — mixture weights.
        mu: [B, T, num_components, latent_dim] — means for all components.
        log_var: [B, T, num_components, latent_dim] — log variances for all components.
        comp_idx_expanded: [B, T, 1, latent_dim] — expanded indices of chosen components.
        """
        # 1. Get SSM features, shape: [B, T, latent_dim]
        ssm_features = self.main_backbone(x, t, features)

        # 2. Predict mixture parameters
        pi_logits = self.pi_linear(ssm_features)  # [B, T, num_components]
        # print("pi_logits shape:", pi_logits.shape)
        pi = torch.softmax(pi_logits, dim=-1)      # [B, T, num_components]
        pi = pi.clamp(min=1e-6, max=1.0)
        #print("pi shape:", pi.shape)
        # 3. Predict mu and log_var in flattened form then reshape
        B, T, _ = ssm_features.shape
        mu_flat = self.mu_linear(ssm_features)           # [B, T, num_components * latent_dim]
        #print("mu_flat shape:", mu_flat.shape)
        log_var_flat = self.log_var_linear(ssm_features)  # [B, T, num_components * latent_dim]
        #print("log_var_flat shape:", log_var_flat.shape)
        latent_dim = mu_flat.shape[-1] // self.num_components
        mu = mu_flat.view(B, T, self.num_components, latent_dim)           # [B, T, K, latent_dim]
        #print("mu shape:", mu.shape)
        log_var = log_var_flat.view(B, T, self.num_components, latent_dim)  # [B, T, K, latent_dim]
        log_var = torch.clamp(log_var, min=-16.0, max=8.0)
        #print("log_var shape:", log_var.shape)
        # 4. Compute standard deviation
        std = torch.exp(0.5 * log_var)  # [B, T, K, latent_dim]
        #print("std shape:", std.shape)
        # 5. Sample component indices per timestep
        comp_idx = torch.multinomial(pi.view(-1, self.num_components), num_samples=1).view(B, T)
        #print("comp_idx shape:", comp_idx.shape)
        # 6. Expand indices for gathering, then gather the corresponding mu and std
        comp_idx_expanded = comp_idx.unsqueeze(2).unsqueeze(3).expand(B, T, 1, latent_dim)
        #print("comp_idx_expanded shape:", comp_idx_expanded.shape)
        chosen_mu = torch.gather(mu, 2, comp_idx_expanded).squeeze(2)   # [B, T, latent_dim]
        #print("chosen_mu shape:", chosen_mu.shape)
        chosen_std = torch.gather(std, 2, comp_idx_expanded).squeeze(2)  # [B, T, latent_dim]
        #print("chosen_std shape:", chosen_std.shape)
        # 7. Sample latent variable z using the reparameterization trick
        eps = torch.randn_like(chosen_std)
        z = chosen_mu + chosen_std * eps  # [B, T, latent_dim]
        #print("z shape:", z.shape)
        return z, pi, mu, log_var, comp_idx_expanded


class DPVAEEncoder(nn.Module):
    def __init__(self,
                 input_dim, hidden_dim, output_dim, step_emb,
                 num_residual_blocks, num_features,  residual_block="s4",        dropout=0.0,  init_skip=False, num_components=5,
                 stick_alpha=1.0):
        super().__init__()
        self.K = num_components #truncation_K
        self.alpha = stick_alpha

        # 1) SSM backbone as before
        self.main_backbone = BackboneModel(
            input_dim, hidden_dim, output_dim,
            step_emb, num_residual_blocks, num_features,
            residual_block, dropout, init_skip=init_skip)

        # 2) Instead of pi_linear, we predict Kumaraswamy parameters (a,b) for each stick:
        #    shape: [B,T,K]
        self.v_a = nn.Linear(output_dim, self.K)
        self.v_b = nn.Linear(output_dim, self.K)

        # 3) The Gaussian heads remain as before:
        self.mu_linear     = nn.Linear(output_dim, self.K * output_dim)
        self.logvar_linear = nn.Linear(output_dim, self.K * output_dim)

    def forward(self, x, t, features=None):
        B, T, _ = x.shape
        ssm = self.main_backbone(x, t, features)  # [B,T,latent_dim]

        # --- 1) sample stick-breaking weights via Kumaraswamy ---
        a = F.softplus(self.v_a(ssm)) + 1e-3      # ensure > 0
        b = F.softplus(self.v_b(ssm)) + 1e-3

        # reparam sampling: u ~ Uniform(0,1)
        u = torch.rand_like(a)
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)      # draws from Kumar(a,b)

        # compute pi via stick-breaking:
        # π₁ = v₁
        # π₂ = v₂ (1−v₁)
        # π₃ = v₃ (1−v₁)(1−v₂)
        # …
        # π_K = ∏_{k=1}^{K−1} (1−v_k)
        one_minus_v = 1 - v
        # cumulative product of (1−v) along K axis:
        cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)  # [B,T,K]
        # shift cumprod to right and insert ones for π₁ denominator:
        pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
        denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
        pi = v * denom  # [B,T,K], sums approximately to 1

        # --- 2) the Gaussian parameters as before ---
        latent_dim = ssm.size(-1)
        mu_flat    = self.mu_linear(ssm).view(B, T, self.K, latent_dim)
        logvar_flat= self.logvar_linear(ssm).view(B, T, self.K, latent_dim)
        logvar     = torch.clamp(logvar_flat, -16, 8)
        std        = (0.5 * logvar).exp()

        # 3) draw a component index per time step
        comp_idx = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        idx = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, latent_dim)

        # 4) gather and reparameterize
        chosen_mu  = torch.gather(mu_flat, 2, idx).squeeze(2)    # [B,T,latent_dim]
        chosen_std = torch.gather(std,   2, idx).squeeze(2)     # [B,T,latent_dim]
        eps        = torch.randn_like(chosen_std)
        z          = chosen_mu + chosen_std * eps

        return z, pi, mu_flat, logvar, idx


# class FourierBranch(nn.Module):
#     def __init__(self, input_dim, fourier_hidden_dim, output_dim):
#         """
#         A simple branch that computes the FFT along the time dimension,
#         extracts the amplitude, and processes it with some layers.
#         """
#         super().__init__()
#         # For example, a linear layer to reduce the FFT amplitude features:
#         self.fc1 = nn.Linear(input_dim, fourier_hidden_dim)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(fourier_hidden_dim, output_dim)
    
#     def forward(self, x):
#         # x: [B, T, C_in]
#         fft_x = torch.fft.fft(x, dim=1)         # [B, T, C_in]
#         amplitude = torch.abs(fft_x)              # [B, T, C_in]
#         #T = amplitude.size(1)
#         # Mask out lower frequencies: set the first half to zero
#         #masked_amplitude = amplitude.clone()
#         #masked_amplitude[:, :T//2, :] = 0.0       # Zero out lower frequencies
#         # Optionally, you can choose to use the masked amplitude directly:
#         out = self.fc1(amplitude)          # [B, T, fourier_hidden_dim]
#         out = self.relu(out)
#         out = self.fc2(out)                       # [B, T, output_dim]
#         return out

