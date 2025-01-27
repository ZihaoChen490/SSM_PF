import math
import torch
from torch import nn
from arch.s4 import S4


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
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamightEncoder(nn.Module):
    def __init__(
        self,
        input_dim,         # Raw time series feature dimension
        hidden_dim,        # Hidden dimension for SSM backbone
        output_dim,        # Latent dimension (for mu, log_var)
        step_emb,          # Time embedding dimension (for diffusion, not necessarily Fourier)
        num_residual_blocks,
        num_features,
        residual_block="s4",
        dropout=0.0,
        init_skip=False,
        fourier_hidden_dim=32,   # New hyperparameter for Fourier branch
        fourier_output_dim=32    # New hyperparameter for Fourier branch output
    ):
        super().__init__()
        # Standard backbone using SSM or similar
        self.main_backbone = BackboneModel(
            input_dim, hidden_dim, output_dim,  # output_dim replaced by hidden_dim for encoder
            step_emb, num_residual_blocks, num_features,
            residual_block, dropout, init_skip=init_skip,
        )
        
        # Additional Fourier branch. Here we assume that x has shape [B, T, input_dim],
        # and we want to extract Fourier features from it.
        self.fourier_branch = FourierBranch(output_dim, fourier_hidden_dim, fourier_output_dim)
        
        # We'll fuse the SSM branch features and the Fourier branch features.
        # Suppose we apply average pooling to the SSM output over time:
        self.fusion_fc = nn.Linear(output_dim + fourier_output_dim, hidden_dim)
        
        # Finally, linear layers to produce mu and log_var:
        self.mu_linear = nn.Linear(hidden_dim, output_dim)
        self.log_var_linear = nn.Linear(hidden_dim, output_dim)
        # print('input_dim',input_dim)
        # print('hidden_dim',hidden_dim)
        # print('output_dim',output_dim)
    
    def forward(self, x, t, features=None):
        """
        x: [B, T, input_dim]
        t: [B] or similar.
        """
        # Get features from the SSM-based backbone.
        ssm_features = self.main_backbone(x, t, features)  # [B, T, hidden_dim]
        # Use average pooling over the sequence dimension to get a global vector:
        
        # Get Fourier branch features directly from the input x.
        fourier_features = self.fourier_branch(x)  # [B, fourier_output_dim]
        
        # Concatenate along the last dimension and fuse:
        fused_features = torch.cat([ssm_features, fourier_features], dim=-1)
        fused = self.fusion_fc(fused_features)  # [B, hidden_dim]
        
        # Then produce mu and log_var:
        mu = self.mu_linear(fused)              
        raw_log_var = self.log_var_linear(fused)
        log_var = torch.clamp(raw_log_var, min=-10, max=20)
        
        # Use a softplus-based trick for stability:
        #std = torch.sqrt(log_var)
        std = torch.exp(0.5 * log_var) 
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, log_var


import torch
import torch.nn as nn
import torch.nn.functional as F

class FourierBranch(nn.Module):
    def __init__(self, input_dim, fourier_hidden_dim, output_dim):
        """
        A simple branch that computes the FFT along the time dimension,
        extracts the amplitude, and processes it with some layers.
        """
        super().__init__()
        # For example, a linear layer to reduce the FFT amplitude features:
        self.fc1 = nn.Linear(input_dim, fourier_hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(fourier_hidden_dim, output_dim)
    
    def forward(self, x):
        # x: [B, T, C_in] ; assume T is the time dimension
        # Compute FFT along the time axis (dim=1) for each channel.
        fft_x = torch.fft.fft(x, dim=1)  # shape: [B, T, C_in], complex-valued
        # We take the amplitude:
        amplitude = torch.abs(fft_x)     # [B, T, C_in]
        # Optionally, you could take the average or select high-frequency components:
        # For instance, take a global average over time, or only use the high-frequency part:
        # high_freq = amplitude[:, T//2:, :] # last half, if high frequencies lie there.
        # For simplicity, let’s compute a mean amplitude over time:
        amp_features = amplitude

        # Process through a small network:
        out = self.fc1(amp_features)  # [B, fourier_hidden_dim]
        out = self.relu(out)
        out = self.fc2(out)           # [B, output_dim]
        return out