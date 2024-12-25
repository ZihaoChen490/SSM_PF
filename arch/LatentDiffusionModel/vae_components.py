import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

############################################################
# Simplified versions of Encoder, Decoder, and VectorQuantizer
# NOTE: The original code references custom blocks (DownEncoderBlock2D, UpDecoderBlock2D, etc.).
# Here we provide simplified placeholders. In practice, implement your own down/up blocks.
############################################################

class SimpleDownBlock(nn.Module):
    """
    A simple downsampling block (conv + downsample) as a placeholder for DownEncoderBlock2D.
    Adjust as needed.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.block(x)


class SimpleUpBlock(nn.Module):
    """
    A simple upsampling block (conv transpose) as a placeholder for UpDecoderBlock2D.
    Adjust as needed.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.block(x)


class SimpleMidBlock(nn.Module):
    """
    A simple "middle" block that can add attention or residual connections.
    Here we just do a simple Conv block.
    """
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(32, channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        block_out_channels=(64,),
        layers_per_block=1,
        double_z=True,
    ):
        super().__init__()
        # Simple: first conv
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[0], 3, 1, 1)

        self.down_blocks = nn.ModuleList([])
        current_channels = block_out_channels[0]

        for oc in block_out_channels:
            self.down_blocks.append(SimpleDownBlock(current_channels, oc))
            current_channels = oc

        self.mid_block = SimpleMidBlock(current_channels)

        self.conv_norm_out = nn.GroupNorm(32, current_channels)
        self.conv_act = nn.SiLU()

        conv_out_channels = out_channels * 2 if double_z else out_channels
        self.conv_out = nn.Conv2d(current_channels, conv_out_channels, 3, 1, 1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        block_out_channels=(64,),
        layers_per_block=1,
    ):
        super().__init__()
        # Start from latent channels
        self.conv_in = nn.Conv2d(in_channels, block_out_channels[-1], 3, 1, 1)

        self.mid_block = SimpleMidBlock(block_out_channels[-1])

        self.up_blocks = nn.ModuleList([])
        reversed_block_out = list(reversed(block_out_channels))
        current_channels = reversed_block_out[0]

        for oc in reversed_block_out:
            self.up_blocks.append(SimpleUpBlock(current_channels, oc))
            current_channels = oc

        self.conv_norm_out = nn.GroupNorm(32, block_out_channels[0])
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, 3, 1, 1)

    def forward(self, x, latent_embeds=None):
        x = self.conv_in(x)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        return x


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e: int,
        vq_embed_dim: int,
        beta: float,
    ):
        super().__init__()
        self.n_e = n_e
        self.vq_embed_dim = vq_embed_dim
        self.beta = beta
        self.embedding = nn.Embedding(n_e, vq_embed_dim)
        self.embedding.weight.data.uniform_(-1.0 / n_e, 1.0 / n_e)

    def forward(self, z: torch.Tensor):
        # z: (B, C, H, W)
        # Move to BHWC
        z_perm = z.permute(0, 2, 3, 1).contiguous()
        flat_z = z_perm.view(-1, self.vq_embed_dim)

        # Compute distances
        dist = torch.cdist(flat_z, self.embedding.weight)
        indices = torch.argmin(dist, dim=1)
        z_q = self.embedding(indices).view(z_perm.shape)

        # Compute loss
        if self.beta is not None:
            loss = torch.mean((z_q.detach() - z_perm)**2) + self.beta * torch.mean((z_q - z_perm.detach())**2)
        else:
            loss = torch.mean((z_q.detach() - z_perm)**2) + torch.mean((z_q - z_perm.detach())**2)

        # Straight-through
        z_q = z_perm + (z_q - z_perm).detach()
        z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q, loss, (None, None, indices)

    def get_codebook_entry(self, indices: torch.LongTensor, shape: Tuple[int, ...]):
        z_q = self.embedding(indices)
        z_q = z_q.view(shape)
        z_q = z_q.permute(0, 3, 1, 2).contiguous()
        return z_q
