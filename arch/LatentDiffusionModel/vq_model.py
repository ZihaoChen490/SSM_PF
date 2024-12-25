import torch
import torch.nn as nn
from .model_utils import ConfigMixin, ModelMixin
from .base_outputs import VQEncoderOutput, DecoderOutput
from .vae_components import Encoder, Decoder, VectorQuantizer

class VQModel(ModelMixin, ConfigMixin, nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        block_out_channels=(64,),
        latent_channels=3,
        num_vq_embeddings=256,
        vq_embed_dim=None,
        scaling_factor=0.18215,
    ):
        super().__init__()

        if vq_embed_dim is None:
            vq_embed_dim = latent_channels

        # Encoder
        self.encoder = Encoder(
            in_channels=in_channels,
            out_channels=latent_channels,
            block_out_channels=block_out_channels,
            layers_per_block=1,
            double_z=False
        )

        self.quant_conv = nn.Conv2d(latent_channels, vq_embed_dim, 1)
        self.quantize = VectorQuantizer(num_vq_embeddings, vq_embed_dim, beta=0.25)
        self.post_quant_conv = nn.Conv2d(vq_embed_dim, latent_channels, 1)

        # Decoder
        self.decoder = Decoder(
            in_channels=latent_channels,
            out_channels=out_channels,
            block_out_channels=block_out_channels,
            layers_per_block=1,
        )

        self.scaling_factor = scaling_factor

    def encode(self, x: torch.Tensor, return_dict: bool = True) -> VQEncoderOutput:
        h = self.encoder(x)
        h = self.quant_conv(h)
        if not return_dict:
            return (h,)
        return VQEncoderOutput(latents=h)

    def decode(self, h: torch.Tensor, force_not_quantize: bool = False, return_dict: bool = True, shape=None):
        if not force_not_quantize:
            quant, commit_loss, _ = self.quantize(h)
        else:
            quant = h
            commit_loss = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)

        quant2 = self.post_quant_conv(quant)
        dec = self.decoder(quant2, quant if False else None)

        if not return_dict:
            return dec, commit_loss
        return DecoderOutput(sample=dec, commit_loss=commit_loss)

    def forward(self, sample: torch.Tensor, return_dict: bool = True):
        h = self.encode(sample).latents
        dec = self.decode(h)
        if not return_dict:
            return dec.sample, dec.commit_loss
        return dec
