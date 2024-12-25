import torch
from torch import nn
from arch.transformer import Transformer
from einops.layers.torch import Rearrange

class CausalTransformerDecoder(nn.Module):
    def __init__(
        self,
        *,
        sequence_len,
        patch_size,
        dim,
        depth,
        heads,
        mlp_dim,
        
        latent_dim=256,
        channels=6,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0
    ):
        super().__init__()
        self.num_patches = sequence_len // patch_size
        # print('num_patches', self.num_patches)
        # print('sequence_len', sequence_len)
        # print('patch_size', patch_size)
        patch_dim = channels * patch_size
        # print('patch_dim', patch_dim)
        # Latent-to-Transformer input projection
        self.latent_to_transformer_input = nn.Sequential(
            nn.Linear(latent_dim, dim),
            nn.LayerNorm(dim))
        # Positional embedding and cls token (optional, can be reused from the encoder or omitted)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        # Transformer decoder
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout, causal=False)
        # Projection to input space
        self.to_patch_dim = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, patch_dim),
            nn.LayerNorm(patch_dim),
        )
        self.to_input = Rearrange("b h (p c) -> b c (h p)", p=patch_size)

    def forward(self, x):

        # Project the latent space back to the transformer input dimension
        latent_seq = self.latent_to_transformer_input(x)
        b, n, _ = latent_seq.shape
        latent_seq += self.pos_embedding[:, :n]
        latent_seq = self.dropout(latent_seq)
        #print('latent_seq', latent_seq.shape)
        # Transformer Decoder
        decoded_seq = self.transformer(latent_seq)
        # Project back to patches
        #print('decoded_seq', decoded_seq.shape)
        decoded_seq = decoded_seq[:, :self.num_patches]  # Ensure it matches num_patches
        #print('decoded_seq2', decoded_seq.shape)
        decoded_seq = self.to_patch_dim(decoded_seq)
        #print('decoded_seq3', decoded_seq.shape)
        reconstructed_seq = self.to_input(decoded_seq)
        # layer_norm = nn.LayerNorm(reconstructed_seq.size()[1:]).to(latent_z.device)
        # reconstructed_seq=layer_norm(reconstructed_seq)
        #print('reconstructed_seq', reconstructed_seq.shape)
        return reconstructed_seq
    