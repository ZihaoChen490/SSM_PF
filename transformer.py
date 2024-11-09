"""Adapted from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py"""

import torch
from torch import nn
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, causal=False):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

        self.causal = causal

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if self.causal:
            mask = torch.triu(torch.ones_like(dots), diagonal=1).bool()
            dots.masked_fill_(mask, float("-inf"))
           
        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0, causal=False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout, causal=causal),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
            )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


class CausalTransformer(nn.Module):
    def __init__(
        self,
        *,
        sequence_len,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_dim,
        pool="cls",
        channels=1,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0
    ):
        super().__init__()

        assert (
            sequence_len % patch_size == 0
        ), "Sequence length must be divisible by the patch size."

        num_patches = sequence_len // patch_size
        patch_dim = channels * patch_size
        self.channels = channels
        assert pool in {
            "cls",
            "mean",
        }, "pool type must be either cls (cls token) or mean (mean pooling)"

        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p) -> b h (p c)", p=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout, causal=True)

        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, x,mask=None):

        nan_mask = ~x.isnan().any(axis=-1)
        x[~nan_mask] = 0
        #x = self.input_fc(x)  # B x T x Ch
        # generate & apply mask
        if mask is None:
            if self.training:
                mask = self.mask_mode
            else:
                mask = 'all_true'
        #print('mask', mask)
        print('x', x.shape)
        x = self.to_patch_embedding(x)
        #print('x0', x.shape)
        if mask == 'binomial':
            mask = generate_binomial_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'continuous':
            mask = generate_continuous_mask(x.size(0), x.size(1)).to(x.device)
        elif mask == 'all_true':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
        elif mask == 'all_false':
            mask = x.new_full((x.size(0), x.size(1)), False, dtype=torch.bool)
        elif mask == 'mask_last':
            mask = x.new_full((x.size(0), x.size(1)), True, dtype=torch.bool)
            mask[:, -1] = False
        
        mask &= nan_mask
        x[~mask] = 0        
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        # print('x1', x.shape)
        # print('pos_embedding', self.pos_embedding[:, : (n + 1)].shape)
        # print('cls_tokens', cls_tokens.shape)
        x += self.pos_embedding[:, : (n + 1)]
        x = self.dropout(x)

        x  = self.transformer(x)

        
        cls_token = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        cls_token = cls_token.detach()

        cls_token = self.to_latent(cls_token)
        # print('cls_token', cls_token.shape)
        # cls= self.mlp_head(cls_token)
        # print('cls_final', cls.shape)
        return x, self.mlp_head(cls_token)

def generate_binomial_mask(B, T, p=0.5):
    return torch.from_numpy(np.random.binomial(1, p, size=(B, T))).to(torch.bool)


def generate_continuous_mask(B, T, n=5, l=0.1):
    res = torch.full((B, T), True, dtype=torch.bool)
    if isinstance(n, float):
        n = int(n * T)
    n = max(min(n, T // 2), 1)
    
    if isinstance(l, float):
        l = int(l * T)
    l = max(l, 1)
    
    for i in range(B):
        for _ in range(n):
            t = np.random.randint(T-l+1)
            res[i, t:t+l] = False
    return res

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
    
    
class LatentDiffusionTransformer(nn.Module):
    def __init__(
        self,
        *,
        num_tokens,
        dim,
        depth,
        heads,
        mlp_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        steps=100,
    ):
        super().__init__()

        if num_tokens <= 1:
            raise ValueError("number of tokens must be greater than one")
        self.num_tokens = num_tokens

        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout, causal=True)

        self.step_emb = nn.Embedding(steps, dim)

    def forward(self, x, step_idx):
        b, n, _ = x.shape
        x += self.pos_embedding[:, :n]
        #print('self.step_idx',step_idx.shape)
        x = torch.cat((self.step_emb(step_idx)[:, None, :], x), dim=1)

        x = self.dropout(x)
        x = self.transformer(x)
        x = x[:, 1:]
        return x


class LatentConsistencyModel:
    def __init__(self, denoiser, noise_scheduler, encoder, mu=0.999):
        self.denoiser = denoiser
        self.noise_scheduler = noise_scheduler
        self.encoder = encoder
        self.mu = mu
        self.theta = denoiser.parameters()
        self.theta_ema = {k: v.clone().detach() for k, v in denoiser.state_dict().items()}

    def update_ema(self):
        with torch.no_grad():
            for key, param in self.denoiser.named_parameters():
                ema_param = self.theta_ema[key]
                ema_param.mul_(self.mu).add_(param, alpha=1 - self.mu)
                self.theta_ema[key] = ema_param

    def step(self, online_y, target_y, guidance_scale):
        kernel_size = self.denoiser.num_tokens - 1
        target_y = rearrange(target_y[:, 1:], "b n c -> b c n ()")
        unfolded_future = F.unfold(target_y, kernel_size=(kernel_size, 1))
        unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)

        # Sample noise and time steps
        noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)
        timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
        noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)

        # ODE Solver and Consistency Step
        z_tn_k = noisy_future
        z_tn = z_tn_k + (1 + guidance_scale) * self.denoiser(z_tn_k, timesteps)
        z_hat_tn = z_tn_k + (1 + guidance_scale) * self.denoiser(z_tn, timesteps)
        
        # Compute loss
        consistency_loss = F.mse_loss(z_hat_tn, z_tn)

        # Apply gradients and update model
        loss = consistency_loss
        loss.backward()
        optimizer.step()

        # Update EMA of parameters
        self.update_ema()

        return loss.item()