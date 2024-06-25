import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat

class SelfAttention(nn.Module):
    def __init__(self, dim, heads, attn_dropout_p=0.0, out_dropout_p=0.0):
        super().__init__()
        self.heads = heads
        self.attn_dropout_p = attn_dropout_p

        self.ln = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(out_dropout_p),
        )

    def forward(self, x):
        x = self.ln(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout_p)
        attn = rearrange(attn, 'b h n d -> b n (h d)')

        out = self.to_out(attn)
        return out

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout_p=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mult*dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(mult*dim, dim),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, dim, heads, 
                 ffn_mult=4, attn_dropout_p=0.0, lin_dropout_p=0.0):
        super().__init__()
        self.attn = SelfAttention(dim, heads, attn_dropout_p, lin_dropout_p)
        self.ffn = FeedForward(dim, ffn_mult, lin_dropout_p)
    
    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, 
                 ffn_mult=4, attn_dropout_p=0.0, lin_dropout_p=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            Block(dim, heads, ffn_mult, attn_dropout_p, lin_dropout_p)
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class MonkeeFusion(nn.Module):
    def __init__(self, dim_in, dim, ctx_length, steps, depth, heads, 
                 ffn_mult=4, attn_dropout_p=0.0, lin_dropout_p=0.0):
        super().__init__()
        self.inp_proj = nn.Linear(dim_in, dim)
        self.out_proj = nn.Linear(dim, dim_in)
        self.time_emb = nn.Embedding(ctx_length, dim)
        self.step_emb = nn.Embedding(steps, dim)
        self.transformer = Transformer(
            dim, depth, heads, ffn_mult, attn_dropout_p, lin_dropout_p
        )

    def forward(self, x, step_idx):
        """
        Args: 
            x: Float Tensor (B, N, Din,)
            step_idx: Integer Tensor (B,)
        """
        x = self.inp_proj(x) + self.time_emb.weight[None, :, :]
        step_token = self.step_emb(step_idx)[:, None, :]

        tf_inp = torch.cat([step_token, x], dim=1)
        tf_out = self.transformer(tf_inp)

        y = self.out_proj(tf_out[:, 1:, :])
        return y


if __name__ == "__main__":
    model = MonkeeFusion(2, 256, 100, 50, 8, 4)
    x = torch.randn(2, 100, 2)
    y = model(x, torch.randint(0, 50, (2,)))
    print(y.shape)