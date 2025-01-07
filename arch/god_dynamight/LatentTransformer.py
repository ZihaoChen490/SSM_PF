import torch
from torch import nn
from arch.transformer import Transformer
    
class LatentDiffusionTransformer(nn.Module):
    def __init__(
        self,
        *,
        context_length,
        input_size,
        depth,
        heads,
        mlp_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        steps=100,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, context_length, input_size))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(input_size, depth, heads, dim_head, mlp_dim, dropout, causal=True)

        self.step_emb = nn.Embedding(steps, input_size)

    def forward(self, x, step_idx,features):
        b, n, _ = x.shape
        #print('x',x.shape)
        #print('self.pos_embedding',self.pos_embedding.shape)
        x = x+ self.pos_embedding[:, :]
        #print('x',x.shape)  
        #print('self.step_idx',step_idx.shape)
        #x = torch.cat((self.step_emb(step_idx)[:, None, :], x), dim=1)
        x = self.dropout(x)
        #print('x before transformer',x.shape)
        x = self.transformer(x)
        #print('x after transformer',x.shape)
        return x
