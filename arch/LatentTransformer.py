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


# class LatentConsistencyModel:
#     def __init__(self, denoiser, noise_scheduler, encoder, mu=0.999):
#         self.denoiser = denoiser
#         self.noise_scheduler = noise_scheduler
#         self.encoder = encoder
#         self.mu = mu
#         self.theta = denoiser.parameters()
#         self.theta_ema = {k: v.clone().detach() for k, v in denoiser.state_dict().items()}

#     def update_ema(self):
#         with torch.no_grad():
#             for key, param in self.denoiser.named_parameters():
#                 ema_param = self.theta_ema[key]
#                 ema_param.mul_(self.mu).add_(param, alpha=1 - self.mu)
#                 self.theta_ema[key] = ema_param

#     def step(self, online_y, target_y, guidance_scale):
#         kernel_size = self.denoiser.num_tokens - 1
#         target_y = rearrange(target_y[:, 1:], "b n c -> b c n ()")
#         unfolded_future = F.unfold(target_y, kernel_size=(kernel_size, 1))
#         unfolded_future = rearrange(unfolded_future, "b (c k) n -> (b n) k c", k=kernel_size)

#         # Sample noise and time steps
#         noise = torch.randn(unfolded_future.shape, device=unfolded_future.device)
#         timesteps = torch.randint(0, self.noise_scheduler.num_timesteps, (unfolded_future.shape[0],), device=unfolded_future.device).long()
#         noisy_future = self.noise_scheduler.add_noise(unfolded_future, noise, timesteps)

#         # ODE Solver and Consistency Step
#         z_tn_k = noisy_future
#         z_tn = z_tn_k + (1 + guidance_scale) * self.denoiser(z_tn_k, timesteps)
#         z_hat_tn = z_tn_k + (1 + guidance_scale) * self.denoiser(z_tn, timesteps)
        
#         # Compute loss
#         consistency_loss = F.mse_loss(z_hat_tn, z_tn)

#         # Apply gradients and update model
#         loss = consistency_loss
#         loss.backward()
#         optimizer.step()

#         # Update EMA of parameters
#         self.update_ema()

#         return loss.item()