
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from src.arch.StateSpaceModel import BackboneModel#,ChannelSeparatedBackboneModel
# from src.arch.decoder import TimeSeriesTransformer
from src.arch.discriminator import DynamightDisciminator
from src.arch.denoiser import DynamightDenoiser
from einops import rearrange, repeat
import torch
from src.arch.StateSpaceModel import BackboneModel
from src.arch.transformer import Transformer

class TimeSeriesTransformer(nn.Module):
    def __init__(self,
        input_size,  # Number of input features per time step
        output_size,  # Number of output features per time step
        context_length,  # Length of the past context
        prediction_length,  # Length of the prediction horizon
        latent_dim,  # Embedding dimension
        depth,  # Transformer depth
        heads,  # Number of attention heads
        mlp_dim,  # MLP hidden dimension
        num_time_features=0,
        dropout=0.0,  # Dropout rate
    ):
        super(TimeSeriesTransformer, self).__init__()
        self.input_size = input_size
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.num_time_features=num_time_features
        self.time_embedding = nn.Linear(num_time_features, latent_dim)
        self.past_values_embedding = nn.Linear(self.input_size, latent_dim)
        self.transformer = Transformer(latent_dim, depth, heads, latent_dim // heads, mlp_dim, dropout, causal=True)
        # Final projection
        self.projection = nn.Linear(latent_dim, output_size)

    
    def forward(
        self,
        past_values,
        past_time_features = None,
    ):
        batch_size, sequence_length = past_values.shape[:2]
        # Handle time features
        if past_time_features is not None:
            # Ensure correct shape for time features
            if past_time_features.ndim == 2:  # Flattened shape
                num_time_features = self.num_time_features
                past_time_features = past_time_features.view(batch_size, sequence_length, num_time_features)
            past_values = self.past_values_embedding(past_values)  # Map to latent space
            #print('past_values 2', past_values.shape)
            time_features = self.time_embedding(past_time_features)  # Embed time features
           #print('time_features', time_features.shape)
            x = past_values+ time_features  # Combine past values with time features
        else:
            x = past_values  # Use only past values if no time features are provided
            x = self.past_values_embedding(past_values)  # Map to latent space
        # print('x', x.shape)
        # Process with Transformer
        x = self.transformer(x)
        predictions = self.projection(x)  # Only project prediction window
        return predictions


class god_dynamight(nn.Module):
    """
    Proper DPVAE model with mixture modeling and SSM backbone.
    Based on the original DPVAE implementation from exp_dynamight.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        step_emb: int,
        num_residual_blocks: int,
        num_features: int,
        num_components: int = 5,
        residual_block: str = "s4",
        dropout: float = 0.0,
        init_skip: bool = True,
        stick_alpha: float = 1.0,
        seq_len: int = 336,
        pred_len: int = 96,
        latent_dim: int = 32,
        pretrain_mode: bool = True,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.step_emb = step_emb
        self.num_residual_blocks = num_residual_blocks
        self.num_features = num_features
        self.num_components = num_components
        self.residual_block = residual_block
        self.dropout = dropout
        self.init_skip = init_skip
        self.latent_dim = latent_dim
        self.K = num_components
        self.alpha = stick_alpha
        self.pretrain_mode = pretrain_mode
        # Import proper components

        
        # Simplified backbone for speed (remove complex SSM)
        # 1) Backbone: the core SSM feature extractor
        self.backbone = BackboneModel(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
        )
        
        # Kumaraswamy stick-breaking parameters
        hidden = max(hidden_dim, 4 * self.K)
        self.v_a = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_dim, self.K * input_dim),
        )
        self.v_b = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_dim, self.K * input_dim),
        )
        
        # # Projection from input_dim to latent_dim
        # self.latent_projection = nn.Linear(input_dim, latent_dim)
        
        # Gaussian parameter heads
        self.mu_head = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_dim, self.K * input_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_dim, self.K * input_dim),
        )
        # 3) Transformer Decoder: autoregressive sequence decoder
        self.decoder = TimeSeriesTransformer(
            input_size=self.output_dim,
            output_size=self.output_dim,
            context_length=self.seq_len,
            prediction_length=self.pred_len,
            latent_dim=self.latent_dim,
            depth=3,
            heads=4,
            mlp_dim=64,
            dropout=0.2,
            num_time_features=self.num_features,
        )
        self.discriminator = DynamightDisciminator(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
        )
        # 4) Denoiser SSM: the critic/denoiser on SSM features
        self.denoiser = DynamightDenoiser(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.input_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
        )
        # masking schedule (hide future)
        # self.mask_p_start = 0.0     # start with no masking
        # self.mask_p_end   = 0.4     # end at 80% masked (tune 0.6~0.9)
        # self.mask_warmup_steps = 2000  # steps to reach end rate
        # self.mask_period = 50      # out of 100 batches, mask ~mask_p*100
        # self.mask_step = 0
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None


    # def mask_prob(self, step):
    #     t = min(1.0, step / max(1, self.mask_warmup_steps))
    #     return self.mask_p_start + t * (self.mask_p_end - self.mask_p_start)


    def _compute_stick_breaking_weights(self, ssm):
        """Compute mixture weights using Kumaraswamy stick-breaking."""
        B, T, _ = ssm.shape
        
        # Kumaraswamy parameters
        a = F.softplus(self.v_a(ssm))
        b = F.softplus(self.v_b(ssm))
        
        # Sample from Kumaraswamy distribution
        u = torch.rand_like(a)
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)
        
        # Stick-breaking construction
        one_minus_v = 1 - v
        cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)
        pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
        denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
        pi = v * denom
        pi = pi / pi.sum(dim=-1, keepdim=True)
        
        return pi
        
    def encode(self, x, t=None, features=None):
        ssm = self.backbone(x, t, features)        # → [B, T, output_dim]
        ssm_f = self.forecast_fc(ssm.transpose(1, 2)).transpose(1, 2)  # → [B, T, pred_len]
        z, pi, mu_flat, logvar_flat, comp_idx = self.ssm_to_latent(ssm_f)  # → [B, T, K * latent_dim]
        return z, pi, mu_flat, logvar_flat, comp_idx
    
    def ssm_to_latent(self, ssm):
        """
        Convert SSM features to latent space.
        This is a simplified version for compatibility with the original DPVAE.
        """
        if ssm.dim() == 2:
            B, T = ssm.shape
            ssm = ssm.unsqueeze(-1)  # [B, T, output_dim]
        else:
            B, T, _ = ssm.shape
        pi = self._compute_stick_breaking_weights(ssm)  # → [B, T, K]

        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std_flat   = (0.5 * logvar_flat).exp()       # → [B, T, K, latent_dim]

        # 4) Sample component index per timestep
        comp_idx   = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        #    expand for gather:
        idx_expanded = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, self.input_dim)
        # 5) Gather chosen μ and σ, then reparameterize
        chosen_mu   = torch.gather(mu_flat,    2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        chosen_std  = torch.gather(std_flat,   2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        eps         = torch.randn_like(chosen_std)
        z           = chosen_mu + chosen_std * eps    
        return z, pi, mu_flat, logvar_flat, comp_idx
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick (for compatibility)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    
    def forecast(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor],
            bym: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            z, _, _, _, _ = self.encode(x, tk, features=bxm)  # [B, seq_len, latent_dim]
            #bym = bym.view(self.C, -1, self.pred_len, self.num_features) if bym is not None else None
            # seq = self.decoder(z.view(-1,self.pred_len,self.C), bym[0,...])
            seq = self.decoder(z, bym)
            return seq#.reshape(B, self.pred_len, C)            # last P steps

    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            bxm: Optional[torch.Tensor]
        ) -> torch.Tensor:
            ssm = self.backbone(x, tk, features=bxm)  # [B, seq_len, input_dim]
            z, _, _, _, _ = self.ssm_to_latent(ssm)  # [B, seq_len, latent_dim]
            # seq_len = self.seq_len if bxm.size(1)==self.seq_len else self.pred_len
            # bxm = bxm.view(self.C, -1, seq_len, self.num_features) if bxm is not None else None
            # seq = self.decoder(z.view(-1,seq_len,self.C), bxm[0,...])
            seq = self.decoder(z, bxm)  # [B, seq_len, input_dim]
            return seq#.view(-1, seq_len, 1)  # reconstruct full sequence

    def forward(self, batch_x, batch_y, bxm=None, bym=None):
        """Pretrain forward pass with proper feature extraction and masking"""
        # Handle different batch structures
        # self.mask_step += 1
        tk = torch.zeros(batch_x.size(0), dtype=torch.long, device=batch_x.device)
        forecast = self.forecast(batch_x, tk, bxm, bym)  # Forecast future
        forecast_loss = F.mse_loss(forecast, batch_y, reduction='mean')  # MSE loss for reconstruction
        recon = self.reconstruct(batch_x, tk, bxm)  # Forecast future
        recon_x_loss = F.mse_loss(recon, batch_x, reduction='mean')
        # recon_y = self.reconstruct(batch_y, tk, bym)  # Forecast future
        # recon_y_loss = F.mse_loss(recon_y, batch_y, reduction='mean')
        # real_logits, D_real = self.discriminator(batch_y, tk, bym)
        # fake_logits, D_fake = self.discriminator(forecast.detach(), tk, bym)
        # adv_loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        # Extract mu and logvar from the encoder output
        # enc_k contains: z, pi, mu_flat, logvar_flat, comp_idx        
        # Compute KL loss using the flat tensors
        # KL divergence for each component, then average
        # Sum over the output_dim dimension first, then average over batch and time
        # kl = -0.5 * torch.sum(1 + logvar_flat - mu_flat.pow(2) - logvar_flat.exp(), dim=-1)  # [B, T, K]
        # kl = torch.mean(kl)  # Average over all dimensions
        loss = forecast_loss+ 0.2*recon_x_loss# 0.1* adv_loss + #+ 0.002 * kl  0.3*(recon_x_loss+recon_y_loss) +
        
        loss_dict = {
            'total_loss': loss,
            'recon_x_loss': recon_x_loss,
              # 'recon_y_loss': recon_y_loss,
            # 'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
 