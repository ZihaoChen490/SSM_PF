
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
# from src.arch.StateSpaceModel import BackboneModel#,ChannelSeparatedBackboneModel
# from src.arch.decoder import TimeSeriesTransformer
from src.arch.discriminator import DynamightDisciminator
from src.arch.transformer import Transformer
from src.arch.fast_backbone import FastBackbone
# from src.arch.fast_backbone_DP import FastBackbone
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
        # 1) Backbone: the core SSM feature extractor
        self.residual_block = "dwglu"
        self.backbone = FastBackbone(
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
        hidden_dim = max(hidden_dim, 4 * self.K)
        # self.v_a = nn.Sequential(
        #         nn.Linear(input_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Dropout(self.dropout),
        #         nn.Linear(hidden_dim, self.K * input_dim),
        # )
        # self.v_b = nn.Sequential(
        #         nn.Linear(input_dim, hidden_dim),
        #         nn.ReLU(),
        #         nn.Dropout(self.dropout),
        #         nn.Linear(hidden_dim, self.K * input_dim),
        # )
        C = input_dim
        self.v_a = nn.Conv1d(in_channels=C, out_channels=C*self.K, kernel_size=1, groups=C, bias=True)
        self.v_b = nn.Conv1d(in_channels=C, out_channels=C*self.K, kernel_size=1, groups=C, bias=True)

        # # Projection from input_dim to latent_dim
        self.latent_projection = nn.Linear(input_dim, latent_dim)
        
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
            depth=1,
            heads=12,
            mlp_dim=128,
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
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)
        self.C = None


    def _compute_stick_breaking_weights(self, ssm):
        """Compute mixture weights using Kumaraswamy stick-breaking."""
        B, T, C = ssm.shape
        ssm = ssm.transpose(1, 2)  # [B, C, T]
        # Kumaraswamy parameters
        a = F.softplus(self.v_a(ssm))
        b = F.softplus(self.v_b(ssm))
        a = a.permute(0, 2, 1).contiguous().view(B, T, C, self.K)  # [B,T,C,K]
        b = b.permute(0, 2, 1).contiguous().view(B, T, C, self.K)  # [B,T,C,K]


        # Sample from Kumaraswamy distribution
        u = torch.rand_like(a)
        v = (1 - u.pow(1.0 / b)).pow(1.0 / a)
        
        # Stick-breaking construction
        one_minus_v = 1 - v
        cumprod_1mv = torch.cumprod(one_minus_v, dim=-1)
        denom = torch.cat([torch.ones_like(cumprod_1mv[..., :1]), cumprod_1mv[..., :-1]], dim=-1)
        
        #pad = torch.ones(B, T, 1, device=v.device, dtype=v.dtype)
        #denom = torch.cat([pad, cumprod_1mv[..., :-1]], dim=-1)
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
        B, T, C = ssm.shape
        pi = self._compute_stick_breaking_weights(ssm)  # → [B, T, K]

        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.input_dim)
        logvar_flat= torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std_flat   = (0.5 * logvar_flat).exp()       # → [B, T, K, latent_dim]
        # z = (pi.unsqueeze(-1) * mu_flat).sum(dim=2) 
        
        # 4) Sample component index per timestep
        #comp_idx   = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        comp_idx = torch.multinomial(pi.reshape(-1, self.K), 1).view(B,T,C) 
        #    expand for gather:
        idx = comp_idx.unsqueeze(-1)#.expand(B, T, 1, self.input_dim)
        # # 5) Gather chosen μ and σ, then reparameterize
        # chosen_mu   = torch.gather(mu_flat,    2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        # chosen_std  = torch.gather(std_flat,   2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        # eps         = torch.randn_like(chosen_std)
        # z           = chosen_mu + chosen_std * eps    

        mu_c = torch.gather(mu_flat.permute(0,1,3,2), 3, idx).squeeze(-1)            # [B,T,C]
        sd_c = torch.gather(std_flat.permute(0,1,3,2), 3, idx).squeeze(-1)           # [B,T,C]
        z = mu_c + sd_c * torch.randn_like(sd_c)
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
            bxm: Optional[torch.Tensor]=None,
            bym: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            z, _, _, _, _ = self.encode(x, tk, features=bxm)  # [B, seq_len, latent_dim]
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
        recon_y = self.reconstruct(batch_y, tk, bym)  # Forecast future
        recon_y_loss = F.mse_loss(recon_y, batch_y, reduction='mean')
        (logits_real, logits_fake), (D_real, D_fake) = self.discriminator([batch_y, forecast.detach()], tk, bym)
        adv_loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        loss = forecast_loss+ recon_x_loss+recon_y_loss + adv_loss  #+ 0.002 * kl  0.3*(recon_x_loss+recon_y_loss) +
        
        loss_dict = {
            'total_loss': loss,
            # 'recon_x_loss': recon_x_loss,
              # 'recon_y_loss': recon_y_loss,
            # 'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
 

class DynamightDenoiser(FastBackbone):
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
        kernel_size=5,
        causal=False,
    ):
        # Store additional parameters for this class
        self.kernel_size = kernel_size
        self.causal = causal
        
        # Call parent constructor with only the parameters it accepts
        super().__init__(
            input_dim,
            hidden_dim,
            output_dim,
            step_emb,
            num_residual_blocks,
            num_features,
            residual_block,
            dropout,
            init_skip
        )


    def forward(self, input, t, features=None):
        out = super().forward(x, t, features)
        return out


    @torch.no_grad()
    def sample_latent(self, shape, feats=None):
        z = torch.randn(shape, device=self.device)
        for i in reversed(range(T)):
            t = torch.full((shape[0],), i, device=z.device, dtype=torch.long)
            # DDIM update (pick only one sampler implementation)
            noise_pred = self.denoiser(z, t, feats)
            a_bar_t    = extract(self.alphas_cumprod, t, z.shape)
            sqrt_a     = a_bar_t.sqrt()
            sqrt_1a    = (1 - a_bar_t).sqrt()
            x0_hat     = (z - sqrt_1a * noise_pred) / (sqrt_a + 1e-8)
            if i == 0: 
                z = x0_hat
            else:
                a_bar_prev = extract(self.alphas_cumprod_prev, t, z.shape)
                z = a_bar_prev.sqrt() * x0_hat + (1 - a_bar_prev).sqrt() * noise_pred
        return z