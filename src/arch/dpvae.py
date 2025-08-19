
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from src.arch.StateSpaceModel import BackboneModel,ChannelSeparatedBackboneModel
from src.arch.decoder import TimeSeriesTransformer
from src.arch.discriminator import DynamightDisciminator
from src.arch.denoiser import DynamightDenoiser
from einops import rearrange, repeat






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
        hidden = 32 # max(input_dim, 4 * self.K)
        self.v_a = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.K),
        )
        self.v_b = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.K),
        )
        
        # # Projection from input_dim to latent_dim
        # self.latent_projection = nn.Linear(input_dim, latent_dim)
        
        # Gaussian parameter heads
        self.mu_head = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.K * input_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.K * input_dim),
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
            output_dim=self.output_dim,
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
            output_dim=self.output_dim,
            step_emb=self.step_emb,
            num_residual_blocks=self.num_residual_blocks,
            num_features=self.num_features,
            residual_block=self.residual_block,
            dropout=self.dropout,
            init_skip=self.init_skip,
        )
        # masking schedule (hide future)
        self.mask_p_start = 0.0     # start with no masking
        self.mask_p_end   = 0.4     # end at 80% masked (tune 0.6~0.9)
        self.mask_warmup_steps = 2000  # steps to reach end rate
        self.mask_period = 50      # out of 100 batches, mask ~mask_p*100
        self.mask_step = 0


    def mask_prob(self, step):
        t = min(1.0, step / max(1, self.mask_warmup_steps))
        return self.mask_p_start + t * (self.mask_p_end - self.mask_p_start)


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

        B, T, C = x.shape
        x = rearrange(x, "B L C -> (B C) L 1")
        features = repeat(features, "B L F -> (B C) L F", C=C) if features is not None else None
        B = B * C  # update batch size for flattened input
        C = 1
        # 1) SSM features
        #    (if your backbone needs time & features, pass them; else drop t, features)
        ssm = self.backbone(x, t, features)        # → [B, T, output_dim]

        # 2) Stick-breaking weights via Kumaraswamy
        #    uses your v_a, v_b heads and _compute_stick_breaking_weights
        pi = self._compute_stick_breaking_weights(ssm)  # → [B, T, K]

        # 3) Gaussian heads: get μ and log σ² for each component
        mu_flat    = self.mu_head(ssm)               # → [B, T, K * latent_dim]
        logvar_flat= self.logvar_head(ssm)           # → [B, T, K * latent_dim]
        mu_flat    = mu_flat.view(B, T, self.K, self.output_dim)
        logvar_flat= logvar_flat.view(B, T, self.K, self.output_dim)
        logvar_flat= torch.clamp(logvar_flat, min=-32.0, max=32.0)
        std_flat   = (0.5 * logvar_flat).exp()       # → [B, T, K, latent_dim]

        # 4) Sample component index per timestep
        comp_idx   = torch.multinomial(pi.view(-1, self.K), 1).view(B, T)
        #    expand for gather:
        idx_expanded = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, self.output_dim)

        # 5) Gather chosen μ and σ, then reparameterize
        chosen_mu   = torch.gather(mu_flat,    2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        chosen_std  = torch.gather(std_flat,   2, idx_expanded).squeeze(2)  # [B,T,latent_dim]
        eps         = torch.randn_like(chosen_std)
        z           = chosen_mu + chosen_std * eps                         # [B,T,latent_dim]

        return z, pi, mu_flat, logvar_flat, comp_idx
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick (for compatibility)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, features=None):
        """Decode from latent space using simple MLP decoder"""
        # z: (batch_size, latent_dim)
        B, T, _ = z.shape
        C = B//features.size(0)
        features = repeat(features, "B L F -> (B C) L F", C=C) if features is not None else None
        return self.decoder(z, features).reshape(-1, T, C)  # [B, pred_len, output_dim]

    
    def forecast(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor],
            feats: Optional[torch.Tensor]
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            B, T, C = x.shape
            x = rearrange(x, "B L C -> (B C) L 1")
            feats = repeat(feats, "B L F -> (B C) L F", C=C) if feats is not None else None
            z, _, _, _, _ = self.encode(x, tk, features=feats)  # [B, seq_len, latent_dim]
            seq = self.decoder(z, feats)                  # [B, seq_len, input_dim]
            return seq[:, -self.pred_len :, :].reshape(B, self.pred_len, C)            # last P steps



    def forward(self, batch_x, batch_y, feats):
        """Pretrain forward pass with proper feature extraction and masking"""
        # Handle different batch structures
        B, _, C = batch_x.shape
        x_unmasked = torch.cat([batch_x, batch_y], dim=1)               # teacher forcing
        x_masked   = torch.cat([batch_x, torch.zeros_like(batch_y)], 1)  # future hidden
        x_unmasked = rearrange(x_unmasked, "B L C -> (B C) L 1")
        x_masked   = rearrange(x_masked,   "B L C -> (B C) L 1")
        feats = repeat(feats, "B L F -> (B C) L F", C=C) if feats is not None else None
        B = B * C  # update batch size for flattened input
        C = 1        
        p = self.mask_prob(getattr(self, "mask_step", 0))
        flags = (torch.rand(B, device=batch_x.device) < p).view(B, 1, 1)              # [B] bool
        # mix within the batch
        x = torch.where(flags, x_masked, x_unmasked)                   # [B, Tctx+Pred, C]
        self.mask_step += 1
        tk = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        z_k, *enc_k = self.encode(x, t=tk, features=feats)
        x_recon_k = self.decoder(z_k, feats)
        recon = F.mse_loss(x_recon_k, x_unmasked)
        
        real_logits, D_real = self.discriminator(x_unmasked, tk, feats)
        fake_logits, D_fake = self.discriminator(x_recon_k.detach(), tk, feats)
        adv_loss = -(torch.log(D_real) + torch.log(1.0 - D_fake)).mean()
        # Extract mu and logvar from the encoder output
        # enc_k contains: z, pi, mu_flat, logvar_flat, comp_idx        
        # Compute KL loss using the flat tensors
        # KL divergence for each component, then average
        # Sum over the output_dim dimension first, then average over batch and time
        # kl = -0.5 * torch.sum(1 + logvar_flat - mu_flat.pow(2) - logvar_flat.exp(), dim=-1)  # [B, T, K]
        # kl = torch.mean(kl)  # Average over all dimensions
        loss = recon + 0.1* adv_loss #+ 0.002 * kl
        
        loss_dict = {
            'total_loss': loss,
            'recon_loss': recon,
            'adv_loss': adv_loss,
            #'kl_loss': kl
        }
        
        return loss, loss_dict
 