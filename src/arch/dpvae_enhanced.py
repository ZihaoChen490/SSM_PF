
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from src.arch.fast_backbone_TD import  TimeSplitBackbone

#from src.arch.fast_backbone_MT import TimeSplitBackboneHMT
# from src.arch.fast_backbone_DFT import  TimeSplitBackbone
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
        save_dir: Optional[str] = None,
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
        self.save_dir = save_dir
        # Import proper components        
        # 1) Backbone: the core SSM feature extractor
        self.backbone = TimeSplitBackbone(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_features=self.num_features,
            dropout=self.dropout,
            init_skip=self.init_skip,
            # output_dim=self.output_dim,
            # residual_block=self.residual_block,
            # num_residual_blocks=self.num_residual_blocks,
            # step_emb=self.step_emb
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            tree_depth=2,     # try 2–3 for ETTx
            leaf_kernel=5,
            overlap=8,
            causal=False,
            save_dir = save_dir,
        )
        self.forecast_fc = nn.Linear(self.seq_len, self.pred_len)


    def forecast(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor]=None,
            bxm: Optional[torch.Tensor]=None,
            bym: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Generate only the future horizon from pooled latent z.
            Returns x_fore: [B, pred_len, input_dim]
            """
            ssm = self.backbone(x,mode="forecast")        # → [B, T, output_dim]
            # ssm = ssm.permute(0,2,1)                       # → [B, output_dim, T]
            # ssm = self.forecast_fc(ssm)                    # → [B, output_dim, pred_len]
            # ssm = ssm.permute(0,2,1)
            return ssm

    def reconstruct(
            self,
            x: torch.Tensor,
            tk: Optional[torch.Tensor]=None,
            bxm: Optional[torch.Tensor]=None
        ) -> torch.Tensor:
            ssm = self.backbone(x)  # [B, seq_len, input_dim]
            return ssm

    def forward(self, batch_x, batch_y, bxm=None, bym=None):
        """Pretrain forward pass with proper feature extraction and masking"""
        forecast = self.forecast(batch_x)  # Forecast future
        forecast_loss = F.mse_loss(forecast, batch_y, reduction='mean')  # MSE loss for reconstruction
        recon = self.reconstruct(batch_x)  # Forecast future
        recon_x_loss = F.mse_loss(recon, batch_x, reduction='mean')
        loss = forecast_loss + recon_x_loss 
        return loss
