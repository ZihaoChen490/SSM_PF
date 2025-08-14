import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from einops import rearrange, repeat
from typing import Optional, Dict, Any, Tuple
import numpy as np

from src.utils.metrics import metric


class DPADLightning(pl.LightningModule):
    def __init__(self, context_length, prediction_length, lr=1e-3,
                 w_fore=1.0, w_dp_kl=0.0, use_features=False,
                 # Tree configuration parameters
                 input_dim=1, latent_dim=512, K_IMF=6, depth=2, 
                 dropout=0.1,
                 # Optional: pass tree directly (for backward compatibility)
                 tree=None):
        super().__init__()
        
        # Save all hyperparameters for checkpoint loading
        self.save_hyperparameters()
        
        # Build tree from parameters if not provided directly
        if tree is not None:
            self.tree = tree
        else:
            from src.arch.dpad_imf_tree import DPADIMFTree
            self.tree = DPADIMFTree(
                output_len=prediction_length,
                input_len=context_length,
                input_dim=input_dim,
                enc_hidden=latent_dim,
                dec_hidden=latent_dim,
                num_levels=depth,
                dropout=dropout,
                K_IMP=K_IMF,
                RIN=False
            )
        
        self.ctx = context_length
        self.P = prediction_length
        self.lr = lr
        self.w_fore = w_fore
        self.w_dp_kl = w_dp_kl
        self._val_preds, self._val_trues = [], []

    def _extract(self, batch):
        bx, by = batch[0].float(), batch[1].float()      # [B,ctx,N], [B,P,N]
        return bx, by

    def training_step(self, batch, batch_idx):
        bx, by = self._extract(batch)
        pred = self.tree(bx)  # pred: [B,P,N]
        loss_fore = F.mse_loss(pred, by)

        loss = self.w_fore * loss_fore
        self.log_dict({"train/forecast": loss_fore, "train/total": loss},
                      on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        bx, by = self._extract(batch)
        pred = self.tree(bx)
        loss = F.mse_loss(pred, by)
        self._val_preds.append(pred.detach().cpu().numpy())
        self._val_trues.append(by.detach().cpu().numpy())
        self.log("val_forecast_loss", loss, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        if self._val_preds:
            preds = np.concatenate(self._val_preds, 0)
            trues = np.concatenate(self._val_trues, 0)
            mae = np.mean(np.abs(preds - trues))
            mse = np.mean((preds - trues)**2)
            self.log_dict({"val/mae": mae, "val/mse": mse}, prog_bar=True)
            self._val_preds.clear(); self._val_trues.clear()

    def test_step(self, batch, batch_idx):
        bx, by = self._extract(batch)
        pred = self.tree(bx)
        mse = F.mse_loss(pred, by); mae = F.l1_loss(pred, by); rmse = torch.sqrt(mse)
        self.log_dict({"test/mse": mse, "test/mae": mae, "test/rmse": rmse}, prog_bar=True)
        return {"mse": mse, "mae": mae}

    def configure_optimizers(self):
        model_optim = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {"optimizer": model_optim}
        # opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        # sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(1, self.trainer.max_epochs//4), T_mult=2)
        # return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}
