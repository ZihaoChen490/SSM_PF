#!/usr/bin/env python3
"""
Optimized long-term forecasting experiment - no more amateur hour code duplication
"""
import os
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from src.data.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from torch.utils.data import DataLoader
# Local imports
# from src.utils.metrics import metric
# from src.data.data_factory import data_provider
from src.exp.exp_basic import Exp_Basic
from src.arch.dpvae_enhanced import god_dynamight
from src.utils.tools import EarlyStopping

# Constants - no more magic strings scattered everywhere
MODES = {
    'pretrain': 'pretrain',
    'diffusion': 'diffusion',
    'finetune': 'finetune'
}

MODEL_TYPES = {
    'god_dynamight': 'god_dynamight',
    'dpad_imf_tree': 'dpad_imf_tree',
    'unconditional': 'unconditional'
}

DIFFUSION_MODES = {
    'conditional': 'conditional',
    'autoregressive': 'autoregressive',
    'no_latent': 'no_latent'
}

residual_block_s4_backbone = {
    "input_dim": 7,
    "hidden_dim": 32,
    "output_dim": 7,
    "step_emb": 32,
    "num_residual_blocks": 5,
    "residual_block": "s4",
}

import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")



def tic(): torch.cuda.synchronize(); return time.time()
def toc(t0, tag): 
    torch.cuda.synchronize(); 
    print(f"[TIMER] {tag}: {time.time()-t0:.3f}s"); 
    return time.time()
def MAE(pred, true):
    return np.mean(np.abs(pred-true))

def MSE(pred, true):
    return np.mean((pred-true)**2)
def adjust_learning_rate(optimizer, epoch, args):
    if args.train.lradj==1:
        lr_adjust = {epoch: args.train.learning_rate * (0.95 ** (epoch // 1))}

    elif args.train.lradj==2:
        lr_adjust = {
            0: 0.0001, 5: 0.0005, 10:0.001, 20: 0.0001, 30: 0.00005, 40: 0.00001
            , 70: 0.000001
        }

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))
    else:
        for param_group in optimizer.param_groups:
            lr = param_group['lr']
    return lr

class Exp_Long_Term_Forecast(Exp_Basic):
    """Optimized long-term forecasting experiment - no more monolithic mess."""
    
    def __init__(self, args: Any) -> None:
        self.precision_mode = args.train.precision_mode
        super().__init__(args)
        self.precision_map = {
            "float32": 32,
            "float64": 64,
            "mixed16": 16,
        }
    
    def _build_model(self) -> torch.nn.Module:
        """Build model - simplified for dpvae only."""
        # Backbone params with I/O from args
        model = god_dynamight(
            input_dim=self.args.model.params.enc_in,
            hidden_dim=self.args.model.params.hidden_size,
            output_dim=self.args.model.params.c_out,
            step_emb=self.args.model.params.d_model,
            num_residual_blocks=5,
            num_features=getattr(self.args, "num_features",None),
            num_components=self.args.model.params.num_components,
            residual_block=self.args.model.params.residual_block,
            dropout=self.args.model.params.dropout,
            init_skip=self.args.model.params.init_skip,
            seq_len=self.args.data.context_length,
            pred_len=self.args.data.prediction_length,
            pretrain_mode=True,
            save_dir=self.args.log_dir
        )
        # Hook up save_dir if the base class set it
        model.save_dir = getattr(self, "save_dir", None)

        
        # Return the model with consistent dtype
        # if self.args.train.precision_mode == "float64":
        #     return model.double()
        # elif self.args.train.precision_mode == "mixed16":
        #     return model.half()
        # else:
        return model.float()
    
    def _get_data(self, flag: str) -> Tuple[Any, Any]:
            """Get data loader."""
            args = self.args
            data_dict = {
                'ETTh1':Dataset_ETT_hour,
                'ETTh2':Dataset_ETT_hour,
                'ETTm1':Dataset_ETT_minute,
                'ETTm2':Dataset_ETT_minute,
                'weather':Dataset_Custom,
                'ECL':Dataset_Custom,
                'electricity':Dataset_Custom,
                'Solar':Dataset_Custom,
                'traffic':Dataset_Custom,
                'exchange':Dataset_Custom,
                'illness':Dataset_Custom
            }
            # data = "Dataset_Custom" if args.data.dataset in {"traffic", "weather2", "electricity", "weather", "exchange_rate"} else args.data.dataset
            Data = data_dict[args.data.dataset]
            timeenc = 0 if args.data.embed != 'timeF' else 1

            if flag == 'test':
                shuffle_flag = False; drop_last = False; batch_size = 512
            else:
                shuffle_flag = True; drop_last = False; batch_size = args.data.batch_size #args.data.batch_size 
            if flag == "val":
                shuffle_flag = False; drop_last = False; batch_size = 512
            data_set = Data(
                root_path=args.data.root_path,
                data_path=args.data.data_path,
                flag=flag,
                size=[args.data.context_length, args.data.label_length, args.data.prediction_length],
                features=args.data.features,
                target=args.data.target,
                timeenc=timeenc
            )
            print(flag, len(data_set))
            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.data.num_workers,
                drop_last=drop_last
                )
            return data_loader
        #return #data_provider(self.args, flag)
    
    def _select_optimizer(self) -> torch.optim.Optimizer:
        """Select optimizer."""
        return optim.Adam(self.model.parameters(), lr=self.args.lr)
    
    def _select_criterion(self) -> nn.Module:
        """Select loss function."""
        return nn.MSELoss()
    def vali(self, loader: Any, mode: str = MODES['pretrain']) -> Dict[str, float]:
        """Validation method - plots bands once at i==5 (first epoch batch trigger)."""
        self.model.eval()
        total_loss, mses, maes = [], [], []

        with torch.no_grad():
            for i, (bx, by) in enumerate(loader):
                bx = bx.float().to(self.args.rank)
                by = by.float().to(self.args.rank)

                # ---- plot once per epoch on batch i==5 ----
                preds = self.model.module.forecast(bx, y=by)  # Forecast future

                # NaN/Inf diagnostics for validation
                def _stat(t):
                    t_cpu = t.detach().float().cpu()
                    return dict(
                        shape=tuple(t_cpu.shape),
                        has_nan=torch.isnan(t_cpu).any().item(),
                        has_inf=torch.isinf(t_cpu).any().item(),
                        min=float(torch.nan_to_num(t_cpu).min().item()) if t_cpu.numel() > 0 else 0.0,
                        max=float(torch.nan_to_num(t_cpu).max().item()) if t_cpu.numel() > 0 else 0.0,
                        mean=float(torch.nan_to_num(t_cpu).mean().item()) if t_cpu.numel() > 0 else 0.0,
                    )
                pstat = _stat(preds)
                ystat = _stat(by)
                # Always dump first batch to log for visibility
                if i == 0:
                    pc = preds.detach().float().cpu(); yc = by.detach().float().cpu()
                    print(f"[NaNDump][vali][batch {i}] (always) preds={pstat} by={ystat}")
                    print(f"[NaNDump] preds[:16]={pc.reshape(-1)[:16].tolist()}")
                    print(f"[NaNDump] by[:16]   ={yc.reshape(-1)[:16].tolist()}")
                if pstat["has_nan"] or pstat["has_inf"] or ystat["has_nan"] or ystat["has_inf"]:
                    print(f"[NaNDiag][vali][batch {i}] preds={pstat} by={ystat}")

                val_loss = F.mse_loss(preds.detach().cpu(), by.detach().cpu(), reduction="mean")
                mse = MSE(preds.detach().cpu().numpy(), by.detach().cpu().numpy())
                mae = MAE(preds.detach().cpu().numpy(), by.detach().cpu().numpy())

                # If metrics are NaN, dump concrete numeric slices
                if not np.isfinite(mse) or not np.isfinite(mae):
                    pc = preds.detach().float().cpu()
                    yc = by.detach().float().cpu()
                    print(f"[NaNDump][vali][batch {i}] preds.shape={tuple(pc.shape)} by.shape={tuple(yc.shape)}")
                    print(f"[NaNDump] preds: min={float(torch.nan_to_num(pc).min())} max={float(torch.nan_to_num(pc).max())} mean={float(torch.nan_to_num(pc).mean())} nan={torch.isnan(pc).sum().item()} inf={torch.isinf(pc).sum().item()} finite={torch.isfinite(pc).sum().item()}")
                    print(f"[NaNDump] by   : min={float(torch.nan_to_num(yc).min())} max={float(torch.nan_to_num(yc).max())} mean={float(torch.nan_to_num(yc).mean())} nan={torch.isnan(yc).sum().item()} inf={torch.isinf(yc).sum().item()} finite={torch.isfinite(yc).sum().item()}")
                    # Print small slices to see actual numbers
                    ps = pc.reshape(-1)[:32].tolist()
                    ys = yc.reshape(-1)[:32].tolist()
                    print(f"[NaNDump] preds[:32] = {ps}")
                    print(f"[NaNDump] by[:32]    = {ys}")

                total_loss.append(val_loss)
                mses.append(mse)
                maes.append(mae)

        avg_loss = float(np.average(total_loss))
        mse = float(np.average(mses))
        mae = float(np.average(maes))
        print('-----------start to {} {}-----------\n|  Normed  | mse:{:5.4f} | mae:{:5.4f} |'.format(self.args.rank, avg_loss, mse, mae))
        return avg_loss

    # def vali(self, loader: Any, mode: str = MODES['pretrain']) -> Dict[str, float]:
    #     """Validation method - based on original exp_dynamight implementation."""
    #     self.model.eval()
    #     # autocast_dtype = torch.float16 if self.args.train.precision_mode == "mixed16" else torch.float32
    #     total_loss =  []
    #     num_batches = 0
    #     mses =[]
    #     maes = []
    #     with torch.no_grad():
    #         for i, (bx,by) in enumerate(loader):
    #             # Move batch to device and convert to float
    #             bx = bx.float().to(self.args.rank)
    #             by = by.float().to(self.args.rank)
    #             # t0 = tic()
    #             # bxm = bxm.float().to(self.args.rank) if bxm is not None else None
    #             # bym = bym.float().to(self.args.rank) if bym is not None else None
    #             # bx = rearrange(bx, "B L C -> (B C) L 1")
    #             # by = rearrange(by, "B L C -> (B C) L 1")
    #             # bxm = repeat(bxm, "B L F -> (B C) L F", C=C) if bxm is not None else None
    #             # bym = repeat(bym, "B L F -> (B C) L F", C=C) if bym is not None else None
    #             # Concatenate input
    #             # Encode & decode
    #             # tk = torch.zeros(bx.size(0), dtype=torch.long, device=bx.device)
    #             preds = self.model.module.forecast(bx)  # Forecast future
    #             #recon_x = self.model.module.reconstruct(bx, tk, bxm)  # Forecast future
    #             #recon_y = self.model.module.reconstruct(by, tk, bym)  # Forecast future
    #             #recon_mse = F.mse_loss(recon_x, bx, reduction="mean") + F.mse_loss(recon_y, by, reduction="mean")
    #             val_loss = F.mse_loss(preds.detach().cpu(), by.detach().cpu(), reduction="mean")
    #             # Combined loss with forecasting weight
    #             #α = 0.8  # forecasting weight
    #             #val_loss = fore_mse #+ (1 - α) * recon_mse
    #             mse = MSE(preds.detach().cpu().numpy(), by.detach().cpu().numpy())
    #             mae = MAE(preds.detach().cpu().numpy(), by.detach().cpu().numpy())
    #             mses.append(mse)
    #             maes.append(mae)
    #             total_loss.append(val_loss)
    #             # num_batches += 1
    #             # t1 = toc(t0, "val batch")
    #     avg_loss = np.average(total_loss)
    #     mse = np.average(mses)
    #     mae = np.average(maes)
    #     print('-----------start to {} {}-----------\n|  Normed  | mse:{:5.4f} | mae:{:5.4f} |'.format(self.args.rank, avg_loss, mse, mae))
    #     # avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    #     return avg_loss
        
    def train(self, mode: str = MODES["pretrain"]) -> Tuple[torch.nn.Module, Any, Any, torch.device, str]:
        """Minimal, sane training loop with optional AMP and rank-0 checkpointing."""
        t0 = tic()
        # Data
        train_loader = self._get_data("train")
        val_loader = self._get_data("val")
        test_loader = self._get_data('test')
        # Configure bands plot output dir to match OUTDIR/WANDB_NAME convention
        # Export envs used by plotting helper to avoid 'None' paths
        batch = next(iter(train_loader))[0]
        C = batch.size(2)
        self.model.module.C = C  # Get C from first batch
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.train.learning_rate)
        early_stopping = EarlyStopping(patience=self.args.train.patience, verbose=True, delta=0.0002)
        # amp_enabled = use_fp16 or use_bf16
        if self.args.train.use_amp:
            scaler      = torch.cuda.amp.GradScaler()  # bf16 doesn't need scaling
        # amp_dtype   = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else None)
        best_val = float("inf")
        max_epochs = getattr(self.args.train, "max_epochs", getattr(self.args, "train_epochs", 1))
        for epoch in range(int(max_epochs)):
            # Set current epoch for plotting
            if hasattr(self.model, 'module') and hasattr(self.model.module, 'backbone') and hasattr(self.model.module.backbone, 'tree'):
                self.model.module.backbone.tree.set_current_epoch(epoch)
            
            self.model.train()
            epoch_time = time.time()
            train_loss = []
            t0 = toc(t0, "train_time")
            for step, (bx,by) in enumerate(train_loader):
                optimizer.zero_grad()
                bx = bx.float().to(self.args.rank, non_blocking=True); by = by.float().to(self.args.rank, non_blocking=True)
                # bxm = bxm.float().to(self.args.rank) if bxm is not None else None
                # bym = bym.float().to(self.args.rank) if bym is not None else None
                # bx = rearrange(bx, "B L C -> (B C) L 1")  # Flatten for reconstruction
                # by = rearrange(by, "B L C -> (B C) L 1")
                # bxm = repeat(bxm, "B L F -> (B C) L F", C=C) if bxm is not None else None
                # bym = repeat(bym, "B L F -> (B C) L F", C=C) if bym is not None else None
                loss, loss_dict = self.model(bx,by)
                # backward
                if self.args.train.use_amp:
                    scaler.scale(loss).backward()
                    # t0 = toc(t0, "backward")
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                # t0 = toc(t0, "opt.step")
                train_loss.append(loss.item())
                if step % 100 == 0:
                    print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            #lr = adjust_learning_rate(optimizer, epoch+1, self.args)
            print("Epoch: {} cost time: {}".format(epoch+1, time.time()-epoch_time))
            avg_train = np.average(train_loss)
            print(f"[epoch {epoch}] train_loss={avg_train:.4f}")
            # Validation
            avg_val = self.vali(val_loader, mode=mode)
            print(f"[epoch {epoch}] val_loss={avg_val:.4f}")
            test_mse,test_mae = self.test(test_loader, mode=mode)
            print(f"[epoch {epoch}] test_mse={test_mse:.4f}, test_mae={test_mae:.4f}")
            t0 = toc(t0, "validation_time")
            early_stopping(avg_val, self.model, self.save_dir)
            # early_stopping(test_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        best = self.save_dir / f"best_model.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train,
            "val_loss": avg_val,
            "mode": mode,
        }, best)
        print(f"🏆 saved best {best} (val {best_val:.4f})")
    
    def test(self,test_loader = None, mode: str = MODES['pretrain']) -> List[Dict[str, float]]:
        """Test method - based on original exp_dynamight implementation."""
        self.model.eval()
        if test_loader is None:
            test_loader = self._get_data('test')
        mse_loss = 0.0
        mae_loss = 0.0
        num_batches = 0
        P = self.args.data.prediction_length
        # dtype = torch.float16 if self.args.train.precision_mode == "mixed16" else torch.float32
        with torch.no_grad():
            for batch in test_loader:
                # Move batch to device and convert to float
                batch = [b.cuda().float() if torch.is_tensor(b) else b for b in batch]
                bx, by = batch[0], batch[1]
                # bxm, bym = batch[2], batch[3] if len(batch) > 2 else (None, None)
                # C = bx.size(2)
                # bx = rearrange(bx, "B L C -> (B C) L 1")  # Flatten for reconstruction
                # by = rearrange(by, "B L C -> (B C) L 1")
                # bxm = repeat(bxm, "B L F -> (B C) L F", C=C) if bxm is not None else None
                # bym = repeat(bym, "B L F -> (B C) L F", C=C) if bym is not None else None
                # Handle optional features
                #tk = torch.zeros(bx.size(0), dtype=torch.long, device=bx.device)
                preds = self.model.module.forecast(bx, y=by)  # Forecast future
                # Compute metrics
                mse = F.mse_loss(preds.detach().cpu(), by.detach().cpu(), reduction="mean")
                mae = F.l1_loss(preds.detach().cpu(), by.detach().cpu(), reduction="mean")

                mse_loss += mse.item()
                mae_loss += mae.item()
                num_batches += 1

        
        avg_mse = mse_loss / num_batches if num_batches > 0 else 0.0
        avg_mae = mae_loss / num_batches if num_batches > 0 else 0.0
        self.model.train()
        
        return avg_mse, avg_mae
    
    # def _test_dpad_tree(self, test_data: Any, test_loader: Any, mode: str) -> Dict[str, float]:
    #     """Test D-PAD tree models."""
    #     return ValidationEngine.validate_dpad_tree(
    #         self.model, test_loader, self.args, self.device, mode
    #     )
    

