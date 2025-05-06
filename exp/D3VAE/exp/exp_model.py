# -*-Encoding: utf-8 -*-
"""
Authors:
    Li,Yan (liyan22021121@gmail.com)
"""

import logging
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from data_load.data_loader import CachedIterable, Dataset_Custom
from model.model import denoise_net
from torch.utils.data import DataLoader
from tqdm import tqdm

from exp.exp_basic import Exp_Basic
from utils.metric import metric
from utils.tools import EarlyStopping, adjust_learning_rate

warnings.filterwarnings("ignore")

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Exp_Model(Exp_Basic):
    def __init__(self, args):
        super(Exp_Model, self).__init__(args)
        self.args = args
        # build and move the whole denoise_net (which contains diffusion_generate, etc.)
        self.denoise_net = denoise_net(args).to(self.device)
        logger.info(f"self.device : {self.device}")
        # if you want multi‐GPU, wrap AFTER the .to(...)
        check_device(self.denoise_net, self.device)

        if args.use_multi_gpu and torch.cuda.device_count() > 1:
            ids = [int(x) for x in args.devices.split(",")]

            self.denoise_net = nn.DataParallel(self.denoise_net, device_ids=ids)
        self.diff_step = args.diff_steps

    def _get_data(self, flag):
        args = self.args
        data_set = Dataset_Custom(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.sequence_length, args.prediction_length],
            features=args.features,
            target=args.target,
            percentage=args.percentage,
            inverse=args.inverse,
        )
        logger.info(f"{flag}, {len(data_set)}")

        shuffle_flag = False if (flag == "test" or flag == "TEST") else True
        drop_last = True

        data_loader = DataLoader(
            data_set,
            batch_size=args.batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            pin_memory=torch.cuda.is_available(),
        )

        return data_set, data_loader

    def _select_optimizer(self):
        """
        Add the grad_clip to constraint the gradient of weight in the torch version.
        """
        # clip = lambda: clip_grad.clip_grad_norm_(self.denoise_net.parameters(), max_norm=1.0)

        denoise_optim = torch.optim.Adam(
            self.denoise_net.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        return denoise_optim

    def _select_criterion(self):
        criterion = nn.MSELoss(reduction="mean")
        return criterion

    def train(self, setting):
        train_data, train_loader = self._get_data(flag="train")
        vali_data, vali_loader = self._get_data(flag="val")
        test_data, test_loader = self._get_data(flag="test")
        train_steps = len(train_loader)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        denoise_optim = self._select_optimizer()
        criterion = self._select_criterion()
        train = []

        for epoch in range(self.args.train_epochs):
            all_loss1, all_loss2, all_loss, mse = [], [], [], []
            self.denoise_net.train()
            for i, (batch_x, batch_y, x_mark, y_mark) in enumerate(
                tqdm(train_loader, leave=True, dynamic_ncols=True)
            ):
                batch_x = batch_x.float().to(self.device)
                x_mark = x_mark.float().to(self.device)

                batch_y = batch_y[..., -self.args.target_dim :].float().to(self.device)

                t = torch.randint(
                    low=0,
                    high=self.diff_step,
                    size=(batch_x.size(0),),
                    dtype=torch.long,
                    device=self.device,
                )

                # Data type casting
                recon, sample, y_noisy, total_c, loss2 = self.denoise_net(
                    batch_x, x_mark, batch_y, t
                )
                total_c = total_c.mean()
                loss2 = loss2.mean()

                mse_loss = criterion(sample, y_noisy)

                loss1 = -torch.mean(torch.sum(recon, axis=[1, 2, 3]))

                # The bigger total correlation means better disentanglement.
                loss = (
                    loss1 * self.args.psi
                    + loss2 * self.args.lambda1
                    + mse_loss
                    - self.args.gamma * total_c
                )

                all_loss.append(loss.item())
                nn.utils.clip_grad_norm_(self.denoise_net.parameters(), max_norm=1.0)
                loss.backward()

                denoise_optim.step()
                denoise_optim.zero_grad()  # Zero out the gradients after the update
                all_loss1.append(loss1.item() * self.args.psi)
                all_loss2.append(loss2.item() * self.args.lambda1)
                mse.append(mse_loss.item())

            all_loss = np.average(all_loss)
            train.append(all_loss)
            all_loss1 = np.average(all_loss1)
            all_loss2 = np.average(all_loss2)
            mse = np.average(mse)
            vali_mse = self.vali(vali_data, vali_loader, criterion)
            test_mse = self.vali(test_data, test_loader, criterion)
            logger.info(f"vali_mse: {vali_mse:.7f}, test_mse: {test_mse:.7f}")
            logger.info(
                f"Epoch: {epoch + 1}, Steps: {train_steps} | Train Loss1: {all_loss1:.7f} Train loss2: {all_loss2:.7f} Train loss3: {mse:.7f} Train loss:{all_loss:.7f}"
            )

            early_stopping(vali_mse, self.denoise_net, path)
            if early_stopping.early_stop:
                logger.info("Early stopping")
                break
            adjust_learning_rate(denoise_optim, epoch + 1, self.args)

        best_model_path = path + "/" + "checkpoint.pth"
        self.denoise_net.load_state_dict(torch.load(best_model_path))
        logger.info("Loading the best model from the checkpoint!")

    def vali(self, vali_data, vali_loader, criterion):
        total_mse = []
        total_mae = []
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(
            tqdm(vali_loader, leave=True, dynamic_ncols=True)
        ):
            batch_x = batch_x.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y = batch_y[..., -self.args.target_dim :].float().to(self.device)
            # check if multi GPU
            if self.args.use_multi_gpu and torch.cuda.device_count() > 1:
                _, out, _ = self.denoise_net.module.pred(batch_x, batch_x_mark)
            else:
                _, out, _ = self.denoise_net.pred(batch_x, batch_x_mark)
            mse = criterion(out.squeeze(1), batch_y)
            total_mse.append(mse.item())
        total_mse = np.average(total_mse)
        return total_mse

    def test(self, setting):
        test_data, test_loader = self._get_data(flag="test")
        preds, trues, noisy, input = [], [], [], []

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(
            tqdm(test_loader, leave=True, dynamic_ncols=True)
        ):
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y[..., -self.args.target_dim :].float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            if self.args.use_multi_gpu and torch.cuda.device_count() > 1:
                noisy_out, out, _ = self.denoise_net.module.pred(batch_x, batch_x_mark)
            else:
                noisy_out, out, _ = self.denoise_net.pred(batch_x, batch_x_mark)

            noisy.append(noisy_out.squeeze(1).detach().cpu().numpy())
            preds.append(out.squeeze(1).detach().cpu().numpy())
            trues.append(batch_y.detach().cpu().numpy())
            input.append(batch_x[..., -1:].detach().cpu().numpy())

        if self.args.inverse:
            preds = test_data.inverse_transform(preds)
            trues = test_data.inverse_transform(trues)

        # e.g. shape (N, pred_len*target_dim) or (N*pred_len*target_dim,)
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        noisy = np.concatenate(noisy, axis=0)
        input = np.concatenate(input, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        # varis = varis.reshape(-1, varis.shape[-2], varis.shape[-1])

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        logger.info(f"mse:{mse}, mae:{mae}")

        folder_path = Path(self.args.checkpoints) / "results" / setting
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        np.save(folder_path / "metrics.npy", np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path / "pred.npy", preds)
        np.save(folder_path / "noisy.npy", noisy)
        np.save(folder_path / "true.npy", trues)
        np.save(folder_path / "input.npy", input)
        return mae, mse


def check_device(model: nn.Module, target_device: torch.device):
    bad = []
    for name, param in model.named_parameters():
        if param.device != target_device:
            bad.append((name, param.device))
    for name, buf in model.named_buffers():
        if buf.device != target_device:
            bad.append((name, buf.device))
    if bad:
        logger.info("FOUND mismatched devices:")
        for name, dev in bad:
            logger.info(f"  {name}: {dev}")
    else:
        logger.info(f"All parameters and buffers on  {target_device}")
