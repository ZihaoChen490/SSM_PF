# src/exp/exp_classification.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.exp.exp_basic import Exp_Basic
from src.data.data_factory import data_provider
from src.utils.tools import EarlyStopping,cal_accuracy
from src.diff_configs import residual_block_s4_backbone
from src.arch.dpvae_classifier import god_dynamight,DPVAEClassifier


class Exp_Classification(Exp_Basic):
    """
    Minimal classification experiment:
      - expects dataloader batches: (batch_x, label, padding_mask)
      - model forward signature: model(x, padding_mask, *_unused)
      - uses CrossEntropyLoss + optional grad clipping
      - evaluates accuracy via cal_accuracy
    """

    def __init__(self, args):
        super().__init__(args)

    # ---------- model / data / optim ----------

    def _build_model(self) -> torch.nn.Module:
        """Build model - simplified for dpvae only."""
        # Backbone params with I/O from args
        train_data, _ = self._get_data(flag='TRAIN')
        in_dim = int(getattr(train_data, 'feature_df').shape[1])
        num_classes = int(len(getattr(train_data, 'class_names', []))) if hasattr(train_data, 'class_names') else None
        self.args.model.params.enc_in = in_dim
        self.args.model.params.c_out  = in_dim
        if num_classes is not None:
            self.args.data.num_classes = num_classes
        
        backbone_params = dict(residual_block_s4_backbone)
        backbone_params["input_dim"]  = int(self.args.model.params.enc_in)
        backbone_params["output_dim"] = int(self.args.model.params.c_out)
        dpvae_backbone = god_dynamight(
            input_dim=backbone_params["input_dim"],
            hidden_dim=backbone_params["hidden_dim"],
            output_dim=backbone_params["output_dim"],
            step_emb=backbone_params["step_emb"],
            num_residual_blocks=backbone_params["num_residual_blocks"],
            num_features=getattr(self.args, "num_features", backbone_params["input_dim"]),
            num_components=self.args.model.params.num_components,
            residual_block=backbone_params["residual_block"],
            dropout=backbone_params.get("dropout", 0.0),
            init_skip=self.args.model.params.init_skip,
            seq_len=self.args.data.context_length,
            pred_len=self.args.data.prediction_length,
            pretrain_mode=True,
        )
        # Hook up save_dir if the base class set it
        model = DPVAEClassifier(dpvae_backbone.backbone, feat_dim=in_dim, num_classes=num_classes, pool="mean")

        model.save_dir = getattr(self, "save_dir", None)


        
        # Return the model with consistent dtype
        # if self.args.train.precision_mode == "float64":
        #     return model.double()
        # elif self.args.train.precision_mode == "mixed16":
        #     return model.half()
        # else:
        return model.float()

    def _get_data(self, flag):
        """
        Delegate to the repo's unified data_provider for classification:
          - flag in {"TRAIN","VAL","TEST"} or {"train","val","test"} depending on your setup.
        Returns:
          dataset, dataloader
        """
        dataset, dataloader = data_provider(self.args, flag)
        return dataset, dataloader

    def _select_optimizer(self):
        # RAdam is a nice default; keep Adam fallback as comment
        # return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return optim.RAdam(self.model.parameters(), lr=self.args.train.learning_rate)

    def _select_criterion(self):
        return nn.CrossEntropyLoss()

    # ---------- validation / train / test ----------

    @torch.no_grad()
    def vali(self, vali_data, vali_loader, criterion):
        """
        Evaluate on a validation (or test) loader.
        Returns:
          avg_loss (float), accuracy (float)
        """
        self.model.eval()

        total_losses = []
        all_logits = []
        all_labels = []

        for i, (batch_x, label, padding_mask) in enumerate(vali_loader):
            batch_x = batch_x.float().to(self.args.rank, non_blocking=True)
            padding_mask = padding_mask.float().to(self.args.rank, non_blocking=True)
            label = label.to(self.args.rank, non_blocking=True)

            # forward
            outputs = self.model(batch_x, padding_mask, None, None)  # logits [B, num_class]

            # loss on CPU for numeric stability in some setups
            loss = criterion(outputs, label.long().squeeze(-1))
            total_losses.append(loss.detach().cpu().item())

            all_logits.append(outputs.detach().cpu())
            all_labels.append(label.detach().cpu())

        # aggregate
        avg_loss = float(np.mean(total_losses)) if total_losses else 0.0
        logits = torch.cat(all_logits, dim=0) if all_logits else torch.empty(0, self.args.data.num_classes)
        labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty(0, dtype=torch.long)

        if logits.numel() == 0:
            return avg_loss, 0.0

        probs = torch.softmax(logits, dim=1)                     # [N, num_class]
        preds = torch.argmax(probs, dim=1).cpu().numpy()         # [N]
        trues = labels.flatten().cpu().numpy()                   # [N]
        accuracy = cal_accuracy(preds, trues)

        self.model.train()
        return avg_loss, float(accuracy)

    def train(self, setting):
        """
        Standard supervised training loop with:
          - early stopping on validation accuracy
          - gradient clipping (max_norm=4.0)
          - simple ETA printouts
        """
        train_data, train_loader = self._get_data(flag='TRAIN')
        vali_data,  vali_loader  = self._get_data(flag='VAL' if self.args.get('has_val_split', False) else 'TEST')
        test_data,  test_loader  = self._get_data(flag='TEST')

        # checkpoints dir
        path = os.path.join(self.args.log_dir, setting)
        os.makedirs(path, exist_ok=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.train.patience, verbose=True)

        for epoch in range(self.args.train_epochs):
            self.model.train()
            iter_count = 0
            train_losses = []
            epoch_time = time.time()

            for i, (batch_x, label, padding_mask) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad(set_to_none=True)

                batch_x = batch_x.float().to(self.args.rank, non_blocking=True)
                padding_mask = padding_mask.float().to(self.args.rank, non_blocking=True)
                label = label.to(self.args.rank, non_blocking=True)

                logits = self.model(batch_x, padding_mask)          # [B, num_class]
                loss = criterion(logits, label.long().squeeze(-1))

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
                model_optim.step()

                train_losses.append(loss.item())

                if (i + 1) % 100 == 0:
                    speed = (time.time() - time_now) / max(iter_count, 1)
                    left = speed * ((self.args.train_epochs - epoch - 1) * train_steps - i - 1)
                    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
                    print(f"\tspeed: {speed:.4f}s/iter; left time: {left:.4f}s")
                    iter_count = 0
                    time_now = time.time()

            print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            vali_loss,  vali_acc  = self.vali(vali_data,  vali_loader,  criterion)
            test_loss,  test_acc  = self.vali(test_data,  test_loader,  criterion)

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.3f} "
                "Val Loss: {3:.3f} Val Acc: {4:.3f} "
                "Test Loss: {5:.3f} Test Acc: {6:.3f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, vali_acc, test_loss, test_acc
                )
            )

            # EarlyStopping on *negative* val accuracy (maximize accuracy)
            early_stopping(-vali_acc, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        # load best
        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    @torch.no_grad()
    def test(self, setting, test=0):
        """
        Final test pass, saves accuracy to ./results/<setting>/result_classification.txt
        """
        _, test_loader = self._get_data(flag='TEST')
        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(os.path.join('./checkpoints', setting, 'checkpoint.pth'), map_location=self.device)
            )

        self.model.eval()

        all_logits = []
        all_labels = []

        for i, (batch_x, label, padding_mask) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.args.rank)
            padding_mask = padding_mask.float().to(self.args.rank)
            label = label.to(self.args.rank)

            outputs = self.model(batch_x, padding_mask, None, None)
            all_logits.append(outputs.detach().cpu())
            all_labels.append(label.detach().cpu())

        logits = torch.cat(all_logits, dim=0) if all_logits else torch.empty(0, self.args.data.num_classes)
        labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty(0, dtype=torch.long)

        print('test shape:', logits.shape, labels.shape)

        probs = torch.softmax(logits, dim=1)                 # [N, num_class]
        preds = torch.argmax(probs, dim=1).cpu().numpy()     # [N]
        trues = labels.flatten().cpu().numpy()               # [N]
        accuracy = cal_accuracy(preds, trues)

        # save
        folder_path = os.path.join('./results', setting)
        os.makedirs(folder_path, exist_ok=True)
        with open(os.path.join(folder_path, 'result_classification.txt'), 'a') as f:
            f.write(setting + "  \n")
            f.write(f'accuracy:{accuracy}')
            f.write('\n\n')

        print(f'accuracy:{accuracy}')
        return accuracy
