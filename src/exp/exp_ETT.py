import os
import time

import numpy as np

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import warnings

# from model.D_PAD_GAT import DPAD_GAT
# from model.D_PAD_ATT import DPAD_ATT
# from model.D_PAD_SEBlock import DPAD_SE
# from model.D_PAD_adpGCN import DPAD_GCN


from src.utils.metrics import metric
from src.utils.tools import adjust_learning_rate, visual
warnings.filterwarnings('ignore')
from src.data.ETT_data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute
from src.exp.exp_basic import Exp_Basic
from pathlib import Path
from src.utils.tools import EarlyStopping, adjust_learning_rate, save_model
from src.utils.ETTh_metrics import metric, metric_
import torch.distributed as dist


class Exp_ETT(Exp_Basic):
    def __init__(self, args):
        super(Exp_ETT, self).__init__(args)
        self.test_loader = self._get_data(flag = 'test')

    def _pretrain_dir(self, setting: str) -> Path:
        """temp/logs/exp_ETT/<setting>/pretrain"""
        d = Path("temp") / "logs" / "exp_ETT" / setting / "pretrain"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _save_epoch_ckpt(self, setting: str, epoch: int, optimizer=None) -> str:
        """Save temp/logs/exp_ETT/<setting>/pretrain/pretrain-epoch=XX.ckpt"""
        ckpt_dir = self._pretrain_dir(setting)
        ckpt_path = ckpt_dir / f"pretrain-epoch={epoch:02d}.ckpt"
        payload = {
            "state_dict": self.model.state_dict(),
            "epoch": epoch,
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, str(ckpt_path))
        print(f"[save] epoch ckpt → {ckpt_path}")
        return str(ckpt_path)

    def _save_best_ckpt(self, setting: str, optimizer=None) -> str:
        """Save temp/logs/exp_ETT/<setting>/pretrain/pretrain-best.ckpt"""
        ckpt_dir = self._pretrain_dir(setting)
        ckpt_path = ckpt_dir / "pretrain-best.ckpt"
        payload = { "state_dict": self.model.state_dict() }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, str(ckpt_path))
        print(f"[save] best ckpt  → {ckpt_path}")
        return str(ckpt_path)

    def _load_pretrain_ckpt(self, setting: str, epoch: int | None = None, best: bool = True, strict: bool = True):
        """
        Load a ckpt from temp/logs/exp_ETT/<setting>/pretrain/.
        If best=True, loads pretrain-best.ckpt, else loads pretrain-epoch=XX.ckpt.
        """
        ckpt_dir = self._pretrain_dir(setting)
        if best:
            ckpt_path = ckpt_dir / "pretrain-best.ckpt"
        else:
            if epoch is None:
                raise ValueError("epoch must be provided when best=False")
            ckpt_path = ckpt_dir / f"pretrain-epoch={epoch:02d}.ckpt"

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        map_location = f"cuda:{self.args.rank}" if torch.cuda.is_available() else "cpu"
        blob = torch.load(str(ckpt_path), map_location=map_location)
        state = blob.get("state_dict", blob)  # robust to raw state_dict or dict
        self.model.load_state_dict(state, strict=strict)
        print(f"[load] loaded ckpt  ← {ckpt_path}")
        return str(ckpt_path)

    def _build_model(self):
        # Map configuration parameters to the expected format
        features = self.args.features
        dataset = self.args.data
        
        if features == 'S':
            self.input_dim = 1
        elif features == 'M':
            if "ETT" in dataset:
                self.input_dim = 7
            elif dataset == 'ECL' or dataset == 'electricity':
                self.input_dim = 321
            elif dataset == 'solar_AL':
                self.input_dim = 137
            elif dataset == 'exchange':
                self.input_dim = 8
            elif dataset == 'traffic':
                self.input_dim = 862
            elif dataset == 'weather':
                self.input_dim = 21
            elif dataset == 'illness':
                self.input_dim = 7
        else:
            print('Error!')

        # Only support DPAD IMF Tree model for now
        model_name = getattr(self.args, 'model_name', 'DPAD_IMF_Tree')
        if 'DPAD_IMF_Tree' in model_name or 'exp_ETT' in model_name:
            from great_explosion_murder_god_dynamight.temp.z_old_temp.dpad_imf_tree import DPADIMFTree
            model = DPADIMFTree(
                output_len=self.args.pred_len,
                input_len=self.args.seq_len,
                input_dim=self.input_dim,
                enc_hidden=self.args.enc_hidden,
                dec_hidden=self.args.dec_hidden,
                num_levels=self.args.levels,
                dropout=self.args.dropout,
                K_IMP=self.args.K_IMP,
                RIN=self.args.RIN,
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}. Only DPAD_IMF_Tree is supported.")

        # print(model)
        return model

    def _get_data(self, flag):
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
        Data = data_dict[self.args.data]

        if flag == 'test':
            shuffle_flag = False; drop_last = True; batch_size = args.batch_size
        else:
            shuffle_flag = True; drop_last = True; batch_size = args.batch_size
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag, 
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            cols=args.cols
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last
            )

        return data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=float(self.args.lr))
        return model_optim

    def _select_criterion(self, losstype):
        if losstype == "mse":
            criterion = nn.MSELoss()
        elif losstype == "mae":
            criterion = nn.L1Loss()
        else:
            criterion = nn.L1Loss()
        return criterion

    def train(self, setting):
        train_loader = self._get_data(flag = 'train')
        valid_loader = self._get_data(flag = 'val')
        self.test_loader = self._get_data(flag = 'test')


        time_now = time.time()
        
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, delta=0.0002)
        
        model_optim = self._select_optimizer()
        criterion =  self._select_criterion("mse")

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        epoch_start = 0
        best_val = float('inf')

        for epoch in range(epoch_start, self.args.train_epochs):
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x,batch_y) in enumerate(train_loader):
                iter_count += 1
                
                model_optim.zero_grad()
                pred, true = self._process_one_batch_DPAD(batch_x, batch_y)

                loss = criterion(pred, true)
                train_loss.append(loss.item())

                if (i+1) % 100==0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time()-time_now)/iter_count
                    left_time = speed*((self.args.train_epochs - epoch)*train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch+1, time.time()-epoch_time))
            train_loss = np.average(train_loss)
            print('--------start to validate-----------')
            valid_loss = self.valid(valid_loader, criterion, flag="valid")
            print('--------start to test-----------')
            test_loss = self.valid(self.test_loader, criterion, flag="test")

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} valid Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, valid_loss, test_loss))

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} | Test Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, test_loss))

            early_stopping(valid_loss, self.model, str(pre_dir))
            # early_stopping(test_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            lr = adjust_learning_rate(model_optim, epoch+1, self.args)

        best_model_path = str(self._pretrain_dir(setting) / "pretrain-best.ckpt")
        save_model(epoch, lr, self.model, best_model_path, model_name=self.args.data, horizon=self.args.pred_len)
        
        return best_model_path

    def valid(self, valid_loader, criterion, flag):
        self.model.eval()
        total_loss = []

        mses = []
        maes = []


        for i, (batch_x, batch_y) in enumerate(valid_loader):
            pred, true = self._process_one_batch_DPAD(batch_x, batch_y)

            mae, mse = metric(pred.detach().cpu().numpy(), true.detach().cpu().numpy())
            mses.append(mse)
            maes.append(mae)

            loss = criterion(pred.detach().cpu(), true.detach().cpu())
            total_loss.append(loss)


        total_loss = np.average(total_loss)
        mse = np.average(mses)
        mae = np.average(maes)


        print('-----------start to {} {}-----------\n|  Normed  | mse:{:5.4f} | mae:{:5.4f} |'.format(self.args.rank, flag, mse, mae))
        
        return total_loss


    def test(self, setting, evaluate=0):
        
        self.model.eval()
        
        preds = []
        trues = []

        folder_path = f'./test_results/{setting}/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)


        if evaluate:
            self._load_pretrain_ckpt(setting, best=True, strict=True)
        for i, (batch_x, batch_y) in enumerate(self.test_loader):
            pred, true = self._process_one_batch_DPAD(batch_x, batch_y)
            pred = pred.detach().cpu().numpy()
            true = true.detach().cpu().numpy()

            preds.append(pred)
            trues.append(true)


        preds = np.array(preds)
        trues = np.array(trues)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])


        mae, mse, rmse, mape, mspe, corr = metric_(preds, trues)
        print('|  Normed  | mse:{:5.4f} | mae:{:5.4f} | rmse:{:5.4f} | mape:{:5.4f} | mspe:{:5.4f} | corr:{:5.4f} |'.format(mse, mae, rmse, mape, mspe, corr))
                
        # result save
        folder_path = 'exp/ETT_results/' + setting + '/'
        if not os.path.exists(folder_path):
             os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, corr = metric_(preds, trues)
        print('Test:mse:{:.4f}, mae:{:.4f}, rmse:{:.4f}, mape:{:.4f}, mspe:{:.4f}, corr:{:.4f}'.format(mse, mae, rmse, mape, mspe, corr))
      

        return mse, mae 


    def _process_one_batch_DPAD(self,batch_x, batch_y):
        batch_x = batch_x.float().to(self.args.rank)
        batch_y = batch_y.float()

        outputs = self.model(batch_x)

        f_dim = -1 if self.args.features=='MS' else 0
        # batch_y
        batch_y = batch_y[:,-self.args.pred_len:,f_dim:].to(self.args.rank)

        return outputs, batch_y


        
